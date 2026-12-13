#!/usr/bin/env python3
"""Directed checks of the GPU core's intra-warp pipelining (Verilator and the RISC-V assembler only, no EDA).

Runs tests/rtl/gpu_pipeline_tb.sv on Gpu_partitionedCore with straight-line programs (one optional divergent
block) whose every FP result is exact in FP32, and compares the final data memory with a Python model of the
program (every f register of every thread, fflags, and the words the program stores). Every thread runs the
same code on its own inputs (small integers). The bench also counts the pipelining events of each run
(gpu_pipeline_tb.sv); each test names the events it must produce in at least one configuration, so that a
passing test cannot be vacuous. Tests:

  raw_waw      RAW and WAW pairs of plain FP32 arithmetic at distances 1 to 6 (independent instructions in
               between), and a WAW behind a slow FDIV;
  war          younger writers of the sources of an older pipelined instruction: FMV.W.X and FCVT.S.W right
               behind it on the primary path (they can write before its replay), FLW through the memory
               admission unit while its replay waits behind an FDIV of its own slice, FP32 arithmetic collected
               beside a replay, and the next beat of a wide command;
  credits      long runs of independent FMAs of every warp, with FMV.W.X writes that take the FP result
               channel first (FP_MOVE_PRIORITY), so that the completion credits run out;
  divsqrt      FDIV and FSQRT between FMAs of their own warp (the DIV/SQRT waits for its slice's requests and
               keeps the slice), with dependent and independent successors;
  pair         (FP64 builds) FP32 instructions on the words of register pairs beside D instructions: a D result
               and FLD writing a pair whose odd word an older pipelined instruction reads (WAR on rd|1), a D
               source pair whose odd word a pipelined instruction writes (RAW), a D result over a pending odd
               word (WAW), FSD of such a pair;
  csr          an FCSR read right after a pipelined inexact FDIV (the read must wait for it: it accrues NX at
               its replay), then the same after a pipelined FDIV beside other warps' work;
  ssr_frep     (SSR + FREP builds) stream FMAs naming ft0/ft1 interleaved with plain FP32 arithmetic, then a
               FREP loop of plain FP32 arithmetic: the plain instructions outside the loop are pipelined, the
               stream instructions and the loop body are not (the bench counts any that are);
  random_*     random straight-line programs over ten registers (dense RAW/WAW/WAR at short distances) with
               FP32 arithmetic, sign injection, FMV.W.X, FCVT.S.W, FLW, FSW and a divergent block.

A corrupted expectation must be rejected (negative control of the comparison). --expect-failure turns the run
into a mutant check: it passes when some test fails. Cycles are directed-test diagnostics, not performance
results.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import threading

ROOT = Path(__file__).resolve().parents[3]
from tools.lib import experiment_config
from tools.lib.verilator_limits import gpu_collector_replication_args  # noqa: E402

TB = ROOT / "tests/rtl/gpu_pipeline_tb.sv"
FILELIST = ROOT / "GPU-RTL/filelist_pwidth.f"
IN_BASE, OUT_BASE, OUT_STRIDE, SCRATCH = 0x1000, 0x8000, 512, 304
# The fair-point switches, and FP_MOVE_PRIORITY 1 (organization C's value; the fair point keeps the RTL default 0) so
# that the FMV.W.X writes of the credits test take the FP result channel first.
FAIR = dict(RF_COLLECT_OVERLAP=1, HEAD_INT_PRIORITY=1, LOADS_PER_SLICE=4, WRITE_PORTS=2, COLLECTOR_SLOTS=4,
            FP_MOVE_PRIORITY=1, GROUP_POLICY=1)
CONFIGS = {
    # One slice per warp, no overlapped collection; NON_BLOCKING and BLOCKING load policy.
    "p4_w1": dict(PARTITIONS=1, SLICES=2),
    "p4_w1_blocking": dict(PARTITIONS=1, SLICES=2, LOAD_POLICY=0),
    # The fair-point switches: two slices per warp at P4 (two warps) and P8 (four warps per partition).
    "p4_w2": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, **FAIR),
    "p8_w2": dict(PARTITIONS=2, SLICES=8, WARP_SLICES=2, **FAIR),
    # Four slices per warp, two issue slots, four completion credits.
    "p4_w4": dict(PARTITIONS=1, SLICES=8, WARP_SLICES=4, **FAIR),
    "p4_w2_dual": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, ISSUE_SLOTS=2, FETCH_WIDTH=4, **FAIR),
    "p4_w2_credits4": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, FP_CREDITS=4, **FAIR),
    # FP64 register pairs, and SSR + FREP (organization C's mechanisms).
    "p8_w2_fp64": dict(PARTITIONS=2, SLICES=4, WARP_SLICES=2, ENABLE_FP64=1, **FAIR),
    "p4_w1_fp64": dict(PARTITIONS=1, SLICES=2, ENABLE_FP64=1),
    # With one beat per warp every collected instruction is whole, so the stream FMAs reach the pipelining
    # decision (with two beats their stream data arrive for beat 0 a cycle before beat 1).
    "p4_w1_ssr": dict(PARTITIONS=1, SLICES=2, SSR=1, FREP=1, **FAIR),
    "p4_w2_ssr": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, SSR=1, FREP=1, **FAIR),
    "p8_w2_ssr": dict(PARTITIONS=2, SLICES=8, WARP_SLICES=2, SSR=1, FREP=1, **FAIR),
}
POOL = list(range(3, 13))       # registers of the random programs
CONSTS = {20: 3, 21: -5, 22: 7, 23: 2}   # x20..x23: integers (FCVT.S.W), their FP32 bits in x24..x27


# ------------------------------------------------------------------------------------------------ exact model
def bits32(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def exact32(v, negzero=False):
    """v as FP32 bits if it is zero (signed by negzero) or a normal FP32 number exactly (magnitude 2**-20 to
    2**24, so nothing is rounded, subnormal or large), else None."""
    if v == 0:
        return 0x80000000 if negzero else 0
    if abs(v) >= 2 ** 24 or abs(v) < Fraction(1, 2 ** 20):
        return None
    b = bits32(v)
    return b if from32(b) == v else None


def from32(b):
    s, e, m = b >> 31, (b >> 23) & 0xff, b & 0x7fffff
    if e == 0 and m == 0:
        return Fraction(0)
    assert 0 < e < 255, f"{b:08x} is not a normal number"
    return (-1) ** s * Fraction((1 << 23) | m, 1 << 23) * Fraction(2) ** (e - 127)


def isqrt_exact(v):
    if v <= 0 or v.denominator != 1:
        return None
    r = math.isqrt(v.numerator)
    return Fraction(r) if r * r == v.numerator else None


ARITH = {"fadd.s": 2, "fsub.s": 2, "fmul.s": 2, "fmadd.s": 3, "fmsub.s": 3, "fnmsub.s": 3, "fnmadd.s": 3,
         "fdiv.s": 2, "fsqrt.s": 1, "fmin.s": 2, "fmax.s": 2}


def fp_op(op, words):
    """IEEE result bits of an FP32 operation in round-to-nearest-even, or None if the exact result is not
    representable (rounded, subnormal, overflowing) or the operation is invalid or divides by zero."""
    v = [from32(w) for w in words]
    s = [w >> 31 for w in words]

    def add(x, sx, y, sy):          # x + y with signed zeros: an exact zero sum is +0 unless both are -0
        r = x + y
        return exact32(r, negzero=(r == 0 and x == 0 and y == 0 and sx and sy))
    if op == "fadd.s":
        return add(v[0], s[0], v[1], s[1])
    if op == "fsub.s":
        return add(v[0], s[0], -v[1], 1 - s[1])
    if op == "fmul.s":
        return exact32(v[0] * v[1], negzero=bool(s[0] ^ s[1]))
    if op in ("fmadd.s", "fmsub.s", "fnmsub.s", "fnmadd.s"):
        neg_p, neg_c = op in ("fnmsub.s", "fnmadd.s"), op in ("fmsub.s", "fnmadd.s")
        p, sp = v[0] * v[1], s[0] ^ s[1]
        c, sc = v[2], s[2]
        return add(-p if neg_p else p, sp ^ neg_p, -c if neg_c else c, sc ^ neg_c)
    if op == "fdiv.s":
        if v[1] == 0:
            return None
        return exact32(v[0] / v[1], negzero=bool(s[0] ^ s[1]))
    if op == "fsqrt.s":
        if v[0] == 0:
            return words[0]
        r = isqrt_exact(v[0])
        return None if r is None else exact32(r)
    if op in ("fmin.s", "fmax.s"):
        a, b = (v[0], -s[0]), (v[1], -s[1])     # -0 orders below +0 (key: value, then sign)
        lo, hi = (words[0], words[1]) if a <= b else (words[1], words[0])
        return lo if op == "fmin.s" else hi
    raise ValueError(op)
SIGN = ("fsgnj.s", "fsgnjn.s", "fsgnjx.s")


class Thread:
    """Architectural state of one thread for the model: f words, integer constants, its memory words."""

    def __init__(self, tid, inputs):
        self.tid = tid
        self.f = list(inputs)
        self.mem = {}          # word address -> value (input region and stores)
        for r, w in enumerate(inputs):
            self.mem[IN_BASE // 4 + 32 * tid + r] = w

    def val(self, r):
        return from32(self.f[r])

    def apply(self, ins):
        """Execute one instruction (a tuple); returns False if the result would not be exact."""
        op = ins[0]
        if op in ARITH:
            b = fp_op(op, [self.f[r] for r in ins[2:2 + ARITH[op]]])
            if b is None:
                return False
            self.f[ins[1]] = b
        elif op in SIGN:
            a, b = self.f[ins[2]], self.f[ins[3]]
            sb = {"fsgnj.s": b >> 31, "fsgnjn.s": 1 - (b >> 31), "fsgnjx.s": (a ^ b) >> 31}[op]
            self.f[ins[1]] = (a & 0x7fffffff) | (sb << 31)
        elif op == "fmv.w.x":           # rd, x register holding FP32 bits (x0: +0.0)
            self.f[ins[1]] = 0 if ins[2] == 0 else bits32(CONSTS[ins[2] - 4])
        elif op == "fcvt.s.w":          # rd, x20..x23
            self.f[ins[1]] = bits32(CONSTS[ins[2]])
        elif op == "flw":               # rd, input word index
            self.f[ins[1]] = self.mem[IN_BASE // 4 + 32 * self.tid + ins[2]]
        elif op == "fsw":               # rs2, scratch word index
            self.mem[(OUT_BASE + OUT_STRIDE * self.tid) // 4 + SCRATCH // 4 + ins[2]] = self.f[ins[1]]
        else:
            raise ValueError(op)
        return True


def asm(ins):
    op = ins[0]
    if op in ARITH:
        return f"{op} f{ins[1]}, " + ", ".join(f"f{r}" for r in ins[2:2 + ARITH[op]])
    if op in SIGN:
        return f"{op} f{ins[1]}, f{ins[2]}, f{ins[3]}"
    if op == "fmv.w.x":
        return f"fmv.w.x f{ins[1]}, x{ins[2]}"
    if op == "fcvt.s.w":
        return f"fcvt.s.w f{ins[1]}, x{ins[2]}"
    if op == "flw":
        return f"flw f{ins[1]}, {4 * ins[2]}(x1)"
    if op == "fsw":
        return f"fsw f{ins[1]}, {SCRATCH + 4 * ins[2]}(x2)"
    raise ValueError(op)


@dataclass
class Test:
    name: str
    body: list                         # instructions (tuples) or raw asm strings with their model
    needs: tuple = ()                  # bench events that must be nonzero in some configuration
    diverge: tuple = (0, 0)            # (first, end) of body indices that threads with tid & 1 skip
    fp64: bool = False
    ssr: bool = False
    raw_model: object = None           # for hand-written programs: f(thread) applying the body to the model
    inputs: object = None              # f(tid, r) -> Fraction input of f r (default small integers)
    fflags: int = 0                    # expected accrued fflags at the end

    def program(self):
        lines = [".option norvc", ".text", "_start:", "csrr x6, mhartid", "slli x7, x6, 7",
                 f"li x1, {IN_BASE:#x}", "add x1, x1, x7", "slli x9, x6, 9", f"li x2, {OUT_BASE:#x}",
                 "add x2, x2, x9", "csrrw x0, fflags, x0"]
        for x, v in CONSTS.items():
            lines += [f"li x{x}, {v}", f"li x{x + 4}, {bits32(v):#x}"]
        lines += [f"flw f{r}, {4 * r}(x1)" for r in range(32)]
        for k, ins in enumerate(self.body):
            if self.diverge[1] and k == self.diverge[0]:
                lines += ["andi x10, x6, 1", "bnez x10, 1f"]
            lines.append(ins if isinstance(ins, str) else asm(ins))
            if self.diverge[1] and k == self.diverge[1] - 1:
                lines.append("1:")
        lines += [f"fsw f{r}, {8 * r}(x2)" for r in range(32)]
        lines += ["csrr x16, fflags", "sw x16, 256(x2)", "ebreak"]
        return "\n".join(lines) + "\n"

    def input_word(self, tid, r):
        v = self.inputs(tid, r) if self.inputs else Fraction(1 + (3 * tid + 5 * r) % 7) * (1 if (tid + r) % 3 else -1)
        return bits32(v)

    def expected(self, threads):
        """Expected data image after the run (dict word address -> value) and the input image."""
        image, want = {}, {}
        for t in range(threads):
            inputs = [self.input_word(t, r) for r in range(32)]
            th = Thread(t, inputs)
            image.update(th.mem)
            if self.raw_model:
                self.raw_model(th)
            else:
                for k, ins in enumerate(self.body):
                    if self.diverge[1] and (t & 1) and self.diverge[0] <= k < self.diverge[1]:
                        continue
                    if not th.apply(ins):
                        raise ValueError(f"{self.name}: instruction {k} {ins} is not exact for thread {t}")
            out = (OUT_BASE + OUT_STRIDE * t) // 4
            for r in range(32):
                want[out + 2 * r] = th.f[r]
            want[out + 64] = self.fflags    # fflags: every operation is exact unless the test says otherwise
            want.update({a: v for a, v in th.mem.items() if a >= OUT_BASE // 4})
        return image, want


# ------------------------------------------------------------------------------------------------ programs
def raw_waw():
    body = []
    for d in range(1, 7):
        body.append(("fmul.s", 16, 3, 4))                       # producer
        body += [("fadd.s", 24 + i, 5, 6) for i in range(d - 1)]
        body.append(("fadd.s", 17, 16, 7))                      # RAW at distance d
        body.append(("fmadd.s", 18, 17, 8, 18))                 # accumulate (RAW and WAW on f18)
        body.append(("fsub.s", 19, 9, 10))                      # WAW pair at distance d on f19
        body += [("fmul.s", 25 + i, 8, 9) for i in range(d - 1)]
        body.append(("fadd.s", 19, 11, 12))
        body.append(("fsw", 19, d))
    # WAW behind a slow FDIV (divisor f13 holds a power of two, see inputs).
    body += [("fdiv.s", 20, 14, 13), ("fadd.s", 20, 3, 4), ("fadd.s", 21, 20, 5)]
    return Test("raw_waw", body, needs=("pipe_collects", "pipe_replays", "same_warp_overlaps"),
                inputs=lambda t, r: Fraction(2 ** (t % 3)) if r == 13 else
                Fraction(1 + (3 * t + 5 * r) % 7) * (1 if (t + r) % 3 else -1))


def war():
    body = []
    for k in range(3):
        # The older reader (three odd sources: with two beats both words of a register share a bank), then
        # fast younger writers of its sources on the primary path.
        body += [("fmadd.s", 22, 9, 11, 13), ("fmv.w.x", 9, 24 + k), ("fcvt.s.w", 11, 20 + k), ("flw", 13, 3 + k),
                 ("fsw", 22, k)]
        body += [("fmul.s", 23, 15, 17), ("fadd.s", 15, 3, 4), ("fsub.s", 17, 5, 6), ("fsw", 23, 3 + k)]
        # A reader whose replay waits behind an FDIV of its own slice (f28 holds a power of two), then loads
        # of its sources: the memory admission unit runs independently of the held replay.
        body += [("fdiv.s", 30, 3, 28), ("fmadd.s", 25, 19, 21, 27), ("flw", 21, 7 + k), ("flw", 19, 10 + k),
                 ("fmv.w.x", 27, 25 + k), ("fsw", 25, 6 + k), ("fsw", 30, 12 + k)]
        body += [("fadd.s", 26, 29, 31), ("fmul.s", 29, 3, 3), ("fadd.s", 31, 26, 4), ("fsw", 31, 9 + k)]
    return Test("war", body, needs=("war_present", "war_mem", "war_raw"),
                inputs=lambda t, r: Fraction(2 ** (t % 3)) if r == 28 else
                Fraction(1 + (3 * t + 5 * r) % 7) * (1 if (t + r) % 3 else -1))


def credits():
    body = []
    for rep in range(3):
        body += [("fmadd.s", 8 + i, 3, 4, 5) for i in range(16)]
        body += [("fmv.w.x", 24 + (i % 4), 24 + (i % 4)) for i in range(4)]
        body += [("fadd.s", 6, 8 + i, 9 + i) for i in range(0, 15, 2)]
    return Test("credits", body, needs=("credit_waits",))


def divsqrt():
    body = []
    for k in range(3):
        body += [("fdiv.s", 20, 14, 13), ("fmadd.s", 21, 3, 4, 5), ("fmadd.s", 22, 4, 5, 6),
                 ("fsqrt.s", 23, 15), ("fmul.s", 24, 6, 7), ("fadd.s", 25, 20, 23), ("fmadd.s", 26, 21, 22, 24),
                 ("fdiv.s", 27, 26, 13), ("fadd.s", 28, 3, 7), ("fsw", 25, k), ("fsw", 27, 3 + k)]
    return Test("divsqrt", body, needs=("div_slice_waits", "fma_div_waits"),
                inputs=lambda t, r: Fraction(2 ** (t % 3)) if r == 13 else
                Fraction((1 + (t + r) % 5) ** 2) if r == 15 else
                Fraction(1 + (3 * t + 5 * r) % 7) * (1 if (t + r) % 3 else -1))


def random_test(seed, threads, n=72):
    rng = random.Random(seed)
    inputs = lambda t, r: Fraction(2 ** ((t + r) % 3)) if r in (11, 12) else \
        Fraction(1 + (7 * t + 3 * r) % 9) * (1 if (t * r + r) % 4 else -1)
    probe = [Thread(t, [bits32(inputs(t, r)) for r in range(32)]) for t in range(threads)]
    body, stores = [], 0
    div = (rng.randrange(n // 3, n // 2), 0)
    div = (div[0], div[0] + rng.randrange(5, 12))
    ops = list(ARITH) + list(SIGN) + ["fmv.w.x", "fcvt.s.w", "flw", "fsw"]
    weights = [6, 6, 5, 6, 3, 3, 3, 2, 1, 1, 1] + [1, 1, 1] + [2, 2, 2, 2]
    while len(body) < n:
        op = rng.choices(ops, weights)[0]
        rd = rng.choice(POOL)
        if op in ARITH:
            srcs = [rng.choice(POOL) for _ in range(ARITH[op])]
            if op == "fdiv.s":
                srcs[1] = rng.choice((11, 12))
            ins = (op, rd, *srcs)
        elif op in SIGN:
            ins = (op, rd, rng.choice(POOL), rng.choice(POOL))
        elif op == "fmv.w.x":
            ins = (op, rd, rng.choice((24, 25, 26, 27)))
        elif op == "fcvt.s.w":
            ins = (op, rd, rng.choice((20, 21, 22, 23)))
        elif op == "flw":
            ins = (op, rd, rng.randrange(3, 11))
        else:
            ins = (op, rng.choice(POOL), stores)
            stores += 1
        if rd in (11, 12) and op not in ("fsw",):
            continue                     # keep the power-of-two divisors
        k = len(body)
        trial = [Thread(t, list(th.f)) for t, th in enumerate(probe)]
        for th, old in zip(trial, probe):
            th.mem = dict(old.mem)
        ok = all(th.apply(ins) for t, th in enumerate(trial)
                 if not ((t & 1) and div[0] <= k < div[1]))
        if not ok:
            continue
        probe = trial
        body.append(ins)
    return Test(f"random_{seed}", body, needs=("pipe_collects", "war_present", "war_raw"), diverge=div,
                inputs=inputs)


def pair():
    """FP64 builds: FP32 instructions on words of pairs beside D instructions."""
    lines = [
        # WAR on rd|1 through FLD while the reader's replay waits behind an FDIV of its slice (f28 holds a power
        # of two): the pipelined fmul.s reads f31 (the odd word of pair f30); FLD writes f30/f31.
        "fdiv.s f18, f3, f28", "fmul.s f19, f31, f3", "fld f30, 40(x1)",
        # WAR on rd|1: the pipelined fadd.s reads f5 (the odd word of pair f4); the D result writes f4/f5.
        "fmadd.s f20, f5, f7, f9", "fcvt.d.w f4, x21",
        # WAR on rd|1 through FLD: the pipelined fmul.s reads f15; FLD writes f14/f15.
        "fmul.s f22, f15, f3", "fld f14, 24(x1)",
        # RAW on the odd word: the pipelined fmul.s writes f9; fsgnj.d reads the pair f8/f9 and writes f10/f11.
        "fmul.s f9, f3, f6", "fsgnj.d f10, f8, f8",
        # WAW on rd|1: the pipelined fadd.s writes f13; the D result writes f12/f13 afterwards.
        "fadd.s f13, f3, f3", "fcvt.d.w f12, x22",
        # FSD of a pair whose odd word a pipelined instruction writes.
        "fadd.s f17, f3, f6", f"fsd f16, {SCRATCH}(x2)",
        # A D source over a pipelined FP32 result: fcvt.s.d of a pair written by fcvt.d.w, then FP32 use.
        "fcvt.d.w f24, x20", "fadd.s f26, f27, f3", "fcvt.s.d f28, f24", "fadd.s f29, f28, f26",
    ]

    def model(th):
        f = th.f
        def d2w(v):
            b = struct.unpack("<Q", struct.pack("<d", float(v)))[0]
            return b & 0xffffffff, b >> 32
        def e(op, *regs):
            b = fp_op(op, [f[r] for r in regs])
            assert b is not None, (op, regs)
            return b
        f[18] = e("fdiv.s", 3, 28)
        f[19] = e("fmul.s", 31, 3)
        f[30], f[31] = th.mem[IN_BASE // 4 + 32 * th.tid + 10], th.mem[IN_BASE // 4 + 32 * th.tid + 11]
        f[20] = e("fmadd.s", 5, 7, 9)
        f[4], f[5] = d2w(CONSTS[21])
        f[22] = e("fmul.s", 15, 3)
        f[14], f[15] = th.mem[IN_BASE // 4 + 32 * th.tid + 6], th.mem[IN_BASE // 4 + 32 * th.tid + 7]
        f[9] = e("fmul.s", 3, 6)
        f[10], f[11] = f[8], f[9]
        f[13] = e("fadd.s", 3, 3)
        f[12], f[13] = d2w(CONSTS[22])
        f[17] = e("fadd.s", 3, 6)
        out = (OUT_BASE + OUT_STRIDE * th.tid) // 4 + SCRATCH // 4
        th.mem[out], th.mem[out + 1] = f[16], f[17]
        f[24], f[25] = d2w(CONSTS[20])
        f[26] = e("fadd.s", 27, 3)
        f[28] = bits32(CONSTS[20])
        f[29] = e("fadd.s", 28, 26)
    return Test("pair", lines * 1, needs=("war_pair", "war_mem", "pipe_collects"), fp64=True, raw_model=model,
                inputs=lambda t, r: Fraction(2 ** (t % 3)) if r == 28 else Fraction(1 + (3 * t + 5 * r) % 7))


def csr():
    """An FCSR read right after a pipelined FDIV that sets NX (f3 / 3, f3 not a multiple of 3): the read waits
    for the FDIV, which accrues its flags only at its replay and response. Integer work first lets the FP loads
    of the prologue settle, so that the FDIVs are collected whole (pipelined); each FDIV has its own
    destination, overwritten at the end."""
    lines = [f"li x19, {40 + 4 * k}" if k == 0 else "addi x19, x19, -1" for k in range(1)]
    lines += ["9:", "addi x19, x19, -1", "bnez x19, 9b"]
    for k in range(3):
        lines += [f"fdiv.s f{8 + k}, f3, f7", "csrr x17, fflags", f"sw x17, {SCRATCH + 4 * k}(x2)",
                  "csrrw x0, fflags, x0", "fmadd.s f20, f3, f4, f5", f"fdiv.s f{12 + k}, f4, f7", "fadd.s f21, f20, f4",
                  "frflags x18", f"sw x18, {SCRATCH + 12 + 4 * k}(x2)"]
    lines += [f"fmv.w.x f{r}, x24" for r in (8, 9, 10, 12, 13, 14)]

    def model(th):
        f = th.f
        out = (OUT_BASE + OUT_STRIDE * th.tid) // 4 + SCRATCH // 4
        for k in range(3):
            th.mem[out + k] = 1                        # NX of f3 / 3
            f[20] = fp_op("fmadd.s", [f[3], f[4], f[5]])
            f[21] = fp_op("fadd.s", [f[20], f[4]])
            th.mem[out + 3 + k] = 1                    # NX of f4 / 3
        for r in (8, 9, 10, 12, 13, 14):
            f[r] = bits32(CONSTS[20])
    return Test("csr", lines, needs=("csr_waits",), raw_model=model, fflags=1,
                inputs=lambda t, r: Fraction(3) if r == 7 else Fraction((1, 2, 4, 5, 7, 8)[(t + r) % 6]))


def ssr_frep():
    """SSR + FREP builds: stream FMAs (old path), plain FP32 arithmetic (pipelined), a FREP loop (old path). The
    stream FMAs and the loop body are independent instructions (each could be collected whole), so that only the
    exclusion keeps them off the pipelined path."""
    lines = []
    for k, base in ((0, 16), (1, 24)):
        c = 0x7d0 + 16 * k
        lines += ["li x24, 0", f"csrw {c + 1:#x}, x24", "li x24, 7", f"csrw {c + 2:#x}, x24", "li x24, 4",
                  f"csrw {c + 6:#x}, x24", "li x24, 0", f"csrw {c + 10:#x}, x24", f"addi x24, x1, {4 * base}",
                  f"csrw {c:#x}, x24"]
    lines += ["csrsi 0x7c0, 1"]
    for i in range(8):
        lines += [f"fmadd.s f{8 + i}, f0, f1, f3", "fadd.s f21, f21, f3", "fmul.s f22, f4, f5"]
    lines += ["csrci 0x7c0, 1", "fadd.s f20, f8, f9"] + [f"fadd.s f20, f20, f{10 + i}" for i in range(6)]
    lines += ["li x5, 3", ".insn r 0x2b, 0, 0x0, x0, x5, x1",
              "fmul.s f23, f6, f7", "fadd.s f24, f6, f4", "fadd.s f25, f23, f24", "fmul.s f26, f25, f3"]

    def model(th):
        f = th.f
        e = lambda op, *w: fp_op(op, list(w))
        stream0, stream1 = list(f[16:24]), list(f[24:32])
        for i in range(8):
            f[8 + i] = e("fmadd.s", stream0[i], stream1[i], f[3])
            f[21] = e("fadd.s", f[21], f[3])
            f[22] = e("fmul.s", f[4], f[5])
        f[20] = e("fadd.s", f[8], f[9])
        for i in range(6):
            f[20] = e("fadd.s", f[20], f[10 + i])
        f[23] = e("fmul.s", f[6], f[7])
        f[24] = e("fadd.s", f[6], f[4])
        f[25] = e("fadd.s", f[23], f[24])
        f[26] = e("fmul.s", f[25], f[3])
    return Test("ssr_frep", lines, needs=("pipe_collects",), ssr=True, raw_model=model,
                inputs=lambda t, r: Fraction(1 + (3 * t + 5 * r) % 7))


# ------------------------------------------------------------------------------------------------ runner
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(prefix, text, out):
    src, obj, binary = out.with_suffix(".s"), out.with_suffix(".o"), out.with_suffix(".bin")
    src.write_text(text)
    subprocess.run([prefix + "as", "-march=rv32ifd_zicsr_zifencei_zmmul", "-mabi=ilp32d", str(src), "-o", str(obj)],
                   check=True, timeout=120, capture_output=True)
    subprocess.run([prefix + "objcopy", "-O", "binary", "-j", ".text", str(obj), str(binary)],
                   check=True, timeout=120)
    data = binary.read_bytes()
    out.write_text("".join(f"{int.from_bytes(data[i:i + 4], 'little'):08x}\n" for i in range(0, len(data), 4)))
    for f in (obj, binary):
        f.unlink()


def build(args, config, out):
    command = [args.verilator, "-Wno-fatal", "-Wno-WIDTH", "-Wno-PINMISSING", "-Werror-UNOPTFLAT",
               "-Werror-LATCH", "--top-module", "Gpu_pipeline_tb", "-IGPU-RTL", "-f", str(FILELIST.relative_to(ROOT)),
               str(TB.relative_to(ROOT)), *[f"-G{k}={v}" for k, v in config.items()],
               *gpu_collector_replication_args(config.get("COLLECTOR_SLOTS", 4), config.get("WARP_SLICES", 1)),
               "--binary", "--timing", "--assert", "--build", "-j", "2", "--Mdir", str(out / "obj")]
    with (out / "build.log").open("w") as f:
        f.write(repr(command) + "\n")
        f.flush()
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=7200)
    return out / "obj/VGpu_pipeline_tb"


def run(binary, imem, dmem, dump, log):
    r = subprocess.run([str(binary), f"+IMEM={imem}", f"+DMEM={dmem}", f"+DUMP={dump}", "+MAX_CYCLES=400000"],
                       cwd=ROOT, text=True, capture_output=True, timeout=1800)
    log.write_text(r.stdout + r.stderr)
    m = re.search(r"\[pipe-tb\] (\{.*\})", r.stdout)
    ok = r.returncode == 0 and m is not None
    return dict(ok=ok, events=json.loads(m[1]) if m else None, error=None if ok else (r.stdout + r.stderr)[-1500:])


def compare(want, dump):
    for addr, value in sorted(want.items()):
        if dump[addr] != value:
            return f"word {4 * addr:#x}: got {dump[addr]:08x} want {value:08x}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    ap.add_argument("--random", type=int, default=6, help="random programs per configuration")
    ap.add_argument("--seed", type=int, default=7919)
    ap.add_argument("--only", nargs="*", default=None, help="run only these test names")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--expect-failure", action="store_true", help="mutant run: pass if some test fails")
    ap.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    ap.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = ap.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = [FILELIST, TB, Path(__file__)]
    files += [ROOT / x.strip() for x in FILELIST.read_text().splitlines() if x.strip() and not x.startswith("#")]
    hashes = {str(f.relative_to(ROOT)): sha(f) for f in files}
    report = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
                  source_sha256=hashes, expect_failure=args.expect_failure,
                  scope="Directed intra-warp pipelining checks against an exact FP32 model; not ISA conformance "
                        "or performance.", configs=[])
    lock = threading.Lock()
    failures, coverage = [], {}

    def save():
        with lock:
            (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    save()
    for name in args.configs:
        config = CONFIGS[name]
        threads = 4 * config.get("PARTITIONS", 1) * config.get("SLICES", 2)
        case = out / name
        case.mkdir()
        binary = build(args, config, case)
        tests = [raw_waw(), war(), credits(), divsqrt(), csr()]
        tests += [random_test(args.seed + 101 * i + sum(map(ord, name)), threads) for i in range(args.random)]
        if config.get("ENABLE_FP64"):
            tests.append(pair())
        if config.get("SSR"):
            tests.append(ssr_frep())
        if args.only:
            tests = [t for t in tests if t.name in args.only]
        rows = []

        def one(test):
            if args.expect_failure and failures:
                return dict(name=test.name, status="SKIPPED")
            d = case / test.name
            d.mkdir()
            image, want = test.expected(threads)
            words = [0] * 16384
            for a, v in image.items():
                words[a] = v
            (d / "dmem.hex").write_text("".join(f"{w:08x}\n" for w in words))
            assemble(args.riscv_prefix, test.program(), d / "prog.hex")
            res = run(binary, d / "prog.hex", d / "dmem.hex", d / "out.dump", d / "run.log")
            row = dict(name=test.name, events=res["events"])
            if not res["ok"]:
                row.update(status="FAIL", error=res["error"])
                return row
            dump = [int(x, 16) for x in (d / "out.dump").read_text().split()]
            err = compare(want, dump)
            if err:
                row.update(status="FAIL", error=err)
                return row
            ev = res["events"]
            if ev["ssr_named"] or ev["frep_body"]:
                row.update(status="FAIL", error=f"pipelined SSR-naming {ev['ssr_named']} / FREP-body "
                                                f"{ev['frep_body']} instructions")
                return row
            (d / "out.dump").unlink()
            row["status"] = "PASS"
            return row

        with ThreadPoolExecutor(max(1, args.jobs)) as pool:
            for row in pool.map(one, tests):
                rows.append(row)
                if row["status"] not in ("PASS", "SKIPPED"):
                    with lock:
                        failures.append(f"{name}/{row['name']}: {str(row.get('error'))[:300]}")
                elif row["status"] == "PASS":
                    test = next(t for t in tests if t.name == row["name"])
                    key = re.sub(r"_\d+$", "", test.name)
                    for need in test.needs:
                        coverage.setdefault(f"{key}:{need}", 0)
                        coverage[f"{key}:{need}"] += row["events"][need]
        # Negative control of the comparison: a corrupted expectation is rejected.
        neg = None
        sample = next((r for r in rows if r["status"] == "PASS"), None)
        if sample:
            test = next(t for t in tests if t.name == sample["name"])
            image, want = test.expected(threads)
            d = case / test.name
            res = run(binary, d / "prog.hex", d / "dmem.hex", d / "out.dump", d / "neg.log")
            dump = [int(x, 16) for x in (d / "out.dump").read_text().split()]
            addr = min(want)
            want[addr] ^= 1
            neg = "PASS" if res["ok"] and compare(want, dump) else "FAIL"
            (d / "out.dump").unlink()
            if neg != "PASS":
                failures.append(f"{name}: corrupted expectation not rejected")
        totals = {k: sum((r.get("events") or {}).get(k, 0) for r in rows)
                  for k in ("pipe_collects", "same_warp_overlaps", "pipe_replays", "war_present", "war_pair",
                            "war_mem", "war_raw", "credit_waits", "div_slice_waits", "fma_div_waits")}
        totals["max_slice_inflight"] = max([(r.get("events") or {}).get("max_slice_inflight", 0) for r in rows] or [0])
        summary = dict(tests=len(rows), passed=sum(r["status"] == "PASS" for r in rows),
                       corrupted_expectation_rejected=neg, events=totals)
        with lock:
            report["configs"].append(dict(name=name, config=config, threads=threads, summary=summary, tests=rows))
        save()
        print(f"{name}: {summary}", flush=True)
        subprocess.run(["rm", "-rf", str(case / "obj")], check=True)
        if args.expect_failure and failures:
            break
    if not args.expect_failure and not args.only:
        missing = [k for k, v in coverage.items() if v == 0]
        if missing:
            failures.append(f"events never produced: {missing}")
    report["coverage"] = coverage
    changed = [f for f, h in hashes.items() if sha(ROOT / f) != h]
    if changed:
        report.update(status="FAIL", error=f"sources changed during the run: {changed}")
    elif args.expect_failure:
        report.update(status="PASS" if failures else "FAIL", failures=failures[:20])
    else:
        report.update(status="PASS" if not failures else "FAIL", failures=failures[:50])
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps(dict(status=report["status"], failures=report.get("failures", [])[:10]), indent=1))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
