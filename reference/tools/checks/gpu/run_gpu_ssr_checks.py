#!/usr/bin/env python3
"""Directed, random and mutant checks of the GPU SSR (stream semantic registers, GpuCore SSR=1).

Every test is an assembled RV32IF + Zmmul program run by tests/rtl/gpu_ssr_tb.sv on Gpu_partitionedCore with
SSR=1. All threads run the same program (the thread id selects bases and branches); each thread writes
its observations (stream elements read through fmv.x.w, FP results, CSR values) to its own output area,
and the write-stream tests store through ft2. A Python reference of the stream element order (nested
dimensions, repeat, window replay) gives the expected data memory; the dump after all lanes halted must
match it word for word, including the done marker of every thread that must complete and its absence for
threads that must halt on an illegal instruction. Mutants are copies of GPU-RTL with one deliberate SSR
bug each; the directed suite must fail on every mutant. Cycles are diagnostics, not benchmark results.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
from tools.lib import experiment_config

ROOT = Path(__file__).resolve().parents[3]
TB = ROOT / "tests/rtl/gpu_ssr_tb.sv"
FILELIST = ROOT / "GPU-RTL/filelist_pwidth.f"

# Hardware variants of the testbench: P8 with two beats (the fair point's shape at N32), one partition
# with four beats, and an FP32-only build with one beat.
CONFIGS = {
    "p8_wb2": dict(PARTITIONS=2, SLICES=4, WARP_SLICES=2, LOADS_PER_SLICE=4, ENABLE_FP64=1),
    "p4_wb4": dict(PARTITIONS=1, SLICES=8, WARP_SLICES=4, LOADS_PER_SLICE=4, ENABLE_FP64=1),
    "p8_wb1_fp32": dict(PARTITIONS=2, SLICES=2, WARP_SLICES=1, LOADS_PER_SLICE=1, ENABLE_FP64=0, HEAD_INT_PRIORITY=0),
}

# Data memory map (64 KiB): input pattern, write-stream destinations, per-thread output areas.
IN, IN_END = 0x1000, 0x8000
WOUT, WOUT_END = 0x8000, 0xC000
OUT, OUT_STRIDE = 0xC000, 0x100
DONE = 0x600D
SSR_CSR, CFG = 0x7C0, 0x7D0


def f2b(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def b2f(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def pattern(addr):
    """Input word at a byte address: a small integer as FP32, so sums and products are exact."""
    return f2b(float(((addr >> 2) * 7) % 251 - 125))


def csr(s, f):
    return CFG + 16 * s + f


class Stream:
    """A stream descriptor (fields as written) and the Python reference of its element order."""

    def __init__(self, bounds, strides, rep=0, replay1=False):
        self.bounds, self.strides = list(bounds), list(strides)
        self.dims, self.rep, self.replay1 = len(bounds), rep, replay1

    @property
    def shape(self):
        return (self.dims - 1) | (16 if self.replay1 else 0)

    def addrs(self, base, deliveries=True):
        idx = [0] * 4
        strides = list(self.strides) + [0] * (4 - self.dims)
        bounds = list(self.bounds) + [0] * (4 - self.dims)
        if self.replay1 and self.dims >= 2:
            strides[1] = 0
        out = []
        for i3 in range(bounds[3] + 1):
            for i2 in range(bounds[2] + 1):
                for i1 in range(bounds[1] + 1):
                    for i0 in range(bounds[0] + 1):
                        a = (base + i0 * strides[0] + i1 * strides[1] + i2 * strides[2] + i3 * strides[3]) & 0xFFFFFFFF
                        out += [a] * ((self.rep + 1) if deliveries else 1)
        return out

    def config(self, s):
        """Assembly writing the warp-uniform fields of stream s."""
        lines = [f"li t0, {self.rep}", f"csrw {csr(s, 1):#x}, t0"]
        for d in range(4):
            lines += [f"li t0, {self.bounds[d] if d < self.dims else 0}", f"csrw {csr(s, 2 + d):#x}, t0",
                      f"li t0, {self.strides[d] if d < self.dims else 0}", f"csrw {csr(s, 6 + d):#x}, t0"]
        lines += [f"li t0, {self.shape}", f"csrw {csr(s, 10):#x}, t0"]
        return lines


class Program:
    """Builds the per-thread program and its expected memory."""

    def __init__(self, threads):
        self.threads = threads
        self.lines = []
        self.out = {t: [] for t in range(threads)}       # words written at the output pointer
        self.mem = {}                                     # other expected words (write streams)
        self.done = set(range(threads))                   # threads that reach the done marker
        self.init = {}                                     # extra initial data words
        self.tb_checks = {}                                # expected [gpu-ssr-tb] counters

    def asm(self, *lines):
        self.lines += list(lines)

    def emit_word(self, reg="t1"):
        self.asm(f"sw {reg}, 0(s11)", "addi s11, s11, 4")

    def text(self):
        head = [".text", ".globl _start", "_start:", "csrr s0, mhartid", f"li s10, {OUT:#x}", "slli t0, s0, 8",
                "add s10, s10, t0", "mv s11, s10"]
        tail = [f"li t0, {DONE:#x}", f"sw t0, {OUT_STRIDE - 4}(s10)", "ebreak", "1: j 1b"]
        return "\n".join(head + self.lines + tail) + "\n"

    def expected_memory(self):
        mem = {}
        for a in range(IN, IN_END, 4):
            mem[a] = self.init.get(a, pattern(a))
        for a in range(WOUT, WOUT_END, 4):
            mem[a] = 0
        for t in range(self.threads):
            base = OUT + t * OUT_STRIDE
            words = self.out[t]
            if len(words) > OUT_STRIDE // 4 - 1:
                raise ValueError("too many output words")
            for k in range(OUT_STRIDE // 4):
                mem[base + 4 * k] = 0
            for k, w in enumerate(words):
                mem[base + 4 * k] = w & 0xFFFFFFFF
            mem[base + OUT_STRIDE - 4] = DONE if t in self.done else 0
        mem.update(self.mem)
        return mem


def value(addr, init):
    return init.get(addr, pattern(addr))


def thread_base(p, reg, tid_shift, offset, region=IN):
    """reg = region + offset + tid << tid_shift."""
    p.asm(f"li {reg}, {region + offset:#x}", f"slli t0, s0, {tid_shift}", f"add {reg}, {reg}, t0")


# ------------------------------------------------------------------------------------------------ tests
def t_fields(p):
    """Every configuration field of the three streams written and read back (CSRRW returns the old
    value); done bits of idle streams, ssr reads 0 then 1 (csrsi), and 0 after csrci."""
    vals = {1: 0x1A5, 2: 0x12345, 3: 0xFFFF, 4: 7, 5: 0x8001, 6: 0x10, 7: 0xFFFFFFF0, 8: 0x12345678, 9: 4, 10: 0x0F3}
    # Field widths; the shape keeps bits 8 (64-bit elements), 4 (replay1) and 1:0 (dimensions - 1).
    width = {1: 0xFF, 2: 0xFFFF, 3: 0xFFFF, 4: 0xFFFF, 5: 0xFFFF, 10: 0x113}
    p.asm(f"csrr t1, {SSR_CSR:#x}")
    for t in p.out: p.out[t].append(0)
    p.emit_word()
    for s in range(3):
        p.asm(f"csrr t1, {csr(s, 0):#x}")
        for t in p.out: p.out[t].append(1)
        p.emit_word()
        for f, v in vals.items():
            v2 = (0x0F0 | s) if f == 10 else (v + s) & 0xFFFFFFFF
            # 2 * old (0: reset value) + read-back value.
            p.asm(f"li t0, {v2}", f"csrrw t1, {csr(s, f):#x}, t0", f"csrr t2, {csr(s, f):#x}",
                  "slli t1, t1, 1", "add t1, t1, t2")
            for t in p.out: p.out[t].append(v2 & width.get(f, 0xFFFFFFFF))
            p.emit_word()
    # CSRRS/CSRRC (immediate forms) on a configuration field: 5 | 8 = 13, then 13 & ~1 = 12 (old 13).
    p.asm("li t0, 5", f"csrw {csr(1, 1):#x}, t0", f"csrsi {csr(1, 1):#x}, 8", f"csrr t1, {csr(1, 1):#x}")
    for t in p.out: p.out[t].append(13)
    p.emit_word()
    p.asm(f"csrrci t1, {csr(1, 1):#x}, 1", f"csrr t2, {csr(1, 1):#x}", "slli t1, t1, 8", "add t1, t1, t2")
    for t in p.out: p.out[t].append((13 << 8) + 12)
    p.emit_word()
    p.asm(f"csrsi {SSR_CSR:#x}, 1", f"csrr t1, {SSR_CSR:#x}")
    for t in p.out: p.out[t].append(1)
    p.emit_word()
    p.asm(f"csrrci t1, {SSR_CSR:#x}, 1", f"csrr t2, {SSR_CSR:#x}", "add t1, t1, t2")
    for t in p.out: p.out[t].append(1)
    p.emit_word()


def read_test(p, streams, ops, rmw=None):
    """Arm read streams {s: (Stream, offset, tid_shift)} on every thread, enable ssr, run the pop ops
    ('0', '1', '01', '00', 'fma0', 'add01'), disable ssr. Expected outputs from the reference order."""
    seqs = {}
    for s, (st, off, sh) in streams.items():
        p.asm(*st.config(s))
        thread_base(p, f"s{1 + s}", sh, off)
        p.asm(f"csrw {csr(s, 0):#x}, s{1 + s}")
        seqs[s] = {t: [value(a, p.init) for a in st.addrs(IN + off + (t << sh))] for t in p.out}
    p.asm(f"csrsi {SSR_CSR:#x}, 1")
    pos = {s: 0 for s in streams}
    for op in ops:
        take = lambda s: [seqs[s][t][pos[s]] for t in p.out]
        if op == "0" or op == "1":
            s = int(op)
            p.asm(f"fmv.x.w t1, ft{s}")
            vals = take(s); pos[s] += 1
            res = vals
        elif op == "01":
            p.asm("fsgnj.s ft3, ft0, ft1", "fmv.x.w t1, ft3")
            a, b = take(0), take(1); pos[0] += 1; pos[1] += 1
            res = [(x & 0x7FFFFFFF) | (y & 0x80000000) for x, y in zip(a, b)]
        elif op == "00":
            p.asm("fsgnjx.s ft3, ft0, ft0", "fmv.x.w t1, ft3")
            a = take(0); pos[0] += 1
            res = [x & 0x7FFFFFFF for x in a]
        elif op == "fma0":
            p.asm("fmadd.s ft3, ft0, ft0, ft0", "fmv.x.w t1, ft3")
            a = take(0); pos[0] += 1
            res = [f2b(b2f(x) * b2f(x) + b2f(x)) for x in a]
        elif op == "add01":
            p.asm("fadd.s ft3, ft1, ft0", "fmv.x.w t1, ft3")
            a, b = take(0), take(1); pos[0] += 1; pos[1] += 1
            res = [f2b(b2f(x) + b2f(y)) for x, y in zip(a, b)]
        else:
            raise ValueError(op)
        for t, r in zip(p.out, res): p.out[t].append(r)
        p.emit_word()
    for s in streams:
        p.asm(f"csrr t1, {csr(s, 0):#x}")
        done = int(pos[s] == len(seqs[s][0]))
        for t in p.out: p.out[t].append(done)
        p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    return seqs


def t_dims1(p):
    read_test(p, {0: (Stream([15], [4]), 0, 6), 1: (Stream([7], [8]), 0x2000, 6)},
              ["0"] * 8 + ["1"] * 4 + ["01"] * 4 + ["00"] * 4)


def t_dims234(p):
    st0 = Stream([1, 2, 1, 1], [4, 40, -100, 400])
    st1 = Stream([2, 1, 2], [-4, 64, 12])
    read_test(p, {0: (st0, 0x400, 6), 1: (st1, 0x3000, 5)}, ["0", "1", "01"] * 6 + ["0"] * 6 + ["1"] * 6 + ["0"] * 6)


def t_repeat(p):
    read_test(p, {0: (Stream([3], [4], rep=3), 0, 4), 1: (Stream([2, 1], [8, 100], rep=1), 0x2000, 6)},
              ["0"] * 16 + ["1"] * 12)


def t_window(p):
    b = Stream([3, 2, 3], [16, 0, 64])            # replay through stride[1] = 0
    r = Stream([1, 3, 2], [4, 36, 8], replay1=True, rep=1)   # replay1 ignores stride[1]
    read_test(p, {0: (b, 0, 7), 1: (r, 0x2000, 6)}, ["01"] * 24 + ["0"] * 24)


def t_both(p):
    read_test(p, {0: (Stream([11], [4]), 0, 6), 1: (Stream([11], [4]), 0x2000, 6)},
              ["01", "00", "fma0", "add01"] * 3 + ["1"] * 3)


def t_gemm(p):
    """The SSR GEMM pattern: A rows with repeat 3, B a 4-column window replayed over 4 rows, k = 3;
    16 accumulators in registers, then stored."""
    n, sq = 16, 4
    a = Stream([3, 2], [4 * n, 4], rep=3)
    b = Stream([3, 3, 2], [4 * sq, 0, 4 * n])
    p.asm(*a.config(0), *b.config(1))
    thread_base(p, "s1", 4, 0)                   # A row block base (64 B per thread)
    thread_base(p, "s2", 2, 0x3000)              # B column base (4 B per thread)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(1, 0):#x}, s2", f"csrsi {SSR_CSR:#x}, 1")
    regs = [f"ft{3 + k}" for k in range(9)] + [f"fa{k}" for k in range(7)]
    p.asm("fmv.w.x fa7, zero")
    for k in range(3):
        for i in range(4):
            for j in range(4):
                c = regs[4 * i + j]
                p.asm(f"fmadd.s {c}, ft0, ft1, {'fa7' if k == 0 else c}")
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        ab, bb = IN + (t << 4), IN + 0x3000 + (t << 2)
        for i in range(4):
            for j in range(4):
                acc = 0.0
                for k in range(3):
                    acc += b2f(value(ab + 4 * n * i + 4 * k, p.init)) * b2f(value(bb + 4 * sq * j + 4 * n * k, p.init))
                p.out[t].append(f2b(acc))
    for c in regs:
        p.asm(f"fmv.x.w t1, {c}")
        p.emit_word()


def t_move_first(p):
    """Simple FP-register writes beside FMAs (as the SSR GEMM block's fmv.w.x beside the FMA results of the
    other warps). 48 stream-fed FMAs, then with ssr off 32 FMAs on register operands (they
    never wait for memory, so their results return densely), into eight accumulators; every FMA is followed
    by one to three simple writes (fmv.w.x of a counter, fsgnjn.s of the last helper) into eight helper
    registers, so that simple writes meet returning FMA results in many phases. With FP_MOVE_PRIORITY 1 or
    2 the simple write goes first and the result waits; every accumulator and helper register is checked."""
    n, dense = 48, 32
    p.asm(*Stream([n - 1], [4]).config(0), *Stream([n - 1], [4]).config(1))
    thread_base(p, "s1", 8, 0)
    thread_base(p, "s2", 8, 0x2000)
    acc = [f"ft{3 + k}" for k in range(8)]
    helper = [f"fa{k}" for k in range(8)]
    for r in acc + helper:
        p.asm(f"fmv.w.x {r}, zero")
    # fs0 = tid + 2, fs1 = 3: the operands of the register FMAs.
    p.asm("addi t3, s0, 2", "fcvt.s.w fs0, t3", "li t3, 3", "fcvt.s.w fs1, t3")
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(1, 0):#x}, s2", f"csrsi {SSR_CSR:#x}, 1", "addi t3, s0, 1")
    sums = {t: [0.0] * 8 for t in p.out}
    regs = {t: [0] * 8 for t in p.out}
    count = {t: t + 1 for t in p.out}
    h = 0
    for i in range(n + dense):
        if i == n:
            p.asm(f"csrci {SSR_CSR:#x}, 1")
        p.asm(f"fmadd.s {acc[i % 8]}, {'ft0, ft1' if i < n else 'fs0, fs1'}, {acc[i % 8]}")
        for t in p.out:
            sums[t][i % 8] += (b2f(value(IN + (t << 8) + 4 * i, p.init)) *
                               b2f(value(IN + 0x2000 + (t << 8) + 4 * i, p.init))) if i < n else 3.0 * (t + 2)
        for k in range(1 + i % 3):
            if k == 1:
                p.asm(f"fsgnjn.s {helper[h % 8]}, {helper[(h - 1) % 8]}, {helper[(h - 1) % 8]}")
                for t in p.out: regs[t][h % 8] = regs[t][(h - 1) % 8] ^ 0x80000000
            else:
                p.asm("addi t3, t3, 1", f"fmv.w.x {helper[h % 8]}, t3")
                for t in p.out:
                    count[t] += 1
                    regs[t][h % 8] = count[t]
            h += 1
    for k, r in enumerate(acc + helper):
        p.asm(f"fmv.x.w t1, {r}")
        for t in p.out: p.out[t].append(f2b(sums[t][k]) if k < 8 else regs[t][k - 8])
        p.emit_word()


def write_test(p, wst, pushes, sh=7, off=0, end="off"):
    """Write stream on every thread (base WOUT + off + tid << sh); pushes: 'v' fmv.w.x of a counter value,
    'c' copy of a stream-0 element (fsgnj.s ft2, ft0, ft0), 'a' fadd.s ft2, ft0, ft1. end: how the
    thread waits for the stream: 'off' (csrci ssr), 'fence', 'none' (halt)."""
    rs = Stream([len(pushes) + 4], [4])
    p.asm(*rs.config(0), *rs.config(1), *wst.config(2))
    thread_base(p, "s1", 8, 0)
    thread_base(p, "s2", 8, 0x2000)
    thread_base(p, "s3", sh, off, WOUT)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(1, 0):#x}, s2", f"csrw {csr(2, 0):#x}, s3",
          f"csrsi {SSR_CSR:#x}, 1", "slli t2, s0, 16")
    addrs = {t: wst.addrs(WOUT + off + (t << sh), deliveries=False) for t in p.out}
    pos0 = pos1 = 0
    for k, kind in enumerate(pushes):
        for t in p.out:
            if kind == "v":
                v = (t << 16) | k
            elif kind == "c":
                v = value(IN + (t << 8) + 4 * pos0, p.init)
            else:
                v = f2b(b2f(value(IN + (t << 8) + 4 * pos0, p.init)) + b2f(value(IN + 0x2000 + (t << 8) + 4 * pos1, p.init)))
            if k < len(addrs[t]):
                p.mem[addrs[t][k]] = v
        if kind == "v":
            p.asm(f"addi t3, t2, {k}", "fmv.w.x ft2, t3")
        elif kind == "c":
            p.asm("fsgnj.s ft2, ft0, ft0", "fmv.w.x ft3, zero")
            pos0 += 1
        else:
            p.asm("fadd.s ft2, ft0, ft1")
            pos0 += 1
            pos1 += 1
    if end == "off":
        p.asm(f"csrci {SSR_CSR:#x}, 1")
    elif end == "fence":
        p.asm("fence")
    return addrs


def t_write(p):
    write_test(p, Stream([3, 2], [8, 128]), list("vcavvcacvaca"), sh=9)


def t_masks(p):
    """Only even threads arm stream 0 (its active mask); they pop all 8 elements, odd threads pop nothing
    and their lanes request nothing."""
    st = Stream([7], [4])
    p.asm(*st.config(0))
    thread_base(p, "s1", 6, 0)
    p.asm("andi t0, s0, 1", "bnez t0, 1f", f"csrw {csr(0, 0):#x}, s1", "1:", f"csrsi {SSR_CSR:#x}, 1",
          "andi t0, s0, 1", "bnez t0, 2f")
    for k in range(8):
        p.asm("fmv.x.w t1, ft0")
        p.emit_word()
    p.asm("2:", f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        if t % 2 == 0:
            p.out[t] = [value(IN + (t << 6) + 4 * k, p.init) for k in range(8)]
    # Inactive lanes request nothing: one lane request per element and armed (even) thread.
    p.tb_checks["stream_request_lanes"] = 8 * (p.threads // 2)


def t_inactive_pop(p):
    """A lane outside the stream's active mask that pops it (on its own divergent path) executes an
    illegal instruction; the armed lanes consume normally."""
    st = Stream([7], [4])
    p.asm(*st.config(0))
    thread_base(p, "s1", 6, 0)
    p.asm("andi t0, s0, 1", "bnez t0, 1f", f"csrw {csr(0, 0):#x}, s1", "1:", f"csrsi {SSR_CSR:#x}, 1",
          "andi t0, s0, 1", "bnez t0, 3f")
    for k in range(2):
        p.asm("fmv.x.w t1, ft0")
        p.emit_word()
    p.asm("j 4f", "3:", "fmv.x.w t1, ft0", "4:", f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        if t % 2 == 0:
            p.out[t] = [value(IN + (t << 6) + 4 * k, p.init) for k in range(2)]
        else:
            p.done.discard(t)


def t_divergent(p):
    """Divergent consumption: even threads pop 3 elements in one path, odd threads 1 in another, then all
    pop 5 more; every lane keeps its own position."""
    st = Stream([9], [4])
    p.asm(*st.config(0))
    thread_base(p, "s1", 6, 0)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrsi {SSR_CSR:#x}, 1", "andi t0, s0, 1", "bnez t0, 1f")
    for k in range(3):
        p.asm("fmv.x.w t1, ft0")
        p.emit_word()
    p.asm("j 2f", "1:")
    p.asm("fmv.x.w t1, ft0")
    p.emit_word()
    p.asm("2:")
    for k in range(5):
        p.asm("fmv.x.w t1, ft0")
        p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        n = 8 if t % 2 == 0 else 6
        p.out[t] = [value(IN + (t << 6) + 4 * k, p.init) for k in range(n)]


def t_yields(p):
    """Stream FMAs whose third source waits on a slow FP division (beats yield and replay; a wide
    command takes several beats); each delivery is consumed once."""
    st = Stream([11], [4])
    p.asm(*st.config(0), *st.config(1))
    thread_base(p, "s1", 6, 0)
    thread_base(p, "s2", 6, 0x2000)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(1, 0):#x}, s2", "li t0, 3", "fcvt.s.w ft8, t0",
          "li t0, 6", "fcvt.s.w ft9, t0", f"csrsi {SSR_CSR:#x}, 1")
    for k in range(12):
        if k % 3 == 0:
            p.asm("fdiv.s ft10, ft9, ft8")             # 2.0, slow
            src = "ft10"
        else:
            src = "ft9"
        p.asm(f"fmadd.s ft3, ft0, ft1, {src}", "fmv.x.w t1, ft3")
        p.emit_word()
        for t in p.out:
            a = b2f(value(IN + (t << 6) + 4 * k, p.init))
            b = b2f(value(IN + 0x2000 + (t << 6) + 4 * k, p.init))
            p.out[t].append(f2b(a * b + (2.0 if k % 3 == 0 else 6.0)))
    p.asm(f"csrci {SSR_CSR:#x}, 1")


def t_flw_before(p):
    """RAW/WAW around ssr: FLW ft0 before enabling (the enable waits for it) is invisible while ssr is
    set (ft0 reads stream 0) and visible again after disabling; a write stream push to ft2 does not
    write f2."""
    st = Stream([3], [4])
    p.asm(*st.config(0), *Stream([0], [4]).config(2))
    thread_base(p, "s1", 6, 0)
    thread_base(p, "s3", 6, 0, WOUT)
    p.asm(f"li t0, {IN + 0x5000:#x}", "slli t1, s0, 2", "add t0, t0, t1", "flw ft0, 0(t0)", "li t1, 77",
          "fcvt.s.w ft2, t1", f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(2, 0):#x}, s3", f"csrsi {SSR_CSR:#x}, 1")
    for k in range(4):
        p.asm("fmv.x.w t1, ft0")
        p.emit_word()
    p.asm("li t1, 99", "fmv.w.x ft2, t1", f"csrci {SSR_CSR:#x}, 1", "fmv.x.w t1, ft0")
    p.emit_word()
    p.asm("fmv.x.w t1, ft2")
    p.emit_word()
    for t in p.out:
        p.out[t] = [value(IN + (t << 6) + 4 * k, p.init) for k in range(4)] + \
                   [value(IN + 0x5000 + 4 * t, p.init), f2b(77.0)]
        p.mem[WOUT + (t << 6)] = 99


def illegal_test(p, body, before=0):
    """Stream 0 armed (8 elements) and ssr on; `before` pops, then the illegal instruction(s)."""
    st = Stream([7], [4])
    p.asm(*st.config(0))
    thread_base(p, "s1", 6, 0)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrsi {SSR_CSR:#x}, 1")
    for k in range(before):
        p.asm("fmv.x.w t1, ft0")
        p.emit_word()
    p.asm(*body)
    p.asm("li t1, 1")
    p.emit_word()
    for t in p.out:
        p.out[t] = [value(IN + (t << 6) + 4 * k, p.init) for k in range(before)]
    p.done.clear()


def t_ill_write_ft0(p): illegal_test(p, ["fadd.s ft0, ft3, ft3"], 1)
def t_ill_read_ft2(p): illegal_test(p, ["fadd.s ft3, ft2, ft4"], 1)
def t_ill_flw_ft1(p): illegal_test(p, [f"li t0, {IN:#x}", "flw ft1, 0(t0)"], 1)
def t_ill_fsw_ft2(p): illegal_test(p, [f"li t0, {WOUT:#x}", "fsw ft2, 0(t0)"], 1)
def t_ill_armed_cfg(p): illegal_test(p, ["li t0, 3", f"csrw {csr(0, 2):#x}, t0"], 2)
def t_ill_shape64(p): illegal_test(p, ["li t0, 0x100", f"csrw {csr(1, 10):#x}, t0", f"csrw {csr(1, 0):#x}, s1"], 1)
def t_ill_replay_1d(p): illegal_test(p, ["li t0, 0x10", f"csrw {csr(1, 10):#x}, t0", f"csrw {csr(1, 0):#x}, s1"], 1)
def t_ill_replay_write(p):
    illegal_test(p, [*Stream([1, 1], [4, 0], replay1=True).config(2), f"csrw {csr(2, 0):#x}, s1"], 1)
def t_ill_excess_push(p):
    illegal_test(p, [*Stream([1], [4]).config(2), f"li t0, {WOUT:#x}", "slli t1, s0, 6", "add t0, t0, t1",
                     f"csrw {csr(2, 0):#x}, t0", "fmv.w.x ft2, zero", "fmv.w.x ft2, zero", "fmv.w.x ft2, zero"], 1)
def t_ill_nonuniform(p): illegal_test(p, [f"csrw {csr(1, 1):#x}, s0"], 1)
def t_ill_window(p): illegal_test(p, [*Stream([4, 1], [4, 0], replay1=True).config(1), f"csrw {csr(1, 0):#x}, s1"], 1)
def t_ill_exhausted(p):
    illegal_test(p, ["fmv.x.w t1, ft0"] * 9, 0)
def t_ill_unarmed_push(p): illegal_test(p, ["fmv.w.x ft2, zero"], 1)


def t_fflags(p):
    """Exception flags of stream operands: inf - inf (NV), 2^127 * 4 (OF, NX); fflags read back."""
    for t in range(p.threads):
        p.init[IN + (t << 6)] = 0x7F800000
        p.init[IN + 0x2000 + (t << 6)] = 0x7F800000
        p.init[IN + (t << 6) + 4] = 0x7F000000
        p.init[IN + 0x2000 + (t << 6) + 4] = f2b(4.0)
    p.asm(*Stream([1], [4]).config(0), *Stream([1], [4]).config(1))
    thread_base(p, "s1", 6, 0)
    thread_base(p, "s2", 6, 0x2000)
    p.asm("csrw fflags, zero", f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(1, 0):#x}, s2", f"csrsi {SSR_CSR:#x}, 1",
          "fsub.s ft3, ft0, ft1", "fmv.x.w t1, ft3", "csrr t2, fflags", "sw t1, 0(s11)", "sw t2, 4(s11)",
          "csrw fflags, zero", "fmul.s ft3, ft0, ft1", "fmv.x.w t1, ft3", "csrr t2, fflags",
          "sw t1, 8(s11)", "sw t2, 12(s11)", "addi s11, s11, 16", f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        p.out[t] = [0x7FC00000, 0x10, 0x7F800000, 0x05]


def t_reconfig(p):
    """Streams keep their state while ssr is clear: arm stream 0 and let its FIFO fill, pop 3, clear and set
    ssr, pop the other 5. Once the stream is done, arm it on another array and pop all 8; then change its
    bounds and stride and arm it again (an element of an earlier arming must never appear)."""
    st = Stream([7], [4])
    p.asm(*st.config(0))
    thread_base(p, "s1", 6, 0)
    thread_base(p, "s2", 6, 0x3000)
    p.asm(f"csrw {csr(0, 0):#x}, s2", f"csrsi {SSR_CSR:#x}, 1", "li t4, 24", "1: addi t4, t4, -1", "bnez t4, 1b")
    for k in range(3):
        p.asm("fmv.x.w t1, ft0"); p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1", "li t4, 8", "2: addi t4, t4, -1", "bnez t4, 2b", f"csrsi {SSR_CSR:#x}, 1")
    for k in range(5):
        p.asm("fmv.x.w t1, ft0"); p.emit_word()
    p.asm(f"csrw {csr(0, 0):#x}, s1")
    for k in range(8):
        p.asm("fmv.x.w t1, ft0"); p.emit_word()
    st2 = Stream([4], [12])
    p.asm(*st2.config(0), f"csrw {csr(0, 0):#x}, s2")
    for k in range(5):
        p.asm("fmv.x.w t1, ft0"); p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        p.out[t] = [value(IN + 0x3000 + (t << 6) + 4 * k, p.init) for k in range(8)] + \
                   [value(IN + (t << 6) + 4 * k, p.init) for k in range(8)] + \
                   [value(IN + 0x3000 + (t << 6) + 12 * k, p.init) for k in range(5)]


def t_fence(p):
    """Pushes, FENCE, then an explicit load of the last pushed address sees the pushed value."""
    write_test(p, Stream([5], [4]), list("vvvvvv"), sh=6, end="fence")
    p.asm(f"li t0, {WOUT + 20:#x}", "slli t1, s0, 6", "add t0, t0, t1", "lw t1, 0(t0)")
    p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        p.out[t] = [(t << 16) | 5]


def t_barrier(p):
    """Pushes, then a barrier; each thread then reads the next thread's last pushed word."""
    write_test(p, Stream([3], [4]), list("vvvv"), sh=6, end="none")
    p.asm(".word 0x0000000b", "addi t0, s0, 1", f"li t1, {p.threads - 1}", "and t0, t0, t1", "slli t0, t0, 6",
          f"li t1, {WOUT + 12:#x}", "add t0, t0, t1", "lw t1, 0(t0)")
    p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        p.out[t] = [(((t + 1) % p.threads) << 16) | 3]


def t_barrier_slow(p):
    """The last push before a barrier comes from a slow FP division (still in flight when the thread
    arrives); right after the barrier each thread loads the next thread's pushed word."""
    st = Stream([0], [4])
    p.asm(*st.config(2))
    thread_base(p, "s3", 6, 0, WOUT)
    p.asm(f"csrw {csr(2, 0):#x}, s3", "li t0, 6", "fcvt.s.w ft8, t0", "li t0, 3", "fcvt.s.w ft9, t0",
          f"csrsi {SSR_CSR:#x}, 1", "addi t0, s0, 1", f"li t1, {p.threads - 1}", "and t0, t0, t1", "slli t0, t0, 6",
          f"li t1, {WOUT:#x}", "add t0, t0, t1", "fdiv.s ft2, ft8, ft9", ".word 0x0000000b", "lw t1, 0(t0)")
    p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        p.out[t] = [f2b(2.0)]
        p.mem[WOUT + (t << 6)] = f2b(2.0)


def t_halt(p):
    """Pushes immediately followed by the halt: the memory dumped right after the last halt has them."""
    write_test(p, Stream([2, 1], [4, 64]), list("vcvvca"), sh=7, end="none")


def t_backpressure(p):
    """A 64-element stream (8 FIFO entries) consumed slowly, with a write stream of the same length."""
    st = Stream([63], [4])
    p.asm(*st.config(0), *st.config(2))
    thread_base(p, "s1", 8, 0)
    thread_base(p, "s3", 8, 0, WOUT)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(2, 0):#x}, s3", f"csrsi {SSR_CSR:#x}, 1", "li t4, 0")
    for k in range(64):
        p.asm("fsgnj.s ft2, ft0, ft0")
        if k % 8 == 7:
            p.asm("addi t4, t4, 1", "addi t4, t4, 1", "addi t4, t4, 1", "addi t4, t4, 1")
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        for k in range(64):
            p.mem[WOUT + (t << 8) + 4 * k] = value(IN + (t << 8) + 4 * k, p.init)


def t_fair(p):
    """Every context streams two inputs and one output at once: out = a + b (32 elements per thread)."""
    st = Stream([31], [4])
    p.asm(*st.config(0), *st.config(1), *st.config(2))
    thread_base(p, "s1", 7, 0)
    thread_base(p, "s2", 7, 0x3000)
    thread_base(p, "s3", 7, 0, WOUT)
    p.asm(f"csrw {csr(0, 0):#x}, s1", f"csrw {csr(1, 0):#x}, s2", f"csrw {csr(2, 0):#x}, s3",
          f"csrsi {SSR_CSR:#x}, 1", "li t4, 4", "1:")
    for k in range(8):
        p.asm("fadd.s ft2, ft0, ft1")
    p.asm("addi t4, t4, -1", "bnez t4, 1b", f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        for k in range(32):
            a = b2f(value(IN + (t << 7) + 4 * k, p.init))
            b = b2f(value(IN + 0x3000 + (t << 7) + 4 * k, p.init))
            p.mem[WOUT + (t << 7) + 4 * k] = f2b(a + b)


def reserved_frm_in_odd_threads(p):
    """frm 5, 6 or 7 in the odd threads (by thread id), RNE in the even ones, without a branch (the lanes stay
    convergent): frm = (t & 1) * (5 + k), k = (t >> 1) & 3 with 3 read as 0."""
    p.asm("andi t0, s0, 1", "andi t2, s0, 6", "srli t2, t2, 1", "sltiu t3, t2, 3", "mul t2, t2, t3",
          "addi t2, t2, 5", "mul t2, t2, t0", "csrw frm, t2")


def t_reserved_rm_pop(p):
    """A DYN FP32 instruction whose operand pops a read stream, in lanes whose frm holds a reserved value: the
    instruction is illegal for those lanes (odd threads, frm 5, 6 or 7), which halt there without a result and
    without a done marker, while the even lanes (frm RNE) of the same warps consume that element and the next
    one in order (tools/checks/gpu/run_gpu_reserved_rm_checks.py checks the same rule without streams). The
    element commands in flight beside the halt keep their lanes."""
    st = Stream([7], [4])
    p.asm(*st.config(0))
    thread_base(p, "s1", 6, 0)
    p.asm(f"csrw {csr(0, 0):#x}, s1")
    reserved_frm_in_odd_threads(p)
    p.asm(f"csrsi {SSR_CSR:#x}, 1", "fmv.x.w t1, ft0")
    p.emit_word()
    p.asm("fadd.s ft3, ft0, ft0, dyn", "fmv.x.w t1, ft3")
    p.emit_word()
    p.asm("fmv.x.w t1, ft0")
    p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        e = [value(IN + (t << 6) + 4 * k, p.init) for k in range(3)]
        if t % 2:
            p.out[t] = e[:1]
            p.done.discard(t)
        else:
            p.out[t] = [e[0], f2b(b2f(e[1]) + b2f(e[1])), e[2]]


def t_reserved_rm_push(p):
    """A write-stream push in flight (a slow FDIV to ft2) when a younger DYN FP32 instruction is illegal for the
    pushing lanes (odd threads, reserved frm): like any halting instruction it waits until no push is in flight
    and nothing can be stored, so every thread's element is stored; the even threads finish."""
    p.asm(*Stream([0], [4]).config(2))
    thread_base(p, "s3", 6, 0, WOUT)
    p.asm(f"csrw {csr(2, 0):#x}, s3", "li t0, 3", "fcvt.s.w ft8, t0", "li t0, 6", "fcvt.s.w ft9, t0",
          "li t0, 1", "fcvt.s.w ft4, t0")
    reserved_frm_in_odd_threads(p)
    p.asm(f"csrsi {SSR_CSR:#x}, 1", "fdiv.s ft2, ft9, ft8, rne", "fadd.s ft3, ft4, ft4, dyn", "fmv.x.w t1, ft3")
    p.emit_word()
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    for t in p.out:
        p.mem[WOUT + (t << 6)] = f2b(2.0)
        if t % 2:
            p.done.discard(t)
        else:
            p.out[t] = [f2b(2.0)]


DIRECTED = {name[2:]: fn for name, fn in globals().items() if name.startswith("t_")}
# Tests run with random LSU response backpressure as well (+GPU_RSP_STALL).
STALLED = ("window", "gemm", "write", "yields", "backpressure", "fair", "reconfig", "divergent", "move_first")


def t_random(p, seed):
    """Random descriptors (1-4 dimensions, negative and zero strides, repeat, window replay) on both read
    streams and a random mix of pops, two-stream instructions, pushes and unrelated work."""
    rng = random.Random(seed)
    streams, seqs = {}, {}
    for s in (0, 1):
        while True:
            dims = rng.randint(1, 4)
            bounds = [rng.randint(0, 3) for _ in range(dims)]
            strides = [4 * rng.choice([-9, -3, -1, 0, 1, 2, 5, 16]) for _ in range(dims)]
            rep = rng.choice([0, 0, 1, 3])
            replay1 = dims >= 2 and bounds[0] <= 3 and rng.random() < 0.4
            st = Stream(bounds, strides, rep, replay1)
            n = len(st.addrs(0))
            if 4 <= n <= 24:
                break
        streams[s] = st
        p.asm(*st.config(s))
        base_off = 0x1800 + 0x2000 * s
        thread_base(p, f"s{1 + s}", 6, base_off)
        p.asm(f"csrw {csr(s, 0):#x}, s{1 + s}")
        seqs[s] = {t: [value(a, p.init) for a in st.addrs(IN + base_off + (t << 6))] for t in p.out}
    total = len(seqs[0][0]) + len(seqs[1][0])
    wst = Stream([total + 2], [4])
    p.asm(*wst.config(2))
    thread_base(p, "s3", 8, 0, WOUT)
    p.asm(f"csrw {csr(2, 0):#x}, s3", f"csrsi {SSR_CSR:#x}, 1", "li t5, 0")
    pos, pushed = {0: 0, 1: 0}, 0
    left = lambda s: len(seqs[s][0]) - pos[s]
    while left(0) or left(1):
        choice = rng.random()
        take = lambda s: [seqs[s][t][pos[s]] for t in p.out]
        if choice < 0.15:
            p.asm("addi t5, t5, 3", "fcvt.s.w ft7, t5")
            continue
        if left(0) and left(1) and choice < 0.45:
            if rng.random() < 0.5:
                p.asm("fadd.s ft2, ft0, ft1")
                a, b = take(0), take(1)
                for t, x, y in zip(p.out, a, b):
                    p.mem[WOUT + (t << 8) + 4 * pushed] = f2b(b2f(x) + b2f(y))
                pushed += 1
            else:
                p.asm("fsgnj.s ft3, ft1, ft0", "fmv.x.w t1, ft3")
                a, b = take(0), take(1)
                for t, x, y in zip(p.out, a, b): p.out[t].append((y & 0x7FFFFFFF) | (x & 0x80000000))
                p.emit_word()
            pos[0] += 1; pos[1] += 1
            continue
        s = 0 if left(0) and (not left(1) or rng.random() < 0.5) else 1
        if rng.random() < 0.5 and len(p.out[0]) < 50:
            p.asm(f"fmv.x.w t1, ft{s}")
            for t, x in zip(p.out, take(s)): p.out[t].append(x)
            p.emit_word()
        else:
            p.asm(f"fsgnj.s ft2, ft{s}, ft{s}")
            for t, x in zip(p.out, take(s)): p.mem[WOUT + (t << 8) + 4 * pushed] = x
            pushed += 1
        pos[s] += 1
    p.asm(f"csrci {SSR_CSR:#x}, 1")
    return dict(streams={s: vars(st) for s, st in streams.items()}, pushes=pushed)


# ------------------------------------------------------------------------------------------------ mutants
CORE_SSR = "ssr/GpuSsr.sv"
MUTANTS = {
    # A lane's element is consumed at every executed beat of the instruction (lanes of earlier beats
    # again), not once at the instruction's retirement.
    "double_consume": (CORE_SSR, "pop = pop_fire && int'(pop_ctx) == c && on_q[c] && (r == 0 ? p_src0 : p_src1);",
                       "pop = (pop_fire ? int'(pop_ctx) == c : (ex_fire && pc == c)) && on_q[c] && (r == 0 ? p_src0 : p_src1);"),
    # Every live lane of the context advances at a pop, also lanes that did not execute the instruction.
    "inactive_lane_consumes": (CORE_SSR, "popm = pop ? ((acc_q[c] | lanes_now) & smask_q[r][c]) : '0;",
                               "popm = pop ? (live_of(c) & smask_q[r][c]) : '0;"),
    # The window is replayed one time too few.
    "window_off_by_one": (CORE_SSR, "if (replay_q[r][c] && itr_q[r][c][l] != bound_q[r][c][1])",
                          "if (replay_q[r][c] && itr_q[r][c][l] + 16'd1 < bound_q[r][c][1])"),
    # FENCE, barrier, collectives and halt do not wait for the write stream.
    "write_fifo_not_drained": ("GpuCore.sv", "ssr_quiet[c] = ssr_drained[c] && !(ssr_on[c] && ssr_f2_busy[c]);",
                               "ssr_quiet[c] = 1'b1;"),
    # A read stream counts as done once every element is fetched, so it can be reconfigured while elements
    # of the arming are still buffered (they are then lost, and the new arming's data mix with them).
    "stale_after_reconfig": (CORE_SSR, "rdone[r][c] = !armed_q[r][c] || (gdone_q[r][c] && rcount_q[r][c] == '0);",
                             "rdone[r][c] = !armed_q[r][c] || gdone_q[r][c];"),
}
# Mutants of the FP result channel. They act only when a simple FP-register write goes before a waiting
# result of the FP backend, so they run with --fp-move-priority 1 or 2 only. Each is a list of edits.
FP_RSP_READY = "!convert_rsp_fire && rf_wb_ready && !simple_f_first;"
FP_MOVE_MUTANTS = {
    # The backend's result is taken from its completion queue in the cycle of the simple write and is
    # not written: a lost FP result.
    "fp_move_drops_result": ("GpuCore.sv", [
        (FP_RSP_READY, "!convert_rsp_fire && rf_wb_ready;"),
        ("end else if (fp_rsp_fire) begin\n            f_wb_mask = fp_rsp_mask;",
         "end else if (fp_rsp_fire && !simple_f_first) begin\n            f_wb_mask = fp_rsp_mask;")]),
    # The backend's result does not wait and takes the write port: the simple instruction executes without
    # its register write.
    "fp_move_drops_simple_write": ("GpuCore.sv", [(FP_RSP_READY, "!convert_rsp_fire && rf_wb_ready;")]),
}


# ------------------------------------------------------------------------------------------------ runner
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble(prefix, text, out):
    src, obj, binary = out.with_suffix(".S"), out.with_suffix(".o"), out.with_suffix(".bin")
    src.write_text(text)
    # The ISA the GPU core implements at FP32 (no integer division: the assembler rejects one).
    subprocess.run([prefix + "as", "-march=rv32if_zicsr_zmmul", "-mabi=ilp32f", str(src), "-o", str(obj)],
                   check=True, timeout=60)
    subprocess.run([prefix + "objcopy", "-O", "binary", "-j", ".text", str(obj), str(binary)], check=True, timeout=60)
    data = binary.read_bytes()
    if len(data) // 4 > 4096:
        raise RuntimeError(f"{out}: program exceeds the testbench IMEM")
    out.write_text("".join(f"{int.from_bytes(data[i:i + 4], 'little'):08x}\n" for i in range(0, len(data), 4)))


def build(verilator, config, rtl_root, directory, group_policy=0, fp_move_priority=0):
    # group_policy 1: min-PC PC-group leader (the RTL's MINPC_GUARD default, as at the fair point).
    params = dict(CONFIGS[config], **({"GROUP_POLICY": group_policy} if group_policy else {}),
                  **({"FP_MOVE_PRIORITY": fp_move_priority} if fp_move_priority else {}))
    files = [rtl_root / line.strip() for line in (rtl_root / "GPU-RTL/filelist_pwidth.f").read_text().splitlines()
             if line.strip() and not line.strip().startswith(("#", "//"))]
    command = [verilator, "--binary", "--timing", "--assert", "-j", "2", "-Wno-fatal", "-Wno-PINMISSING",
               "-Werror-UNOPTFLAT", "-Werror-LATCH", "--unroll-count", "1024", "--top-module", "Gpu_ssr_tb",
               *[f"-G{k}={v}" for k, v in params.items()], f"-I{rtl_root / 'GPU-RTL'}", *map(str, files), str(TB),
               "--Mdir", str(directory / "obj")]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "build.log").open("w") as stream:
        stream.write("Command: " + repr(command) + "\n"); stream.flush()
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=3600, check=True)
    return directory / "obj/VGpu_ssr_tb"


def make_program(config, name, seed=None):
    threads = 4 * CONFIGS[config]["PARTITIONS"] * CONFIGS[config]["SLICES"]
    p = Program(threads)
    info = t_random(p, seed) if name == "random" else DIRECTED[name](p)
    return p, info


def run_test(binary, prefix, config, name, directory, seed=None, stall=(0, 0), corrupt=False, trace=False):
    directory.mkdir(parents=True, exist_ok=True)
    p, info = make_program(config, name, seed)
    assemble(prefix, p.text(), directory / "program.hex")
    expected = p.expected_memory()
    init = {a: v for a, v in expected.items() if IN <= a < IN_END}
    words = [0] * 16384
    for a, v in init.items():
        words[a // 4] = v
    (directory / "dmem.hex").write_text("".join(f"{w:08x}\n" for w in words))
    if corrupt:
        k = OUT + OUT_STRIDE - 4
        expected[k] ^= 1
    command = [str(binary), f"+IMEM={directory / 'program.hex'}", f"+DMEM={directory / 'dmem.hex'}",
               f"+DUMP={directory / 'dump.hex'}", "+MAX_CYCLES=400000", f"+SEED={seed or 1}",
               f"+verilator+seed+{seed or 1}",
               f"+GPU_RSP_STALL={stall[0]}"]
    r = subprocess.run(command, cwd=directory, text=True, capture_output=True, timeout=1200)
    output = r.stdout + r.stderr
    (directory / "run.log").write_text("Command: " + repr(command) + "\n" + output)
    rows = [json.loads(m) for m in re.findall(r"^\[gpu-ssr-tb\] (\{.*\})$", output, re.M)]
    errors = []
    if r.returncode or len(rows) != 1:
        errors.append(f"simulation failed (exit {r.returncode})")
    elif not rows[0]["finished"]:
        errors.append("timeout: not every lane halted")
    if not errors:
        dump = [int(x, 16) for x in (directory / "dump.hex").read_text().split()]
        for a, v in sorted(expected.items()):
            if dump[a // 4] != v:
                errors.append(f"{a:#06x}: got {dump[a // 4]:08x} expected {v:08x}")
                if len(errors) >= 8:
                    break
        for key, want in p.tb_checks.items():
            if rows[0].get(key) != want:
                errors.append(f"{key}: got {rows[0].get(key)} expected {want}")
    if errors and trace:
        # Rerun with the memory admission unit's per-cycle trace; keep its end.
        r = subprocess.run(command + ["+ISSUE_MEM_TRACE"], cwd=directory, text=True, capture_output=True, timeout=1200)
        lines = (r.stdout + r.stderr).splitlines()
        (directory / "trace.log").write_text("\n".join(lines[-3000:]) + "\n")
    return dict(test=name, seed=seed, stall=list(stall), status="FAIL" if errors else "PASS", errors=errors,
                tb=rows[0] if rows else None, info=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="*", choices=sorted(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--tests", nargs="+", choices=sorted(DIRECTED), default=list(DIRECTED))
    parser.add_argument("--random", type=int, default=40, help="random programs per configuration")
    parser.add_argument("--mutants", nargs="*", choices=sorted({**MUTANTS, **FP_MOVE_MUTANTS}), default=None,
                        help="default: every SSR mutant, and with --fp-move-priority 1 or 2 the mutants of "
                             "the FP result channel")
    parser.add_argument("--mutant-config", default="p8_wb2", choices=sorted(CONFIGS))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--group-policy", type=int, choices=(0, 1), default=0,
                        help="PC-group leader policy of the scheduler (0 round-robin, 1 min-PC)")
    parser.add_argument("--fp-move-priority", type=int, choices=(0, 1, 2), default=0,
                        help="FP result channel (FP_MOVE_PRIORITY): 0 the RTL default and the fair point, "
                             "1 organization C's value, 2 also before a replay (needs HEAD_INT_PRIORITY)")
    parser.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    parser.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    if args.mutants is None:
        args.mutants = list(MUTANTS) + (list(FP_MOVE_MUTANTS) if args.fp_move_priority else [])
    if not args.fp_move_priority and set(args.mutants) & set(FP_MOVE_MUTANTS):
        parser.error("the FP result channel mutants need --fp-move-priority 1 or 2")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = [FILELIST, TB, Path(__file__)] + [ROOT / l.strip() for l in FILELIST.read_text().splitlines()
                                               if l.strip() and not l.startswith("#")]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in dict.fromkeys(inputs)}
    manifest = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
                    source_sha256=hashes, configs={}, mutants=[], group_policy=args.group_policy,
                    fp_move_priority=args.fp_move_priority,
                    scope="Directed/random SSR checks against a Python reference of the stream order; "
                          "cycles are diagnostics, not benchmark results.")

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def suite(binary, config, root, tests, randoms, stop_on_fail=False):
        jobs = [(t, None, (0, 0)) for t in tests]
        # Responses withheld in 75% (60%) of the cycles: the response bandwidth then limits the streams,
        # their FIFOs run empty and the LSU's request queue backpressures the partitions.
        jobs += [(t, None, (75, 0)) for t in tests if t in STALLED]
        jobs += [("random", 1000 + k, (0, 0) if k % 2 == 0 else (60, 0)) for k in range(randoms)]
        rows = []
        for name, seed, stall in jobs:
            label = f"{name}{'' if seed is None else seed}{'_stall' if stall[0] else ''}"
            row = run_test(binary, args.riscv_prefix, config, name, root / label, seed, stall, trace=not stop_on_fail)
            rows.append(row)
            if row["status"] != "PASS" and stop_on_fail:
                break
        return rows

    save()
    try:
        def run_config(config):
            d = out / config
            binary = build(args.verilator, config, ROOT, d, args.group_policy, args.fp_move_priority)
            rows = suite(binary, config, d, args.tests, args.random)
            neg = run_test(binary, args.riscv_prefix, config, "dims1", d / "negative_control", corrupt=True)
            shutil.rmtree(d / "obj")
            return config, rows, neg
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for config, rows, neg in pool.map(run_config, args.configs):
                failed = [r for r in rows if r["status"] != "PASS"]
                # Coverage of the timing cases (sums over the passing tests; max_offer_wait: the longest run
                # of cycles a ready stream command of one (context, stream) waited for the command port).
                tbs = [r["tb"] for r in rows if r["status"] == "PASS" and r["tb"]]
                coverage = {k: sum(t[k] for t in tbs) for k in ("pops", "pushes", "stream_requests", "yields_waiting",
                            "replay_stalls_waiting", "wide_stream_commands", "overlap_stream_collects",
                            "stream_replays", "rsp_held", "req_held", "move_first")}
                coverage["max_offer_wait"] = max((t["max_offer_wait"] for t in tbs), default=0)
                manifest["configs"][config] = dict(parameters=CONFIGS[config], tests=len(rows), failed=len(failed),
                                                   negative_control="PASS" if neg["status"] == "FAIL" else "FAIL",
                                                   coverage=coverage, results=rows)
                save()
                print(f"[gpu-ssr] {config}: {len(rows) - len(failed)}/{len(rows)} PASS, negative control "
                      f"{manifest['configs'][config]['negative_control']}", flush=True)

        def run_mutant(name):
            if name in MUTANTS:
                rel, old, new = MUTANTS[name]
                edits = [(old, new)]
            else:
                rel, edits = FP_MOVE_MUTANTS[name]
            root = out / "mutants" / name
            shutil.copytree(ROOT / "GPU-RTL", root / "GPU-RTL")
            path = root / "GPU-RTL" / rel
            text = path.read_text()
            for old, new in edits:
                if text.count(old) != 1:
                    return dict(mutant=name, status="ERROR", error=f"mutation site found {text.count(old)} times")
                text = text.replace(old, new)
            path.write_text(text)
            for rest in ("rtl-common", "RVV-RTL", "third_party"):
                (root / rest).symlink_to(ROOT / rest)
            try:
                binary = build(args.verilator, args.mutant_config, root, root / "build", args.group_policy,
                               args.fp_move_priority)
            except subprocess.CalledProcessError:
                return dict(mutant=name, status="ERROR", error="build failed")
            rows = suite(binary, args.mutant_config, root / "runs", args.tests, 0, stop_on_fail=True)
            caught = [r for r in rows if r["status"] != "PASS"]
            shutil.rmtree(root / "build" / "obj")
            return dict(mutant=name, status="CAUGHT" if caught else "SURVIVED",
                        caught_by=[(r["test"], r["errors"][:2]) for r in caught], tests_run=len(rows))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for row in pool.map(run_mutant, args.mutants):
                manifest["mutants"].append(row)
                save()
                print(f"[gpu-ssr] mutant {row['mutant']}: {row['status']}", flush=True)
        changed = [p for p, d in hashes.items() if sha(ROOT / p) != d]
        if changed:
            raise RuntimeError("Sources changed during checks: " + repr(changed))
        ok = all(c["failed"] == 0 and c["negative_control"] == "PASS" for c in manifest["configs"].values()) and \
            all(m["status"] == "CAUGHT" for m in manifest["mutants"])
        # --fp-move-priority: in the move_first test of every configuration a simple FP-register write
        # must have gone before a waiting backend result (without and with response backpressure).
        if args.fp_move_priority and "move_first" in args.tests:
            for c in manifest["configs"].values():
                c["move_first_events"] = [r["tb"]["move_first"] for r in c["results"]
                                          if r["test"] == "move_first" and r["tb"]]
            ok = ok and all(c["move_first_events"] and min(c["move_first_events"]) > 0
                            for c in manifest["configs"].values())
        manifest["status"] = "PASS" if ok else "FAIL"
    except Exception as error:
        manifest.update(status="FAIL", error=str(error))
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"[gpu-ssr] {manifest['status']}: {out / 'manifest.json'}")
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
