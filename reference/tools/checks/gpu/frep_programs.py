"""FREP test programs for the GPU core (tools/checks/gpu/run_gpu_frep_checks.py).

A test is a program with FREP and its reference program, in which every FREP is expanded into the
instructions it stands for (the common SSR/FREP ISA, docs/ssr_frep.md): frep.o repeats the body as a block, frep.i
repeats every body instruction; iteration i adds i mod (smax + 1) to the selected register fields.
Both run on the same RTL model and must leave the same data memory. A FREP whose rs1 is not uniform
over its lanes is illegal: the reference replaces it by the illegal word 0 for the threads of a faulting
stream. A body that contains an instruction other than FP arithmetic stops at it in iteration 0: the
reference expands the body up to it and then holds the illegal word. Some tests also have an exact
oracle: small integers whose every intermediate result is exact in FP32, evaluated in Python.

FP64 uses register pairs: a double is in {f[r+1], f[r]} of an even register r, so the FP64 tests load and
store the 16 pairs (FLD/FSD of the even registers) and their D instructions name even registers only (an odd
one is illegal; fcvt.d.s reads and fcvt.s.d writes a single word, any register). A stagger that makes a D
specifier odd makes that iteration's instruction illegal in both programs (fp64_stagger_odd).

Memory map of the 64 KiB data image (words, initial values written by the generator):
  0x1000 + 128*t  32 FP32 inputs of thread t (f0..f31); FP64 tests use 0x1000 + 256*t (64-bit inputs of the
                  16 even registers at 8*r)
  0x6000 + 4*t    per-thread integer parameter (FREP rs1 of the non-uniform tests)
  0x6200 + 4*t    per-thread flag: the thread's FREP faults (reference programs only)
  0x6400 + 4*t    exchange slot (barrier tests)
  0x8000 + 512*t  outputs: f0..f31 (8 bytes each), fflags at +256, exchange value at +260; SSR tests: the
                  write stream (ft2) from +264 (up to 62 elements)

SSR tests (SSR=1 hardware) arm the read streams ft0/ft1 over the thread's input words and the write
stream ft2 before their FREP block (the same setup in the reference), sized to exactly the pops and
pushes of the block, and clear ssr after it. Their bodies use ft0 only in rs1, ft1 only in rs2 and ft2
only in rd, and the stagger never selects a field that names a stream register.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import itertools
import random
import struct

IN_BASE, IN_BASE_D, PARAM_BASE, FLAG_BASE, XCHG_BASE, OUT_BASE = 0x1000, 0x1000, 0x6000, 0x6200, 0x6400, 0x8000
OUT_STRIDE = 512
FREP_OPCODE = 0x2b
_labels = itertools.count(1)

# Body operations: name -> (format, sources). R4: rd, rs1, rs2, rs3; R: rd, rs1, rs2; U: rd, rs1 (rs2 field
# fixed). The rounding-mode suffix is added where the instruction has one.
OPS32 = {
    "fmadd.s": ("R4", 3), "fmsub.s": ("R4", 3), "fnmsub.s": ("R4", 3), "fnmadd.s": ("R4", 3),
    "fadd.s": ("R", 2), "fsub.s": ("R", 2), "fmul.s": ("R", 2), "fdiv.s": ("R", 2),
    "fmin.s": ("Rn", 2), "fmax.s": ("Rn", 2), "fsgnj.s": ("Rn", 2), "fsgnjn.s": ("Rn", 2),
    "fsgnjx.s": ("Rn", 2), "fsqrt.s": ("U", 1),
}
OPS64 = {
    "fmadd.d": ("R4", 3), "fadd.d": ("R", 2), "fsub.d": ("R", 2), "fmul.d": ("R", 2),
    "fmin.d": ("Rn", 2), "fsgnjn.d": ("Rn", 2), "fsqrt.d": ("U", 1), "fdiv.d": ("R", 2),
}
CONVERT = {"fcvt.d.s": ("U", 1), "fcvt.s.d": ("U", 1)}
EXACT_OPS = ("fmadd.s", "fmsub.s", "fnmsub.s", "fnmadd.s", "fadd.s", "fsub.s", "fmul.s",
             "fmin.s", "fmax.s", "fsgnj.s", "fsgnjn.s")
ROUNDING = ("", "rne", "rtz", "rdn", "rup", "rmm", "dyn")
# Words that may not be in a body; each has a visible side effect if it were executed.
ILLEGAL_BODY = {
    "fsw": "fsw f1, 504(x2)", "sw": "sw x6, 508(x2)", "flw": "flw f3, 0(x1)", "addi": "addi x2, x2, -64",
    "fmv.x.w": "fmv.x.w x2, f1", "fcvt.w.s": "fcvt.w.s x2, f1", "fmv.w.x": "fmv.w.x f2, x6",
    "feq.s": "feq.s x2, f1, f1", "frep": ".insn r 0x2b, 0, 0, x0, x0, x0", "beq": "beq x0, x0, 0f",
    "jal": "jal x0, 0f", "fence": "fence", "ebreak": "ebreak", "csrr": "csrr x2, fflags",
}


@dataclass
class Insn:
    op: str
    rd: int
    rs: tuple
    rm: str = ""

    def fmt(self):
        return {**OPS32, **OPS64, **CONVERT}[self.op][0]

    def staggered(self, mask, off):
        """The instruction of an iteration with offset off (modulo 32)."""
        rd = (self.rd + off) % 32 if mask & 1 else self.rd
        rs = list(self.rs)
        for k in range(len(rs)):
            # rs1 always names a register; rs2 only in the two- and three-source forms, rs3 only in R4.
            if mask & (2 << k):
                rs[k] = (rs[k] + off) % 32
        return Insn(self.op, rd, tuple(rs), self.rm)

    def asm(self):
        regs = ", ".join(f"f{r}" for r in (self.rd, *self.rs))
        # fcvt.d.s is exact and has no rounding-mode operand in the assembler.
        rm = f", {self.rm}" if self.rm and self.fmt() != "Rn" and self.op != "fcvt.d.s" else ""
        return f"{self.op} {regs}{rm}"


@dataclass
class Frep:
    """One FREP block: frep.o/frep.i on rs1 = x5 with the given body."""
    body: list
    reps: int
    inner: bool = False
    mask: int = 0
    smax: int = 0
    illegal_at: int = -1       # index of an illegal body word (ILLEGAL_BODY key in illegal_kind)
    illegal_kind: str = ""
    rs1_from_param: bool = False  # rs1 loaded from the per-thread parameter (non-uniform tests)
    supply: bool = False       # frep.o with rd = 1 (FREP-only operand supply): illegal on the SIMT core

    def stagger_field(self):
        return (self.smax << 4) | self.mask

    def length(self):
        return len(self.body) + (1 if self.illegal_at >= 0 else 0)

    def frep_insn(self):
        rd = "x1" if self.supply else "x0"
        return f".insn r {FREP_OPCODE:#x}, {1 if self.inner else 0}, {self.stagger_field():#x}, {rd}, x5, x{self.length() - 1}"

    def body_words(self):
        words = [b.asm() for b in self.body]
        if self.illegal_at >= 0:
            words.insert(self.illegal_at, ILLEGAL_BODY[self.illegal_kind])
        return words

    def expansion(self, loop_ok=True):
        """Reference instructions (asm lines). Long expansions become counted loops over smax + 1
        iterations (t6 is reserved for them)."""
        s = self.smax + 1
        if self.supply:
            # The SIMT core keeps program order in a warp (no run-ahead refill loads): rd = 1 is illegal.
            return [".word 0"]
        if self.illegal_at >= 0:
            prefix = self.body[:self.illegal_at]
            lines = []
            if self.inner:
                for b in prefix:
                    lines += [b.staggered(self.mask, i % s).asm() for i in range(self.reps)]
            else:
                lines += [b.asm() for b in prefix]
            return lines + [".word 0"]
        if self.inner:
            lines = []
            for b in self.body:
                lines += self._repeat([b], self.reps, s, loop_ok)
            return lines
        return self._repeat(self.body, self.reps, s, loop_ok)

    def _repeat(self, body, reps, s, loop_ok):
        if reps * len(body) <= 2048 or not loop_ok:
            return [b.staggered(self.mask, i % s).asm() for i in range(reps) for b in body]
        q, r = divmod(reps, s)
        label = f"9{next(_labels)}"
        lines = [f"li x31, {q}", f"{label}:"]
        lines += [b.staggered(self.mask, i).asm() for i in range(s) for b in body]
        lines += ["addi x31, x31, -1", f"bnez x31, {label}b"]
        lines += [b.staggered(self.mask, i).asm() for i in range(r) for b in body]
        return lines


@dataclass
class Ssr:
    """Stream setup of an SSR test. A read stream is (offset in words, repeat, window w, windows n1,
    stride1 bytes or None for one dimension): deliveries = (repeat + 1) * w * n1. writes: elements of the
    write stream (one dimension)."""
    s0: tuple = None
    s1: tuple = None
    writes: int = 0

    def setup(self):
        lines = []
        for k, shape in ((0, self.s0), (1, self.s1)):
            if shape is None:
                continue
            off, repeat, w, n1, stride1 = shape
            base = 0x7d0 + 16 * k
            fields = [(1, repeat), (2, w - 1), (6, 4)]
            if stride1 is not None:
                fields += [(3, n1 - 1), (7, stride1), (10, 1)]
            else:
                fields += [(10, 0)]
            for f, v in fields:
                lines += [f"li x24, {v}", f"csrw {base + f:#x}, x24"]
            lines += [f"addi x24, x1, {4 * off}", f"csrw {base:#x}, x24"]
        if self.writes:
            lines += [f"li x24, {self.writes - 1}", "csrw 0x7f2, x24", "li x24, 4", "csrw 0x7f6, x24",
                      "csrw 0x7fa, x0", "addi x24, x2, 264", "csrw 0x7f0, x24"]
        return lines + ["csrsi 0x7c0, 1"]


@dataclass
class Test:
    name: str
    blocks: list                      # Frep blocks, run one after the other
    fp64: bool = False
    diverge: int = 0                  # threads with tid & diverge != 0 skip the FREP blocks
    stagger_entry: int = 0            # threads with tid & stagger_entry != 0 reach the FREP later
    post: str = ""                    # "", "fence", "barrier" (with an exchange through memory)
    sw_loop: int = 1                  # the FREP blocks run inside a software loop of this many trips
    faulting_streams: tuple = ()      # (partition, stream) whose rs1 is not uniform
    fault_beat: int = -1              # -1: one lane of beat 0 differs; b: every lane of beat b differs
    exact: bool = False               # also checked against the Python exact oracle
    inputs: list = field(default_factory=list)  # per-register input generator seed values
    restart: bool = False             # also run with flushes injected in the middle of its loops
    ssr: Ssr = None                   # SSR test (one block, SSR=1 hardware)

    def program(self, reference, rep_value=None):
        """Assembly text; reference=True expands every FREP."""
        lines = [".option norvc", ".text", "_start:",
                 "csrr x6, mhartid",
                 f"slli x7, x6, {8 if self.fp64 else 7}", f"li x1, {IN_BASE:#x}", "add x1, x1, x7",
                 "slli x8, x6, 2", f"li x3, {PARAM_BASE:#x}", "add x3, x3, x8",
                 "slli x9, x6, 9", f"li x2, {OUT_BASE:#x}", "add x2, x2, x9",
                 "csrrw x0, fflags, x0"]
        for r in range(0, 32, 2 if self.fp64 else 1):
            lines.append(f"fld f{r}, {8 * r}(x1)" if self.fp64 else f"flw f{r}, {4 * r}(x1)")
        if self.sw_loop > 1:
            lines += [f"li x30, {self.sw_loop}", "8:"]
        if self.stagger_entry:
            lines += [f"andi x10, x6, {self.stagger_entry}", "beqz x10, 7f", "addi x11, x0, 1",
                      "addi x11, x11, 1", "addi x11, x11, 1", "7:"]
        if self.diverge:
            lines += [f"andi x10, x6, {self.diverge}", "bnez x10, 6f"]
        if self.ssr:
            lines += self.ssr.setup()
        for n, b in enumerate(self.blocks):
            if b.rs1_from_param:
                lines.append("lw x5, 0(x3)")
            else:
                lines.append(f"li x5, {b.reps - 1}")
            if reference:
                if b.rs1_from_param:
                    lines += [f"lw x12, {FLAG_BASE - PARAM_BASE}(x3)", f"beqz x12, 5{n}f", ".word 0",
                              f"5{n}:"]
                lines += b.expansion()
            else:
                lines.append(b.frep_insn())
                lines += b.body_words()
            lines.append("0:")
        if self.ssr:
            # Clearing ssr waits until the write stream has stored every element.
            lines.append("csrci 0x7c0, 1")
        lines.append("6:")
        if self.sw_loop > 1:
            lines += ["addi x30, x30, -1", "bnez x30, 8b"]
        if self.post == "fence":
            lines += ["fence", "fence.i"]
        elif self.post in ("barrier", "fence_barrier"):
            # Each thread publishes f1 and, after the barrier, reads its neighbour's slot. The barrier
            # drains older memory traffic itself; fence_barrier puts a FENCE before it (a FENCE does not
            # wait for a barrier generation that is still collecting arrivals).
            lines += [f"li x13, {XCHG_BASE:#x}", "add x13, x13, x8", "fsw f1, 0(x13)"]
            if self.post == "fence_barrier":
                lines.append("fence")
            lines += [".word 0x0000000b", "xori x14, x8, 4", f"li x13, {XCHG_BASE:#x}", "add x13, x13, x14",
                      "lw x15, 0(x13)", "sw x15, 260(x2)"]
        for r in range(0, 32, 2 if self.fp64 else 1):
            lines.append(f"fsd f{r}, {8 * r}(x2)" if self.fp64 else f"fsw f{r}, {8 * r}(x2)")
        lines += ["csrr x16, fflags", "sw x16, 256(x2)", "ebreak"]
        return "\n".join(lines) + "\n"


def f32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def f64(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def input_values(test, threads, rng):
    """Per-thread FP inputs: small integers (exact tests) or small dyadic values."""
    values = []
    for t in range(threads):
        if test.exact:
            values.append([rng.choice((-4, -3, -2, -1, 1, 2, 3, 4)) for _ in range(32)])
        else:
            values.append([rng.randint(-64, 64) / 8 for _ in range(32)])
    return values


def data_image(test, threads, values, streams_of, param):
    """64 KiB data image (16,384 words) of a test."""
    words = [0] * 16384
    for t in range(threads):
        for r in range(32):
            if test.fp64:
                v = f64(values[t][r])
                words[(IN_BASE_D + 256 * t) // 4 + 2 * r] = v & 0xffffffff
                words[(IN_BASE_D + 256 * t) // 4 + 2 * r + 1] = v >> 32
            else:
                words[(IN_BASE + 128 * t) // 4 + r] = f32(values[t][r])
        words[PARAM_BASE // 4 + t] = param[t]
        words[FLAG_BASE // 4 + t] = 1 if streams_of(t) in test.faulting_streams else 0
    return words


def thread_stream(t, partitions, beats):
    """(partition, stream) of hart t: hart = partition*4 + warp*4P + lane (Gpu_partitionedCore)."""
    p4 = 4 * partitions
    return ((t % p4) // 4, (t // p4) // max(1, beats))


def thread_beat(t, partitions, beats):
    return (t // (4 * partitions)) % max(1, beats)


def params(test, threads, partitions, beats):
    """Per-thread FREP rs1 values of the rs1_from_param blocks (all blocks share them)."""
    reps = next((b.reps for b in test.blocks if b.rs1_from_param), 1)
    values = []
    for t in range(threads):
        v = reps - 1
        if thread_stream(t, partitions, beats) in test.faulting_streams:
            beat, lane = thread_beat(t, partitions, beats), t % 4
            if (test.fault_beat < 0 and beat == 0 and lane == 1) or (test.fault_beat >= 0 and beat == test.fault_beat):
                v += 1
        values.append(v)
    return values


class Exact:
    """An FP32 value of the exact tests: a rational and a sign bit (which matters only for zeros)."""
    def __init__(self, value, neg=None):
        self.v = Fraction(value)
        self.neg = (self.v < 0) if neg is None else neg

    def __eq__(self, other):
        return self.v == other.v and self.neg == other.neg

    def bits(self):
        return f32(-0.0) if self.v == 0 and self.neg else f32(float(self.v))


def _add(a, b):
    """Exact sum with the IEEE sign of an exact zero (round to nearest: -0 only for -0 + -0)."""
    v = a.v + b.v
    return Exact(v, (a.neg and b.neg) if v == 0 else None)


def _mul(a, b):
    v = a.v * b.v
    return Exact(v, (a.neg != b.neg) if v == 0 else None)


def _neg(a):
    return Exact(-a.v, not a.neg)


def exact_oracle(test, values):
    """Python model of the exact tests: register values (Exact) after the program for one thread, or None
    when an intermediate value is not exact in FP32 (an integer below 2**24 in magnitude)."""
    regs = [Exact(v) for v in values]

    def run(insn):
        a = [regs[r] for r in insn.rs]
        op = insn.op
        if op == "fmadd.s": v = _add(_mul(a[0], a[1]), a[2])
        elif op == "fmsub.s": v = _add(_mul(a[0], a[1]), _neg(a[2]))
        elif op == "fnmsub.s": v = _add(_neg(_mul(a[0], a[1])), a[2])
        elif op == "fnmadd.s": v = _add(_neg(_mul(a[0], a[1])), _neg(a[2]))
        elif op == "fadd.s": v = _add(a[0], a[1])
        elif op == "fsub.s": v = _add(a[0], _neg(a[1]))
        elif op == "fmul.s": v = _mul(a[0], a[1])
        elif op in ("fmin.s", "fmax.s"):
            x, y = a
            if x.v == y.v:  # equal values: -0 is the smaller zero
                v = Exact(x.v, (x.neg or y.neg) if op == "fmin.s" else (x.neg and y.neg))
            else:
                v = (x if x.v < y.v else y) if op == "fmin.s" else (x if x.v > y.v else y)
        elif op == "fsgnj.s": v = Exact(abs(a[0].v) * (-1 if a[1].neg else 1), a[1].neg)
        elif op == "fsgnjn.s": v = Exact(abs(a[0].v) * (1 if a[1].neg else -1), not a[1].neg)
        else: raise ValueError(op)
        if v.v.denominator != 1 or abs(v.v) >= 2 ** 24:
            return False
        regs[insn.rd] = v
        return True

    for _ in range(test.sw_loop):
        for b in test.blocks:
            s = b.smax + 1
            order = ([(i, x) for x in b.body for i in range(b.reps)] if b.inner else
                     [(i, x) for i in range(b.reps) for x in b.body])
            for i, x in order:
                if not run(x.staggered(b.mask, i % s)):
                    return None
    return regs


# ---------------------------------------------------------------------------------------------------
# Test sets


EVEN = range(0, 32, 2)


def rand_insn(rng, ops, regs=range(32), rm=True):
    """A random body instruction; D operands and results name even registers (register pairs)."""
    op = rng.choice(ops)
    fmt, n = {**OPS32, **OPS64, **CONVERT}[op]
    rd_regs = EVEN if op in OPS64 or op == "fcvt.d.s" else regs
    rs_regs = EVEN if op in OPS64 or op == "fcvt.s.d" else regs
    return Insn(op, rng.choice(rd_regs), tuple(rng.choice(rs_regs) for _ in range(n)),
                rng.choice(ROUNDING) if rm and fmt != "Rn" else "")


def accumulate_body(n, acc0=16, src_a=0, src_b=8, rm=""):
    """n FMAs acc[k] += a[k % 4] * b[k // 4 % 4] with a in f0.. (stride 2), b in f8.. (stride 2)."""
    return [Insn("fmadd.s", acc0 + k, (src_a + 2 * (k % 4), src_b + 2 * ((k // 4) % 4), acc0 + k), rm)
            for k in range(n)]


def directed(fp64_ok, long=True):
    """Named directed tests; long: include the 70,000-iteration loop (beyond a 16-bit counter)."""
    T = []
    # Body lengths 1 and 16, both modes, repeat counts 1 and larger; exact accumulations.
    T.append(Test("o_len1_rep1", [Frep(accumulate_body(1), 1)], exact=True))
    T.append(Test("o_len1_rep7", [Frep(accumulate_body(1), 7)], exact=True))
    T.append(Test("o_len16_rep1", [Frep(accumulate_body(16), 1)], exact=True))
    T.append(Test("o_len16_rep5", [Frep(accumulate_body(16), 5)], exact=True))
    T.append(Test("i_len1_rep6", [Frep(accumulate_body(1), 6, inner=True)], exact=True))
    T.append(Test("i_len16_rep3", [Frep(accumulate_body(16), 3, inner=True)], exact=True))
    T.append(Test("i_len3_rep1", [Frep(accumulate_body(3), 1, inner=True)], exact=True))
    # Large repeat counts (the reference loops over smax + 1 unrolled iterations).
    T.append(Test("o_len2_rep1500", [Frep([Insn("fadd.s", 20, (20, 3)), Insn("fsub.s", 21, (21, 4))], 1500)]))
    T.append(Test("i_len2_rep700", [Frep([Insn("fadd.s", 20, (20, 3)), Insn("fsub.s", 21, (21, 4))], 700,
                                         inner=True)]))
    if long:
        T.append(Test("o_len1_rep70000_stagger", [Frep([Insn("fadd.s", 20, (20, 3))], 70000, mask=0b0011, smax=3)]))
    # Stagger on each field alone, and all fields, both modes, several smax.
    for name, mask in (("rd", 1), ("rs1", 2), ("rs2", 4), ("rs3", 8), ("all", 15)):
        for smax in (1, 3, 7):
            body = [Insn("fmadd.s", 24, (2, 10, 24)), Insn("fadd.s", 26, (3, 11)), Insn("fsub.s", 28, (4, 12))]
            T.append(Test(f"o_stagger_{name}_s{smax}", [Frep(body, 2 * smax + 3, mask=mask, smax=smax)], exact=True))
            T.append(Test(f"i_stagger_{name}_s{smax}", [Frep(body, smax + 2, inner=True, mask=mask, smax=smax)],
                          exact=True))
    # Stagger wrapping modulo 32 and the unary forms (rs2 is not a register there).
    T.append(Test("o_stagger_wrap", [Frep([Insn("fmadd.s", 30, (31, 29, 30)), Insn("fsqrt.s", 31, (30,))], 6,
                                          mask=15, smax=7)]))
    T.append(Test("o_stagger_unary", [Frep([Insn("fsqrt.s", 20, (4,)), Insn("fadd.s", 21, (20, 5))], 4, mask=6,
                                           smax=3)]))
    # The GEMM inner block of the FREP-only kernel: double-buffered rs1/rs2 sets, 16 FMAs, two iterations.
    T.append(Test("o_gemm_block", [Frep([Insn("fmadd.s", 16 + 4 * i + j, (2 * i, 8 + 2 * j, 16 + 4 * i + j))
                                         for i in range(4) for j in range(4)], 2, mask=6, smax=1)], exact=True))
    # Mid-loop stream restarts (+FLUSH_INJECT_LOOP): staggered sources, so a restart that loses the
    # loop state (no rewrite or redirect after it) changes the result.
    T.append(Test("o_restart_stagger", [Frep(accumulate_body(3), 40, mask=6, smax=3)], exact=True, restart=True))
    T.append(Test("i_restart_stagger", [Frep(accumulate_body(2), 20, inner=True, mask=6, smax=3)], exact=True,
                  restart=True))
    # Rounding modes, division, fflags accumulated across iterations.
    T.append(Test("o_fflags_div", [Frep([Insn("fdiv.s", 20, (20, 3), "dyn"), Insn("fmul.s", 21, (21, 4), "rtz"),
                                         Insn("fsqrt.s", 22, (22,), "rup")], 9, mask=0b0010, smax=1)]))
    T.append(Test("i_fflags_overflow", [Frep([Insn("fmul.s", 20, (20, 20)), Insn("fdiv.s", 21, (21, 0))], 40,
                                             inner=True)]))
    # Two FREPs back to back, a FREP inside a software loop, and both modes in sequence.
    T.append(Test("two_blocks", [Frep(accumulate_body(4), 3, mask=2, smax=1),
                                 Frep(accumulate_body(5, acc0=24), 2, inner=True, mask=1, smax=2)], exact=True))
    T.append(Test("sw_loop", [Frep(accumulate_body(3), 2, mask=6, smax=1)], sw_loop=5, exact=True))
    # Masks: some threads skip the FREP, threads reaching the FREP at different times.
    for dv in (1, 2, 4, 5, 16):
        T.append(Test(f"diverge_{dv}", [Frep(accumulate_body(6), 3, mask=6, smax=1)], diverge=dv, exact=True))
    T.append(Test("stagger_entry", [Frep(accumulate_body(7), 4, inner=True, mask=1, smax=3)], stagger_entry=1,
                  exact=True))
    T.append(Test("stagger_entry_diverge", [Frep(accumulate_body(1), 5, mask=1, smax=4)], stagger_entry=4,
                  diverge=2, exact=True))
    # FENCE and barrier after FREP.
    T.append(Test("post_fence", [Frep(accumulate_body(8), 3, mask=2, smax=2)], post="fence", exact=True))
    T.append(Test("post_barrier", [Frep(accumulate_body(8), 3, mask=4, smax=1)], post="barrier", exact=True))
    T.append(Test("post_barrier_diverge", [Frep(accumulate_body(2), 6, inner=True)], post="barrier", diverge=3,
                  exact=True))
    # A FENCE before the barrier, also in a lane group that arrives after the other group of its warp.
    T.append(Test("post_fence_barrier", [Frep(accumulate_body(8), 3, mask=4, smax=1)], post="fence_barrier",
                  exact=True))
    T.append(Test("post_fence_barrier_diverge", [Frep(accumulate_body(2), 6, inner=True)], post="fence_barrier",
                  diverge=3, exact=True))
    # Illegal body words (each would have a visible effect if it executed), both modes.
    for k, kind in enumerate(sorted(ILLEGAL_BODY)):
        T.append(Test(f"illegal_{kind}", [Frep(accumulate_body(3), 3, inner=bool(k % 2), illegal_at=k % 4,
                                               illegal_kind=kind)]))
    # frep.o with rd = 1 (the common specification's FREP-only operand supply with run-ahead refills).
    T.append(Test("illegal_supply_rd1", [Frep(accumulate_body(4), 4, mask=6, smax=1, supply=True)]))
    if fp64_ok:
        # D instructions on even register pairs; FP32 instructions and single conversion operands on odd words.
        T.append(Test("fp64_o", [Frep([Insn("fmadd.d", 20, (2, 4, 20)), Insn("fadd.d", 22, (22, 6)),
                                       Insn("fsqrt.d", 24, (24,))], 5)], fp64=True))
        T.append(Test("fp64_i", [Frep([Insn("fmul.d", 20, (20, 6)), Insn("fdiv.d", 22, (22, 8)),
                                       Insn("fcvt.s.d", 25, (22,)), Insn("fcvt.d.s", 26, (25,))], 4, inner=True)],
                      fp64=True))
        T.append(Test("fp64_mixed", [Frep([Insn("fadd.s", 21, (1, 3)), Insn("fmadd.d", 22, (4, 6, 22)),
                                           Insn("fmin.d", 24, (22, 8)), Insn("fsgnjn.s", 27, (21, 5))], 6)], fp64=True))
        # A stagger of 1 makes the D destination odd in iteration 1: that instance is illegal (both programs).
        T.append(Test("fp64_stagger_odd", [Frep([Insn("fadd.d", 20, (20, 2))], 4, mask=1, smax=1)], fp64=True))
    return T


def read_shape(pops, rng, max_words):
    """A read-stream shape with exactly pops deliveries (see Ssr), or None for no pops."""
    if pops == 0:
        return None
    off = rng.randrange(0, 9)
    room = 32 - off
    shapes = []
    for repeat in (0, 1, 3):
        if pops % (repeat + 1):
            continue
        deliveries = pops // (repeat + 1)
        for w in (1, 2, 3, 4, 5, 6, 8):
            if deliveries % w or w > room:
                continue
            n1 = deliveries // w
            if n1 == 1:
                shapes.append((off, repeat, w, 1, None))
            else:
                shapes.append((off, repeat, w, n1, 0))
                if w * n1 <= room:
                    shapes.append((off, repeat, w, n1, 4 * w))
    return rng.choice(shapes)


def ssr_block(rng, n, reps, inner, smax, kinds=None, mask_pref=None):
    """A FREP block over stream registers and the registers f3..f31-smax, with its Ssr setup."""
    top = 31 - smax
    regs = list(range(3, top + 1))
    body = []
    for k in range(n):
        kind = kinds[k] if kinds else rng.choice(("both", "a", "b", "push_both", "push_a", "push_b", "plain"))
        a = "both" in kind or kind.endswith("_a") or kind == "a"
        b = "both" in kind or kind.endswith("_b") or kind == "b"
        push = kind.startswith("push")
        op = rng.choice(("fmadd.s", "fmsub.s", "fnmadd.s", "fadd.s", "fmul.s", "fsub.s"))
        fmt, nsrc = OPS32[op]
        rd = 2 if push else rng.choice(regs)
        rs = [0 if a else rng.choice(regs), 1 if b else rng.choice(regs)]
        if nsrc == 3:
            rs.append(rng.choice(regs))
        body.append(Insn(op, rd, tuple(rs), rng.choice(("", "rne", "rtz", "dyn"))))
    mask = 0
    if not any(i.rd == 2 for i in body):
        mask |= 1
    if not any(i.rs[0] == 0 for i in body):
        mask |= 2
    if not any(i.rs[1] == 1 for i in body):
        mask |= 4
    mask |= 8
    mask &= rng.randrange(16) if mask_pref is None else mask_pref
    pops0 = reps * sum(i.rs[0] == 0 for i in body)
    pops1 = reps * sum(i.rs[1] == 1 for i in body)
    writes = reps * sum(i.rd == 2 for i in body)
    ssr = Ssr(read_shape(pops0, rng, 32), read_shape(pops1, rng, 32), writes)
    return Frep(body, reps, inner, mask, smax if mask else 0), ssr


def ssr_directed():
    """SSR + FREP directed tests (SSR=1 hardware): pops and pushes of re-fetched instances."""
    rng = random.Random(20261112)
    T = []
    def add(name, n, reps, inner, smax=0, kinds=None, **kw):
        block, ssr = ssr_block(rng, n, reps, inner, smax, kinds, mask_pref=15 if smax else 0)
        T.append(Test(name, [block], ssr=ssr, **kw))
    add("ssr_o_block", 4, 12, False, 1, ["both", "a", "b", "push_both"])
    add("ssr_i_block", 3, 8, True, 1, ["both", "push_a", "b"])
    add("ssr_o_one_push", 1, 30, False, 0, ["push_both"])
    add("ssr_i_one_push", 1, 20, True, 0, ["push_both"])
    add("ssr_o_gemm", 16, 6, False, 0, ["both"] * 16)
    add("ssr_o_reads_only", 6, 9, False, 3, ["a", "b", "both", "plain", "a", "b"])
    add("ssr_post_fence", 3, 10, False, 1, ["both", "push_a", "plain"], post="fence")
    add("ssr_post_barrier", 3, 10, True, 1, ["both", "push_b", "plain"], post="barrier")
    add("ssr_fence_barrier", 2, 7, False, 0, ["push_both", "a"], post="fence_barrier")
    add("ssr_restart", 4, 15, False, 3, ["both", "plain", "push_a", "b"], restart=True)
    return T


def ssr_random(seed, count):
    rng = random.Random(seed)
    tests = []
    for k in range(count):
        n = rng.choice((1, 1, 2, 3, 4, 6, 8, 12, 16))
        inner = rng.random() < 0.35
        reps = rng.choice((1, 2, 3, 4, 5, 8, 13))
        while reps * n > 62:
            reps = max(1, reps // 2)
            if reps * n > 62:
                n = max(1, n // 2)
        block, ssr = ssr_block(rng, n, reps, inner, rng.randrange(4))
        tests.append(Test(f"ssrrand{seed}_{k}", [block], ssr=ssr,
                          post=rng.choice(("", "", "fence", "barrier", "fence_barrier"))))
    return tests


def nonuniform(partitions, beats):
    """FREP rs1 that differs within one beat, and (WARP_SLICES) only between beats; one stream faults."""
    tests = [Test("nonuniform_lane", [Frep(accumulate_body(4), 3, rs1_from_param=True)],
                  faulting_streams=((0, 0),))]
    if beats > 1:
        tests.append(Test("nonuniform_beat", [Frep(accumulate_body(4), 3, rs1_from_param=True)],
                          faulting_streams=((partitions - 1, 0),), fault_beat=beats - 1))
    tests.append(Test("uniform_param", [Frep(accumulate_body(4), 3, mask=6, smax=1, rs1_from_param=True)]))
    return tests


def random_tests(seed, count, fp64_ok):
    rng = random.Random(seed)
    tests = []
    for k in range(count):
        exact = rng.random() < 0.4
        fp64 = fp64_ok and not exact and rng.random() < 0.25
        ops = list(EXACT_OPS) if exact else list(OPS32) + (list(OPS64) + list(CONVERT) if fp64 else [])
        blocks = []
        for _ in range(rng.choice((1, 1, 1, 2))):
            n = rng.choice((1, 1, 2, 3, 4, 6, 8, 12, 16))
            inner = rng.random() < 0.35
            reps = rng.choice((1, 2, 3, 4, 5, 8, 13)) if n * 13 < 2000 else rng.choice((1, 2, 3))
            body = [rand_insn(rng, ops, rm=not exact) for _ in range(n)]
            mask, smax = rng.randrange(16), rng.randrange(8)
            # FP64: no stagger, which would make D specifiers odd (illegal; fp64_stagger_odd covers that).
            blocks.append(Frep(body, reps, inner, 0 if fp64 else mask, smax))
        t = Test(f"rand{seed}_{k}", blocks, fp64=fp64, exact=exact,
                 diverge=rng.choice((0, 0, 0, 1, 2, 4, 6, 9)),
                 stagger_entry=rng.choice((0, 0, 0, 1, 8)),
                 post=rng.choice(("", "", "fence", "barrier")),
                 sw_loop=rng.choice((1, 1, 1, 2, 3)))
        if t.post == "barrier" and t.diverge and rng.random() < 0.5:
            t.diverge = 0
        tests.append(t)
    return tests
