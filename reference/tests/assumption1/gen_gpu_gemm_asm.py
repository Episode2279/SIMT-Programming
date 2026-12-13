#!/usr/bin/env python3
"""Generate gpu_gemm_tc.h: the software-pipelined 4 x 4 GEMM block of the GPU's scratchpad GEMM (tcdm_kernels.c
TC_GEMM_SG), for one tile layout. The image builder (tools/lib/kernel_images.py) writes it into the image.

block_header(kb, ast, bst, cs, cst, unroll, acc, spread=False) returns the header text. One call of the asm block SG_ASM computes
the block's 16 outputs over one k chunk of kb values (a multiple of 4, at least 8): a_i = A[i][k] at ar + 4 * (i *
ast + k) bytes, b_j = B[k][j] at bc + 4 * (k * bst + j * cs) (bc runs SG_BBIAS words ahead, see below), c_ij at
ct + 4 * (i * cst + j * cs). The first k chunk of a block (first != 0) starts from zero: its first k step adds the
products to a register holding +0.0, c_ij = a_i * b_j + 0.0, as the pk6 loop (gemm_pk6_block.h PK6T_FZERO) does;
a later chunk (acc: the tile has more than one k chunk) starts from the C tile. The call stores c_ij in the C
tile. Same FMAs in the same k order per accumulator as the pk6 loop, so the results are bit-identical to
gemm{n}tcpk6.

Schedule (the GPU core: a warp instruction takes WARP_SLICES beats of the partition's single execute slot; FP
arithmetic leaves the instruction buffer when its operands are collected; FLW/FSW leave through the memory
admission unit, which takes one instruction at a time, and a stream presents its next instruction only after its
head has left):
  - Two operand sets of four a and four b registers (set 0: fa6 fa7 fs2 fs3 / fs4..fs7, set 1: fs8..fs11 /
    ft8..ft11), 16 accumulators (ft0..ft7, fs0, fs1, fa0..fa5, row-major); step k reads set k % 2.
  - The eight loads of step k + 1 go into the other set, one after each of the first eight FMAs of step k (spread:
    one after every second FMA, 0, 2, ..., 14), in the order the next step uses them (a0 b0 b1 b2 b3 a1 a2 a3). A load is therefore never more than one instruction
    ahead of the stream's next FMA, so the memory admission unit takes the warp's loads while the warp (and the
    other warps) keep presenting FMAs, and no warp sits in a phase of eight loads; every loaded register was last
    read five or more FMAs earlier (no write-after-read wait) and is read eight or more FMAs later.
  - The zero of the first step is c33's accumulator (fa5, written last in that step).
  - k runs as a peeled first group of four steps, a loop of `unroll` groups per iteration (one addi/addi/bne per
    4 * unroll steps) and a tail of max(unroll - 1, 1) groups whose last step stores c_ij six FMAs after its
    FMA (ten of the sixteen stores are paired with FMAs).
  - B offsets that exceed a 12-bit immediate: bc runs SG_BBIAS words ahead so that they fall into [-2048, 2047];
    pointer steps beyond an immediate use a register operand.
Usage as a script: gen_gpu_gemm_asm.py KB AST BST CS CST UNROLL ACC [SPREAD] (prints the header)."""
import sys

ACC = ["ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5"]
SETS = [(["fa6", "fa7", "fs2", "fs3"], ["fs4", "fs5", "fs6", "fs7"]),
        (["fs8", "fs9", "fs10", "fs11"], ["ft8", "ft9", "ft10", "ft11"])]
ZERO = ACC[15]
# Register maps (accumulators, operand sets). "abi": the map above. "bank4": the same program with the registers
# renamed so that the three sources of every FMA lie in three different RF banks whenever a lane owns two or four
# banks (bank = f-register number mod banks-per-lane, GpuCommonFpRf's layout): a in f0, f4, ..., f28 (0 mod 4), b in
# f1, f5, ..., f29 (1 mod 4), the accumulators in the registers 2 and 3 mod 4. Loads then write only the a and b
# banks and FMA results only the accumulator banks.
REGMAPS = {
    "abi": (ACC, SETS),
    "bank4": ([f"f{4 * (q // 2) + 2 + q % 2}" for q in range(16)],
              [([f"f{4 * i + 16 * s}" for i in range(4)], [f"f{4 * j + 16 * s + 1}" for j in range(4)])
               for s in (0, 1)]),
    # "bank4b": distinct banks per FMA AND equal read shares per bank (4 banks per lane): a_0, a_1 in 0 mod 4 and
    # a_2, a_3 in 2 mod 4; b_0, b_1 in 1 mod 4 and b_2, b_3 in 3 mod 4; the accumulator of (i, j) avoids both:
    # quadrant (i<2, j<2) in {2, 3}, (i<2, j>=2) in {1, 2}, (i>=2, j<2) in {0, 3}, (i>=2, j>=2) in {0, 1}.
    "bank4b": (["f18", "f19", "f17", "f26", "f22", "f23", "f21", "f30",
                "f16", "f27", "f24", "f25", "f20", "f31", "f28", "f29"],
               [(["f0", "f4", "f2", "f6"], ["f1", "f5", "f3", "f7"]),
                (["f8", "f12", "f10", "f14"], ["f9", "f13", "f11", "f15"])]),
}
LOAD_ORDER = [("a", 0), ("b", 0), ("b", 1), ("b", 2), ("b", 3), ("a", 1), ("a", 2), ("a", 3)]
STORE_DELAY = 6


def block_header(kb, ast, bst, cs, cst, unroll, acc, spread=False, regmap="abi"):
    ACC, SETS = REGMAPS[regmap]
    ZERO = ACC[15]
    if kb % 4 or kb < 8:
        raise ValueError("the SIMT GEMM loop needs kb a multiple of 4 and at least 8")
    groups = kb // 4
    tail = max(unroll - 1, 1)
    if (groups - 1 - tail) % unroll or groups - 1 - tail < 0:
        raise ValueError(f"kb {kb}: {groups} groups do not split into 1 + {unroll} x n + {tail}")
    loops = (groups - 1 - tail) // unroll
    nmax = max(4, 4 * unroll if loops else 0, 4 * tail - 1)
    bmax = 4 * (nmax * bst + 3 * cs)
    if bmax > 4095:
        raise ValueError(f"B offsets up to {bmax} bytes exceed the immediate range (unroll {unroll}, B rows {bst})")
    bias = 0 if bmax <= 2047 else (bmax // 2) // 4 * 4
    if 4 * (3 * ast + nmax) > 2047 or 4 * (3 * cst + 3 * cs) > 2047:
        raise ValueError("A or C offsets exceed an immediate")
    out = []
    inputs = []

    def ins(s):
        out.append(s)

    def aoff(i, n):
        return 4 * (i * ast + n)

    def boff(j, n):
        return 4 * (n * bst + j * cs) - bias

    def coff(i, j):
        return 4 * (i * cst + j * cs)

    def load(dst_set, kind, idx, n):
        a, b = SETS[dst_set]
        if kind == "a":
            ins(f"flw {a[idx]},{aoff(idx, n)}(%[ar])")
        else:
            ins(f"flw {b[idx]},{boff(idx, n)}(%[bc])")

    def load_set(dst_set, n):
        for kind, idx in LOAD_ORDER:
            load(dst_set, kind, idx, n)

    def step(s, nxt=None, zero=False, store=False):
        a, b = SETS[s]
        for m in range(16):
            i, j = divmod(m, 4)
            ins(f"fmadd.s {ACC[m]},{a[i]},{b[j]},{ZERO if zero else ACC[m]}")
            if nxt is not None and (m % 2 == 0 if spread else m < 8):
                load(1 - s, *LOAD_ORDER[m // 2 if spread else m], nxt)
            if store and m >= STORE_DELAY:
                q = m - STORE_DELAY
                ins(f"fsw {ACC[q]},{coff(*divmod(q, 4))}(%[ct])")
        if store:
            for q in range(16 - STORE_DELAY, 16):
                ins(f"fsw {ACC[q]},{coff(*divmod(q, 4))}(%[ct])")

    def advance(steps, name):
        ins(f"addi %[ar],%[ar],{4 * steps}")
        d = 4 * steps * bst
        if d <= 2047:
            ins(f"addi %[bc],%[bc],{d}")
        else:
            inputs.append(f'[{name}] "r"({d})')
            ins(f"add %[bc],%[bc],%[{name}]")

    # Peeled first group: step 0 (from zero, or from the C tile), steps 1..3.
    if acc:
        ins("bnez %[first],10f")
        load_set(0, 0)
        for q in range(16):
            ins(f"flw {ACC[q]},{coff(*divmod(q, 4))}(%[ct])")
        step(0, nxt=1)
        ins("j 11f")
        ins("10:")
    ins(f"fmv.w.x {ZERO},zero")
    load_set(0, 0)
    step(0, nxt=1, zero=True)
    if acc:
        ins("11:")
    for r in range(1, 4):
        step(r % 2, nxt=r + 1)
    advance(4, "bs4")
    if loops:
        ins("1:")
        for r in range(4 * unroll):
            step(r % 2, nxt=r + 1)
        advance(4 * unroll, "bsu")
        ins("bne %[ar],%[aend],1b")
    last = 4 * tail - 1
    for r in range(4 * tail):
        step(r % 2, nxt=None if r == last else r + 1, store=r == last)
    body = "\\n\\t".join(out)
    fregs = ", ".join(f'"{r}"' for r in ACC + SETS[0][0] + SETS[0][1] + SETS[1][0] + SETS[1][1])
    instructions = sum(1 for s in out if not s.endswith(":"))
    lines = [
        "// Generated by tests/assumption1/gen_gpu_gemm_asm.py (do not edit): the SIMT software-pipelined GEMM",
        f"// block for kb {kb}, A rows {ast} words, B rows {bst}, columns {cs}, C rows {cst}; {unroll} group(s) of four",
        f"// k steps per loop iteration ({loops} iterations), {'with' if acc else 'without'} the path from the C tile,",
        f"// loads after FMAs {'0, 2, ..., 14' if spread else '0..7'} of a step;",
        f"// {instructions} instructions ({4 * instructions} bytes).",
        "#ifndef GPU_GEMM_TC_H",
        "#define GPU_GEMM_TC_H",
        f"#define SG_KB {kb}",
        f"#define SG_UNROLL {unroll}",
        f"#define SG_LOOPS {loops}",
        f"#define SG_ACC {1 if acc else 0}",
        f"#define SG_BBIAS {bias // 4}",
        f"#define SG_AEND {4 + 4 * unroll * loops}",
        f"#define SG_INSTRUCTIONS {instructions}",
        f"#define SG_EXTRA_INPUTS {', ' + ', '.join(inputs) if inputs else ''}",
        f"#define SG_FREGS {fregs}",
        f'#define SG_ASM "{body}\\n\\t"',
        "#endif",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    kb, ast, bst, cs, cst, unroll, acc = (int(x) for x in sys.argv[1:8])
    sys.stdout.write(block_header(kb, ast, bst, cs, cst, unroll, bool(acc), len(sys.argv) > 8 and sys.argv[8] == "1"))
