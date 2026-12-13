# Independent compute and memory streams. All values and final sums are exact.
# The testbench assigns roles by temporal instruction stream, including WB4.
# Doubles live in even/odd register pairs named by the even register; the FP32 values use registers
# outside the live pairs (FLW f20 after the D write of pair 20 is a deliberate WAW on its even word).
    .section .text
    .globl _start
_start:
    csrr    x6, mhartid
    slli    x7, x6, 3
    li      x8, 0x1800
    add     x8, x8, x7
    fld     f12, 0(x8)
    slli    x7, x6, 2
    li      x9, 0x1a00
    add     x9, x9, x7
    flw     f2, 0(x9)
    li      x10, 0x1f00
    add     x10, x10, x7
    lw      x15, 0(x10)
    slli    x7, x6, 6
    li      x2, 0x2000
    add     x2, x2, x7
    li      x11, 1
    fcvt.s.w f3, x11
    fcvt.d.w f14, x11
    fmv.w.x f10, x0
    fcvt.d.w f16, x0
    # RAW and WAW on the loaded destination; WAR from the stores to
    # the following overwrite. FSW->FLD also overlaps older store ACKs.
    flw     f5, 0(x9)
    fadd.s  f5, f5, f3
    fsw     f5, 32(x2)
    fld     f18, 0(x8)
    fadd.s  f5, f5, f3
    fsw     f5, 36(x2)
    fadd.d  f18, f18, f14
    fsd     f18, 40(x2)
    fadd.d  f18, f18, f14
    fsd     f18, 48(x2)
    fence   rw, rw
    flw     f7, 32(x2)
    fsw     f7, 56(x2)
    fdiv.d  f20, f14, f16       # DZ must be visible before the CSR read.
    csrr    x26, fflags
    sw      x26, 60(x2)
    bnez    x15, memory
    li      x12, 64
single_loop:
    .ifdef TEST_HELPER_PRESSURE
    fmv.w.x f25, x11            # Direct FP write with an integer source every iteration.
    .endif
    fmadd.s f10, f2, f3, f10
    addi    x12, x12, -1
    bnez    x12, single_loop
    li      x12, 64
double_loop:
    fmadd.d f16, f12, f14, f16
    addi    x12, x12, -1
    bnez    x12, double_loop
    j       finish
memory:
    li      x12, 64
memory_loop:
    flw     f20, 0(x9)
    fsw     f20, 16(x2)
    fld     f22, 0(x8)
    fsd     f22, 24(x2)
    addi    x12, x12, -1
    bnez    x12, memory_loop
finish:
    fsw     f10, 0(x2)
    fsd     f16, 8(x2)
    ebreak
