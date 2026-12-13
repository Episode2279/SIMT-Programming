# GPU FP64 directed program "mix" (tests/rtl/gpu_fp64_core_tb.sv +PROGRAM=mix).
# Every thread interleaves D instructions with FP32 arithmetic, FLW/LW loads and integer work in a
# loop, so that the fair front-end modes (RF_COLLECT_OVERLAP, HEAD_INT_PRIORITY, WARP_SLICES,
# LOADS_PER_SLICE) and the memory admission unit act beside D instructions of other warps; then a divergent
# section runs D instructions with partial masks, and a role section in which role-0 threads run long
# D DIV/SQRT while role-1 threads (other warp pairs, i.e. other beat-pair streams) run an integer and
# load loop, so that HEAD_INT_PRIORITY and loads act while the D engine is busy; last, even warps run a
# collected FP32 FMA chain while odd warps run a load loop, so that dual loads have FP32 replays to
# go beside (no load goes beside a replayed D instruction). Exact small integers.
# Register pairs: every double is in an even/odd pair {f[r+1], f[r]} named by its even register r; the
# FP32 values use odd registers that are not the odd word of a live double.
# Inputs (written by the TB): A[t] = (double)(t+1) at 0x1800+8t, B[t] = (float)(2t+1) at 0x1a00+4t,
# role[t] = (warp/2)%2 at 0x1f00+4t, role2[t] = warp%2 at 0x1f80+4t.
# Outputs: 128 bytes per thread at 0x2000+128t (layout checked by the TB).
.option norvc
.text
    csrr    x6, mhartid
    slli    x7, x6, 3
    li      x1, 0x1800
    add     x1, x1, x7          # &A[t]
    slli    x8, x6, 2
    li      x9, 0x1a00
    add     x9, x9, x8          # &B[t]
    slli    x10, x6, 7
    li      x2, 0x2000
    add     x2, x2, x10         # output
    li      x12, 4
    li      x15, 0
    fcvt.d.w f10, x0            # D accumulator 0.0
    fmv.w.x f21, x0             # FP32 accumulator 0.0
loop:
    fld     f4, 0(x1)           # D load (two word transactions, one pair write)
    flw     f3, 0(x9)           # FP32 load (FP load write channel)
    fmadd.d f10, f4, f4, f10    # collected D instruction
    fmadd.s f21, f3, f3, f21    # plain FP32 arithmetic (overlap candidate)
    lw      x13, 0(x9)          # integer load (dual-load candidate)
    addi    x14, x13, 1         # integer work (raw-priority candidate)
    fcvt.d.s f6, f3             # D reading the FLW word
    fadd.d  f8, f6, f4          # 3t+2
    fcvt.s.d f23, f8            # FP32 result of a D instruction (one word)
    fadd.s  f25, f23, f3        # FP32 on a D-produced value: 5t+3
    fdiv.d  f12, f10, f4        # i*(t+1)
    add     x15, x15, x14
    addi    x12, x12, -1
    bnez    x12, loop
    fsqrt.d f14, f10            # 2(t+1)
    andi    x20, x6, 1
    beqz    x20, even
    fmul.d  f16, f4, f6         # odd threads: (t+1)(2t+1)
    fsub.s  f27, f25, f3        # 3t+2
    j       join
even:
    fsgnjn.d f16, f4, f4        # even threads: -(t+1)
    fmul.s  f27, f3, f3         # (2t+1)^2
join:
    feq.d   x16, f8, f8         # 1
    fcvt.w.d x17, f8            # 3t+2
    fclass.d x18, f16           # odd 0x40, even 0x02
    fsd     f10, 0(x2)
    fsw     f21, 8(x2)
    fsd     f8, 16(x2)
    fsw     f25, 24(x2)
    fsw     f3, 32(x2)
    fsd     f12, 40(x2)
    fsd     f14, 48(x2)
    fsd     f16, 56(x2)
    fsw     f27, 64(x2)
    sw      x15, 72(x2)
    sw      x16, 76(x2)
    sw      x17, 80(x2)
    sw      x18, 84(x2)
    fsw     f23, 88(x2)
    li      x27, 0x1f00
    add     x27, x27, x8
    lw      x21, 0(x27)         # role
    li      x23, 0
    fcvt.d.w f18, x0
    fcvt.d.w f20, x0
    beqz    x21, dside
    li      x22, 32
iloop:
    lw      x24, 0(x9)          # load beside D replays of the other role
    addi    x23, x23, 3
    addi    x22, x22, -1
    bnez    x22, iloop
    j       rjoin
dside:
    fdiv.d  f18, f10, f4        # 4(t+1)
    fdiv.d  f18, f18, f4        # 4
    fsqrt.d f20, f10            # 2(t+1)
rjoin:
    sw      x23, 96(x2)         # role 1: 96, role 0: 0
    fsd     f18, 104(x2)
    fsd     f20, 112(x2)
    li      x27, 0x1f80
    add     x27, x27, x8
    lw      x21, 0(x27)         # role2
    li      x23, 0
    li      x22, 16
    fmv.w.x f29, x0
    beqz    x21, sside
lloop:
    lw      x24, 0(x9)          # odd warps: loads (dual candidates)
    add     x23, x23, x24
    addi    x22, x22, -1
    bnez    x22, lloop
    j       sjoin
sside:
    fmadd.s f29, f3, f3, f29    # even warps: collected FP32 arithmetic
    addi    x22, x22, -1
    bnez    x22, sside
sjoin:
    sw      x23, 120(x2)        # role2 1: 16*bits(B), role2 0: 0
    fsw     f29, 124(x2)        # role2 0: 16(2t+1)^2, role2 1: 0
    ebreak
