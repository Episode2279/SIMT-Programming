# Unit start priority. In every partition the threads of the last instruction stream execute the
# instructions that start only when the partition's FP32, multiply, conversion and collective units are idle,
# while the other streams keep the FP32 FMA pipeline busy with independent FMAs (with four streams: three
# FMA warps and one waiter warp). WAITER (--defsym) selects what the waiter stream runs: 0 (the default)
# FP64 instructions without an FP source (FCVT.D.W, FCVT.D.WU), a FENCE, a store to the host port (the core's
# TOHOST_ADDR, given by the check with --defsym; it also waits for idle units) and a halt; after a delay that lets the FMA
# streams reach their steady state, 1 a FENCE, 3 a halt (ebreak), 4 an illegal instruction, each class
# alone, so that the waits of one class cannot hide those of another. The testbench assigns the roles (word 0x1f00 + 4t: 1 for
# the waiter stream) and bounds the start latency of each class; all results are exact.
    .ifndef WAITER
    .equ    WAITER, 0
    .endif
    .equ    LOOP, 64            # FMA iterations of an FP32 stream (four FMAs each)
    .equ    REPS, 4             # D instructions of a D stream, each after a short integer delay
    .equ    DELAY, 24
    .section .text
    .globl _start
_start:
    csrr    x6, mhartid
    slli    x7, x6, 7
    li      x2, 0x2000
    add     x2, x2, x7          # output area 0x2000 + 128t
    slli    x7, x6, 2
    li      x10, 0x1f00
    add     x10, x10, x7
    lw      x15, 0(x10)
    bnez    x15, dstream
    li      x11, 1
    fcvt.s.w f1, x11
    fmv.w.x f10, x0
    fmv.w.x f11, x0
    fmv.w.x f12, x0
    fmv.w.x f13, x0
    li      x12, LOOP
fma_loop:
    fmadd.s f10, f1, f1, f10
    fmadd.s f11, f1, f1, f11
    fmadd.s f12, f1, f1, f12
    fmadd.s f13, f1, f1, f13
    addi    x12, x12, -1
    bnez    x12, fma_loop
    fadd.s  f10, f10, f11
    fadd.s  f12, f12, f13
    fadd.s  f10, f10, f12
    fsw     f10, 0(x2)          # 4 * LOOP
    ebreak
dstream:
    .if WAITER == 0
    addi    x11, x6, 3          # t + 3
    li      x13, REPS
    mv      x14, x2
d_loop:
    li      x12, DELAY
delay:
    addi    x12, x12, -1
    bnez    x12, delay
    fcvt.d.w f4, x11
    fsd     f4, 8(x14)          # t + 3 + i
    fcvt.d.wu f6, x11
    fsd     f6, 40(x14)         # t + 3 + i
    addi    x11, x11, 1
    addi    x14, x14, 8
    addi    x13, x13, -1
    bnez    x13, d_loop
    fence   rw, rw              # FENCE: waits for the partition's units
    li      x13, 0x600d
    sw      x13, 72(x2)
    li      x14, TOHOST_ADDR
    sw      x13, 0(x14)         # the host port: issued when the partition is quiescent
    .else
    li      x12, 4 * DELAY
steady:
    addi    x12, x12, -1
    bnez    x12, steady
    .if WAITER == 1
    fence   rw, rw
    li      x13, 0x600d
    sw      x13, 72(x2)
    .elseif WAITER == 4
    .word   0                   # an illegal instruction: drains and halts the lanes
    .endif
    .endif
    ebreak
