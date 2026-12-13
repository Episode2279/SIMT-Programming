.section .init
.option nopic
.globl _start
_start:
    csrr a0, mhartid
    la sp, __stack_top
    # 32 threads x 512 B stays above the <= 21 KiB data image. The old 2 KiB
    # stride would collide with data at W8. All comparison configurations use
    # this same startup; stack bounds are checked in the runner.
    slli t0, a0, 9
    sub sp, sp, t0
    call main
    csrr t2, mhartid
    bnez t2, 1f
    la t0, tohost
    sw a0, 0(t0)
1:  ebreak
    j 1b
