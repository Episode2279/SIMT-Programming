.section .init
.option nopic
.globl _start
_start:
    # A single logical execution context for ABI bring-up, not parallel mapping.
    csrr a0, mhartid
    bnez a0, 3f
    la sp, __stack_top
    la t0, __stack_bottom
    li t1, 0xa5a5a5a5
1:  sw t1, 0(t0)
    addi t0, t0, 4
    bltu t0, sp, 1b
    call main
    la t0, tohost
    sw a0, 0(t0)
3:  ebreak
    j 3b
