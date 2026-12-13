.section .data
.align 4
.globl __boot_done
__boot_done:
    .word 0

.section .init
.option nopic
.globl _start
_start:
    /*
     * Pure Carillon startup:
     * - every hardware thread stays active
     * - each thread gets a private stack window in shared DMEM
     * - thread 0 clears .bss once, then releases the rest of the threads
     */
    csrr  a0, mhartid
    la    sp, __stack_top
    slli  t0, a0, 12
    sub   sp, sp, t0

    bnez  a0, 2f

    la    t0, __bss_start
    la    t1, __bss_end
1:
    bgeu  t0, t1, 3f
    sw    zero, 0(t0)
    addi  t0, t0, 4
    j     1b

3:
    la    t0, __boot_done
    li    t1, 1
    sw    t1, 0(t0)
    j     4f

2:
    la    t0, __boot_done
5:
    lw    t1, 0(t0)
    beqz  t1, 5b

4:
    call  main

    csrr  t2, mhartid
    bnez  t2, 6f
    la    t0, tohost
    sw    a0, 0(t0)
6:
    j     6b
