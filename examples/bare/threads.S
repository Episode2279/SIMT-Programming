/* threads.S -- the SIMT core in twelve instructions of assembly (no C, no runtime).
 *
 * Every thread stores its id to ids[mhartid]; thread 0 then reports success.
 * Compare with examples/bare/hello.c, which does the same through crt0 and C.
 *
 *     toolchain/simt run examples/bare/threads.S --dump 0x110000 16
 *
 * This file provides main, so crt0 still sets up the stacks and ends the program;
 * to see a program with no runtime at all, read runtime/device/crt0.S itself.
 */
    .text
    .globl main
main:                               /* a0 = thread id (crt0 passes mhartid) */
    la      t0, ids                 /* same address in every thread */
    slli    t1, a0, 2
    add     t0, t0, t1              /* &ids[tid]: neighbouring threads, neighbouring words */
    addi    t2, a0, 100
    sw      t2, 0(t0)               /* 16 threads store "at once": 4 lanes per cycle,   */
                                    /* and the 4 words of a lane group share one line  */
    li      a0, 0                   /* exit code */
    ret

    .bss
    .balign 64
ids:
    .space 4 * SIMT_THREADS
