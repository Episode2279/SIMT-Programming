/* crt0.S -- the first instructions every hardware thread executes after reset.
 *
 * All threads start at PC 0 at the same time; the only thing that tells them apart is
 * mhartid.  (Adapted from upstream reference/workloads/runtime/startup.s.)
 *
 *   1. give each thread its own stack:  sp = __stack_top - mhartid * STACK_BYTES
 *   2. call __simt_start(mhartid)      -- bare-metal: your main(); OpenCL: the kernel launcher
 *   3. threads != 0 halt.  Thread 0 waits at a barrier until every other thread has halted,
 *      then reports its return value to the host by a store to `tohost`, which ends the run.
 */
    .section .init, "ax"
    .option nopic
    .globl _start
_start:
    csrr  a0, mhartid
    la    sp, __stack_top
    slli  t0, a0, SIMT_STACK_SHIFT
    sub   sp, sp, t0
    call  __simt_start
    csrr  t0, mhartid
    bnez  t0, 1f
    .insn r 0x0b, 0, 0, x0, x0, x0      /* barrier: all other threads are done (halted) */
    la    t1, __simt_mark
    li    t2, 2
    sw    t2, 0(t1)                     /* close the region of interest, if one is open */
    slli  a0, a0, 1
    ori   a0, a0, 1                     /* tohost = (exit code << 1) | 1 */
    la    t1, tohost
    sw    a0, 0(t1)
1:  ebreak                              /* halt this thread */
    j     1b
