#include "benchmark_runtime.h"
.section .init
.option nopic
.option norvc
.globl __bench_startup_threads, __bench_startup_stack_bytes, __bench_startup_guard_bytes
.set __bench_startup_threads, BENCH_THREADS
.set __bench_startup_stack_bytes, BENCH_STACK_BYTES
.set __bench_startup_guard_bytes, BENCH_GUARD_BYTES
.globl _start
_start:
    csrr a0, mhartid
    li t0, BENCH_THREADS
    bgeu a0, t0, .Lhalt
    la sp, __bench_stack_top
    li t0, BENCH_STACK_BYTES
    mv t1, a0
    beqz t1, .Lfill
.Loffset:
    sub sp, sp, t0
    addi t1, t1, -1
    bnez t1, .Loffset
.Lfill:
    # Initialize this hart's whole stack before any call. The bottom guard is
    # reserved; remaining canaries also support post-run high-water inspection.
    sub t0, sp, t0
    li t1, BENCH_GUARD_PATTERN
.Lfill_word:
    sw t1, 0(t0)
    addi t0, t0, 4
    bltu t0, sp, .Lfill_word
    call bench_bootstrap
    csrr a0, mhartid
    call main
    mv a1, a0
    csrr a0, mhartid
    call bench_finish
    csrr t1, mhartid
    bnez t1, .Lhalt
    la t0, tohost
    sw a0, 0(t0)
.Lhalt:
    ebreak
    j .Lhalt
