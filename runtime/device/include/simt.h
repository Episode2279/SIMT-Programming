/* simt.h -- what a program running ON the SIMT core can use (bare-metal C level).
 *
 * The core is a RISC-V machine: RV32I + Zmmul (multiply, no divide) + F (single-precision
 * float), with many hardware threads that all start at the same PC and differ only in
 * `mhartid`.  Threads that sit at the same PC are executed together, four lanes per cycle
 * (SIMT: single instruction, multiple threads).
 *
 * This header replaces the upstream reference/tests/dlpbench/gpu_simt.h: the instruction
 * encodings are the same, the names are new, and a few teaching helpers are added.
 *
 * The build passes: SIMT_THREADS, SIMT_LANES, SIMT_THREADS_PER_WARP.
 */
#ifndef SIMT_H
#define SIMT_H

#define SIMT_INLINE static inline __attribute__((always_inline))

/* ---- who am I ------------------------------------------------------------------------- */

/* The global thread id, 0 .. SIMT_THREADS-1: one CSR read, no memory access. */
SIMT_INLINE unsigned simt_thread_id(void) {
    unsigned id;
    __asm__ volatile("csrr %0, mhartid" : "=r"(id));
    return id;
}

/* ---- floating point: instructions the hardware has -------------------------------------- */

/* acc + a*b in ONE instruction (fmadd.s) with one rounding: the workhorse of GEMM. */
SIMT_INLINE float simt_fma(float a, float b, float acc) {
    __asm__ volatile("fmadd.s %0, %1, %2, %0" : "+f"(acc) : "f"(a), "f"(b));
    return acc;
}

/* e^x by the hardware exp unit (a 6-stage pipeline per lane; OP-FP funct7 0x7a). */
SIMT_INLINE float simt_exp(float x) {
    float y;
    __asm__ volatile(".insn r 0x53, 0, 0x7a, %0, %1, f0" : "=f"(y) : "f"(x));
    return y;
}

SIMT_INLINE float simt_sqrt(float x) { return __builtin_sqrtf(x); }   /* fsqrt.s */
SIMT_INLINE float simt_fabs(float x) { return __builtin_fabsf(x); }   /* fsgnjx.s */

/* fmax.s / fmin.s: no branch, so the threads of a warp stay together (compare lab1). */
SIMT_INLINE float simt_fmax(float a, float b) {
    float r;
    __asm__ volatile("fmax.s %0, %1, %2" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
SIMT_INLINE float simt_fmin(float a, float b) {
    float r;
    __asm__ volatile("fmin.s %0, %1, %2" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

/* ---- collectives: instructions that involve ALL live threads ----------------------------- */

/* Wait here until every live (not halted) thread has arrived (custom-0 opcode 0x0b).
 * Older loads and stores are finished when it returns, so memory written before the
 * barrier by any thread is visible after it. */
SIMT_INLINE void simt_barrier(void) {
    __asm__ volatile(".insn r 0x0b, 0, 0, x0, x0, x0" ::: "memory");
}

/* Every live thread contributes one value; every thread gets the sum of all of them
 * (a hardware adder tree; OP-FP funct7 0x7b).  All live threads must call it together. */
SIMT_INLINE float simt_reduce_add(float value) {
    float sum;
    __asm__ volatile(".insn r 0x53, 0, 0x7b, %0, %1, f0" : "=f"(sum) : "f"(value) : "memory");
    return sum;
}

/* As simt_reduce_add, with the maximum (OP-FP funct7 0x7c). */
SIMT_INLINE float simt_reduce_max(float value) {
    float max;
    __asm__ volatile(".insn r 0x53, 0, 0x7c, %0, %1, f0" : "=f"(max) : "f"(value) : "memory");
    return max;
}

/* Local no-op on this core; kept so that portable code can say where it needs ordering. */
SIMT_INLINE void simt_fence(void) { __asm__ volatile("fence rw,rw" ::: "memory"); }

/* ---- user hardware operators (rtl/ops/SimtUserOps.sv, docs: labs/lab5) -------------------- */

/* Four operator slots on the custom-2 opcode (0x5b), R4 format: rd = op<slot>(rs1, rs2, rs3).
 * `slot` must be a constant 0..3.  What a slot computes is whatever the RTL in rtl/ops says. */
#define simt_user_op(slot, a, b, c) __extension__({                                         \
    float __r, __a = (a), __b = (b), __c = (c);                                              \
    __asm__ volatile(".insn r4 0x5b, 0, " #slot ", %0, %1, %2, %3"                           \
                     : "=f"(__r) : "f"(__a), "f"(__b), "f"(__c));                            \
    __r; })

/* ---- the host: memory-mapped words served by the simulator ---------------------------------- */

extern volatile unsigned __simt_uart, __simt_mark, __simt_cycle;

/* Region of interest for the statistics: simt_roi_begin() ... simt_roi_end().
 * Call them from ONE thread (or from all threads at the same point). */
SIMT_INLINE void simt_roi_begin(void) { __simt_mark = 1; }
SIMT_INLINE void simt_roi_end(void) { __simt_mark = 2; }

/* The cycle counter of the simulator (a load: it arrives after the memory latency). */
SIMT_INLINE unsigned simt_cycles(void) { return __simt_cycle; }

/* Console.  Print from one thread: threads that store to the UART in the same cycle are
 * merged into one memory transaction, and only one character survives. */
SIMT_INLINE void simt_putc(int c) { __simt_uart = (unsigned)c; }
void simt_puts(const char *text);
void simt_put_uint(unsigned value);
void simt_put_int(int value);
void simt_put_hex(unsigned value);
void simt_put_float(float value);                 /* fixed notation, 4 decimals */
void simt_printf(const char *format, ...);       /* %d %u %x %c %s %% (no %f: use simt_put_float) */

/* ---- libc subset that the compiler may call ---------------------------------------------- */
void *memcpy(void *dst, const void *src, __SIZE_TYPE__ n);
void *memset(void *dst, int value, __SIZE_TYPE__ n);
void *memmove(void *dst, const void *src, __SIZE_TYPE__ n);

#include "simt_ops.h"

#endif
