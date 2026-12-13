/* reduce.c -- three ways to add up an array with many threads.
 *
 *   1. per-thread partial sums in memory, thread 0 adds them after a barrier
 *   2. the hardware collective: one instruction sums a value over all live threads
 *   3. (for reference) thread 0 alone
 *
 *     toolchain/simt run examples/bare/reduce.c
 */
#include "simt.h"

#define N 4096

static float data[N];
static float partial[SIMT_THREADS];
static float result_memory, result_collective, result_serial;

int main(unsigned tid) {
    for (unsigned i = tid; i < N; i += SIMT_THREADS) data[i] = (float)(i & 15u) * 0.25f;   /* exact in float */
    simt_barrier();

    /* 1: partial sums, combined by thread 0. */
    unsigned t0 = simt_cycles();
    float sum = 0.0f;
    for (unsigned i = tid; i < N; i += SIMT_THREADS) sum += data[i];
    partial[tid] = sum;
    simt_barrier();                               /* every partial[] is in memory now */
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned t = 0; t < SIMT_THREADS; ++t) total += partial[t];
        result_memory = total;
    }
    simt_barrier();
    unsigned t1 = simt_cycles();

    /* 2: the same partial sums, combined by the hardware adder tree. */
    sum = 0.0f;
    for (unsigned i = tid; i < N; i += SIMT_THREADS) sum += data[i];
    float total = simt_reduce_add(sum);           /* every thread receives the grand total */
    if (tid == 0) result_collective = total;
    simt_barrier();
    unsigned t2 = simt_cycles();

    if (tid != 0) return 0;

    /* 3: one thread (the others have halted). */
    unsigned t3 = simt_cycles();
    sum = 0.0f;
    for (unsigned i = 0; i < N; ++i) sum += data[i];
    result_serial = sum;
    unsigned t4 = simt_cycles();

    simt_puts("sum via memory     = "); simt_put_float(result_memory);
    simt_printf("  (%u cycles)\n", t1 - t0);
    simt_puts("sum via collective = "); simt_put_float(result_collective);
    simt_printf("  (%u cycles)\n", t2 - t1);
    simt_puts("sum on one thread  = "); simt_put_float(result_serial);
    simt_printf("  (%u cycles)\n", t4 - t3);
    return !(result_memory == result_serial && result_collective == result_serial);
}
