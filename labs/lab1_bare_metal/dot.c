/* lab1: the dot product of two vectors on all hardware threads.
 *
 *     toolchain/simt run labs/lab1_bare_metal/dot.c
 *
 * Fill in the three TODOs.  The program checks its own result (exit code 0 = correct).
 */
#include "simt.h"

#define N 4096

float x[N], y[N];
float partial[SIMT_THREADS];

int main(unsigned tid) {
    /* Each thread initialises the elements it owns: tid, tid + T, tid + 2T, ...
     * (all values are small integers, so every sum below is exact in float). */
    for (unsigned i = tid; i < N; i += SIMT_THREADS) {
        x[i] = (float)(i & 7u);
        y[i] = (float)((i >> 3) & 3u);
    }
    simt_barrier();
    simt_roi_begin();                    /* statistics count from here */

    /* TODO 1: this thread's partial sum over ITS elements (same ownership as above).
     *         Use simt_fma(a, b, acc) = a * b + acc so that each step is one instruction. */
    float sum = 0.0f;

    /* TODO 2: combine the partial sums of all threads into `total`.
     *         Variant A: store sum to partial[tid]; simt_barrier(); thread 0 adds up partial[].
     *         Variant B: one line with simt_reduce_add().
     *         Do A first, then B, and compare roi_cycles. */
    float total = sum;

    if (tid != 0) return 0;

    /* The expected value, computed by thread 0 alone (the other threads have halted). */
    float expected = 0.0f;
    for (unsigned i = 0; i < N; ++i) expected += x[i] * y[i];
    simt_puts("dot = ");
    simt_put_float(total);
    simt_puts(", expected ");
    simt_put_float(expected);
    simt_putc('\n');
    /* TODO 3: the statistics above include the check loop of thread 0.  Where must
     *         simt_roi_end() go so that roi_cycles is the parallel part only? */
    return total != expected;
}
