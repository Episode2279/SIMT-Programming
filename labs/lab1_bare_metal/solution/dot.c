/* lab1, reference solution (variant B; variant A is in the comment below).
 *
 *     toolchain/simt run labs/lab1_bare_metal/solution/dot.c
 *     toolchain/simt run labs/lab1_bare_metal/solution/dot.c -DVARIANT_A
 */
#include "simt.h"

#define N 4096

float x[N], y[N];
float partial[SIMT_THREADS];

int main(unsigned tid) {
    for (unsigned i = tid; i < N; i += SIMT_THREADS) {
        x[i] = (float)(i & 7u);
        y[i] = (float)((i >> 3) & 3u);
    }
    simt_barrier();
    simt_roi_begin();

    float sum = 0.0f;
    for (unsigned i = tid; i < N; i += SIMT_THREADS) sum = simt_fma(x[i], y[i], sum);

#ifdef VARIANT_A
    /* Through memory: every thread publishes its partial sum, a barrier makes them visible,
     * thread 0 adds them.  The other threads do not need the total. */
    partial[tid] = sum;
    simt_barrier();
    float total = 0.0f;
    if (tid == 0)
        for (unsigned t = 0; t < SIMT_THREADS; ++t) total += partial[t];
#else
    /* The hardware collective: synchronises all live threads and sums their values in an
     * adder tree; every thread receives the result. */
    float total = simt_reduce_add(sum);
#endif
    if (tid == 0) simt_roi_end();        /* one thread closes the region, after the parallel part */

    if (tid != 0) return 0;

    float expected = 0.0f;
    for (unsigned i = 0; i < N; ++i) expected += x[i] * y[i];
    simt_puts("dot = ");
    simt_put_float(total);
    simt_puts(", expected ");
    simt_put_float(expected);
    simt_putc('\n');
    return total != expected;
}
