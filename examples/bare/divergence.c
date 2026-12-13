/* divergence.c -- the same code, the same amount of work, three different speeds.
 *
 * Each element takes one of two branches (a short chain of multiply-adds either way).
 * Which branch depends on the sign of the DATA.  On a SIMT machine the threads of a warp
 * share one instruction stream only while they are at the same PC:
 *
 *   pattern "uniform"      all elements positive: every thread takes the same branch
 *   pattern "blocks"       first half negative, second half positive: at any time all
 *                          threads still see the same sign
 *   pattern "alternating"  the sign changes from element to element: half of the threads of
 *                          a warp go one way, half the other, in every iteration
 *
 *     toolchain/simt run examples/bare/divergence.c
 *
 * A branch-free formulation (simt_fmax, simt_clamp, arithmetic selection) avoids the
 * problem when the two sides are cheap; compare relu in oplib/nn.cl.
 */
#include "simt.h"

#define N 2048

/* Not static: a static array that is only written would let the compiler delete work(). */
float input[N], output[N];

static __attribute__((noinline)) void work(unsigned tid) {
    for (unsigned i = tid; i < N; i += SIMT_THREADS) {
        float x = input[i], y;
        if (x < 0.0f) {                       /* branch A: a polynomial in x */
            y = x * 0.5f + 1.0f;
            y = y * x + 2.0f;
            y = y * x + 3.0f;
            y = y * x + 4.0f;
            y = y * x + 5.0f;
            y = y * x + 6.0f;
        } else {                              /* branch B: another one, equally long */
            y = x * 0.25f - 1.0f;
            y = y * x - 2.0f;
            y = y * x - 3.0f;
            y = y * x - 4.0f;
            y = y * x - 5.0f;
            y = y * x - 6.0f;
        }
        output[i] = y;
    }
}

static void fill(unsigned tid, int pattern) {
    for (unsigned i = tid; i < N; i += SIMT_THREADS) {
        float magnitude = 0.001f * (float)(i % 97u) + 0.5f;
        int negative = pattern == 1 ? i < N / 2 : pattern == 2 ? (int)(i & 1u) : 0;
        input[i] = negative ? -magnitude : magnitude;
    }
}

int main(unsigned tid) {
    static const char *const names[3] = {"uniform", "blocks", "alternating"};
    static unsigned cycles[3];
    for (int pattern = 0; pattern < 3; ++pattern) {
        fill(tid, pattern);
        simt_barrier();                       /* everyone starts the measured part together */
        unsigned start = simt_cycles();
        work(tid);
        simt_barrier();
        if (tid == 0) cycles[pattern] = simt_cycles() - start;
    }
    if (tid != 0) return 0;
    for (int pattern = 0; pattern < 3; ++pattern)
        simt_printf("%s: %u cycles for %u elements\n", names[pattern], cycles[pattern], N);
    return 0;
}
