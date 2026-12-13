/* hello.c -- the smallest SIMT program.
 *
 * Every hardware thread runs main() with its own thread id.  There is no operating system:
 * the threads exist because the hardware has that many register sets and program counters.
 *
 *     toolchain/simt run examples/bare/hello.c
 */
#include "simt.h"

unsigned squares[SIMT_THREADS];

int main(unsigned tid) {
    squares[tid] = tid * tid;           /* all threads execute this store "at once" */

    if (tid != 0) return 0;             /* worker threads end here (crt0 halts them) */

    simt_barrier();                     /* thread 0 waits until all other threads have halted */
    simt_printf("hello from a SIMT core with %u threads on %u lanes\n", SIMT_THREADS, SIMT_LANES);
    for (unsigned t = 0; t < SIMT_THREADS; ++t) simt_printf("%u ", squares[t]);
    simt_putc('\n');
    return 0;                           /* thread 0's return value is the exit code */
}
