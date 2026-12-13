// Desynchronized SPMD kernels for the D-side organization experiments (E1): kernels in which the
// threads' memory accesses are NOT in lockstep, so that the stitching of same-cycle accesses onto a
// wide port finds little to stitch. WORKLOAD selects the kernel (20-23, as scaling.c 0-6 and
// batch1_kernels.c 10-16); data.h comes from tools/lib/kernel_images.compile_desync. Same harness as
// scaling.c: per-thread measurement markers around kernel(), then hart 0 compares every output word
// with the independent host oracle (expected[]).
//
// SPMD only (GPU, Carillon, MIMD): plain C, one thread per hardware thread (tid, TEST_THREADS
// threads); there is no RVV version. The threads never share data, so no barrier is needed. Every
// input is a small dyadic value for which every sum and product is exact in FP32 in any order, so
// the oracles are bit exact and independent of the partition (see kernel_images.py).
//
//  20 DSAXPY   output[i] = alpha*a[i] + b[i] over the thread's contiguous block [part[tid], part[tid+1]).
//              The blocks are unequal (weights N + tid, kernel_images.desync_partition) or, for the
//              `e` cases, equal: contiguous blocks put the threads on different lines at the same
//              cycle; unequal blocks also move them out of phase (threads finish at different times).
//  21 DSGATHER output[i] = c[i] + a[off[i]]*b[i] (off: byte offsets, a fixed permutation) over the
//              same contiguous blocks: the gather of scaling.c with a blocked, imbalanced partition.
//  22 DSSPMV   CSR y = A x with rows tid, tid+N, ... and irregular row lengths (1..15 nonzeros, mean 8):
//              y[r] = sum_k val[k]*x[col[k]] (col: byte offsets) with k ascending. Equal numbers of
//              rows per thread, but the inner-loop counts differ row by row, so the threads drift.
//  23 DSCHASE  Pointer chasing: thread tid follows its own chain of len[tid] nodes from head[tid]
//              (next[]: byte offsets of the next node; a fixed random permutation of the nodes cut
//              into N chains of unequal lengths) and sums val[node]. Each step's loads depend on the
//              previous step (one chain per thread), so a core keeps at most T chains in flight.
#include <stddef.h>
#include <stdint.h>
#include "data.h"
#ifdef BASELINE_RVV
#error "The desynchronized kernels are SPMD kernels (GPU, Carillon, MIMD); there is no RVV version"
#endif
#include "gpu_simt.h"
#include "kernel_warmup.h"
#include "spmd_irregular_loops.h"
// One slot per thread; 32 unless more threads run (GPU N64).
#if defined(TEST_THREADS) && TEST_THREADS > 32
#define MARKER_SLOTS TEST_THREADS
#else
#define MARKER_SLOTS 32
#endif
static volatile uint32_t done[MARKER_SLOTS];
// Memory-visible measurement markers; counted overhead, not zero-cost probes.
volatile uint32_t measurement_start[MARKER_SLOTS];
volatile uint32_t measurement_end[MARKER_SLOTS];
KERNEL_PASS_TABLE(MARKER_SLOTS);

__attribute__((noinline)) static void kernel(unsigned tid KERNEL_PARAMS) {
#if WORKLOAD == 20
    const float s = kconst[0];
    const unsigned hi = part[tid + 1];
    for (unsigned i = part[tid]; i < hi; i++)
        output[i] = gpu_fma(b[i], s, a[i]);
#elif WORKLOAD == 21
    // The gather loop of spmd_irregular_loops.h on the thread's block.
    const unsigned hi = part[tid + 1];
    GATHER_LOOP(part[tid], hi, 1, a, off, b, c, output);
#elif WORKLOAD == 22
    // The CSR rows of spmd_irregular_loops.h, which the scratchpad kernel spmv{n}tc runs on its chunks.
    CSR_ROWS(tid, MATRIX_N, TEST_THREADS, rowptr, col, val, x, output);
#elif WORKLOAD == 23
    unsigned node = head[tid];
    const unsigned steps = len[tid];
    float acc = 0.0f;
    for (unsigned k = 0; k < steps; k++) {
        acc = acc + *(const float *)((const char *)val + node);
        node = *(const uint32_t *)((const char *)next + node);
    }
    output[tid] = acc;
#else
#error "WORKLOAD must be 20 (DSAXPY), 21 (DSGATHER), 22 (DSSPMV) or 23 (DSCHASE)"
#endif
}

int main(void) {
    unsigned tid = gpu_thread_id();   // mhartid (gpu_simt.h); a host model may substitute its own
    // One pass, or the warm-up pass on the dummy data set and the measured pass (kernel_warmup.h).
    KERNEL_PASSES {
        KERNEL_PASS_BEGIN();
        KERNEL_START[tid]=1;
        __asm__ volatile("" ::: "memory");
        kernel(tid KERNEL_ARGS);
        __asm__ volatile("" ::: "memory");
        KERNEL_END[tid]=1;
    }
    KERNEL_WINDOW_END();
    done[tid]=1;
    if(tid!=0) return 0;
    for(unsigned t=1; t<TEST_THREADS; t++) while(!done[t]) {}
    __asm__ volatile("" ::: "memory");
    for(unsigned i=0; i<OUTPUTS; i++) {
        union {float f; uint32_t u;} v;
        v.f=output[i];
        if(v.u!=expected[i]) return (int)(0x40000000U|(i+1));
    }
    return 1;
}
