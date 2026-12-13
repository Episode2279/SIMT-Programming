// Batch-1 FP32 kernels (CF'26 kernel table): GEMV, GEMVT, lower-triangular solve (TRSV), random-forest
// inference, one k-means iteration, GELU and layer normalization. WORKLOAD selects the kernel; data.h comes
// from tools/lib/kernel_images.compile_batch1. Same harness as scaling.c: per-thread measurement markers around
// kernel(), then hart 0 compares every output word with the independent host oracle (expected[]).
//
// Two code paths, one algorithm per kernel:
//  - RVV (BASELINE_RVV): one scalar thread with vector intrinsics; TEST_LMUL is the kernel's LMUL.
//  - SPMD (GPU, Carillon and MIMD): plain C, one thread per hardware thread (tid,
//    TEST_THREADS threads), tid-strided loops, and the project's shared custom instructions through the
//    gpu_simt.h helpers. Threads exchange data only through the hardware sum-reduction collective
//    (gpu_reduce_add_hw: every live thread takes part and receives the sum); no kernel shares data through
//    memory between threads, so no memory barrier is needed. A value computed by one thread is broadcast
//    by reducing it with zeros from all other threads (0 + v = v exactly).
// Every input is chosen so that sums and products are exact in FP32 in any order (see kernel_images.py);
// division, square root and EXP are the only rounded or approximated steps.
#include <stddef.h>
#include <stdint.h>
#include "data.h"
#ifdef BASELINE_RVV
#include <riscv_vector.h>
#define CAT_I(a,b) a##b
#define CAT(a,b) CAT_I(a,b)
#define STR_I(x) #x
#define STR(x) STR_I(x)
#if TEST_LMUL == 1
#define MB 32
#elif TEST_LMUL == 2
#define MB 16
#elif TEST_LMUL == 4
#define MB 8
#elif TEST_LMUL == 8
#define MB 4
#else
#error "TEST_LMUL must be 1, 2, 4 or 8"
#endif
// Element type helpers at the kernel's LMUL: VF/VU vector types, VB the matching mask type.
#define VF CAT(CAT(vfloat32m, TEST_LMUL), _t)
#define VU CAT(CAT(vuint32m, TEST_LMUL), _t)
#define VB CAT(CAT(vbool, MB), _t)
#define FOP(op) CAT(CAT(__riscv_, op), CAT(_f32m, TEST_LMUL))
#define UOP(op) CAT(CAT(__riscv_, op), CAT(_u32m, TEST_LMUL))
#define CMP(op) CAT(FOP(op), CAT(_b, MB))
#define UCMP(op) CAT(UOP(op), CAT(_b, MB))
#define VSETVL CAT(__riscv_vsetvl_e32m, TEST_LMUL)
#define VLMAX CAT(__riscv_vsetvlmax_e32m, TEST_LMUL)
#define REDSUM(v, z, vl) __riscv_vfmv_f_s_f32m1_f32(CAT(FOP(vfredusum_vs), _f32m1)((v), (z), (vl)))
#else
#include "gpu_simt.h"
#endif
#include "kernel_warmup.h"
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

// Scalar FP32 square root (fsqrt.s); -fno-builtin leaves sqrtf a library call.
static inline __attribute__((always_inline)) float fsqrt32(float x) {
    float y;
    __asm__ volatile ("fsqrt.s %0, %1" : "=f"(y) : "f"(x));
    return y;
}

#ifndef BASELINE_RVV
// fmin.s (minimumNumber) and flt.s for the branch-free k-means variant. The compare is in inline assembly
// so that the compiler cannot turn the 0/1 result back into a branch.
static inline __attribute__((always_inline)) float fmin32(float a, float b) {
    float y;
    __asm__ volatile ("fmin.s %0, %1, %2" : "=f"(y) : "f"(a), "f"(b));
    return y;
}
static inline __attribute__((always_inline)) unsigned flt32(float a, float b) {
    unsigned y;
    __asm__ volatile ("flt.s %0, %1, %2" : "=r"(y) : "f"(a), "f"(b));
    return y;
}
#endif

#ifdef BASELINE_RVV
#if WORKLOAD == 15
// One GELU strip in fixed registers (the custom EXP has no intrinsic): v8 = x, v16 = c*x, v24 = EXP, 1 + EXP,
// then x/(1 + EXP). v8, v16 and v24 are aligned groups for every LMUL; the clobbers cover LMUL 8.
static inline __attribute__((always_inline)) void gelu_strip(float *dst, const float *src, float c,
                                                            float one, size_t vl) {
    __asm__ volatile (
        "vsetvli zero, %[vl], e32, m" STR(TEST_LMUL) ", ta, ma\n"
        "vle32.v v8, (%[src])\n"
        "vfmul.vf v16, v8, %[c]\n"
#if RVV_STANDARD_OPCODE_MAP
        ".word 0xf3001c0b\n" // vfexp.approx.v v24, v16 (research EXP in custom-0; strict V keeps OP-V)
#else
        ".word 0xf3001c57\n" // historical OP-V encoding of vfexp.approx.v v24, v16
#endif
        "vfadd.vf v24, v24, %[one]\n"
        "vfdiv.vv v24, v8, v24\n"
        "vse32.v v24, (%[dst])\n"
        : : [vl] "r"(vl), [src] "r"(src), [dst] "r"(dst), [c] "f"(c), [one] "f"(one)
        : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}
#endif
#if WORKLOAD == 14
// Squared distance of VL points (coordinates x0..x3) to centroid c: (x0-c0)^2, then (xd-cd)^2 added with
// FMAs, the same operation sequence as the SPMD path.
static inline __attribute__((always_inline)) VF km_dist(VF x0, VF x1, VF x2, VF x3, const float *c, size_t vl) {
    VF d = FOP(vfsub_vf)(x0, c[0], vl);
    d = FOP(vfmul_vv)(d, d, vl);
    VF t = FOP(vfsub_vf)(x1, c[1], vl);
    d = FOP(vfmacc_vv)(d, t, t, vl);
    t = FOP(vfsub_vf)(x2, c[2], vl);
    d = FOP(vfmacc_vv)(d, t, t, vl);
    t = FOP(vfsub_vf)(x3, c[3], vl);
    return FOP(vfmacc_vv)(d, t, t, vl);
}
#endif
#else
#if WORKLOAD == 14
static inline __attribute__((always_inline)) float km_dist(float x0, float x1, float x2, float x3, const float *c) {
    float d = x0 - c[0];
    d = d * d;
    float t = x1 - c[1];
    d = gpu_fma(d, t, t);
    t = x2 - c[2];
    d = gpu_fma(d, t, t);
    t = x3 - c[3];
    return gpu_fma(d, t, t);
}
#endif
#endif

__attribute__((noinline)) static void kernel(unsigned tid KERNEL_PARAMS) {
#ifdef BASELINE_RVV
    (void)tid;
    const vfloat32m1_t z1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const size_t vlmax = VLMAX();
    (void)z1;
#if WORKLOAD == 10 && defined(GEMV_ROW_PER_ELEMENT)
    // GEMV variant without reductions: a vector of VLMAX rows (one row per element, the GPU's mapping);
    // for every column j, a strided load (stride one row) of A[i0..i0+VLMAX-1][j] times x[j].
    for (unsigned i0 = 0; i0 < MATRIX_N; i0 += vlmax) {
        const float *ap = a + i0 * MATRIX_N;
        VF acc = FOP(vfmv_v_f)(0.0f, vlmax);
        for (unsigned j = 0; j < MATRIX_N; j++, ap++)
            acc = FOP(vfmacc_vf)(acc, x[j], FOP(vlse32_v)(ap, 4 * MATRIX_N, vlmax), vlmax);
        FOP(vse32_v)(output + i0, acc, vlmax);
    }
#elif WORKLOAD == 10
    // GEMV y = A x (A row-major): one row at a time, element-wise products of a row strip and the x strip
    // accumulated in a vector, then one unordered reduction per row. MATRIX_N is a multiple of VLMAX.
    for (unsigned i = 0; i < MATRIX_N; i++) {
        const float *ar = a + i * MATRIX_N;
        VF acc = FOP(vfmv_v_f)(0.0f, vlmax);
        for (unsigned j = 0; j < MATRIX_N; j += vlmax)
            acc = FOP(vfmacc_vv)(acc, FOP(vle32_v)(ar + j, vlmax), FOP(vle32_v)(x + j, vlmax), vlmax);
        output[i] = REDSUM(acc, z1, vlmax);
    }
#elif WORKLOAD == 11
    // GEMVT y = A^T x (A row-major): a vector of VLMAX columns accumulates x[i] times the row strip of
    // every row i (unit-stride loads of A, x[i] as the scalar operand).
    for (unsigned j = 0; j < MATRIX_N; j += vlmax) {
        const float *ap = a + j;
        VF acc = FOP(vfmv_v_f)(0.0f, vlmax);
        for (unsigned i = 0; i < MATRIX_N; i++, ap += MATRIX_N)
            acc = FOP(vfmacc_vf)(acc, x[i], FOP(vle32_v)(ap, vlmax), vlmax);
        FOP(vse32_v)(output + j, acc, vlmax);
    }
#elif WORKLOAD == 12
    // TRSV L x = b, forward substitution by rows: x[i] = (b[i] - L[i][0:i] . x[0:i]) / L[i][i]. The dot
    // product is strip-mined (the partial last strip keeps the accumulator tail) and reduced; x[i] is
    // stored to memory and read back by the next rows' vector loads.
    for (unsigned i = 0; i < MATRIX_N; i++) {
        const float *lr = a + i * MATRIX_N;
        float s = 0.0f;
        if (i) {
            VF acc = FOP(vfmv_v_f)(0.0f, vlmax);
            for (unsigned j = 0; j < i;) {
                size_t vl = VSETVL(i - j);
                acc = CAT(FOP(vfmacc_vv), _tu)(acc, FOP(vle32_v)(lr + j, vl), FOP(vle32_v)(output + j, vl), vl);
                j += vl;
            }
            s = REDSUM(acc, z1, vlmax);
        }
        output[i] = (b[i] - s) / lr[i];
    }
#elif WORKLOAD == 13
    // Random forest: VLMAX samples per vector walk each tree together. Node, feature and sample addresses
    // are byte offsets; per level: gather the node's feature offset and threshold, gather the sample's
    // feature, compare (x > threshold) and step to child 2n+1 or 2n+2. Leaves are summed over the trees.
    const VU lane = UOP(vsll_vx)(UOP(vid_v)(vlmax), 6, vlmax);  // 16 features * 4 B per sample
    for (unsigned s0 = 0; s0 < DATA_N; s0 += vlmax) {
        const VU sbase = UOP(vadd_vx)(lane, s0 * (RF_FEATURES * 4), vlmax);
        VF acc = FOP(vfmv_v_f)(0.0f, vlmax);
        for (unsigned t = 0; t < RF_TREES; t++) {
            const uint32_t *ft = feat + t * RF_NODES;
            const float *tt = thr + t * RF_NODES;
            VU node = UOP(vmv_v_x)(0, vlmax);
            for (unsigned d = 0; d < RF_DEPTH; d++) {
                VU fo = UOP(vluxei32_v)(ft, node, vlmax);
                VF th = FOP(vluxei32_v)(tt, node, vlmax);
                VF v = FOP(vluxei32_v)(a, UOP(vadd_vv)(sbase, fo, vlmax), vlmax);
                VB right = CMP(vmfgt_vv)(v, th, vlmax);
                node = UOP(vadd_vx)(UOP(vsll_vx)(node, 1, vlmax), 4, vlmax);
                node = CAT(UOP(vadd_vx), _mu)(right, node, node, 4, vlmax);
            }
            // node is now 4*(63 + leaf index).
            acc = FOP(vfadd_vv)(acc, FOP(vluxei32_v)(leaf + t * RF_LEAVES - RF_NODES, node, vlmax), vlmax);
        }
        FOP(vse32_v)(output + s0, acc, vlmax);
    }
#elif WORKLOAD == 14
    // k-means, one iteration. Assignment: VLMAX points per vector (strided loads of the four coordinates),
    // distances to the eight centroids, running minimum with a strict compare and merges (first minimum).
    // Update without atomics: per-worker partial sums, here one worker per element position: psum[q][e]
    // (q = 4*label + d, counts at q = 32 + label), updated with indexed loads/stores (the positions of one
    // vector never collide), then reduced over the workers; new centroid = sum / count, an empty cluster
    // keeps its centroid.
    const float one = kconst[0];
    const VF zero = FOP(vfmv_v_f)(0.0f, vlmax);
    for (unsigned q = 0; q < KM_PARTIALS; q++) FOP(vse32_v)(psum + q * vlmax, zero, vlmax);
    const VU ebase = UOP(vsll_vx)(UOP(vid_v)(vlmax), 2, vlmax);
    const unsigned row_bytes = 4 * vlmax;
    uint32_t *labels = (uint32_t *)output;
    for (unsigned s0 = 0; s0 < DATA_N; s0 += vlmax) {
        const float *xp = a + s0 * KM_D;
        VF x0 = FOP(vlse32_v)(xp, 16, vlmax), x1 = FOP(vlse32_v)(xp + 1, 16, vlmax);
        VF x2 = FOP(vlse32_v)(xp + 2, 16, vlmax), x3 = FOP(vlse32_v)(xp + 3, 16, vlmax);
        VF best = km_dist(x0, x1, x2, x3, cent, vlmax);
        VU lab = UOP(vmv_v_x)(0, vlmax);
        for (unsigned k = 1; k < KM_K; k++) {
            VF d = km_dist(x0, x1, x2, x3, cent + k * KM_D, vlmax);
            VB closer = CMP(vmflt_vv)(d, best, vlmax);
            best = FOP(vmerge_vvm)(best, d, closer, vlmax);
            lab = UOP(vmerge_vxm)(lab, k, closer, vlmax);
        }
        UOP(vse32_v)(labels + s0, lab, vlmax);
        // Byte offset of psum[4*label + d][e] relative to psum + d*VLMAX: 4*VLMAX*4*label + 4*e.
        const VU off = UOP(vadd_vv)(ebase, UOP(vmul_vx)(lab, 4 * row_bytes, vlmax), vlmax);
        float *p = psum;
        VF v = FOP(vluxei32_v)(p, off, vlmax);
        FOP(vsuxei32_v)(p, off, FOP(vfadd_vv)(v, x0, vlmax), vlmax);
        p += vlmax;
        v = FOP(vluxei32_v)(p, off, vlmax);
        FOP(vsuxei32_v)(p, off, FOP(vfadd_vv)(v, x1, vlmax), vlmax);
        p += vlmax;
        v = FOP(vluxei32_v)(p, off, vlmax);
        FOP(vsuxei32_v)(p, off, FOP(vfadd_vv)(v, x2, vlmax), vlmax);
        p += vlmax;
        v = FOP(vluxei32_v)(p, off, vlmax);
        FOP(vsuxei32_v)(p, off, FOP(vfadd_vv)(v, x3, vlmax), vlmax);
        const VU offc = UOP(vadd_vv)(ebase, UOP(vmul_vx)(lab, row_bytes, vlmax), vlmax);
        p = psum + KM_K * KM_D * vlmax;
        v = FOP(vluxei32_v)(p, offc, vlmax);
        FOP(vsuxei32_v)(p, offc, FOP(vfadd_vf)(v, one, vlmax), vlmax);
    }
    for (unsigned q = 0; q < KM_PARTIALS; q++)
        km_total[q] = REDSUM(FOP(vle32_v)(psum + q * vlmax, vlmax), z1, vlmax);
    // New centroids: element q of 32 divides sum q by count q/4 (gathered at byte offset 4*(q/4) = q & ~3).
    for (unsigned q0 = 0; q0 < KM_K * KM_D;) {
        size_t vl = VSETVL(KM_K * KM_D - q0);
        VU coff = UOP(vand_vx)(UOP(vadd_vx)(UOP(vid_v)(vl), q0, vl), ~3u, vl);
        VF cnt = FOP(vluxei32_v)(km_total + KM_K * KM_D, coff, vl);
        VF nc = FOP(vfdiv_vv)(FOP(vle32_v)(km_total + q0, vl), cnt, vl);
        VB empty = CMP(vmfeq_vf)(cnt, 0.0f, vl);
        nc = FOP(vmerge_vvm)(nc, FOP(vle32_v)(cent + q0, vl), empty, vl);
        FOP(vse32_v)(output + DATA_N + q0, nc, vl);
        q0 += vl;
    }
#elif WORKLOAD == 15
    // GELU y = x / (1 + EXP(-1.702 x)): one multiply, the custom EXP, one add and one division per element.
    const float c = kconst[0], one = kconst[1];
    for (unsigned i = 0; i < DATA_N;) {
        size_t vl = VSETVL(DATA_N - i);
        gelu_strip(output + i, a + i, c, one, vl);
        i += vl;
    }
#elif WORKLOAD == 16
    // Layer normalization per row: mean (sum * 1/C), variance of the centred values (sum * 1/C), one square
    // root and one division per row (scalar), then y = (x - mean) * rstd. Three passes over the row.
    const float inv_c = kconst[0], eps = kconst[1], one = kconst[2];
    for (unsigned r = 0; r < LN_ROWS; r++) {
        const float *xr = a + r * LN_COLS;
        float *yr = output + r * LN_COLS;
        VF acc = FOP(vfmv_v_f)(0.0f, vlmax);
        for (unsigned j = 0; j < LN_COLS; j += vlmax)
            acc = FOP(vfadd_vv)(acc, FOP(vle32_v)(xr + j, vlmax), vlmax);
        const float mean = REDSUM(acc, z1, vlmax) * inv_c;
        acc = FOP(vfmv_v_f)(0.0f, vlmax);
        for (unsigned j = 0; j < LN_COLS; j += vlmax) {
            VF d = FOP(vfsub_vf)(FOP(vle32_v)(xr + j, vlmax), mean, vlmax);
            acc = FOP(vfmacc_vv)(acc, d, d, vlmax);
        }
        const float var = REDSUM(acc, z1, vlmax) * inv_c;
        const float rstd = one / fsqrt32(var + eps);
        for (unsigned j = 0; j < LN_COLS; j += vlmax)
            FOP(vse32_v)(yr + j, FOP(vfmul_vf)(FOP(vfsub_vf)(FOP(vle32_v)(xr + j, vlmax), mean, vlmax), rstd,
                                                vlmax), vlmax);
    }
#else
#error "Unknown batch-1 WORKLOAD"
#endif
#else
#define T TEST_THREADS
#if WORKLOAD == 10
    // GEMV y = A x (A row-major): one row per thread, a sequential dot product (row loads differ per lane).
    for (unsigned i = tid; i < MATRIX_N; i += T) {
        const float *ar = a + i * MATRIX_N;
        float acc = 0.0f;
        for (unsigned j = 0; j < MATRIX_N; j++) acc = gpu_fma(acc, ar[j], x[j]);
        output[i] = acc;
    }
#elif WORKLOAD == 11
    // GEMVT y = A^T x (A row-major): one column per thread; neighbouring threads read neighbouring columns.
    for (unsigned j = tid; j < MATRIX_N; j += T) {
        const float *ap = a + j;
        float acc = 0.0f;
        for (unsigned i = 0; i < MATRIX_N; i++, ap += MATRIX_N) acc = gpu_fma(acc, *ap, x[i]);
        output[j] = acc;
    }
#elif WORKLOAD == 12
    // TRSV L x = b by rows: each thread forms the partial dot product over j = tid (mod T), the collective
    // sums them for every thread; the owner of x[i] (thread i mod T, the only thread that reads x[i] later)
    // divides and stores it.
    for (unsigned i = 0; i < MATRIX_N; i++) {
        const float *lr = a + i * MATRIX_N;
        float part = 0.0f;
        for (unsigned j = tid; j < i; j += T) part = gpu_fma(part, lr[j], output[j]);
        const float s = gpu_reduce_add_hw(part);
        if ((i & (T - 1)) == tid) output[i] = (b[i] - s) / lr[i];
    }
#elif WORKLOAD == 13
    // Random forest: one sample per thread walks each tree (child 2n+1, or 2n+2 when x > threshold) and sums
    // the 16 leaves. Feature indices are byte offsets into the sample's row.
    for (unsigned s = tid; s < DATA_N; s += T) {
        const char *xs = (const char *)(a + s * RF_FEATURES);
        float acc = 0.0f;
        for (unsigned t = 0; t < RF_TREES; t++) {
            const uint32_t *ft = feat + t * RF_NODES;
            const float *tt = thr + t * RF_NODES;
            unsigned node = 0;
            for (unsigned d = 0; d < RF_DEPTH; d++) {
                const float v = *(const float *)(xs + ft[node]);
                node = 2 * node + 1 + (v > tt[node]);
            }
            acc += leaf[t * RF_LEAVES + node - RF_NODES];
        }
        output[s] = acc;
    }
#elif WORKLOAD == 14
    // k-means, one iteration. Assignment: one point per thread, first minimum over the eight centroids.
    // Update without atomics: per-thread partial sums psum[q][tid] (coordinate sums q = 4*label + d, counts
    // q = 32 + label), then one collective per partial; the owner of new coordinate q (thread q mod T)
    // divides (an empty cluster keeps its centroid).
    const float one = kconst[0];
    float *mine = psum + tid;
    for (unsigned q = 0; q < KM_PARTIALS; q++) mine[q * T] = 0.0f;
    uint32_t *labels = (uint32_t *)output;
    for (unsigned s = tid; s < DATA_N; s += T) {
        const float *xp = a + s * KM_D;
        const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float best = km_dist(x0, x1, x2, x3, cent);
        unsigned label = 0;
        for (unsigned k = 1; k < KM_K; k++) {
            const float d = km_dist(x0, x1, x2, x3, cent + k * KM_D);
#ifdef KM_BRANCHLESS
            // Variant without a data-dependent branch (no SIMT divergence): flt.s gives 0 or 1; the label moves
            // to k exactly where d < best, and min keeps the smaller distance (equal: unchanged; no NaN).
            const unsigned closer = 0u - flt32(d, best);
            label ^= (label ^ k) & closer;
            best = fmin32(best, d);
#else
            if (d < best) { best = d; label = k; }
#endif
        }
        labels[s] = label;
        float *p = mine + label * (KM_D * T);
        p[0] += x0; p[T] += x1; p[2 * T] += x2; p[3 * T] += x3;
        mine[(KM_K * KM_D + label) * T] += one;
    }
    for (unsigned k = 0; k < KM_K; k++) {
        const float count = gpu_reduce_add_hw(mine[(KM_K * KM_D + k) * T]);
        for (unsigned d = 0; d < KM_D; d++) {
            const unsigned q = k * KM_D + d;
            const float sum = gpu_reduce_add_hw(mine[q * T]);
            if ((q & (T - 1)) == tid) output[DATA_N + q] = count != 0.0f ? sum / count : cent[q];
        }
    }
#elif WORKLOAD == 15
    // GELU y = x / (1 + EXP(-1.702 x)), one element per thread and step.
    const float c = kconst[0], one = kconst[1];
    for (unsigned i = tid; i < DATA_N; i += T) {
        const float v = a[i];
        output[i] = v / (one + gpu_exp_approx(v * c));
    }
#elif WORKLOAD == 16
    // Layer normalization, all threads on one row: partial sums over j = tid (mod T) and a collective give
    // the mean, then the variance; thread 0 computes rstd = 1/sqrt(var + eps) (one square root and one
    // division per row) and a third collective broadcasts it; each thread normalizes its elements.
    const float inv_c = kconst[0], eps = kconst[1], one = kconst[2];
    for (unsigned r = 0; r < LN_ROWS; r++) {
        const float *xr = a + r * LN_COLS;
        float *yr = output + r * LN_COLS;
        float s = 0.0f;
        for (unsigned j = tid; j < LN_COLS; j += T) s += xr[j];
        const float mean = gpu_reduce_add_hw(s) * inv_c;
        float q = 0.0f;
        for (unsigned j = tid; j < LN_COLS; j += T) {
            const float d = xr[j] - mean;
            q = gpu_fma(q, d, d);
        }
        const float var = gpu_reduce_add_hw(q) * inv_c;
        float rs = 0.0f;
        if (tid == 0) rs = one / fsqrt32(var + eps);
        const float rstd = gpu_reduce_add_hw(rs);
        for (unsigned j = tid; j < LN_COLS; j += T) yr[j] = (xr[j] - mean) * rstd;
    }
#else
#error "Unknown batch-1 WORKLOAD"
#endif
#undef T
#endif
}

int main(void) {
    unsigned tid;
    __asm__ volatile("csrr %0, mhartid" : "=r"(tid));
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
#ifndef BASELINE_RVV
    done[tid]=1;
    if(tid!=0) return 0;
    for(unsigned t=1; t<TEST_THREADS; t++) while(!done[t]) {}
    __asm__ volatile("" ::: "memory");
#endif
    for(unsigned i=0; i<OUTPUTS; i++) {
        union {float f; uint32_t u;} v;
        v.f=output[i];
        if(v.u!=expected[i]) return (int)(0x40000000U|(i+1));
    }
    return 1;
}
