// Fixed-work, global-memory-only RVV LMUL / GPU resident-warp experiment.
#include <stddef.h>
#include <stdint.h>
#include "data.h"
#ifndef TEST_REPEATS
#define TEST_REPEATS 1
#endif
#ifdef BASELINE_RVV
#include <riscv_vector.h>
#if defined(GEMM_PEAK) && GEMM_PEAK == 5
#include "rvv_gemm_pk5.h"
#define PK_BLOCK5 pk5_block5
#define PK_BLOCK_REM pk5_block_rem
#define PK_REM PK5_REM
#elif defined(GEMM_PEAK) && GEMM_PEAK == 7
#include "rvv_gemm_pk7.h"
#define PK_BLOCK5 pk7_block5
#define PK_BLOCK_REM pk7_block_rem
#define PK_REM PK7_REM
#endif
#if defined(AXPY_TUNED) && AXPY_TUNED == 3
#include "rvv_axpy_rot.h"
#endif
#define TYPE_I(m) vfloat32m##m##_t
#define TYPE_II(m) TYPE_I(m)
#define VT TYPE_II(TEST_LMUL)
#define FN_I(op,m) __riscv_##op##_f32m##m
#define FN_II(op,m) FN_I(op,m)
#define FN(op) FN_II(op,TEST_LMUL)
#define SET_I(m) __riscv_vsetvl_e32m##m
#define SET_II(m) SET_I(m)
#define SET SET_II(TEST_LMUL)
#define RED_I(m) __riscv_vfredusum_vs_f32m##m##_f32m1
#define RED_II(m) RED_I(m)
#define RED RED_II(TEST_LMUL)
#define UTYPE_I(m) vuint32m##m##_t
#define UTYPE_II(m) UTYPE_I(m)
#define UT UTYPE_II(TEST_LMUL)
#define UFN_I(op,m) __riscv_##op##_u32m##m
#define UFN_II(op,m) UFN_I(op,m)
#define UFN(op) UFN_II(op,TEST_LMUL)
#include "rvv_gather_strips.h"
#else
#include "gpu_simt.h"
#include "spmd_irregular_loops.h"
#endif
#include "kernel_warmup.h"
#ifdef GEMM_BLOCK_R
// Manual row-blocked GEMM, the same rule on every core (standard instructions only):
// each work item (an RVV vector of columns, or one GPU/Carillon thread's column) keeps
// GEMM_ROWS accumulators that share every loaded B element, and k is unrolled by 4.
// Each output still accumulates over k in order, so results are unchanged.
#if GEMM_BLOCK_R != 2 && GEMM_BLOCK_R != 4
#error "GEMM_BLOCK_R must be 2 or 4"
#endif
#if defined(BASELINE_RVV) && TEST_LMUL == 8 && GEMM_BLOCK_R == 4
// LMUL 8 leaves four vector register groups: four accumulators plus a B operand do
// not fit, so the largest blocking that does (two rows) is used.
#define GEMM_ROWS 2
#else
#define GEMM_ROWS GEMM_BLOCK_R
#endif
// Rows 2 and 3 of a four-row block; empty for two-row blocking.
#if GEMM_ROWS == 4
#define ROWS23(x) x
#else
#define ROWS23(x)
#endif
#endif
// One slot per thread; 32 unless a GPU/Carillon kernel runs more threads (N 64, 11-06), so the data layout
// of every N <= 32 image is unchanged.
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
#ifdef BASELINE_RVV
#if WORKLOAD == 0
    for (unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        VT x=FN(vle32_v)(a+i,vl), y=FN(vle32_v)(b+i,vl), z=FN(vle32_v)(c+i,vl);
        z=FN(vfmacc_vv)(z,x,y,vl);
        FN(vse32_v)(output+i,z,vl);
        i+=vl;
    }
#elif WORKLOAD == 5 && defined(AXPY_TUNED) && AXPY_TUNED == 3
    // axpy{n}b{L} (11-07 rotation-depth experiment): the axpy{n}a schedule at LMUL AXPY_LMUL with
    // 32/(2L) buffer pairs and loads half of them ahead (rvv_axpy_rot.h, gen_rvv_axpy_asm.py).
#if AXPY_LMUL == 1
    axpy_rot_m1(a, b, output, alpha[0], DATA_N);
#elif AXPY_LMUL == 2
    axpy_rot_m2(a, b, output, alpha[0], DATA_N);
#elif AXPY_LMUL == 4
    axpy_rot_m4(a, b, output, alpha[0], DATA_N);
#else
#error "AXPY_LMUL must be 1, 2 or 4"
#endif
#elif WORKLOAD == 5 && defined(AXPY_TUNED) && AXPY_TUNED == 2
    // Hand-scheduled AXPY (axpy{n}a, 11-06; inline assembly as the GEMM pk5 kernel): LMUL 4 strips,
    // four x/y register buffers in rotation, loads two strips ahead, no register moves (the
    // compiled AXPY_TUNED loop needs two vmv8r.v per strip, which drain the vector backend). A
    // strip's buffer is reloaded two strips after its store. Needs DATA_N a multiple of 4*VLMAX(m4)
    // and at least 8 strips (P <= 32 for DATA_N 1024).
    const float s=alpha[0];
    const float *a_ptr=a, *b_ptr=b;
    float *c_ptr=output;
    __asm__ volatile(
        "vsetvli t0, %[n], e32, m4, ta, ma\n"
        "slli t1, t0, 2\n"
        "slli t3, t1, 2\n"
        "add t4, %[pc], %[bytes]\n"
        "sub t4, t4, t3\n"
        "vle32.v v0, (%[pa])\n vle32.v v4, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "vle32.v v8, (%[pa])\n vle32.v v12, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "1:\n"
        "vle32.v v16, (%[pa])\n vle32.v v20, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "vfmacc.vf v4, %[s], v0\n vse32.v v4, (%[pc])\n add %[pc], %[pc], t1\n"
        "vle32.v v24, (%[pa])\n vle32.v v28, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "vfmacc.vf v12, %[s], v8\n vse32.v v12, (%[pc])\n add %[pc], %[pc], t1\n"
        "vle32.v v0, (%[pa])\n vle32.v v4, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "vfmacc.vf v20, %[s], v16\n vse32.v v20, (%[pc])\n add %[pc], %[pc], t1\n"
        "vle32.v v8, (%[pa])\n vle32.v v12, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "vfmacc.vf v28, %[s], v24\n vse32.v v28, (%[pc])\n add %[pc], %[pc], t1\n"
        "bltu %[pc], t4, 1b\n"
        "vle32.v v16, (%[pa])\n vle32.v v20, (%[pb])\n add %[pa], %[pa], t1\n add %[pb], %[pb], t1\n"
        "vfmacc.vf v4, %[s], v0\n vse32.v v4, (%[pc])\n add %[pc], %[pc], t1\n"
        "vle32.v v24, (%[pa])\n vle32.v v28, (%[pb])\n"
        "vfmacc.vf v12, %[s], v8\n vse32.v v12, (%[pc])\n add %[pc], %[pc], t1\n"
        "vfmacc.vf v20, %[s], v16\n vse32.v v20, (%[pc])\n add %[pc], %[pc], t1\n"
        "vfmacc.vf v28, %[s], v24\n vse32.v v28, (%[pc])\n"
        : [pa] "+r"(a_ptr), [pb] "+r"(b_ptr), [pc] "+r"(c_ptr)
        : [n] "r"(DATA_N), [s] "f"(s), [bytes] "r"(4 * DATA_N)
        : "t0", "t1", "t3", "t4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31", "vl", "vtype", "memory");
#elif WORKLOAD == 5 && defined(AXPY_TUNED)
    // Tuned AXPY (11-06): LMUL 8 strips with the next strip's loads issued before this strip's
    // vfmacc and store (software pipelining). DATA_N is a multiple of every VLMAX used.
    const float s=alpha[0];
    size_t vl=__riscv_vsetvl_e32m8(DATA_N);
    vfloat32m8_t x=__riscv_vle32_v_f32m8(a,vl), y=__riscv_vle32_v_f32m8(b,vl);
    for (unsigned i=0; i<DATA_N; i+=vl) {
        vfloat32m8_t xn=x, yn=y;
        if (i+vl<DATA_N) { xn=__riscv_vle32_v_f32m8(a+i+vl,vl); yn=__riscv_vle32_v_f32m8(b+i+vl,vl); }
        y=__riscv_vfmacc_vf_f32m8(y,s,x,vl);
        __riscv_vse32_v_f32m8(output+i,y,vl);
        x=xn; y=yn;
    }
#elif WORKLOAD == 5
    // AXPY: output = alpha*a + b (BLAS saxpy traffic: two loads and one store per FMA).
    const float s=alpha[0];
    for (unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        VT x=FN(vle32_v)(a+i,vl), y=FN(vle32_v)(b+i,vl);
        y=FN(vfmacc_vf)(y,s,x,vl);
        FN(vse32_v)(output+i,y,vl);
        i+=vl;
    }
#elif WORKLOAD == 4
    // GATHER{n}: off[] holds byte offsets, so the indexed load needs no integer vector shift (the strip loop of
    // rvv_gather_strips.h, which the scratchpad kernel gather{n}tc runs on its chunks).
    GATHER_STRIPS(DATA_N, a, off, b, c, output);
#elif WORKLOAD == 6
    // vfmacc.vf probe: PROBE_R independent accumulators (1: one dependent chain), scalars held in
    // registers, one B vector loaded once; PROBE_REPS rounds. output[r][c] = PROBE_REPS*a[r]*b[c].
    size_t vl=SET(MATRIX_N);
    VT bv=FN(vle32_v)(b,vl), acc0=FN(vfmv_v_f)(0.0f,vl);
    const float s0=a[0];
#if PROBE_R == 4
    VT acc1=acc0, acc2=acc0, acc3=acc0;
    const float s1=a[1], s2=a[2], s3=a[3];
#endif
    for(unsigned k=0; k<PROBE_REPS; k++) {
        acc0=FN(vfmacc_vf)(acc0,s0,bv,vl);
#if PROBE_R == 4
        acc1=FN(vfmacc_vf)(acc1,s1,bv,vl);
        acc2=FN(vfmacc_vf)(acc2,s2,bv,vl);
        acc3=FN(vfmacc_vf)(acc3,s3,bv,vl);
#endif
    }
    FN(vse32_v)(output,acc0,vl);
#if PROBE_R == 4
    FN(vse32_v)(output+MATRIX_N,acc1,vl);
    FN(vse32_v)(output+2*MATRIX_N,acc2,vl);
    FN(vse32_v)(output+3*MATRIX_N,acc3,vl);
#endif
#elif WORKLOAD == 1 && defined(GEMM_PEAK) && (GEMM_PEAK == 5 || GEMM_PEAK == 7)
    // Hand-scheduled block kernels (inline assembly, rvv_gemm_pk5.h / rvv_gemm_pk7.h from gen_rvv_gemm_asm.py):
    // five rows per vector of columns at LMUL 4 on every P (the remaining MATRIX_N % 5 rows in one smaller
    // block), B triple-buffered, loads spread between the vfmacc.vf. GEMM_PEAK 7 loads the A values two k
    // steps ahead instead of one (for a memory without an on-chip data store at a long latency).
    for(unsigned row=0; row<MATRIX_N;) {
        const unsigned rows=(MATRIX_N-row>=5) ? 5 : PK_REM;
        for(unsigned col=0; col<MATRIX_N;) {
            size_t vl=__riscv_vsetvl_e32m4(MATRIX_N-col);
#if PK_REM
            if(rows!=5) PK_BLOCK_REM(a+row*MATRIX_N, b+col, output+row*MATRIX_N+col, vl); else
#endif
            PK_BLOCK5(a+row*MATRIX_N, b+col, output+row*MATRIX_N+col, vl);
            col+=vl;
        }
        row+=rows;
    }
#elif WORKLOAD == 1 && defined(GEMM_PEAK)
    // Peak-performance GEMM (2026-11-05). PK_R output rows per
    // vector of columns (two at LMUL 8: four accumulators and a B operand do not fit). A values
    // are loaded into separate scalar registers ahead of their vfmacc.vf:
    // GEMM_PEAK 1: the PK_R values of one k before its B load; 2: the 4*PK_R values of four k;
    // 3: two k at a time with B double-buffered (row k+1 is loaded before the vfmacc of row k);
    // 4: as 3, software-pipelined: each vfmacc of row k is followed by the load of its A value for
    //    k+1, so the scalar loads interleave with the vector work instead of preceding it.
#if TEST_LMUL == 8
#define PK_R 2
#define PK_ROWS(x) x(0) x(1)
#else
#define PK_R 4
#define PK_ROWS(x) x(0) x(1) x(2) x(3)
#endif
#define PK_ACC(r) VT acc##r=FN(vfmv_v_f)(0.0f,vl);
#define PK_STORE(r) FN(vse32_v)(output+(row+(r))*MATRIX_N+col,acc##r,vl);
#define PK_LOAD1(r) float a##r=ar[(r)*MATRIX_N+k];
#define PK_MAC1(r) acc##r=FN(vfmacc_vf)(acc##r,a##r,bv,vl);
#define PK_LOAD4(r) float a##r##0=ar[(r)*MATRIX_N+k], a##r##1=ar[(r)*MATRIX_N+k+1], \
                          a##r##2=ar[(r)*MATRIX_N+k+2], a##r##3=ar[(r)*MATRIX_N+k+3];
#define PK_MAC_0(r) acc##r=FN(vfmacc_vf)(acc##r,a##r##0,bv,vl);
#define PK_MAC_1(r) acc##r=FN(vfmacc_vf)(acc##r,a##r##1,bv,vl);
#define PK_MAC_2(r) acc##r=FN(vfmacc_vf)(acc##r,a##r##2,bv,vl);
#define PK_MAC_3(r) acc##r=FN(vfmacc_vf)(acc##r,a##r##3,bv,vl);
#define PK_LOAD2(r) float a##r##0=ar[(r)*MATRIX_N+k], a##r##1=ar[(r)*MATRIX_N+k+1];
#define PK_MACB0(r) acc##r=FN(vfmacc_vf)(acc##r,a##r##0,b0,vl);
#define PK_MACB1(r) acc##r=FN(vfmacc_vf)(acc##r,a##r##1,b1,vl);
#define PK_SWP_INIT(r) float x##r=ar[(r)*MATRIX_N], y##r;
#define PK_SWP_X(r) acc##r=FN(vfmacc_vf)(acc##r,x##r,b0,vl); y##r=ar[(r)*MATRIX_N+k+1];
#define PK_SWP_Y(r) acc##r=FN(vfmacc_vf)(acc##r,y##r,b1,vl); x##r=ar[(r)*MATRIX_N+k+2];
#define PK_SWP_YLAST(r) acc##r=FN(vfmacc_vf)(acc##r,y##r,b1,vl);
#if GEMM_PEAK < 1 || GEMM_PEAK > 4
#error "GEMM_PEAK must be 1, 2, 3 or 4"
#endif
    for(unsigned row=0; row<MATRIX_N; row+=PK_R) {
        const float *ar=a+row*MATRIX_N;
        for(unsigned col=0; col<MATRIX_N;) {
            size_t vl=SET(MATRIX_N-col);
            const float *bp=b+col;
            PK_ROWS(PK_ACC)
#if GEMM_PEAK == 1
            for(unsigned k=0; k<MATRIX_N; k++) {
                PK_ROWS(PK_LOAD1)
                VT bv=FN(vle32_v)(bp+k*MATRIX_N,vl);
                PK_ROWS(PK_MAC1)
            }
#elif GEMM_PEAK == 4
            VT b0=FN(vle32_v)(bp,vl);
            PK_ROWS(PK_SWP_INIT)
            unsigned k=0;
            for(; k<MATRIX_N-2; k+=2) {
                VT b1=FN(vle32_v)(bp+(k+1)*MATRIX_N,vl);
                PK_ROWS(PK_SWP_X)
                b0=FN(vle32_v)(bp+(k+2)*MATRIX_N,vl);
                PK_ROWS(PK_SWP_Y)
            }
            {
                VT b1=FN(vle32_v)(bp+(k+1)*MATRIX_N,vl);
                PK_ROWS(PK_SWP_X)
                PK_ROWS(PK_SWP_YLAST)
            }
#elif GEMM_PEAK == 3
            VT b0=FN(vle32_v)(bp,vl);
            for(unsigned k=0; k<MATRIX_N-2; k+=2) {
                PK_ROWS(PK_LOAD2)
                VT b1=FN(vle32_v)(bp+(k+1)*MATRIX_N,vl);
                PK_ROWS(PK_MACB0)
                b0=FN(vle32_v)(bp+(k+2)*MATRIX_N,vl);
                PK_ROWS(PK_MACB1)
            }
            {
                unsigned k=MATRIX_N-2;
                PK_ROWS(PK_LOAD2)
                VT b1=FN(vle32_v)(bp+(k+1)*MATRIX_N,vl);
                PK_ROWS(PK_MACB0)
                PK_ROWS(PK_MACB1)
            }
#else
            for(unsigned k=0; k<MATRIX_N; k+=4) {
                PK_ROWS(PK_LOAD4)
                { VT bv=FN(vle32_v)(bp+k*MATRIX_N,vl); PK_ROWS(PK_MAC_0) }
                { VT bv=FN(vle32_v)(bp+(k+1)*MATRIX_N,vl); PK_ROWS(PK_MAC_1) }
                { VT bv=FN(vle32_v)(bp+(k+2)*MATRIX_N,vl); PK_ROWS(PK_MAC_2) }
                { VT bv=FN(vle32_v)(bp+(k+3)*MATRIX_N,vl); PK_ROWS(PK_MAC_3) }
            }
#endif
            PK_ROWS(PK_STORE)
            col+=vl;
        }
    }
#elif WORKLOAD == 1 && defined(GEMM_BLOCK_R)
#define RVV_STEP(u) { \
        VT bv=FN(vle32_v)(b+(k+(u))*MATRIX_N+col,vl); \
        acc0=FN(vfmacc_vf)(acc0,ar[(u)],bv,vl); \
        acc1=FN(vfmacc_vf)(acc1,ar[MATRIX_N+(u)],bv,vl); \
        ROWS23(acc2=FN(vfmacc_vf)(acc2,ar[2*MATRIX_N+(u)],bv,vl); \
               acc3=FN(vfmacc_vf)(acc3,ar[3*MATRIX_N+(u)],bv,vl);) }
    for(unsigned row=0; row<MATRIX_N; row+=GEMM_ROWS) {
        for(unsigned col=0; col<MATRIX_N;) {
            size_t vl=SET(MATRIX_N-col);
            VT acc0=FN(vfmv_v_f)(0.0f,vl), acc1=acc0;
            ROWS23(VT acc2=acc0; VT acc3=acc0;)
            for(unsigned k=0; k<MATRIX_N; k+=4) {
                const float *ar=a+row*MATRIX_N+k;
                RVV_STEP(0) RVV_STEP(1) RVV_STEP(2) RVV_STEP(3)
            }
            FN(vse32_v)(output+row*MATRIX_N+col,acc0,vl);
            FN(vse32_v)(output+(row+1)*MATRIX_N+col,acc1,vl);
            ROWS23(FN(vse32_v)(output+(row+2)*MATRIX_N+col,acc2,vl);
                   FN(vse32_v)(output+(row+3)*MATRIX_N+col,acc3,vl);)
            col+=vl;
        }
    }
#elif WORKLOAD == 1
    for(unsigned row=0; row<MATRIX_N; row++) {
        for(unsigned col=0; col<MATRIX_N;) {
            size_t vl=SET(MATRIX_N-col);
            VT acc=FN(vfmv_v_f)(0.0f,vl);
            for(unsigned k=0; k<MATRIX_N; k++) {
                VT bv=FN(vle32_v)(b+k*MATRIX_N+col,vl);
                acc=FN(vfmacc_vf)(acc,a[row*MATRIX_N+k],bv,vl);
            }
            FN(vse32_v)(output+row*MATRIX_N+col,acc,vl);
            col+=vl;
        }
    }
#else
    vfloat32m1_t sum=__riscv_vfmv_v_f_f32m1(0.0f,1);
    for(unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        VT v=FN(vle32_v)(a+i,vl);
        sum=RED(v,sum,vl);
        i+=vl;
    }
    output[0]=__riscv_vfmv_f_s_f32m1_f32(sum);
#endif
#else
#if WORKLOAD == 0
    for(unsigned i=tid; i<DATA_N; i+=TEST_THREADS)
        output[i]=gpu_fma(c[i],a[i],b[i]);
#elif WORKLOAD == 1 && defined(GEMM_SSR)
    // SSR GEMM (GPU with SSR=1; stream CSRs of docs/ssr_frep.md): the work items and 4 x 4 blocks of
    // GEMM_PEAK 6, with A, B and C as streams and no load, store or address instruction in the loop.
    // ft0 = A: rows i (4, stride N), k, items (stride ROWSTEP rows), each element repeated 4 times (the
    // four columns). ft1 = B: columns j (4, stride SQ), rows i with stride 0 (the 4-column window is
    // replayed from the stream buffer for the 4 rows), k, items (stride 0: the same columns). Both
    // streams fetch 8 elements per 16 FMAs, as GEMM_PEAK 6 loads them. ft2 = C: j, i, items, written by
    // the FMAs of the last k. The first k adds to +0.0 (fa7), so every result equals the C kernel's.
    // Needs TEST_THREADS to be a multiple of SQ (the items of a thread then share their columns).
    // SSR_FREP (gemm{n}ssrfrep, GPU with SSR=1 and FREP=1): the same streams; per item the first k step,
    // then frep.o over the 16 FMAs for the N-2 middle k steps (no loop control), then the last k step.
#define SQ (MATRIX_N/4)
#define SSR_ITEMS (SQ*SQ/TEST_THREADS)
#define SSR_ROWSTEP (4*(TEST_THREADS/SQ))
#if TEST_THREADS % SQ != 0 || (SQ*SQ) % TEST_THREADS != 0 || MATRIX_N % 4 != 0 || MATRIX_N < 8
#error "GEMM_SSR needs TEST_THREADS to be a multiple of MATRIX_N/4 and to divide the work items"
#endif
#define SSR_STR(x) #x
#define SSR_XSTR(x) SSR_STR(x)
#define SSR_CSRW(csr, value) "li t0, " SSR_XSTR(value) "\n csrw " #csr ", t0\n"
#define SSR_ACC(F) F(ft3) F(ft4) F(ft5) F(ft6) F(ft7) F(ft8) F(ft9) F(ft10) F(ft11) \
                   F(fa0) F(fa1) F(fa2) F(fa3) F(fa4) F(fa5) F(fa6)
#define SSR_FIRST(r) "fmadd.s " #r ", ft0, ft1, fa7\n"
#define SSR_NEXT(r) "fmadd.s " #r ", ft0, ft1, " #r "\n"
#define SSR_LAST(r) "fmadd.s ft2, ft0, ft1, " #r "\n"
    {
        unsigned row=4*(tid/SQ), cq=tid%SQ;
        __asm__ volatile(
            SSR_CSRW(0x7d1, 3) SSR_CSRW(0x7d2, 3) SSR_CSRW(0x7d3, MATRIX_N-1) SSR_CSRW(0x7d4, SSR_ITEMS-1)
            SSR_CSRW(0x7d6, 4*MATRIX_N) SSR_CSRW(0x7d7, 4) SSR_CSRW(0x7d8, 4*MATRIX_N*SSR_ROWSTEP)
            SSR_CSRW(0x7da, 2)
            SSR_CSRW(0x7e1, 0) SSR_CSRW(0x7e2, 3) SSR_CSRW(0x7e3, 3) SSR_CSRW(0x7e4, MATRIX_N-1)
            SSR_CSRW(0x7e5, SSR_ITEMS-1) SSR_CSRW(0x7e6, 4*SQ) SSR_CSRW(0x7e7, 0) SSR_CSRW(0x7e8, 4*MATRIX_N)
            SSR_CSRW(0x7e9, 0) SSR_CSRW(0x7ea, 3)
            SSR_CSRW(0x7f2, 3) SSR_CSRW(0x7f3, 3) SSR_CSRW(0x7f4, SSR_ITEMS-1) SSR_CSRW(0x7f6, 4*SQ)
            SSR_CSRW(0x7f7, 4*MATRIX_N) SSR_CSRW(0x7f8, 4*MATRIX_N*SSR_ROWSTEP) SSR_CSRW(0x7fa, 2)
            "csrw 0x7d0, %[ab]\n csrw 0x7e0, %[bb]\n csrw 0x7f0, %[cb]\n"
            "fmv.w.x fa7, zero\n csrsi 0x7c0, 1\n"
            "li t1, " SSR_XSTR(SSR_ITEMS) "\n"
            "1:\n"
#ifdef SSR_FREP
            SSR_ACC(SSR_FIRST)
            "li t0, " SSR_XSTR(MATRIX_N-3) "\n"
            ".insn r 0x2b, 0, 0, x0, t0, x15\n"
            SSR_ACC(SSR_NEXT)
            SSR_ACC(SSR_LAST)
#else
            SSR_ACC(SSR_FIRST) SSR_ACC(SSR_NEXT)
            "li t0, " SSR_XSTR((MATRIX_N-4)/4) "\n"
            "2:\n"
            SSR_ACC(SSR_NEXT) SSR_ACC(SSR_NEXT) SSR_ACC(SSR_NEXT) SSR_ACC(SSR_NEXT)
            "addi t0, t0, -1\n bnez t0, 2b\n"
            SSR_ACC(SSR_NEXT) SSR_ACC(SSR_LAST)
#endif
            "addi t1, t1, -1\n bnez t1, 1b\n"
            // Clearing ssr waits until the write stream has stored every element.
            "csrci 0x7c0, 1\n"
            :
            : [ab] "r"(a+row*MATRIX_N), [bb] "r"(b+cq), [cb] "r"(output+row*MATRIX_N+cq)
            : "t0", "t1", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10", "ft11",
              "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "memory");
    }
#elif WORKLOAD == 5 && defined(AXPY_SSR)
    // SSR AXPY (GPU with SSR=1): ft0 = a, ft1 = b, ft2 = output, each thread's elements i = tid + k*T;
    // the loop is eight fmadd.s ft2 = s*a + b per iteration (as gpu_fma(b[i], s, a[i])).
    // SSR_FREP (axpy{n}ssrfrep, SSR=1 and FREP=1): one frep.o repeats the eight fmadd.s instead of the loop.
#if DATA_N % (8*TEST_THREADS) != 0
#error "AXPY_SSR needs DATA_N to be a multiple of 8*TEST_THREADS"
#endif
#define SSR_STR(x) #x
#define SSR_XSTR(x) SSR_STR(x)
    __asm__ volatile(
        "fmv.s fa7, %[s]\n"
        "li t0, " SSR_XSTR(4*TEST_THREADS) "\n csrw 0x7d6, t0\n csrw 0x7e6, t0\n csrw 0x7f6, t0\n"
        "li t0, " SSR_XSTR(DATA_N/TEST_THREADS-1) "\n csrw 0x7d2, t0\n csrw 0x7e2, t0\n csrw 0x7f2, t0\n"
        "csrw 0x7d1, zero\n csrw 0x7e1, zero\n csrw 0x7da, zero\n csrw 0x7ea, zero\n csrw 0x7fa, zero\n"
        "csrw 0x7d0, %[a]\n csrw 0x7e0, %[b]\n csrw 0x7f0, %[o]\n csrsi 0x7c0, 1\n"
#ifdef SSR_FREP
        "li t1, " SSR_XSTR(DATA_N/(8*TEST_THREADS)-1) "\n"
        ".insn r 0x2b, 0, 0, x0, t1, x7\n"
        "fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n"
        "fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n"
        "fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n"
#else
        "li t1, " SSR_XSTR(DATA_N/(8*TEST_THREADS)) "\n"
        "1:\n"
        "fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n"
        "fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n"
        "fmadd.s ft2, fa7, ft0, ft1\n fmadd.s ft2, fa7, ft0, ft1\n"
        "addi t1, t1, -1\n bnez t1, 1b\n"
#endif
        "csrci 0x7c0, 1\n"
        :
        : [s] "f"(alpha[0]), [a] "r"(a+tid), [b] "r"(b+tid), [o] "r"(output+tid)
        : "t0", "t1", "ft0", "ft1", "ft2", "fa7", "memory");
#elif WORKLOAD == 5 && defined(AXPY_FREP)
    // FREP-only AXPY (axpy{n}frep, GPU with FREP=1; docs/ssr_frep.md section 5.3): the elements, data
    // and oracle of AXPY_TUNED (four elements per thread and step). Explicit loads fill x (f1..f4) and y
    // (f5..f8); frep.o repeats one fmadd.s f9, s, f1, f5 four times with rd, rs2 and rs3 staggered by the
    // iteration (stagger 0x3d: mask rd|rs2|rs3, smax 3), writing f9..f12, which are stored. A one-instruction
    // body keeps its PC across iterations; every iteration is fetched again.
#define AF_S(x) #x
#define AF_X(x) AF_S(x)
#define AF_T AF_X(TEST_THREADS)
    const float s=alpha[0];
    for(unsigned i=tid; i<DATA_N; i+=4*TEST_THREADS) {
        __asm__ volatile(
            "flw f1, 0(%[pa])\n" "flw f2, 4*" AF_T "(%[pa])\n" "flw f3, 8*" AF_T "(%[pa])\n"
            "flw f4, 12*" AF_T "(%[pa])\n"
            "flw f5, 0(%[pb])\n" "flw f6, 4*" AF_T "(%[pb])\n" "flw f7, 8*" AF_T "(%[pb])\n"
            "flw f8, 12*" AF_T "(%[pb])\n"
            ".insn r 0x2b, 0, 0x3d, x0, %[reps], x0\n"
            "fmadd.s f9, %[s], f1, f5\n"
            "fsw f9, 0(%[po])\n" "fsw f10, 4*" AF_T "(%[po])\n" "fsw f11, 8*" AF_T "(%[po])\n"
            "fsw f12, 12*" AF_T "(%[po])\n"
            :
            : [pa]"r"(a+i), [pb]"r"(b+i), [po]"r"(output+i), [s]"f"(s), [reps]"r"(3u)
            : "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "memory");
    }
#undef AF_S
#undef AF_X
#undef AF_T
#elif WORKLOAD == 5 && defined(AXPY_TUNED) && AXPY_TUNED == 2
    // axpy{n}a on the SPMD cores (11-06, the counterpart of the RVV assembly kernel): AXPY_TUNED's four
    // elements per thread and step, software-pipelined over two register sets so that each step's loads
    // are issued one step before its FMAs and stores, without register moves. Needs an even number of
    // steps DATA_N/(4*TEST_THREADS) >= 2.
    const float s=alpha[0];
#define AX_T TEST_THREADS
#define AX_LOAD(p,i) p##x0=a[i]; p##x1=a[(i)+AX_T]; p##x2=a[(i)+2*AX_T]; p##x3=a[(i)+3*AX_T]; \
                     p##y0=b[i]; p##y1=b[(i)+AX_T]; p##y2=b[(i)+2*AX_T]; p##y3=b[(i)+3*AX_T];
#define AX_STORE(p,i) output[i]=gpu_fma(p##y0,s,p##x0); output[(i)+AX_T]=gpu_fma(p##y1,s,p##x1); \
                      output[(i)+2*AX_T]=gpu_fma(p##y2,s,p##x2); output[(i)+3*AX_T]=gpu_fma(p##y3,s,p##x3);
    float ux0,ux1,ux2,ux3,uy0,uy1,uy2,uy3,vx0,vx1,vx2,vx3,vy0,vy1,vy2,vy3;
    unsigned i=tid;
    AX_LOAD(u,i)
    for(; i+8*AX_T<DATA_N; i+=8*AX_T) {
        AX_LOAD(v,i+4*AX_T)
        AX_STORE(u,i)
        AX_LOAD(u,i+8*AX_T)
        AX_STORE(v,i+4*AX_T)
    }
    AX_LOAD(v,i+4*AX_T)
    AX_STORE(u,i)
    AX_STORE(v,i+4*AX_T)
#undef AX_T
#undef AX_LOAD
#undef AX_STORE
#elif WORKLOAD == 5 && defined(AXPY_TUNED)
    // Tuned AXPY (11-06): four elements per thread and iteration, all at immediate offsets of one index.
    const float s=alpha[0];
    for(unsigned i=tid; i<DATA_N; i+=4*TEST_THREADS) {
        float x0=a[i], x1=a[i+TEST_THREADS], x2=a[i+2*TEST_THREADS], x3=a[i+3*TEST_THREADS];
        float y0=b[i], y1=b[i+TEST_THREADS], y2=b[i+2*TEST_THREADS], y3=b[i+3*TEST_THREADS];
        output[i]=gpu_fma(y0,s,x0); output[i+TEST_THREADS]=gpu_fma(y1,s,x1);
        output[i+2*TEST_THREADS]=gpu_fma(y2,s,x2); output[i+3*TEST_THREADS]=gpu_fma(y3,s,x3);
    }
#elif WORKLOAD == 5
    const float s=alpha[0];
    for(unsigned i=tid; i<DATA_N; i+=TEST_THREADS)
        output[i]=gpu_fma(b[i],s,a[i]);
#elif WORKLOAD == 4
    // GATHER{n}: thread tid takes the elements tid + m*TEST_THREADS (the loop of spmd_irregular_loops.h, which the
    // scratchpad kernel gather{n}tc runs on its chunks).
    GATHER_LOOP(tid, DATA_N, TEST_THREADS, a, off, b, c, output);
#elif WORKLOAD == 1 && defined(GEMM_FREP)
    // FREP-only GEMM (gemm{n}frep, GPU with FREP=1; docs/ssr_frep.md section 5.3): the work items, data
    // and oracle of GEMM_PEAK 6 (4 x 4 blocks of C, rows 4*(item/SQ).., columns cq + SQ*j). Per item and
    // per two k, eight explicit loads fill the register set of k (A in f0, f2, f4, f6; B in f8, f10, f12,
    // f14) and eight the set of k + 1 (f1, f3, f5, f7; f9, f11, f13, f15); then frep.o runs the 16 FMAs of
    // the block twice with rs1 and rs2 staggered by the iteration (stagger 0x16: mask rs1|rs2, smax 1), so
    // that the second iteration reads the second set. Accumulators f16..f31. The loads of the next two k
    // follow the body in program order and issue after it (no run-ahead): the warp waits, other warps fill
    // the gap. Two FREPs per loop trip, so k advances by four per trip as in GEMM_PEAK 6.
#define SQ (MATRIX_N/4)
#define FR_S(x) #x
#define FR_X(x) FR_S(x)
#define FR_N FR_X(MATRIX_N)
#define FR_LA(f,i,u) "flw f" #f ", 4*(" #i "*" FR_N "+" #u ")(%[ar])\n"
#define FR_LB(f,j,u) "flw f" #f ", 4*(" #u "*" FR_N "+" #j "*" FR_N "/4)(%[bc])\n"
#define FR_LOADS(u0,u1) FR_LA(0,0,u0) FR_LA(2,1,u0) FR_LA(4,2,u0) FR_LA(6,3,u0) \
    FR_LB(8,0,u0) FR_LB(10,1,u0) FR_LB(12,2,u0) FR_LB(14,3,u0) \
    FR_LA(1,0,u1) FR_LA(3,1,u1) FR_LA(5,2,u1) FR_LA(7,3,u1) \
    FR_LB(9,0,u1) FR_LB(11,1,u1) FR_LB(13,2,u1) FR_LB(15,3,u1)
#define FR_FMA(c,a,b) "fmadd.s f" #c ", f" #a ", f" #b ", f" #c "\n"
#define FR_FREP ".insn r 0x2b, 0, 0x16, x0, %[one], x15\n" \
    FR_FMA(16,0,8) FR_FMA(17,0,10) FR_FMA(18,0,12) FR_FMA(19,0,14) \
    FR_FMA(20,2,8) FR_FMA(21,2,10) FR_FMA(22,2,12) FR_FMA(23,2,14) \
    FR_FMA(24,4,8) FR_FMA(25,4,10) FR_FMA(26,4,12) FR_FMA(27,4,14) \
    FR_FMA(28,6,8) FR_FMA(29,6,10) FR_FMA(30,6,12) FR_FMA(31,6,14)
#define FR_ZERO(c) "fmv.w.x f" #c ", zero\n"
#define FR_ST(c,i,j) "fsw f" #c ", 4*(" #i "*" FR_N "+" #j "*" FR_N "/4)(%[oc])\n"
    for(unsigned item=tid; item<SQ*SQ; item+=TEST_THREADS) {
        unsigned row=4*(item/SQ), cq=item%SQ, trips=MATRIX_N/4;
        const float *ar=a+row*MATRIX_N, *bc=b+cq;
        __asm__ volatile(
            FR_ZERO(16) FR_ZERO(17) FR_ZERO(18) FR_ZERO(19) FR_ZERO(20) FR_ZERO(21) FR_ZERO(22) FR_ZERO(23)
            FR_ZERO(24) FR_ZERO(25) FR_ZERO(26) FR_ZERO(27) FR_ZERO(28) FR_ZERO(29) FR_ZERO(30) FR_ZERO(31)
            "1:\n"
            FR_LOADS(0,1) FR_FREP
            FR_LOADS(2,3) FR_FREP
            "addi %[ar], %[ar], 16\n"
            "add %[bc], %[bc], %[step]\n"
            "addi %[trips], %[trips], -1\n"
            "bnez %[trips], 1b\n"
            FR_ST(16,0,0) FR_ST(17,0,1) FR_ST(18,0,2) FR_ST(19,0,3) FR_ST(20,1,0) FR_ST(21,1,1) FR_ST(22,1,2)
            FR_ST(23,1,3) FR_ST(24,2,0) FR_ST(25,2,1) FR_ST(26,2,2) FR_ST(27,2,3) FR_ST(28,3,0) FR_ST(29,3,1)
            FR_ST(30,3,2) FR_ST(31,3,3)
            : [ar]"+r"(ar), [bc]"+r"(bc), [trips]"+r"(trips)
            : [one]"r"(1u), [step]"r"(16u*MATRIX_N), [oc]"r"(output+row*MATRIX_N+cq)
            : "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14",
              "f15", "f16", "f17", "f18", "f19", "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f27", "f28",
              "f29", "f30", "f31", "memory");
    }
#elif WORKLOAD == 1 && defined(GEMM_PEAK)
    // Peak-performance GEMM for the one-thread-per-lane cores (assumption/plan_gemm_peak.md step 0):
    // every work item is a 4 x 4 block of C, rows 4*(item/SQ).., columns cq + SQ*j (j < 4) with
    // cq = item % SQ. Neighbouring threads read neighbouring B columns (one 16 B line per warp) and
    // the same A element (broadcast); per k: 4 A loads, 4 B loads and 16 FMAs in registers.
#if GEMM_PEAK != 1 && GEMM_PEAK != 6
#error "GEMM_PEAK for GPU/Carillon must be 1 or 6"
#endif
#define SQ (MATRIX_N/4)
#define PK_FMA_ROW(i) c##i##0=gpu_fma(c##i##0,a##i,b0); c##i##1=gpu_fma(c##i##1,a##i,b1); \
                      c##i##2=gpu_fma(c##i##2,a##i,b2); c##i##3=gpu_fma(c##i##3,a##i,b3);
#define PK_OUT_ROW(i) output[(row+(i))*MATRIX_N+cq]=c##i##0; output[(row+(i))*MATRIX_N+cq+SQ]=c##i##1; \
                      output[(row+(i))*MATRIX_N+cq+2*SQ]=c##i##2; output[(row+(i))*MATRIX_N+cq+3*SQ]=c##i##3;
    for(unsigned item=tid; item<SQ*SQ; item+=TEST_THREADS) {
        unsigned row=4*(item/SQ), cq=item%SQ;
        const float *ar=a+row*MATRIX_N, *bc=b+cq;
        float c00=0.0f, c01=0.0f, c02=0.0f, c03=0.0f, c10=0.0f, c11=0.0f, c12=0.0f, c13=0.0f;
        float c20=0.0f, c21=0.0f, c22=0.0f, c23=0.0f, c30=0.0f, c31=0.0f, c32=0.0f, c33=0.0f;
#if GEMM_PEAK == 6
        // Tuned (11-06): k unrolled by four with every A and B address an immediate offset of two
        // pointers advanced once per four k, so a thread issues 64 FMAs, 32 loads and three loop
        // instructions per iteration; the loads can issue beside other warps' FMAs (GPU memory admission unit).
#define PK6_STEP(u) { const float *br=bc+(u)*MATRIX_N; \
            float a0=ar[(u)], a1=ar[MATRIX_N+(u)], a2=ar[2*MATRIX_N+(u)], a3=ar[3*MATRIX_N+(u)]; \
            float b0=br[0], b1=br[SQ], b2=br[2*SQ], b3=br[3*SQ]; \
            PK_FMA_ROW(0) PK_FMA_ROW(1) PK_FMA_ROW(2) PK_FMA_ROW(3) }
#if defined(GEMM_FZERO) && GEMM_FZERO
        // GEMM_FZERO (the GPU and the MIMD, tools/lib/kernel_images.py): the first k step adds its products to +0.0 in one
        // register, c_ij = a_i*b_j + 0.0, the FMA of the zeroed accumulators (bit-identical, the same FMAs), so the
        // zero is not written into the sixteen accumulators; the first 4-step group runs in front of the loop.
#define PK_FMAZ_ROW(i) c##i##0=gpu_fma_add(a##i,b0,z); c##i##1=gpu_fma_add(a##i,b1,z); \
                       c##i##2=gpu_fma_add(a##i,b2,z); c##i##3=gpu_fma_add(a##i,b3,z);
        {
            const float z=gpu_fzero();
            float a0=ar[0], a1=ar[MATRIX_N], a2=ar[2*MATRIX_N], a3=ar[3*MATRIX_N];
            float b0=bc[0], b1=bc[SQ], b2=bc[2*SQ], b3=bc[3*SQ];
            PK_FMAZ_ROW(0) PK_FMAZ_ROW(1) PK_FMAZ_ROW(2) PK_FMAZ_ROW(3)
        }
        PK6_STEP(1) PK6_STEP(2) PK6_STEP(3)
        ar+=4; bc+=4*MATRIX_N;
        for(unsigned k=4; k<MATRIX_N; k+=4, ar+=4, bc+=4*MATRIX_N) {
            PK6_STEP(0) PK6_STEP(1) PK6_STEP(2) PK6_STEP(3)
        }
#else
        for(unsigned k=0; k<MATRIX_N; k+=4, ar+=4, bc+=4*MATRIX_N) {
            PK6_STEP(0) PK6_STEP(1) PK6_STEP(2) PK6_STEP(3)
        }
#endif
        ar=a+row*MATRIX_N;
#else
        for(unsigned k=0; k<MATRIX_N; k++) {
            float a0=ar[k], a1=ar[MATRIX_N+k], a2=ar[2*MATRIX_N+k], a3=ar[3*MATRIX_N+k];
            const float *br=bc+k*MATRIX_N;
            float b0=br[0], b1=br[SQ], b2=br[2*SQ], b3=br[3*SQ];
            PK_FMA_ROW(0) PK_FMA_ROW(1) PK_FMA_ROW(2) PK_FMA_ROW(3)
        }
#endif
        PK_OUT_ROW(0) PK_OUT_ROW(1) PK_OUT_ROW(2) PK_OUT_ROW(3)
    }
#elif WORKLOAD == 6
    // FMA probe for the one-thread-per-lane cores (needs TEST_THREADS == MATRIX_N): thread tid owns
    // column tid and PROBE_R independent accumulators (rows), operands in registers, PROBE_REPS rounds;
    // output[r][tid] = PROBE_REPS*a[r]*b[tid], as the RVV probe.
    const float bt=b[tid], s0=a[0];
    float p0=0.0f;
#if PROBE_R >= 4
    const float s1=a[1], s2=a[2], s3=a[3];
    float p1=0.0f, p2=0.0f, p3=0.0f;
#endif
#if PROBE_R == 8
    const float s4=a[4], s5=a[5], s6=a[6], s7=a[7];
    float p4=0.0f, p5=0.0f, p6=0.0f, p7=0.0f;
#endif
    for(unsigned k=0; k<PROBE_REPS; k++) {
        p0=gpu_fma(p0,s0,bt);
#if PROBE_R >= 4
        p1=gpu_fma(p1,s1,bt); p2=gpu_fma(p2,s2,bt); p3=gpu_fma(p3,s3,bt);
#endif
#if PROBE_R == 8
        p4=gpu_fma(p4,s4,bt); p5=gpu_fma(p5,s5,bt); p6=gpu_fma(p6,s6,bt); p7=gpu_fma(p7,s7,bt);
#endif
    }
    output[tid]=p0;
#if PROBE_R >= 4
    output[MATRIX_N+tid]=p1; output[2*MATRIX_N+tid]=p2; output[3*MATRIX_N+tid]=p3;
#endif
#if PROBE_R == 8
    output[4*MATRIX_N+tid]=p4; output[5*MATRIX_N+tid]=p5; output[6*MATRIX_N+tid]=p6; output[7*MATRIX_N+tid]=p7;
#endif
#elif WORKLOAD == 1 && defined(GEMM_BLOCK_R)
#define SCALAR_STEP(u) { \
        float bv=bc[(k+(u))*MATRIX_N]; \
        acc0=gpu_fma(acc0,ar[(u)],bv); \
        acc1=gpu_fma(acc1,ar[MATRIX_N+(u)],bv); \
        ROWS23(acc2=gpu_fma(acc2,ar[2*MATRIX_N+(u)],bv); \
               acc3=gpu_fma(acc3,ar[3*MATRIX_N+(u)],bv);) }
    for(unsigned row=0; row<MATRIX_N; row+=GEMM_ROWS) {
        for(unsigned col=tid; col<MATRIX_N; col+=TEST_THREADS) {
            const float *bc=b+col;
            float acc0=0.0f, acc1=0.0f;
            ROWS23(float acc2=0.0f; float acc3=0.0f;)
            for(unsigned k=0; k<MATRIX_N; k+=4) {
                const float *ar=a+row*MATRIX_N+k;
                SCALAR_STEP(0) SCALAR_STEP(1) SCALAR_STEP(2) SCALAR_STEP(3)
            }
            output[row*MATRIX_N+col]=acc0;
            output[(row+1)*MATRIX_N+col]=acc1;
            ROWS23(output[(row+2)*MATRIX_N+col]=acc2;
                   output[(row+3)*MATRIX_N+col]=acc3;)
        }
    }
#elif WORKLOAD == 1
    for(unsigned row=0; row<MATRIX_N; row++) {
        for(unsigned col=tid; col<MATRIX_N; col+=TEST_THREADS) {
            float acc=0.0f;
            for(unsigned k=0; k<MATRIX_N; k++)
                acc=gpu_fma(acc,a[row*MATRIX_N+k],b[k*MATRIX_N+col]);
            output[row*MATRIX_N+col]=acc;
        }
    }
#else
    float sum=0.0f;
    for(unsigned i=tid; i<DATA_N; i+=TEST_THREADS) sum+=a[i];
    sum=gpu_reduce_add_hw(sum);
    if(tid==0) output[0]=sum;
#endif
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
#if TEST_REPEATS == 1
        kernel(tid KERNEL_ARGS);
#else
        for(unsigned repeat=0; repeat<TEST_REPEATS; repeat++) {
            kernel(tid KERNEL_ARGS);
            __asm__ volatile("" ::: "memory");
        }
#endif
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
        union {float f; uint32_t u;} x;
        x.f=output[i];
        if(x.u!=expected[i]) return (int)(0x40000000U|(i+1));
    }
    return 1;
}
