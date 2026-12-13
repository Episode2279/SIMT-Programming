// Full stable softmax: max, shift/EXP, sum, normalization. No main-array tiling.
// Default threaded max uses a block collective; the legacy mode is retained
// only for controlled comparisons on the same RTL.
#ifndef SOFTMAX_LEGACY_MAX
#define SOFTMAX_LEGACY_MAX 0
#endif
// Separate from the historical scaling kernel so its evidence remains unchanged.
#include <stddef.h>
#include <stdint.h>
#include "data.h"
#ifdef BASELINE_RVV
#include <riscv_vector.h>
#define CAT_I(a,b) a##b
#define CAT(a,b) CAT_I(a,b)
#define TYPE_I(m) vfloat32m##m##_t
#define TYPE(m) TYPE_I(m)
#define FN_I(op,m) __riscv_##op##_f32m##m
#define FN_II(op,m) FN_I(op,m)
#define FN(op) FN_II(op,TEST_LMUL)
#define RED_I(op,m) __riscv_##op##_vs_f32m##m##_f32m1
#define RED_II(op,m) RED_I(op,m)
#define RED(op) RED_II(op,TEST_LMUL)
#define SET CAT(__riscv_vsetvl_e32m,TEST_LMUL)
#define STR_I(x) #x
#define STR(x) STR_I(x)
typedef TYPE(TEST_LMUL) VT;

static inline __attribute__((always_inline)) void shifted_exp(float *dst, const float *src,
                                                             float maximum, size_t vl) {
    // v8 and v16 are aligned register groups for all m1/m2/m4/m8 settings.
    // Explicit clobbers cover the largest group; no unsupported whole-register moves.
    __asm__ volatile (
        "vsetvli zero, %[vl], e32, m" STR(TEST_LMUL) ", ta, ma\n"
        "vle32.v v8, (%[src])\n"
        "vfsub.vf v8, v8, %[maximum]\n"
#if RVV_STANDARD_OPCODE_MAP
        ".word 0xf280180b\n" // research EXP in custom-0; standard OP-V retains widening FMA
#else
        ".word 0xf2801857\n" // historical comparison vfexp.approx.v v16, v8
#endif
        "vse32.v v16, (%[dst])\n"
        : : [vl] "r"(vl), [src] "r"(src), [dst] "r"(dst), [maximum] "f"(maximum)
        : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "memory");
}
#else
#include "gpu_simt.h"
#endif
#include "kernel_warmup.h"
// One slot per thread; 32 unless the kernel runs more threads (GPU N 64/128), so the data layout of
// every N <= 32 image is unchanged. With 32 fixed slots, threads 32 and up wrote past these arrays
// into the next ones and finally into output[].
#if defined(TEST_THREADS) && TEST_THREADS > 32
#define MARKER_SLOTS TEST_THREADS
#else
#define MARKER_SLOTS 32
#endif
#if !defined(BASELINE_RVV) && SOFTMAX_LEGACY_MAX
static volatile float maxima[MARKER_SLOTS];
static volatile uint32_t max_ready[MARKER_SLOTS];
static volatile float shared_max;
static volatile uint32_t max_published;
#endif
static volatile uint32_t done[MARKER_SLOTS];
volatile uint32_t measurement_start[MARKER_SLOTS], measurement_end[MARKER_SLOTS];
// Keep nonzero float constants in DMEM: this Harvard linker places .rodata in IMEM.
static volatile float check_rtol=0.002f, check_atol=0.00000002f;
static volatile float check_sum_min=0.999f, check_sum_max=1.001f;
KERNEL_PASS_TABLE(MARKER_SLOTS);

__attribute__((noinline)) static void kernel(unsigned tid KERNEL_PARAMS) {
#ifdef BASELINE_RVV
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(a[0], 1);
    for (unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        vmax=RED(vfredmax)(FN(vle32_v)(a+i,vl),vmax,vl);
        i+=vl;
    }
    float maximum=__riscv_vfmv_f_s_f32m1_f32(vmax);
    for (unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        shifted_exp(exps+i,a+i,maximum,vl);
        i+=vl;
    }
    vfloat32m1_t vsum=__riscv_vfmv_v_f_f32m1(0.0f,1);
    for (unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        vsum=RED(vfredusum)(FN(vle32_v)(exps+i,vl),vsum,vl);
        i+=vl;
    }
    float sum=__riscv_vfmv_f_s_f32m1_f32(vsum);
    for (unsigned i=0; i<DATA_N;) {
        size_t vl=SET(DATA_N-i);
        VT v=FN(vle32_v)(exps+i,vl);
        FN(vse32_v)(output+i,FN(vfdiv_vf)(v,sum,vl),vl);
        i+=vl;
    }
#else
    float maximum=a[tid];
#if SOFTMAX_LEGACY_MAX
    for (unsigned i=tid; i<DATA_N; i+=TEST_THREADS)
        if (a[i]>maximum) maximum=a[i];
    maxima[tid]=maximum;
    __asm__ volatile ("" ::: "memory");
    max_ready[tid]=1;
    if (tid==0) {
        for (unsigned t=1; t<TEST_THREADS; t++) {
            while (!max_ready[t]) {}
            if (maxima[t]>maximum) maximum=maxima[t];
        }
        shared_max=maximum;
        __asm__ volatile ("" ::: "memory");
        max_published=1;
    } else {
        while (!max_published) {}
    }
    __asm__ volatile ("" ::: "memory");
    maximum=shared_max;
#else
    for (unsigned i=tid; i<DATA_N; i+=TEST_THREADS)
        maximum=gpu_max_number(maximum,a[i]);
    maximum=gpu_reduce_max_hw(maximum);
#endif
    float sum=0.0f;
    for (unsigned i=tid; i<DATA_N; i+=TEST_THREADS) {
        float e=gpu_exp_approx(a[i]-maximum);
        exps[i]=e;
        sum+=e;
    }
    sum=gpu_reduce_add_hw(sum);
    for (unsigned i=tid; i<DATA_N; i+=TEST_THREADS) output[i]=exps[i]/sum;
#endif
}

int main(void) {
    unsigned tid;
    __asm__ volatile ("csrr %0, mhartid" : "=r"(tid));
    // One pass, or the warm-up pass on the dummy data set and the measured pass (kernel_warmup.h).
    KERNEL_PASSES {
        KERNEL_PASS_BEGIN();
        KERNEL_START[tid]=1;
        __asm__ volatile ("" ::: "memory");
        kernel(tid KERNEL_ARGS);
        __asm__ volatile ("" ::: "memory");
        KERNEL_END[tid]=1;
    }
    KERNEL_WINDOW_END();
#ifndef BASELINE_RVV
    done[tid]=1;
    if (tid!=0) return 0;
    for (unsigned t=1; t<TEST_THREADS; t++) while (!done[t]) {}
#endif
    // Independent real-exp oracle, with a frozen approximation tolerance.
    // Explicit finite/positive checks prevent NaN from silently passing a comparison.
    float sum=0.0f;
    for (unsigned i=0; i<OUTPUTS; i++) {
        union { float f; uint32_t u; } value, reference;
        value.f=output[i]; reference.u=expected[i];
        if ((value.u&0x7f800000U)==0x7f800000U || !(value.f>0.0f) ||
            (reference.u&0x7f800000U)==0x7f800000U)
            return (int)(0x40000000U|(i+1));
        float error=value.f-reference.f;
        if (error<0) error=-error;
        if (error>reference.f*check_rtol+check_atol)
            return (int)(0x40000000U|(i+1));
        sum+=value.f;
    }
    if (sum<check_sum_min || sum>check_sum_max) return (int)0x42000000U;
    return 1;
}
