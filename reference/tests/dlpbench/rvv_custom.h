#ifndef RVV_CUSTOM_H
#define RVV_CUSTOM_H

#include <riscv_vector.h>

#define RVV_CUSTOM_ALWAYS_INLINE static inline __attribute__((always_inline))

// The strict standalone V profile reserves standard OP-V for the ISA's
// widening FMA operations; research operations use the custom-0 opcode.
#if RVV_STANDARD_OPCODE_MAP
#define RVV_CUSTOM_EXP_V8_V1 ".word 0xf210140b\n"
#define RVV_CUSTOM_DOT_V8_V1_V2 ".word 0xf620940b\n"
#else
#define RVV_CUSTOM_EXP_V8_V1 ".word 0xf2101457\n"
#define RVV_CUSTOM_DOT_V8_V1_V2 ".word 0xf6209457\n"
#endif

// Research extension, not an official RVV intrinsic:
//   vfexp.approx.v vd, vs2
// Encoded as opcode=0x57, funct3=001, funct6=111100, vm=1, vs1=0.
//
// Research extension:
//   vfdot4.vv vd, vs1, vs2
// Encoded as opcode=0x57, funct3=001, funct6=111101, vm=1.
// The current RTL defines this as a 4-lane/m1 AI primitive:
//   vd[0] = sum(vs1[i] * vs2[i]), i=0..3.
RVV_CUSTOM_ALWAYS_INLINE size_t rvv_custom_setvl_e32m1(size_t avl) {
    size_t vl;
    __asm__ volatile (
        "vsetvli %0, %1, e32, m1, ta, ma\n"
        : "=r" (vl)
        : "r" (avl)
    );
    return vl;
}

// Load four FP32 elements, evaluate custom exp, and store the result. Keeping this as one
// helper avoids unsupported vector-register move instructions in the current toy RVV core.
RVV_CUSTOM_ALWAYS_INLINE void rvv_exp_approx_store_f32m1(
    float *out,
    const float *x,
    size_t vl
) {
    __asm__ volatile (
        "vsetvli zero, %1, e32, m1, ta, ma\n"
        "vle32.v v1, (%2)\n"
        RVV_CUSTOM_EXP_V8_V1
        "vse32.v v8, (%0)\n"
        :
        : "r" (out), "r" (vl), "r" (x)
        : "v1", "v8", "memory"
    );
}

RVV_CUSTOM_ALWAYS_INLINE void rvv_dot4_row4_store_f32m1(
    float *out,
    const float *row,
    const float *col0,
    const float *col1,
    const float *col2,
    const float *col3,
    size_t vl
) {
    float dot0;
    float dot1;
    float dot2;
    float dot3;

    __asm__ volatile (
        "vsetvli zero, %[vl], e32, m1, ta, ma\n"
        "vle32.v v1, (%[row])\n"
        "vle32.v v2, (%[col0])\n"
        RVV_CUSTOM_DOT_V8_V1_V2
        "vfmv.f.s %[dot0], v8\n"
        "vle32.v v2, (%[col1])\n"
        RVV_CUSTOM_DOT_V8_V1_V2
        "vfmv.f.s %[dot1], v8\n"
        "vle32.v v2, (%[col2])\n"
        RVV_CUSTOM_DOT_V8_V1_V2
        "vfmv.f.s %[dot2], v8\n"
        "vle32.v v2, (%[col3])\n"
        RVV_CUSTOM_DOT_V8_V1_V2
        "vfmv.f.s %[dot3], v8\n"
        : [dot0] "=f" (dot0),
          [dot1] "=f" (dot1),
          [dot2] "=f" (dot2),
          [dot3] "=f" (dot3)
        : [row] "r" (row),
          [col0] "r" (col0),
          [col1] "r" (col1),
          [col2] "r" (col2),
          [col3] "r" (col3),
          [vl] "r" (vl)
        : "v1", "v2", "v8", "memory"
    );

    out[0] = dot0;
    out[1] = dot1;
    out[2] = dot2;
    out[3] = dot3;
}

#endif
