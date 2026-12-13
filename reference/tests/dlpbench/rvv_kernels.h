#ifndef RVV_KERNELS_H
#define RVV_KERNELS_H

#include <stddef.h>
#include <riscv_vector.h>

#define RVV_KERNEL_ALWAYS_INLINE static inline __attribute__((always_inline))

// Standard-RVV 4x4 outer-product tile. B remains column-major to preserve the
// common benchmark data layout, so each vlse32 gathers one logical B row.
RVV_KERNEL_ALWAYS_INLINE void rvv_gemm4x4_outer_store_f32m1(
    float *out,
    const float *a,
    const float *b_cols,
    size_t vl
) {
    const ptrdiff_t b_row_stride = 4 * (ptrdiff_t)sizeof(float);
    vfloat32m1_t acc0 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t acc1 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t acc2 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t acc3 = __riscv_vfmv_v_f_f32m1(0.0f, vl);

    {
        vfloat32m1_t b_row = __riscv_vlse32_v_f32m1(&b_cols[0], b_row_stride, vl);
        const float a0 = a[0];
        const float a1 = a[4];
        const float a2 = a[8];
        const float a3 = a[12];
        acc0 = __riscv_vfmacc_vf_f32m1(acc0, a0, b_row, vl);
        acc1 = __riscv_vfmacc_vf_f32m1(acc1, a1, b_row, vl);
        acc2 = __riscv_vfmacc_vf_f32m1(acc2, a2, b_row, vl);
        acc3 = __riscv_vfmacc_vf_f32m1(acc3, a3, b_row, vl);
    }
    {
        vfloat32m1_t b_row = __riscv_vlse32_v_f32m1(&b_cols[1], b_row_stride, vl);
        const float a0 = a[1];
        const float a1 = a[5];
        const float a2 = a[9];
        const float a3 = a[13];
        acc0 = __riscv_vfmacc_vf_f32m1(acc0, a0, b_row, vl);
        acc1 = __riscv_vfmacc_vf_f32m1(acc1, a1, b_row, vl);
        acc2 = __riscv_vfmacc_vf_f32m1(acc2, a2, b_row, vl);
        acc3 = __riscv_vfmacc_vf_f32m1(acc3, a3, b_row, vl);
    }
    {
        vfloat32m1_t b_row = __riscv_vlse32_v_f32m1(&b_cols[2], b_row_stride, vl);
        const float a0 = a[2];
        const float a1 = a[6];
        const float a2 = a[10];
        const float a3 = a[14];
        acc0 = __riscv_vfmacc_vf_f32m1(acc0, a0, b_row, vl);
        acc1 = __riscv_vfmacc_vf_f32m1(acc1, a1, b_row, vl);
        acc2 = __riscv_vfmacc_vf_f32m1(acc2, a2, b_row, vl);
        acc3 = __riscv_vfmacc_vf_f32m1(acc3, a3, b_row, vl);
    }
    {
        vfloat32m1_t b_row = __riscv_vlse32_v_f32m1(&b_cols[3], b_row_stride, vl);
        const float a0 = a[3];
        const float a1 = a[7];
        const float a2 = a[11];
        const float a3 = a[15];
        acc0 = __riscv_vfmacc_vf_f32m1(acc0, a0, b_row, vl);
        acc1 = __riscv_vfmacc_vf_f32m1(acc1, a1, b_row, vl);
        acc2 = __riscv_vfmacc_vf_f32m1(acc2, a2, b_row, vl);
        acc3 = __riscv_vfmacc_vf_f32m1(acc3, a3, b_row, vl);
    }

    __riscv_vse32_v_f32m1(&out[0], acc0, vl);
    __riscv_vse32_v_f32m1(&out[4], acc1, vl);
    __riscv_vse32_v_f32m1(&out[8], acc2, vl);
    __riscv_vse32_v_f32m1(&out[12], acc3, vl);
}

// Fixed-work 8x4 GEMM used to compare four- and eight-lane RVV cores. Vector
// lanes span rows, so VLEN=128 executes two row groups while VLEN=256 executes
// all eight rows in one group. Both configurations calculate identical data.
RVV_KERNEL_ALWAYS_INLINE void rvv_gemm8x4_row_store_f32m1(
    float *out,
    const float *a,
    const float *b_cols
) {
    const ptrdiff_t row_stride = 4 * (ptrdiff_t)sizeof(float);
    size_t row = 0;

    while (row < 8) {
        const size_t vl = __riscv_vsetvl_e32m1(8 - row);
        vfloat32m1_t acc0 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t acc1 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t acc2 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t acc3 = __riscv_vfmv_v_f_f32m1(0.0f, vl);

        {
            vfloat32m1_t a_col =
                __riscv_vlse32_v_f32m1(&a[(row * 4) + 0], row_stride, vl);
            acc0 = __riscv_vfmacc_vf_f32m1(acc0, b_cols[0], a_col, vl);
            acc1 = __riscv_vfmacc_vf_f32m1(acc1, b_cols[4], a_col, vl);
            acc2 = __riscv_vfmacc_vf_f32m1(acc2, b_cols[8], a_col, vl);
            acc3 = __riscv_vfmacc_vf_f32m1(acc3, b_cols[12], a_col, vl);
        }
        {
            vfloat32m1_t a_col =
                __riscv_vlse32_v_f32m1(&a[(row * 4) + 1], row_stride, vl);
            acc0 = __riscv_vfmacc_vf_f32m1(acc0, b_cols[1], a_col, vl);
            acc1 = __riscv_vfmacc_vf_f32m1(acc1, b_cols[5], a_col, vl);
            acc2 = __riscv_vfmacc_vf_f32m1(acc2, b_cols[9], a_col, vl);
            acc3 = __riscv_vfmacc_vf_f32m1(acc3, b_cols[13], a_col, vl);
        }
        {
            vfloat32m1_t a_col =
                __riscv_vlse32_v_f32m1(&a[(row * 4) + 2], row_stride, vl);
            acc0 = __riscv_vfmacc_vf_f32m1(acc0, b_cols[2], a_col, vl);
            acc1 = __riscv_vfmacc_vf_f32m1(acc1, b_cols[6], a_col, vl);
            acc2 = __riscv_vfmacc_vf_f32m1(acc2, b_cols[10], a_col, vl);
            acc3 = __riscv_vfmacc_vf_f32m1(acc3, b_cols[14], a_col, vl);
        }
        {
            vfloat32m1_t a_col =
                __riscv_vlse32_v_f32m1(&a[(row * 4) + 3], row_stride, vl);
            acc0 = __riscv_vfmacc_vf_f32m1(acc0, b_cols[3], a_col, vl);
            acc1 = __riscv_vfmacc_vf_f32m1(acc1, b_cols[7], a_col, vl);
            acc2 = __riscv_vfmacc_vf_f32m1(acc2, b_cols[11], a_col, vl);
            acc3 = __riscv_vfmacc_vf_f32m1(acc3, b_cols[15], a_col, vl);
        }

        __riscv_vsse32_v_f32m1(
            &out[(row * 4) + 0], row_stride, acc0, vl
        );
        __riscv_vsse32_v_f32m1(
            &out[(row * 4) + 1], row_stride, acc1, vl
        );
        __riscv_vsse32_v_f32m1(
            &out[(row * 4) + 2], row_stride, acc2, vl
        );
        __riscv_vsse32_v_f32m1(
            &out[(row * 4) + 3], row_stride, acc3, vl
        );

        row += vl;
    }
}

// Native 32x32 RVV mapping. Four adjacent output columns live in one vector;
// A is scalar-broadcast while each contiguous B row segment is reused by the
// four physical vector lanes.
RVV_KERNEL_ALWAYS_INLINE void rvv_gemm32_store_f32m1(
    float *out,
    const float *a,
    const float *b
) {
    for (size_t row = 0; row < 32; row++) {
        for (size_t col = 0; col < 32;) {
            const size_t vl = __riscv_vsetvl_e32m1(32 - col);
            vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            for (size_t k = 0; k < 32; k++) {
                vfloat32m1_t b_values = __riscv_vle32_v_f32m1(
                    &b[(k * 32) + col], vl);
                acc = __riscv_vfmacc_vf_f32m1(
                    acc, a[(row * 32) + k], b_values, vl);
            }
            __riscv_vse32_v_f32m1(&out[(row * 32) + col], acc, vl);
            col += vl;
        }
    }
}

#endif
