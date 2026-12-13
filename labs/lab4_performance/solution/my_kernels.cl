/* lab4, reference solutions. */

/* Two rows of C per work-item: b[k][col] is loaded once and feeds two multiply-adds, so there
 * are 3 loads per 2 FMAs instead of 4, and the loop overhead is shared as well.  Half of the
 * work-items (odd rows) have nothing to do; they leave at once. */
__kernel void matmul_two_rows(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    if (row & 1) return;
    __global const float *a0 = a + row * n, *a1 = a0 + n, *pb = b + col;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = 0; k < n; ++k, pb += n) {
        float bk = *pb;
        s0 += a0[k] * bk;
        s1 += a1[k] * bk;
    }
    c[row * n + col] = s0;
    c[(row + 1) * n + col] = s1;
}

/* Four rows per work-item and the k loop unrolled by two: 8 partial sums in registers, 6 loads
 * per 8 FMAs.  n must be a multiple of 4. */
__kernel void matmul_four_rows(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    if (row & 3) return;
    __global const float *a0 = a + row * n, *a1 = a0 + n, *a2 = a1 + n, *a3 = a2 + n, *pb = b + col;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int k = 0; k < n; k += 2, pb += 2 * n) {
        float b0 = pb[0], b1 = pb[n];
        s0 += a0[k] * b0;  t0 += a0[k + 1] * b1;
        s1 += a1[k] * b0;  t1 += a1[k + 1] * b1;
        s2 += a2[k] * b0;  t2 += a2[k + 1] * b1;
        s3 += a3[k] * b0;  t3 += a3[k + 1] * b1;
    }
    c[row * n + col] = s0 + t0;
    c[(row + 1) * n + col] = s1 + t1;
    c[(row + 2) * n + col] = s2 + t2;
    c[(row + 3) * n + col] = s3 + t3;
}
