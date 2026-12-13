/* C = A * B for n x n matrices in row-major order, four ways.  Same arithmetic, different
 * memory behaviour and different use of the FMA pipeline: lab4 measures them. */

/* One work-item per element of C; global id 0 is the COLUMN.
 * The threads of a warp then have the same row and neighbouring columns:
 *   a[row*n + k]   the same word for all lanes       -> one memory line
 *   b[k*n + col]   neighbouring words                -> one memory line per four lanes */
__kernel void matmul(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}

/* The same loop with the dimensions swapped: global id 0 is the ROW.
 * Now a[row*n + k] is n words apart from lane to lane: every lane needs a line of its own. */
__kernel void matmul_rowwise(__global const float *a, __global const float *b, __global float *c, int n) {
    int row = get_global_id(0), col = get_global_id(1);
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}

/* Pointer increments instead of index arithmetic (no multiply in the loop). */
__kernel void matmul_pointers(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    __global const float *pa = a + row * n, *pb = b + col;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k, ++pa, pb += n) sum += *pa * *pb;
    c[row * n + col] = sum;
}

/* Four independent partial sums.  "sum += a*b" is a chain: each fmadd.s needs the result of the
 * previous one and the FMA takes five cycles.  Four chains can be in the pipeline at once.
 * (The result differs in the last bits: the additions happen in a different order.)
 * n must be a multiple of 4. */
__kernel void matmul_unrolled(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    __global const float *pa = a + row * n, *pb = b + col;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < n; k += 4, pa += 4, pb += 4 * n) {
        s0 += pa[0] * pb[0];
        s1 += pa[1] * pb[n];
        s2 += pa[2] * pb[2 * n];
        s3 += pa[3] * pb[3 * n];
    }
    c[row * n + col] = (s0 + s1) + (s2 + s3);
}
