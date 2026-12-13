/* lab4: your matrix-multiply kernels.  Signature (a, b, c, n) and a 2-D range of n x n
 * work-items, like examples/opencl/matmul.cl -- bench.py picks them up automatically.
 * A work-item that has nothing to do must simply return. */

/* TODO (task 3): two rows of C per work-item.
 * Work-item (col, row) with an EVEN row computes c[row][col] and c[row+1][col]; work-items with
 * an odd row return immediately.  The value b[k][col] is then loaded once and used twice. */
__kernel void matmul_two_rows(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    /* remove the next four lines: they are the plain kernel, so that the file works as delivered */
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}
