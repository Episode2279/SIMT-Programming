/* Kernels of the regression tests (tests/test_cl.py): one per runtime feature. */

__kernel void ids1d(__global int *out) {
    size_t i = get_global_id(0);
    out[i] = (int)(i | (get_local_id(0) << 16) | (get_group_id(0) << 24));
}

__kernel void ids2d(__global int *out) {
    int x = get_global_id(0), y = get_global_id(1);
    out[y * (int)get_global_size(0) + x] = (y << 16) | x;
}

__kernel void ids3d(__global int *out) {
    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
    int w = get_global_size(0), h = get_global_size(1);
    out[(z * h + y) * w + x] = (z << 20) | (y << 10) | x;
}

__kernel void scale(__global float *v, float factor, int add, uint count) {
    uint i = get_global_id(0);
    if (i < count) v[i] = v[i] * factor + (float)add;
}

/* Work-group sum the portable OpenCL way: local memory and two barriers. */
__kernel void sum_local(__global const float *x, __global float *out, __local float *scratch) {
    uint l = get_local_id(0);
    scratch[l] = x[get_global_id(0)];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) {
        float sum = 0.0f;
        for (uint i = 0; i < get_local_size(0); ++i) sum += scratch[i];
        out[get_group_id(0)] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);     /* before the next work-group reuses scratch */
}

/* The same with the hardware collective: one instruction sums over all live threads. */
__kernel void sum_hw(__global const float *x, __global float *out) {
    float sum = simt_reduce_add(x[get_global_id(0)]);
    if (get_local_id(0) == 0) out[get_group_id(0)] = sum;
}

__kernel void max_hw(__global const float *x, __global float *out) {
    float m = simt_reduce_max(x[get_global_id(0)]);
    if (get_local_id(0) == 0) out[get_group_id(0)] = m;
}

__kernel void math(__global const float *x, __global float *out) {
    uint i = get_global_id(0);
    float v = x[i];
    out[8 * i + 0] = exp(v);
    out[8 * i + 1] = sqrt(fabs(v));
    out[8 * i + 2] = fmax(v, 0.0f);
    out[8 * i + 3] = fmin(v, 0.5f);
    out[8 * i + 4] = floor(v);
    out[8 * i + 5] = ceil(v);
    out[8 * i + 6] = tanh(v);
    out[8 * i + 7] = clamp(v, -1.0f, 1.0f) + (float)max((int)i, 3) + (float)min((int)i, 5);
}

__kernel void divide(__global int *v, int divisor) {
    uint i = get_global_id(0);
    v[i] = v[i] / divisor + v[i] % divisor;
}

__kernel void gemm(__global const float *a, __global const float *b, __global float *c, int n) {
    int col = get_global_id(0), row = get_global_id(1);
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}
