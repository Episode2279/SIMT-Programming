/* lab2, part 2, reference solution: a dot product with work-groups.
 *
 * OpenCL has no "return value" of a kernel; a reduction is written as:
 *   every work-group produces ONE partial result, the host (or a second kernel) adds them.
 * Here a work-group is one wave of the hardware threads (get_local_size(0) of them).
 */

/* Portable OpenCL: __local scratch memory and barriers. */
__kernel void dot_local(__global const float *x, __global const float *y, __global float *group_sums,
                        __local float *scratch) {
    uint l = get_local_id(0);
    size_t i = get_global_id(0);
    scratch[l] = x[i] * y[i];
    barrier(CLK_LOCAL_MEM_FENCE);                 /* every product of this group is in scratch */
    if (l == 0) {
        float sum = 0.0f;
        for (uint t = 0; t < get_local_size(0); ++t) sum += scratch[t];
        group_sums[get_group_id(0)] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);                 /* nobody starts the next group before the sum is read */
}

/* With the hardware collective of this core: the sum over the group is one instruction. */
__kernel void dot_collective(__global const float *x, __global const float *y, __global float *group_sums) {
    size_t i = get_global_id(0);
    float sum = simt_reduce_add(x[i] * y[i]);
    if (get_local_id(0) == 0) group_sums[get_group_id(0)] = sum;
}

/* No synchronisation at all: each THREAD accumulates privately over all its work-items...
 * which OpenCL C cannot express, because a kernel instance is one work-item.  The usual
 * trick is to give each work-item a strip of the data instead of one element: */
__kernel void dot_strips(__global const float *x, __global const float *y, __global float *strip_sums, int n) {
    int first = get_global_id(0), strips = get_global_size(0);
    float sum = 0.0f;
    for (int i = first; i < n; i += strips) sum += x[i] * y[i];    /* strip = every strips-th element */
    strip_sums[first] = sum;
}
