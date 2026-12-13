/* simt_cl.h -- OpenCL C on the SIMT core.
 *
 * A kernel file (.cl) is compiled as C with this header included first (simtcc does that).
 * It supplies what OpenCL C adds to C99 for the subset this project supports:
 *
 *   qualifiers     __kernel, __global, __local, __constant, __private (and without "__")
 *   types          uchar, ushort, uint, ulong, size_t, bool
 *   work-items     get_global_id, get_global_size, get_local_id, get_local_size,
 *                  get_group_id, get_num_groups, get_work_dim, get_global_offset
 *   synchronization barrier, mem_fence
 *   math           fabs fmin fmax fma mad sqrt rsqrt exp tanh floor ceil trunc, min max clamp, step
 *   extensions     simt_reduce_add / simt_reduce_max (hardware collectives),
 *                  simt_user_op (your own RTL operators), simt_printf
 *
 * Not supported: vector types (float4 ...), images, double (the core has no D extension;
 * unsuffixed constants like 0.5 are single precision, as in OpenCL C without cl_khr_fp64),
 * 64-bit `long` (here `long` is 32 bits), atomics, printf with %f.
 *
 * Reading this file is part of lab2: nothing here is magic.
 */
#ifndef SIMT_CL_H
#define SIMT_CL_H
#include <stdbool.h>
#include <stdint.h>
#include "simt.h"
#include "simt_launch.h"

#define __OPENCL_VERSION__ 120
#define __OPENCL_C_VERSION__ 120
#define CL_VERSION_1_0 100
#define CL_VERSION_1_1 110
#define CL_VERSION_1_2 120
#define __SIMT__ 1

/* ---- qualifiers ----------------------------------------------------------------------------
 * Address spaces: the core has ONE memory, so __global/__local/__private only document intent.
 * __kernel marks an entry point: simtcc finds kernels by this section attribute and generates
 * one launcher per kernel (build/.../<program>_gen.c -- read it!). */
#define __kernel __attribute__((section(".text.simt_kernel")))
#define kernel __kernel
#define __global
#define global
#define __local
#define local
#define __private
#define private
#define __constant const
#define constant const
#define __read_only
#define read_only
#define __write_only
#define write_only
#define __read_write
#define read_write

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;

/* ---- work-item functions ---------------------------------------------------------------------
 * The global id of the work-item a thread is executing lives in three callee-saved registers
 * that the compiler is told never to use for anything else (-ffixed-s9/s10/s11).  So
 * get_global_id() is a register read: no memory access, no call.  The launcher (generated
 * code, see SIMT_FOR_EACH_WORK_ITEM below) advances them. */
register unsigned int __simt_gid0 __asm__("s11");
register unsigned int __simt_gid1 __asm__("s10");
register unsigned int __simt_gid2 __asm__("s9");

extern const simt_launch_t __simt_launch;   /* written by the host before every launch */

SIMT_INLINE size_t get_global_id(uint d) { return d == 0 ? __simt_gid0 : d == 1 ? __simt_gid1 : d == 2 ? __simt_gid2 : 0; }
SIMT_INLINE size_t get_global_size(uint d) { return d < 3 ? __simt_launch.gsize[d] : 1; }
SIMT_INLINE size_t get_global_offset(uint d) { (void)d; return 0; }
SIMT_INLINE uint get_work_dim(void) { return __simt_launch.dim; }
/* One work-group is one "wave" of the participating hardware threads (stride schedule, 1-D):
 * the local id is the thread id, the group id counts the waves. */
SIMT_INLINE size_t get_local_id(uint d) { return d == 0 ? simt_thread_id() : 0; }
SIMT_INLINE size_t get_local_size(uint d) { return d == 0 ? __simt_launch.threads : 1; }
SIMT_INLINE size_t get_group_id(uint d) { return d == 0 ? __simt_gid0 >> __simt_launch.tshift : 0; }
SIMT_INLINE size_t get_num_groups(uint d) {
    return d == 0 ? (__simt_launch.gsize[0] + __simt_launch.threads - 1) >> __simt_launch.tshift : 1;
}

/* ---- synchronization ---------------------------------------------------------------------- */
#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2
SIMT_INLINE void barrier(uint flags) { (void)flags; simt_barrier(); }
SIMT_INLINE void mem_fence(uint flags) { (void)flags; simt_fence(); }

/* ---- math: each of these is one or two instructions of the core ----------------------------- */
SIMT_INLINE float fabs(float x) { return simt_fabs(x); }
SIMT_INLINE float fmin(float a, float b) { return simt_fmin(a, b); }
SIMT_INLINE float fmax(float a, float b) { return simt_fmax(a, b); }
SIMT_INLINE float fma(float a, float b, float c) { return simt_fma(a, b, c); }
SIMT_INLINE float mad(float a, float b, float c) { return simt_fma(a, b, c); }
SIMT_INLINE float sqrt(float x) { return simt_sqrt(x); }
SIMT_INLINE float rsqrt(float x) { return 1.0f / simt_sqrt(x); }
SIMT_INLINE float exp(float x) { return simt_exp(x); }
SIMT_INLINE float tanh(float x) { return 1.0f - 2.0f / (simt_exp(2.0f * x) + 1.0f); }
SIMT_INLINE float step(float edge, float x) { return x < edge ? 0.0f : 1.0f; }

/* Rounding to an integral value through the float-to-int conversions (exact below 2^23). */
SIMT_INLINE float trunc(float x) { return simt_fabs(x) < 8388608.0f ? (float)(int)x : x; }
SIMT_INLINE float floor(float x) {
    float t = trunc(x);
    return t > x ? t - 1.0f : t;
}
SIMT_INLINE float ceil(float x) {
    float t = trunc(x);
    return t < x ? t + 1.0f : t;
}

/* min/max/clamp for floats (fmin.s/fmax.s) and integers (branch-free: a taken/not-taken
 * decision that differs between the threads of a warp splits the warp, see lab1). */
SIMT_INLINE int __simt_imin(int a, int b) { return b ^ ((a ^ b) & -(a < b)); }
SIMT_INLINE int __simt_imax(int a, int b) { return a ^ ((a ^ b) & -(a < b)); }
SIMT_INLINE uint __simt_umin(uint a, uint b) { return b ^ ((a ^ b) & -(uint)(a < b)); }
SIMT_INLINE uint __simt_umax(uint a, uint b) { return a ^ ((a ^ b) & -(uint)(a < b)); }
#define min(a, b) _Generic((a) + (b), float: simt_fmin, unsigned int: __simt_umin, default: __simt_imin)((a), (b))
#define max(a, b) _Generic((a) + (b), float: simt_fmax, unsigned int: __simt_umax, default: __simt_imax)((a), (b))
#define clamp(x, lo, hi) min(max((x), (lo)), (hi))

/* ---- the launcher loop (used only by generated code) -------------------------------------------
 * Which work-items does hardware thread `tid` execute?
 *
 *   stride (default)  tid, tid+T, tid+2T, ...   neighbouring threads get neighbouring items, so
 *                                               the four lanes of a slice touch one memory line
 *   block             a contiguous chunk         what a multi-core CPU runtime would do
 *
 * (T = participating threads.)  lab2 measures the difference.  BODY is the kernel call. */
#define SIMT_FOR_EACH_WORK_ITEM_1D(L, tid, BODY)                                              \
    do {                                                                                      \
        unsigned __first = (tid), __step = (L)->threads, __end = (L)->gsize[0];               \
        if ((L)->schedule == SIMT_SCHEDULE_BLOCK) {                                           \
            __first = (tid) * (L)->chunk;                                                     \
            __step = 1;                                                                       \
            if (__first + (L)->chunk < __end) __end = __first + (L)->chunk;                   \
        }                                                                                     \
        __simt_gid1 = 0;                                                                      \
        __simt_gid2 = 0;                                                                      \
        for (__simt_gid0 = __first; __simt_gid0 < __end; __simt_gid0 += __step) { BODY; }     \
    } while (0)

/* 2-D and 3-D: the work-items are numbered x-fastest and dealt out the same way.  The ids are
 * advanced with carries -- no division anywhere (the core has no divider): the same carry loop
 * also turns a thread's first linear index into (x, y, z). */
#define SIMT_FOR_EACH_WORK_ITEM_ND(L, tid, BODY)                                              \
    do {                                                                                      \
        const unsigned __gx = (L)->gsize[0], __gy = (L)->gsize[1], __gz = (L)->gsize[2];      \
        unsigned __step = (L)->threads, __left = ~0u, __x = (tid), __y = 0, __z = 0;          \
        if ((L)->schedule == SIMT_SCHEDULE_BLOCK) {                                           \
            __x = (tid) * (L)->chunk;                                                         \
            __step = 1;                                                                       \
            __left = (L)->chunk;                                                              \
        }                                                                                     \
        for (;; __x += __step) {                                                              \
            while (__x >= __gx) {                                                             \
                __x -= __gx;                                                                  \
                if (++__y >= __gy) { __y = 0; ++__z; }                                        \
            }                                                                                 \
            if (__z >= __gz || __left-- == 0) break;                                          \
            __simt_gid0 = __x; __simt_gid1 = __y; __simt_gid2 = __z;                          \
            BODY;                                                                             \
        }                                                                                     \
    } while (0)

/* Reinterpret an argument word as a float (fmv.w.x). */
SIMT_INLINE float __simt_word_to_float(unsigned word) {
    union { unsigned u; float f; } bits = {word};
    return bits.f;
}

#endif
