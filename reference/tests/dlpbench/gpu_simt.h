#ifndef GPU_SIMT_H
#define GPU_SIMT_H

#ifndef GPU_LANES
#define GPU_LANES 4
#endif

#ifndef GPU_WARPS
#define GPU_WARPS 1
#endif

#define GPU_ALWAYS_INLINE static inline __attribute__((always_inline))

GPU_ALWAYS_INLINE void gpu_compiler_barrier(void) {
    __asm__ volatile ("" ::: "memory");
}

// The GPU exposes one RV32 architectural thread per resident warp lane.
// mhartid is the global SIMT thread id.
GPU_ALWAYS_INLINE unsigned int gpu_thread_id(void) {
    unsigned int value;
    __asm__ volatile ("csrr %0, mhartid" : "=r" (value));
    return value;
}

GPU_ALWAYS_INLINE unsigned int gpu_lane_id(void) {
    return gpu_thread_id() % GPU_LANES;
}

GPU_ALWAYS_INLINE unsigned int gpu_warp_id(void) {
    return gpu_thread_id() / GPU_LANES;
}

#define GPU_SHARED_BASE 0x10000000u
#define GPU_SHARED_BYTES 4096u

GPU_ALWAYS_INLINE volatile void *gpu_shared_ptr(unsigned int byte_offset) {
    return (volatile void *)(GPU_SHARED_BASE + byte_offset);
}

GPU_ALWAYS_INLINE float gpu_fma(float acc, float lhs, float rhs) {
    __asm__ volatile (
        "fmadd.s %0, %1, %2, %0\n"
        : "+f" (acc)
        : "f" (lhs), "f" (rhs)
    );
    return acc;
}

// acc = lhs * rhs + addend in a new register (gpu_fma accumulates in place); with addend +0.0 (gpu_fzero) it
// is the first FMA of a zero-initialized accumulator, without writing the zero into every accumulator first.
GPU_ALWAYS_INLINE float gpu_fma_add(float lhs, float rhs, float addend) {
    float acc;
    __asm__ volatile (
        "fmadd.s %0, %1, %2, %3\n"
        : "=f" (acc)
        : "f" (lhs), "f" (rhs), "f" (addend)
    );
    return acc;
}

// +0.0 in an FP register (one fmv.w.x).
GPU_ALWAYS_INLINE float gpu_fzero(void) {
    float zero;
    __asm__ volatile ("fmv.w.x %0, zero" : "=f" (zero));
    return zero;
}

GPU_ALWAYS_INLINE float gpu_dot4_fma(const float *lhs, const float *rhs) {
    float acc = 0.0f;
    acc = gpu_fma(acc, lhs[0], rhs[0]);
    acc = gpu_fma(acc, lhs[1], rhs[1]);
    acc = gpu_fma(acc, lhs[2], rhs[2]);
    acc = gpu_fma(acc, lhs[3], rhs[3]);
    return acc;
}

// Match the Carillon custom FP encodings so the GPU can run the same compiler-
// generated RV32IF instruction stream. EXP uses the normal FP backend, while
// REDUCE synchronizes every live SIMT lane and broadcasts a hardware tree sum (RNE, flags accrued).
GPU_ALWAYS_INLINE float gpu_exp_approx(float x) {
    float y;
    __asm__ volatile (
        ".insn r 0x53, 0, 0x7a, %0, %1, f0\n"
        : "=f" (y)
        : "f" (x)
    );
    return y;
}

GPU_ALWAYS_INLINE float gpu_reduce_add_hw(float local_value) {
    float reduced;
    __asm__ volatile (
        ".insn r 0x53, 0, 0x7b, %0, %1, f0\n"
        : "=f" (reduced)
        : "f" (local_value)
        : "memory"
    );
    return reduced;
}

GPU_ALWAYS_INLINE void gpu_barrier_hw(void) {

    __asm__ volatile (
        ".insn r 0x0b, 0, 0, x0, x0, x0\n"
        ::: "memory"
    );
}

// maximumNumber: numeric operand wins over NaN; both NaNs produce canonical
// qNaN; +0 wins over -0; an sNaN raises NV. Matches RVV vfredmax semantics.
GPU_ALWAYS_INLINE float gpu_max_number(float a, float b) {
    float result;
    __asm__ volatile ("fmax.s %0, %1, %2" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// All live threads in the hardware block must participate in the same
// generation. Returns maximumNumber to every participant; an sNaN raises NV in each participant.
GPU_ALWAYS_INLINE float gpu_reduce_max_hw(float local_value) {
    float result;
    __asm__ volatile (
        ".insn r 0x53, 0, 0x7c, %0, %1, f0\n"
        : "=f"(result) : "f"(local_value) : "memory");
    return result;
}

GPU_ALWAYS_INLINE void gpu_mark_done(
    volatile int *done,
    unsigned int tid,
    int phase
) {
    gpu_compiler_barrier();
    done[tid] = phase;
}

GPU_ALWAYS_INLINE void gpu_wait_phase(volatile int *phase_flag, int phase) {
    while (*phase_flag < phase) {
    }
    gpu_compiler_barrier();
}

GPU_ALWAYS_INLINE void gpu_release_phase(volatile int *phase_flag, int phase) {
    gpu_compiler_barrier();
    *phase_flag = phase;
}

GPU_ALWAYS_INLINE void gpu_wait_all(
    volatile int *done,
    unsigned int thread_count,
    int phase
) {
    for (unsigned int thread = 1U; thread < thread_count; thread++) {
        while (done[thread] < phase) {
        }
    }
    gpu_compiler_barrier();
}

// A deterministic shared-memory collective for the PC-group SIMT bring-up.
// All threads must call it with the same phase. Thread 0 publishes the result
// in scratch[0] and releases the other divergent PC groups afterwards.
GPU_ALWAYS_INLINE float gpu_reduce_add_software(
    float local_value,
    volatile float *scratch,
    volatile int *done,
    volatile int *phase_flag,
    unsigned int tid,
    unsigned int thread_count,
    int phase
) {
    float result;
    scratch[tid] = local_value;
    gpu_mark_done(done, tid, phase);

    if (tid == 0U) {
        float sum = local_value;
        gpu_wait_all(done, thread_count, phase);
        for (unsigned int thread = 1U; thread < thread_count; thread++) {
            sum += scratch[thread];
        }
        scratch[0] = sum;
        gpu_release_phase(phase_flag, phase);
    } else {
        gpu_wait_phase(phase_flag, phase);
    }

    gpu_compiler_barrier();
    result = scratch[0];
    gpu_mark_done(done, tid, phase + 1);
    if (tid == 0U) {
        // Do not let the leader reuse scratch for a later collective until
        // every divergent PC group has consumed the broadcast result.
        gpu_wait_all(done, thread_count, phase + 1);
        gpu_release_phase(phase_flag, phase + 1);
    }
    return result;
}

#endif
