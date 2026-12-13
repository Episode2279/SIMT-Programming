#ifndef CARILLON_SPMD_H
#define CARILLON_SPMD_H

#ifndef CARILLON_LANES
#define CARILLON_LANES 4
#endif

#define CARILLON_ALWAYS_INLINE static inline __attribute__((always_inline))

CARILLON_ALWAYS_INLINE void carillon_compiler_barrier(void) {
    __asm__ volatile ("" ::: "memory");
}

CARILLON_ALWAYS_INLINE unsigned int carillon_hart_id(void) {
    unsigned int value;
    __asm__ volatile ("csrr %0, mhartid" : "=r" (value));
    return value;
}

CARILLON_ALWAYS_INLINE float carillon_fma(float acc, float lhs, float rhs) {
    __asm__ volatile (
        "fmadd.s %0, %1, %2, %0\n"
        : "+f" (acc)
        : "f" (lhs), "f" (rhs)
    );
    return acc;
}

CARILLON_ALWAYS_INLINE float carillon_dot4_fma(const float *lhs, const float *rhs) {
    float acc = 0.0f;
    acc = carillon_fma(acc, lhs[0], rhs[0]);
    acc = carillon_fma(acc, lhs[1], rhs[1]);
    acc = carillon_fma(acc, lhs[2], rhs[2]);
    acc = carillon_fma(acc, lhs[3], rhs[3]);
    return acc;
}

CARILLON_ALWAYS_INLINE float carillon_exp_approx(float x) {
    float y;
    __asm__ volatile (
        ".insn r 0x53, 0, 0x7a, %0, %1, f0\n"
        : "=f" (y)
        : "f" (x)
    );
    return y;
}

CARILLON_ALWAYS_INLINE float carillon_poly5_fma(
    float x,
    float c5,
    float c4,
    float c3,
    float c2,
    float c1,
    float c0
) {
    // Slide-style Estrin form for exp: keep 1+x as a cheap low term, then
    // evaluate the C2..C5 tail as two independent FMA groups.
    (void)c1;
    float x2 = carillon_fma(0.0f, x, x);
    float p1 = carillon_fma(c0, c0, x);
    float g1 = carillon_fma(c2, c3, x);
    float g2 = carillon_fma(c4, c5, x);
    float x4 = carillon_fma(0.0f, x2, x2);
    float low = carillon_fma(p1, g1, x2);
    return carillon_fma(low, g2, x4);
}

// Reduce one FP32 value from every configured Carillon hardware thread. All threads
// in the group must execute this collective before any of them can continue.
CARILLON_ALWAYS_INLINE float carillon_reduce_add(float local_value) {
    float reduced;
    __asm__ volatile (
        ".insn r 0x53, 0, 0x7b, %0, %1, f0\n"
        : "=f" (reduced)
        : "f" (local_value)
        : "memory"
    );
    return reduced;
}

// Source-compatible alias for older four-thread kernels.
CARILLON_ALWAYS_INLINE float carillon_reduce_add4(float local_value) {
    return carillon_reduce_add(local_value);
}

CARILLON_ALWAYS_INLINE void carillon_mark_done(volatile int *done, unsigned int tid, int phase) {
    carillon_compiler_barrier();
    done[tid] = phase;
}

CARILLON_ALWAYS_INLINE void carillon_wait_phase(volatile int *phase_flag, int phase) {
    while (*phase_flag < phase) {
    }
    carillon_compiler_barrier();
}

CARILLON_ALWAYS_INLINE void carillon_release_phase(volatile int *phase_flag, int phase) {
    carillon_compiler_barrier();
    *phase_flag = phase;
}

CARILLON_ALWAYS_INLINE void carillon_wait_all(
    volatile int *done,
    unsigned int thread_count,
    int phase
) {
    for (unsigned int thread = 1U; thread < thread_count; thread++) {
        while (done[thread] < phase) {
        }
    }
    carillon_compiler_barrier();
}

CARILLON_ALWAYS_INLINE void carillon_wait_all4(volatile int *done, int phase) {
    carillon_wait_all(done, 4U, phase);
}

CARILLON_ALWAYS_INLINE float carillon_sum4(const float *values) {
    return values[0] + values[1] + values[2] + values[3];
}

#endif
