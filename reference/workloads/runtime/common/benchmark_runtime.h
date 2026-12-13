#ifndef DLP_BENCHMARK_RUNTIME_H
#define DLP_BENCHMARK_RUNTIME_H

#ifndef BENCH_THREADS
#define BENCH_THREADS 1
#endif
#ifndef BENCH_STACK_BYTES
#define BENCH_STACK_BYTES 1024
#endif
#ifndef BENCH_GUARD_BYTES
#define BENCH_GUARD_BYTES 64
#endif
#ifndef BENCH_HEAP_BYTES
#define BENCH_HEAP_BYTES 4096
#endif
#if BENCH_THREADS < 1 || BENCH_THREADS > 32
#error BENCH_THREADS must be in1..32
#endif
#if BENCH_STACK_BYTES < 256 || BENCH_STACK_BYTES % 64
#error BENCH_STACK_BYTES must be a multiple of64 and at least256
#endif
#if BENCH_GUARD_BYTES < 16 || BENCH_GUARD_BYTES % 16 || BENCH_GUARD_BYTES >= BENCH_STACK_BYTES
#error invalid bottom-of-stack guard
#endif
#if BENCH_HEAP_BYTES < 0 || BENCH_HEAP_BYTES % 64
#error BENCH_HEAP_BYTES must be a nonnegative multiple of64
#endif

#define BENCH_PASS 1
#define BENCH_BAD_ARGUMENT 0x20000001
#define BENCH_GUARD_FAILURE 0x20000002
#define BENCH_ZERO_STATUS_FAILURE 0x20000003
#define BENCH_GUARD_PATTERN 0xa5a5a5a5

#ifndef __ASSEMBLER__
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
extern uint32_t measurement_start[BENCH_THREADS], measurement_end[BENCH_THREADS];
extern uint32_t bench_status[BENCH_THREADS], bench_finished[BENCH_THREADS];
extern uint32_t bench_barrier_generation[BENCH_THREADS];
extern const uint32_t bench_participants, bench_guard_pattern;

unsigned bench_thread_id(void);
void bench_bootstrap(unsigned tid);
int bench_barrier(unsigned tid, uint32_t generation);
void bench_roi_begin(unsigned tid);
void bench_roi_end(unsigned tid);
uintptr_t bench_stack_top_for(unsigned tid);
int bench_guard_ok(unsigned tid);
unsigned bench_finish(unsigned tid, unsigned status);
void *bench_alloc(size_t bytes, size_t alignment);
int bench_arena_seal(void);
void *bench_memcpy(void *destination, const void *source, size_t bytes);
void *bench_memmove(void *destination, const void *source, size_t bytes);
void *bench_memset(void *destination, int byte, size_t bytes);

#ifdef BENCH_HOST_TEST
void bench_host_prepare_thread(unsigned tid);
void bench_host_corrupt_guard(unsigned tid);
#endif
#ifdef __cplusplus
}
#endif
#endif
#endif
