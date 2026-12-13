#include "benchmark_runtime.h"

#define BENCH_STRINGIFY_INNER(x) #x
#define BENCH_STRINGIFY(x) BENCH_STRINGIFY_INNER(x)
#ifdef __riscv
__asm__(".globl __bench_runtime_threads\n.set __bench_runtime_threads," BENCH_STRINGIFY(BENCH_THREADS) "\n"
        ".globl __bench_runtime_stack_bytes\n.set __bench_runtime_stack_bytes," BENCH_STRINGIFY(BENCH_STACK_BYTES) "\n"
        ".globl __bench_runtime_guard_bytes\n.set __bench_runtime_guard_bytes," BENCH_STRINGIFY(BENCH_GUARD_BYTES) "\n"
        ".globl __bench_runtime_heap_bytes\n.set __bench_runtime_heap_bytes," BENCH_STRINGIFY(BENCH_HEAP_BYTES) "\n");
#endif

uint32_t measurement_start[BENCH_THREADS], measurement_end[BENCH_THREADS];
uint32_t bench_status[BENCH_THREADS], bench_finished[BENCH_THREADS];
uint32_t bench_barrier_generation[BENCH_THREADS];
const uint32_t bench_participants=BENCH_THREADS, bench_guard_pattern=BENCH_GUARD_PATTERN;
/* This initialized-data flag must NOT be cleared alongside the BSS it guards. */
static uint32_t bench_boot_ready __attribute__((section(".data.bench")))=0;
static uintptr_t arena_cursor;
/* Volatile word storage also prevents LLVM narrowing this private flag to an
 * unsigned byte load, which is not in the three-core common scalar ISA. */
static volatile uint32_t arena_sealed;

#ifdef BENCH_HOST_TEST
static _Thread_local unsigned host_tid;
static uint32_t host_stacks[BENCH_THREADS][BENCH_STACK_BYTES/4];
static unsigned char host_heap[BENCH_HEAP_BYTES ? BENCH_HEAP_BYTES : 1] __attribute__((aligned(64)));
#else
extern uint32_t __bench_stack_top[], __bench_bss_start[], __bench_bss_end[];
extern unsigned char __bench_heap_start[], __bench_heap_end[];
#endif

static void compiler_barrier(void) { __asm__ volatile("" ::: "memory"); }
static void store_release(uint32_t *address, uint32_t value) {
#ifdef __riscv
    compiler_barrier(); *(volatile uint32_t *)address=value;
#else
    __atomic_store_n(address,value,__ATOMIC_RELEASE);
#endif
}
static uint32_t load_acquire(const uint32_t *address) {
#ifdef __riscv
    uint32_t value=*(const volatile uint32_t *)address; compiler_barrier(); return value;
#else
    return __atomic_load_n(address,__ATOMIC_ACQUIRE);
#endif
}

unsigned bench_thread_id(void) {
#ifdef __riscv
    unsigned tid; __asm__ volatile("csrr %0,mhartid":"=r"(tid)); return tid;
#elif defined(BENCH_HOST_TEST)
    return host_tid;
#else
#error Native use requires BENCH_HOST_TEST; target use requires RISC-V
#endif
}

void bench_bootstrap(unsigned tid) {
    if(tid==0) {
#ifndef BENCH_HOST_TEST
        for(volatile uint32_t *p=__bench_bss_start;p<__bench_bss_end;++p)*p=0;
#endif
        store_release(&bench_boot_ready,1);
    } else {
        while(!load_acquire(&bench_boot_ready)) {}
    }
}

int bench_barrier(unsigned tid, uint32_t generation) {
    if(tid>=BENCH_THREADS || !generation || load_acquire(&bench_barrier_generation[tid])>=generation)
        return BENCH_BAD_ARGUMENT;
    /* Each hart owns one slot; monotonic generations never reset or wrap.
     * Target ordering relies on the current uncached, ordered common LSU.
     * This is NOT a general RVWMO/MPI/OpenMP barrier or an atomic algorithm. */
    store_release(&bench_barrier_generation[tid],generation);
    for(unsigned t=0;t<BENCH_THREADS;++t)
        while(load_acquire(&bench_barrier_generation[t])<generation) {}
    compiler_barrier();
    return 0;
}

void bench_roi_begin(unsigned tid) {
    if(tid<BENCH_THREADS)store_release(&measurement_start[tid],1);
}
void bench_roi_end(unsigned tid) {
    if(tid<BENCH_THREADS)store_release(&measurement_end[tid],1);
}

uintptr_t bench_stack_top_for(unsigned tid) {
    if(tid>=BENCH_THREADS)return 0;
#ifdef BENCH_HOST_TEST
    return (uintptr_t)&host_stacks[tid][BENCH_STACK_BYTES/4];
#else
    uintptr_t top=(uintptr_t)__bench_stack_top;
    for(unsigned t=0;t<tid;++t) {
        top-=BENCH_STACK_BYTES;
        /* Prevent closed-form multiply substitution on the RV32I scalar path. */
        __asm__ volatile("":"+r"(top));
    }
    return top;
#endif
}
int bench_guard_ok(unsigned tid) {
    uintptr_t top=bench_stack_top_for(tid);
    if(!top)return 0;
    const volatile uint32_t *guard=(const volatile uint32_t *)(top-BENCH_STACK_BYTES);
    for(unsigned word=0;word<BENCH_GUARD_BYTES/4;++word)
        if(guard[word]!=BENCH_GUARD_PATTERN)return 0;
    return 1;
}
unsigned bench_finish(unsigned tid, unsigned status) {
    if(tid>=BENCH_THREADS)return BENCH_BAD_ARGUMENT;
    if(!bench_guard_ok(tid))status=BENCH_GUARD_FAILURE;
    if(status==0)status=BENCH_ZERO_STATUS_FAILURE;
    store_release(&bench_status[tid],status);
    store_release(&bench_finished[tid],1);
    for(unsigned t=0;t<BENCH_THREADS;++t)
        while(!load_acquire(&bench_finished[t])) {}
    for(unsigned t=0;t<BENCH_THREADS;++t) {
        unsigned result=load_acquire(&bench_status[t]);
        if(result!=BENCH_PASS)return result;
    }
    return BENCH_PASS;
}

void *bench_alloc(size_t bytes, size_t alignment) {
    if(bench_thread_id()!=0 || arena_sealed || !bytes || !alignment)return NULL;
    size_t alignment_mask=alignment-1;
    /* Keep the explicit AND test: LLVM can recognize x&(x-1) as popcount,
     * then lower popcount to __mulsi3 on RV32I without a hardware multiplier. */
    __asm__ volatile("":"+r"(alignment_mask));
    if(alignment&alignment_mask)return NULL;
#ifdef BENCH_HOST_TEST
    uintptr_t start=(uintptr_t)host_heap, end=start+BENCH_HEAP_BYTES;
#else
    uintptr_t start=(uintptr_t)__bench_heap_start, end=(uintptr_t)__bench_heap_end;
#endif
    uintptr_t current=arena_cursor?arena_cursor:start;
    if(current>UINTPTR_MAX-alignment_mask)return NULL;
    uintptr_t aligned=(current+alignment_mask)&~(uintptr_t)alignment_mask;
    if(aligned>end || bytes>end-aligned)return NULL;
    arena_cursor=aligned+bytes;
    return (void *)aligned;
}
int bench_arena_seal(void) {
    if(bench_thread_id()!=0)return BENCH_BAD_ARGUMENT;
    arena_sealed=1;compiler_barrier();return 0;
}

static unsigned load_byte(const void *address) {
#ifdef __riscv
    unsigned value;
    /* Carillon lacks LBU; signed LB followed by a mask is in the common ISA. */
    __asm__ volatile("lb %0,0(%1)":"=r"(value):"r"(address):"memory");
    return value&255u;
#else
    return *(const unsigned char *)address;
#endif
}
void *bench_memcpy(void *destination, const void *source, size_t bytes) {
    unsigned char *dst=destination;const unsigned char *src=source;
    for(size_t i=0;i<bytes;++i)dst[i]=(unsigned char)load_byte(src+i);
    return destination;
}
void *bench_memmove(void *destination, const void *source, size_t bytes) {
    unsigned char *dst=destination;const unsigned char *src=source;
    if((uintptr_t)dst<=(uintptr_t)src)return bench_memcpy(destination,source,bytes);
    while(bytes){--bytes;dst[bytes]=(unsigned char)load_byte(src+bytes);}
    return destination;
}
void *bench_memset(void *destination, int byte, size_t bytes) {
    unsigned char *dst=destination;
    for(size_t i=0;i<bytes;++i)dst[i]=(unsigned char)byte;
    return destination;
}
void *memcpy(void *destination,const void *source,size_t bytes) {return bench_memcpy(destination,source,bytes);}
void *memmove(void *destination,const void *source,size_t bytes) {return bench_memmove(destination,source,bytes);}
void *memset(void *destination,int byte,size_t bytes) {return bench_memset(destination,byte,bytes);}

#ifdef BENCH_HOST_TEST
void bench_host_prepare_thread(unsigned tid) {
    host_tid=tid;
    if(tid<BENCH_THREADS)
        for(unsigned i=0;i<BENCH_STACK_BYTES/4;++i)host_stacks[tid][i]=BENCH_GUARD_PATTERN;
}
void bench_host_corrupt_guard(unsigned tid) {
    if(tid<BENCH_THREADS)host_stacks[tid][BENCH_GUARD_BYTES/4-1]^=1;
}
#endif
