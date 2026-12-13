/* Common-runtime-only RTL smoke, not an FP64 benchmark or performance point. */
#include "benchmark_runtime.h"
static uint32_t phases[BENCH_THREADS];
static unsigned char *shared_buffer;
int main(unsigned tid) {
    unsigned result=BENCH_PASS;
    if(tid==0) {
        shared_buffer=bench_alloc(256,64);
        if(!shared_buffer)result=0x20000101;
        else {
            bench_memset(shared_buffer,0x81,128);
            bench_memcpy(shared_buffer+128,shared_buffer,128);
            bench_memmove(shared_buffer+1,shared_buffer,127);
        }
        if(bench_arena_seal())result=0x20000102;
        if(bench_alloc(4,4))result=0x20000103;
    }
    if(bench_barrier(tid,1))return BENCH_BAD_ARGUMENT;
    bench_roi_begin(tid);
    for(unsigned phase=1;phase<=8;++phase) {
        phases[tid]=phase;
        if(bench_barrier(tid,2*phase))return BENCH_BAD_ARGUMENT;
        for(unsigned t=0;t<BENCH_THREADS;++t)
            if(phases[t]!=phase)result=0x20000104;
        if(bench_barrier(tid,2*phase+1))return BENCH_BAD_ARGUMENT;
    }
    if(shared_buffer) {
        /* Word loads avoid requesting LBU from the common scalar frontend. */
        const volatile uint32_t *words=(const volatile uint32_t *)shared_buffer;
        for(unsigned i=0;i<64;++i)if(words[i]!=0x81818181u)result=0x20000105;
    } else result=0x20000101;
    bench_roi_end(tid);
#ifdef BENCH_SMOKE_CORRUPT_GUARD
    if(tid==BENCH_THREADS-1)
        *(volatile uint32_t *)(bench_stack_top_for(tid)-BENCH_STACK_BYTES)=0;
#endif
#ifdef BENCH_SMOKE_FAIL_LAST_THREAD
    if(tid==BENCH_THREADS-1)result=0x20000106;
#endif
    return (int)result;
}
