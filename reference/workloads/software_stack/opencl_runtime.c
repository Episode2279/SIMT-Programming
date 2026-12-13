#include "abi.h"
#include "official_platform.h"
#include "benchmark_runtime.h"
/* Fixed-residency, single active work-group AOT backend. No OS/TLS/atomics.
 * FENCE plus the audited uncached ordered LSU supplies target visibility.
 * Each barrier slot has one writer and a monotonic generation. */
static unsigned global_size, local_size, current_kernel, active, stride_shift;
static const dlp_args *arguments;
static unsigned global_ids[BENCH_THREADS], group_ids[BENCH_THREADS];
static volatile unsigned arrivals[BENCH_THREADS];
static unsigned generations[BENCH_THREADS];
static double local_storage[DLP_LOCAL_BYTES/8] __attribute__((aligned(64)));
volatile unsigned dlp_thread_work[BENCH_THREADS], dlp_launch_count;
extern volatile unsigned hpl_thread_work[BENCH_THREADS] __attribute__((alias("dlp_thread_work")));
extern volatile unsigned hpcg_thread_work[BENCH_THREADS] __attribute__((alias("dlp_thread_work")));
static void memory_fence(void){__asm__ volatile("fence rw,rw":::"memory");}
unsigned dlp_local_size(void){return BENCH_THREADS;}

/* These overloadable definitions match Clang's OpenCL builtin symbol ABI. */
#define OVERLOAD __attribute__((overloadable))
unsigned OVERLOAD get_global_id(unsigned d){return d==0?global_ids[bench_thread_id()]:0;}
unsigned OVERLOAD get_local_id(unsigned d){return d==0?bench_thread_id():0;}
unsigned OVERLOAD get_group_id(unsigned d){return d==0?group_ids[bench_thread_id()]:0;}
unsigned OVERLOAD get_global_size(unsigned d){return d==0?global_size:1;}
unsigned OVERLOAD get_local_size(unsigned d){return d==0?local_size:1;}
unsigned OVERLOAD get_num_groups(unsigned d){return d==0?global_size/local_size:1;}
unsigned OVERLOAD get_global_offset(unsigned d){(void)d;return 0;}
unsigned OVERLOAD get_work_dim(void){return 1;}
void OVERLOAD barrier(unsigned flags){
 if(!flags || (flags&~3u))official_platform_fail(0x53010001);
 unsigned tid=bench_thread_id(),next=generations[tid]+1;
 if(!next)official_platform_fail(0x53010002);
 memory_fence();generations[tid]=next;arrivals[tid]=next;memory_fence();
 for(unsigned i=0;i<local_size;++i)while(arrivals[i]<next){}
 memory_fence();
}
void OVERLOAD mem_fence(unsigned flags){
 if(!flags || (flags&~3u))official_platform_fail(0x53010003);
 memory_fence();
}
#define DECLARE(S) \
void dlp_copy##S(const dlp_args*);void dlp_axpy##S(const dlp_args*); \
void dlp_gemv##S(const dlp_args*);void dlp_gemm##S(const dlp_args*); \
void dlp_reduce##S(const dlp_args*,void*);
DECLARE(64)
DECLARE(32)
void dlp_ids(const dlp_args*);
void dlp_spmv64(const dlp_args*);
void dlp_waxpby64(const dlp_args*);
void dlp_products64(const dlp_args*);
void dlp_scal64(const dlp_args*);
void dlp_swap64(const dlp_args*);
void dlp_ger64(const dlp_args*);
void dlp_symgs64(const dlp_args*);
/* Units u < hi owned by grid-stride work-item id: u = id, id+G, id+2G, ... */
static unsigned owned(unsigned id,unsigned hi){
 if(id>=hi)return 0;
 return (stride_shift<32 ? (hi-1-id)>>stride_shift : (hi-1-id)/global_size)+1;
}
/* Participation counts owned outputs (padding excluded): one per element
 * work-item; grid-stride kernels own every global_size-th of the n outputs. */
static unsigned assigned(unsigned id){
 if(!DLP_GRID_STRIDE(current_kernel))return 1;
 return owned(id,(unsigned)arguments->n);
}
void dlp_opencl_worker(unsigned index,void *context){
 (void)context;
 unsigned tid=bench_thread_id(),processed=0;
 if(index!=tid)official_platform_fail(0x53010004);
 if(tid>=local_size)return;
 unsigned group=0;
 for(unsigned id=tid;id<global_size;id+=local_size,++group){
  global_ids[tid]=id;group_ids[tid]=group;
  switch(current_kernel){
  case DLP_COPY64:dlp_copy64(arguments);break;
  case DLP_AXPY64:dlp_axpy64(arguments);break;
  case DLP_GEMV64:dlp_gemv64(arguments);break;
  case DLP_GEMM64:dlp_gemm64(arguments);break;
  case DLP_COPY32:dlp_copy32(arguments);break;
  case DLP_AXPY32:dlp_axpy32(arguments);break;
  case DLP_GEMV32:dlp_gemv32(arguments);break;
  case DLP_GEMM32:dlp_gemm32(arguments);break;
  case DLP_REDUCE64:dlp_reduce64(arguments,local_storage);break;
  case DLP_REDUCE32:dlp_reduce32(arguments,local_storage);break;
  case DLP_IDS:dlp_ids(arguments);break;
  case DLP_SPMV64:dlp_spmv64(arguments);break;
  case DLP_WAXPBY64:dlp_waxpby64(arguments);break;
  case DLP_PRODUCTS64:dlp_products64(arguments);break;
  case DLP_SCAL64:dlp_scal64(arguments);break;
  case DLP_SWAP64:dlp_swap64(arguments);break;
  case DLP_GER64:dlp_ger64(arguments);break;
  case DLP_SYMGS64:dlp_symgs64(arguments);break;
  default:official_platform_fail(0x53010005);
  }
  processed+=assigned(id);
 }
 memory_fence();dlp_thread_work[tid]+=processed;
}
int dlp_launch(unsigned kernel,const dlp_args *p,unsigned global,unsigned local){
 if(bench_thread_id()!=0 || active || !p || kernel>=DLP_KERNEL_COUNT ||
    !local || local>BENCH_THREADS || global%local || global>0x7fffffffu || p->n<0 ||
    (DLP_GRID_STRIDE(kernel) ? (p->n && !global) : (unsigned)p->n>global) ||
    (kernel==DLP_GER64 && p->n && p->m<=0) ||
    ((kernel==DLP_GEMM64 || kernel==DLP_GEMM32) && p->n && (p->m<=0 || p->cols<=0 || p->n!=p->m*p->cols)))return -1;
 if(!global)return 0;
 unsigned shift=0;
 while(shift<31 && (1u<<shift)<global)++shift;
 active=1;global_size=global;local_size=local;current_kernel=kernel;arguments=p;
 stride_shift=(1u<<shift)==global?shift:32;
 /* All members are idle after the previous synchronous launch. */
 for(unsigned i=0;i<BENCH_THREADS;++i){arrivals[i]=0;generations[i]=0;}
 memory_fence();++dlp_launch_count;
 official_dispatch(BENCH_THREADS,dlp_opencl_worker,(void*)0);
 memory_fence();active=0;
 return 0;
}
