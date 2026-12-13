#include "abi.h"
/* RVV launcher: the single control flow runs every output through the
 * compiler-vectorized kernels of rvv_kernels.c (the only vector translation
 * unit). This file stays scalar. */
volatile unsigned dlp_thread_work[1],dlp_launch_count;
/* Vector-TU participation: launches, outputs and products routed to the
 * vectorized kernels. Which instructions those kernels contain is checked
 * statically (build audit and instruction inventory), not counted here. */
volatile unsigned hpl_vector_chunks,hpl_vector_elements,hpl_vector_products;
/* One store serves both benchmark checkers; the names read identical totals. */
extern volatile unsigned hpl_thread_work[1] __attribute__((alias("dlp_thread_work")));
extern volatile unsigned hpcg_thread_work[1] __attribute__((alias("dlp_thread_work")));
extern volatile unsigned hpcg_vector_chunks __attribute__((alias("hpl_vector_chunks")));
extern volatile unsigned hpcg_vector_elements __attribute__((alias("hpl_vector_elements")));
extern volatile unsigned hpcg_vector_products __attribute__((alias("hpl_vector_products")));
unsigned dlp_local_size(void){return 1;}
#define DECLARE(S) \
void dlp_rvv_copy##S(const dlp_args*);void dlp_rvv_axpy##S(const dlp_args*); \
void dlp_rvv_gemv##S(const dlp_args*);void dlp_rvv_gemm##S(const dlp_args*);
DECLARE(64)
DECLARE(32)
void dlp_rvv_scal64(const dlp_args*);void dlp_rvv_swap64(const dlp_args*);void dlp_rvv_ger64(const dlp_args*);
void dlp_rvv_products64(const dlp_args*);void dlp_rvv_waxpby64(const dlp_args*);
void dlp_rvv_spmv64(const dlp_args*);void dlp_rvv_symgs64(const dlp_args*);
int dlp_launch(unsigned op,const dlp_args *p,unsigned global,unsigned local){
 if(!p || op>=DLP_KERNEL_COUNT || local!=1 || global>0x7fffffffu || p->n<0 ||
    (DLP_GRID_STRIDE(op) ? (p->n && !global) : (unsigned)p->n>global) ||
    (op==DLP_GER64 && p->n && p->m<=0) ||
    ((op==DLP_GEMM64 || op==DLP_GEMM32) && p->n && (p->m<=0 || p->cols<=0 || p->n!=p->m*p->cols)))return -1;
 if(!global)return 0;
 /* The single control flow executes all outputs; count those, not work-items. */
 ++dlp_launch_count;dlp_thread_work[0]+=DLP_GRID_STRIDE(op)?(unsigned)p->n:global;
 unsigned n=(unsigned)p->n,products=n;
 switch(op){
  /* Qualification-only kernels: one work-item per element, scalar. */
  case DLP_IDS:
   for(unsigned i=0;i<n;++i){unsigned *out=(unsigned*)p->c+5*i;out[0]=i;out[1]=0;out[2]=i;out[3]=global;out[4]=1;}
   return 0;
  case DLP_REDUCE64:for(unsigned i=0;i<n;++i)((double*)p->c)[i]=((const double*)p->a)[i];return 0;
  case DLP_REDUCE32:for(unsigned i=0;i<n;++i)((float*)p->c)[i]=((const float*)p->a)[i];return 0;
  case DLP_COPY64:dlp_rvv_copy64(p);products=0;break;
  case DLP_COPY32:dlp_rvv_copy32(p);products=0;break;
  case DLP_AXPY64:dlp_rvv_axpy64(p);break;
  case DLP_AXPY32:dlp_rvv_axpy32(p);break;
  case DLP_GEMV64:dlp_rvv_gemv64(p);products=p->alpha!=0?n*(unsigned)p->k:0;break;
  case DLP_GEMV32:dlp_rvv_gemv32(p);products=(float)p->alpha!=0?n*(unsigned)p->k:0;break;
  case DLP_GEMM64:dlp_rvv_gemm64(p);products=p->alpha!=0?n*(unsigned)p->k:0;break;
  case DLP_GEMM32:dlp_rvv_gemm32(p);products=(float)p->alpha!=0?n*(unsigned)p->k:0;break;
  case DLP_SCAL64:dlp_rvv_scal64(p);break;
  case DLP_SWAP64:dlp_rvv_swap64(p);products=0;break;
  case DLP_GER64:dlp_rvv_ger64(p);break;
  case DLP_PRODUCTS64:dlp_rvv_products64(p);break;
  case DLP_WAXPBY64:dlp_rvv_waxpby64(p);break;
  case DLP_SPMV64:dlp_rvv_spmv64(p);products=0;break;
  case DLP_SYMGS64:dlp_rvv_symgs64(p);products=0;break;
  default:return -1;
 }
 ++hpl_vector_chunks;hpl_vector_elements+=n;hpl_vector_products+=products;
 return 0;
}
