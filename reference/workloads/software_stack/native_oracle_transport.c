/* Native arithmetic regression transport ONLY; never used for target scores.
 * Executes independent work-items serially, excludes barrier kernels. */
#include "abi.h"
#include <stddef.h>
#include <stdlib.h>
static size_t index_now,size_now;
size_t __attribute__((overloadable)) get_global_id(unsigned d){return d?0:index_now;}
size_t __attribute__((overloadable)) get_local_id(unsigned d){return d?0:index_now%8;}
size_t __attribute__((overloadable)) get_group_id(unsigned d){return d?0:index_now/8;}
size_t __attribute__((overloadable)) get_global_size(unsigned d){return d?1:size_now;}
size_t __attribute__((overloadable)) get_local_size(unsigned d){return d?1:8;}
void __attribute__((overloadable)) barrier(unsigned flags){(void)flags;abort();}
void official_platform_fail(unsigned code){(void)code;abort();}
unsigned dlp_local_size(void){return 8;}
#define DECLARE(S) \
void dlp_copy##S(const dlp_args*);void dlp_axpy##S(const dlp_args*); \
void dlp_gemv##S(const dlp_args*);void dlp_gemm##S(const dlp_args*);
DECLARE(64)
DECLARE(32)
void dlp_scal64(const dlp_args*);void dlp_swap64(const dlp_args*);void dlp_ger64(const dlp_args*);
void dlp_spmv64(const dlp_args*);void dlp_waxpby64(const dlp_args*);void dlp_products64(const dlp_args*);
void dlp_symgs64(const dlp_args*);
int dlp_launch(unsigned kernel,const dlp_args *p,unsigned global,unsigned local){
 if(local!=8)return -1;size_now=global;
 for(index_now=0;index_now<global;++index_now){
  switch(kernel){
   case DLP_COPY64:dlp_copy64(p);break;case DLP_AXPY64:dlp_axpy64(p);break;
   case DLP_GEMV64:dlp_gemv64(p);break;case DLP_GEMM64:dlp_gemm64(p);break;
   case DLP_COPY32:dlp_copy32(p);break;case DLP_AXPY32:dlp_axpy32(p);break;
   case DLP_GEMV32:dlp_gemv32(p);break;case DLP_GEMM32:dlp_gemm32(p);break;
   case DLP_SCAL64:dlp_scal64(p);break;case DLP_SWAP64:dlp_swap64(p);break;case DLP_GER64:dlp_ger64(p);break;
   case DLP_SPMV64:dlp_spmv64(p);break;case DLP_WAXPBY64:dlp_waxpby64(p);break;
   case DLP_PRODUCTS64:dlp_products64(p);break;case DLP_SYMGS64:dlp_symgs64(p);break;
   default:return -1;
  }
 }
 return 0;
}
