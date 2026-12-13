/* Opt-in HPL CBLAS backend selection; official solver/checker stay unchanged. */
#include "hpl.h"
#include "abi.h"
#include "official_platform.h"
#ifndef DLP_DIRECT_THRESHOLD
#define DLP_DIRECT_THRESHOLD 32
#endif
/* Per-class direct-path thresholds (experiment.json software_stack.tuning, per core). At or below them the
 * calling thread runs the scalar routine. L1: vector length; L2: m*n; GEMM: m*n*k
 * (0 = always parallel). The cap keeps m*n and m*n*k below 2^31 without division. */
#ifndef DLP_T_L1
#define DLP_T_L1 DLP_DIRECT_THRESHOLD
#endif
#ifndef DLP_T_L2
#define DLP_T_L2 DLP_DIRECT_THRESHOLD
#endif
#ifndef DLP_T_GEMM
#define DLP_T_GEMM 0
#endif
_Static_assert(DLP_T_L1>=0 && DLP_T_L2>=0 && DLP_T_L2<=46340 && DLP_T_GEMM>=0 && DLP_T_GEMM<=46340,
               "direct-path thresholds out of range");
void __real_cblas_dcopy(int,const double*,int,double*,int);
void __real_cblas_daxpy(int,double,const double*,int,double*,int);
void __real_cblas_dswap(int,double*,int,double*,int);
void __real_cblas_dscal(int,double,double*,int);
void __real_cblas_dgemv(enum HPL_ORDER,enum HPL_TRANS,int,int,double,const double*,int,const double*,int,double,double*,int);
void __real_cblas_dgemm(enum HPL_ORDER,enum HPL_TRANS,enum HPL_TRANS,int,int,int,double,const double*,int,const double*,int,double,double*,int);
void __real_cblas_dger(enum HPL_ORDER,int,int,double,const double*,int,const double*,int,double*,int);
void __real_cblas_dtrsm(enum HPL_ORDER,enum HPL_SIDE,enum HPL_UPLO,enum HPL_TRANS,enum HPL_DIAG,int,int,double,const double*,int,double*,int);
volatile unsigned dlp_hpl_direct_calls,dlp_hpl_backend_calls;
static int order_ok(enum HPL_ORDER o){return o==HplColumnMajor||o==HplRowMajor;}
static int trans_ok(enum HPL_TRANS t){return t==HplNoTrans||t==HplTrans||t==HplConjTrans;}
static int start(int n,int inc){return inc<0?(1-n)*inc:0;}
/* Division-free integer guards for m,n,k >= 1 (no M on RVV, no DIV anywhere):
 * n <= T/m  <=>  m*n <= T, and m,n <= 46340 cannot overflow m*n. */
static int small(int m,int n){return m<=DLP_T_L2 && n<=DLP_T_L2 && m*n<=DLP_T_L2;}
static int small_gemm(int m,int n,int k){
 return m<=DLP_T_GEMM && n<=DLP_T_GEMM && k<=DLP_T_GEMM && m*n<=DLP_T_GEMM && m*n*k<=DLP_T_GEMM;
}
static int too_many(int m,int n){return (m>46340 || n>46340) && m>0x7fffffff/n;}
static void matrix(enum HPL_ORDER o,enum HPL_TRANS t,int ld,int *row,int *col){
 *row=o==HplColumnMajor?1:ld;*col=o==HplColumnMajor?ld:1;
 if(t!=HplNoTrans){int v=*row;*row=*col;*col=v;}
}
/* ABI v2 grid stride: one work-item per resident context owns every local-th output. */
static void submit(unsigned kernel,dlp_args *p){
 unsigned local=dlp_local_size();
 ++dlp_hpl_backend_calls;
 if(dlp_launch(kernel,p,local,local))official_platform_fail(0x53030001);
}
void __wrap_cblas_dcopy(int n,const double *x,int incx,double *y,int incy){
 if(n<=DLP_T_L1||!incx||!incy){++dlp_hpl_direct_calls;__real_cblas_dcopy(n,x,incx,y,incy);return;}
 dlp_args p={0};p.a=(void*)(x+start(n,incx));p.c=y+start(n,incy);p.n=n;p.ar=incx;p.cr=incy;submit(DLP_COPY64,&p);
}
void __wrap_cblas_daxpy(int n,double alpha,const double *x,int incx,double *y,int incy){
 if(n<=DLP_T_L1||!incx||!incy||alpha==0){++dlp_hpl_direct_calls;__real_cblas_daxpy(n,alpha,x,incx,y,incy);return;}
 dlp_args p={0};p.a=(void*)(x+start(n,incx));p.c=y+start(n,incy);p.n=n;p.ar=incx;p.cr=incy;p.alpha=alpha;submit(DLP_AXPY64,&p);
}
void __wrap_cblas_dswap(int n,double *x,int incx,double *y,int incy){
 if(n<=DLP_T_L1||!incx||!incy){++dlp_hpl_direct_calls;__real_cblas_dswap(n,x,incx,y,incy);return;}
 dlp_args p={0};p.a=x+start(n,incx);p.c=y+start(n,incy);p.n=n;p.ar=incx;p.cr=incy;submit(DLP_SWAP64,&p);
}
void __wrap_cblas_dscal(int n,double alpha,double *x,int incx){
 if(n<=DLP_T_L1||incx<=0){++dlp_hpl_direct_calls;__real_cblas_dscal(n,alpha,x,incx);return;}
 dlp_args p={0};p.c=x;p.n=n;p.cr=incx;p.alpha=alpha;submit(DLP_SCAL64,&p);
}
void __wrap_cblas_dgemv(enum HPL_ORDER o,enum HPL_TRANS t,int m,int n,double alpha,const double *a,int lda,
                       const double *x,int incx,double beta,double *y,int incy){
 if(!order_ok(o)||!trans_ok(t)||m<=0||n<=0||!incx||!incy||lda<Mmax(1,o==HplColumnMajor?m:n)||
    alpha==0||small(m,n)){
  ++dlp_hpl_direct_calls;__real_cblas_dgemv(o,t,m,n,alpha,a,lda,x,incx,beta,y,incy);return;
 }
 dlp_args p={0};p.n=t==HplNoTrans?m:n;p.k=t==HplNoTrans?n:m;
 p.a=(void*)a;p.b=(void*)(x+start(p.k,incx));p.c=y+start(p.n,incy);
 matrix(o,t,lda,&p.ar,&p.ac);p.br=incx;p.cr=incy;p.alpha=alpha;p.beta=beta;submit(DLP_GEMV64,&p);
}
void __wrap_cblas_dgemm(enum HPL_ORDER o,enum HPL_TRANS ta,enum HPL_TRANS tb,int m,int n,int k,
                       double alpha,const double *a,int lda,const double *b,int ldb,double beta,double *c,int ldc){
 int ar=ta==HplNoTrans?m:k,ac=ta==HplNoTrans?k:m,br=tb==HplNoTrans?k:n,bc=tb==HplNoTrans?n:k;
 if(!order_ok(o)||!trans_ok(ta)||!trans_ok(tb)||m<=0||n<=0||k<=0||
    lda<Mmax(1,o==HplColumnMajor?ar:ac)||ldb<Mmax(1,o==HplColumnMajor?br:bc)||ldc<Mmax(1,o==HplColumnMajor?m:n)||
    alpha==0||too_many(m,n)||small_gemm(m,n,k)){
  ++dlp_hpl_direct_calls;__real_cblas_dgemm(o,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);return;
 }
 dlp_args p={0};p.a=(void*)a;p.b=(void*)b;p.c=c;p.n=m*n;p.m=m;p.cols=n;p.k=k;p.alpha=alpha;p.beta=beta;
 matrix(o,ta,lda,&p.ar,&p.ac);matrix(o,tb,ldb,&p.br,&p.bc);matrix(o,HplNoTrans,ldc,&p.cr,&p.cc);
 submit(DLP_GEMM64,&p);
}
void __wrap_cblas_dger(enum HPL_ORDER o,int m,int n,double alpha,const double *x,int incx,const double *y,int incy,double *a,int lda){
 if(!order_ok(o)||m<=0||n<=0||!incx||!incy||alpha==0||lda<Mmax(1,o==HplColumnMajor?m:n)||
    too_many(m,n)||small(m,n)){
  ++dlp_hpl_direct_calls;__real_cblas_dger(o,m,n,alpha,x,incx,y,incy,a,lda);return;
 }
 dlp_args p={0};p.a=(void*)(x+start(m,incx));p.b=(void*)(y+start(n,incy));p.c=a;p.n=m*n;p.m=m;
 p.ar=incx;p.br=incy;p.alpha=alpha;matrix(o,HplNoTrans,lda,&p.cr,&p.cc);submit(DLP_GER64,&p);
}
void __wrap_cblas_dtrsm(enum HPL_ORDER o,enum HPL_SIDE s,enum HPL_UPLO u,enum HPL_TRANS t,enum HPL_DIAG d,
                       int m,int n,double alpha,const double *a,int lda,double *b,int ldb){
 /* Keep the checked triangular dependency order; no single-element dispatch. */
 ++dlp_hpl_direct_calls;__real_cblas_dtrsm(o,s,u,t,d,m,n,alpha,a,lda,b,ldb);
}
