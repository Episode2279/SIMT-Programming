/* RVV backend kernels: plain C, vectorized by the compiler only. No intrinsics,
 * no manual register blocking or unrolling; build.py compiles this file as the
 * only vector translation unit, with the same kernel optimization flags as the
 * OpenCL kernels of the threaded cores.
 *
 * Vector-model form: the output index is the innermost loop. Each output keeps
 * the scalar reference order (0 + p0 + p1 + ..., then the beta/alpha combine of
 * kernels.cl), so vectorization needs no reassociation and none is allowed
 * (-ffp-contract=off, -fno-fast-math). Loop-invariant alpha/beta cases are
 * separate loops, as in any vector code, rather than per-element selects. */
#include "abi.h"

/* GEMV/GEMM partial sums of one output column: with outputs innermost the
 * accumulators of a column chunk live here, not in registers. */
#define DLP_RVV_SUMS 1024
static union { double d[DLP_RVV_SUMS]; float f[DLP_RVV_SUMS]; } sums;

/* result = (beta==0 ? 0 : beta*c) + alpha*sum when alpha!=0, else that old value. */
#define COMBINE(T) \
 if(alpha==0){ \
  if(beta==0)for(int i=0;i<rows;++i)c[i*cr]=(T)0; \
  else for(int i=0;i<rows;++i)c[i*cr]=beta*c[i*cr]; \
 }else if(beta==0)for(int i=0;i<rows;++i)c[i*cr]=(T)0+alpha*sum[i]; \
 else for(int i=0;i<rows;++i)c[i*cr]=beta*c[i*cr]+alpha*sum[i];

/* One output column: rows outputs c[i*cr] = sum_l a[i*ar+l*ac]*b[l*br]. */
#define COLUMN(T,SUM) \
static void column##SUM(int rows,int k,const T *a,int ar,int ac,const T *b,int br, \
                        T *c,int cr,T alpha,T beta){ \
 T *sum=sums.SUM; \
 for(int i=0;i<rows;++i)sum[i]=0; \
 if(alpha!=0)for(int l=0;l<k;++l,a+=ac,b+=br){ \
  T s=*b; \
  for(int i=0;i<rows;++i)sum[i]+=a[i*ar]*s; \
 } \
 COMBINE(T) \
}
COLUMN(double,d)
COLUMN(float,f)

#define DEFINE_DENSE(T,S,SUM) \
void dlp_rvv_copy##S(const dlp_args *p){ \
 const T *a=p->a;T *c=p->c;int n=p->n,ar=p->ar,cr=p->cr; \
 for(int i=0;i<n;++i)c[i*cr]=a[i*ar]; \
} \
void dlp_rvv_axpy##S(const dlp_args *p){ \
 const T *a=p->a;T *c=p->c;int n=p->n,ar=p->ar,cr=p->cr;T alpha=(T)p->alpha; \
 for(int i=0;i<n;++i)c[i*cr]+=alpha*a[i*ar]; \
} \
void dlp_rvv_gemv##S(const dlp_args *p){ \
 const T *a=p->a,*b=p->b;T *c=p->c;int n=p->n,ar=p->ar,cr=p->cr; \
 for(int i=0;i<n;i+=DLP_RVV_SUMS,a+=DLP_RVV_SUMS*ar,c+=DLP_RVV_SUMS*cr) \
  column##SUM(n-i<DLP_RVV_SUMS?n-i:DLP_RVV_SUMS,p->k,a,ar,p->ac,b,p->br,c,cr,(T)p->alpha,(T)p->beta); \
} \
/* n = m*cols outputs, column by column. */ \
void dlp_rvv_gemm##S(const dlp_args *p){ \
 const T *b=p->b;T *c=p->c;int m=p->m,ar=p->ar,cr=p->cr; \
 for(int j=0;j<p->cols;++j,b+=p->bc,c+=p->cc){ \
  const T *a=p->a;T *cj=c; \
  for(int i=0;i<m;i+=DLP_RVV_SUMS,a+=DLP_RVV_SUMS*ar,cj+=DLP_RVV_SUMS*cr) \
   column##SUM(m-i<DLP_RVV_SUMS?m-i:DLP_RVV_SUMS,p->k,a,ar,p->ac,b,p->br,cj,cr,(T)p->alpha,(T)p->beta); \
 } \
}
DEFINE_DENSE(double,64,d)
DEFINE_DENSE(float,32,f)

void dlp_rvv_scal64(const dlp_args *p){
 double *c=p->c;int n=p->n,cr=p->cr;double alpha=p->alpha;
 for(int i=0;i<n;++i)c[i*cr]*=alpha;
}
void dlp_rvv_swap64(const dlp_args *p){
 double *x=p->a,*y=p->c;int n=p->n,ar=p->ar,cr=p->cr;
 for(int i=0;i<n;++i){double v=x[i*ar];x[i*ar]=y[i*cr];y[i*cr]=v;}
}
/* n = m*columns outputs a[i*cr+j*cc] += x[i*ar]*(alpha*y[j*br]); columns are
 * counted by subtraction (no divide). */
void dlp_rvv_ger64(const dlp_args *p){
 const double *x=p->a,*y=p->b;double *a=p->c;int m=p->m,ar=p->ar,cr=p->cr;double alpha=p->alpha;
 for(int done=0;done<p->n;done+=m,y+=p->br,a+=p->cc){
  double t=alpha*y[0];
  for(int i=0;i<m;++i)a[i*cr]+=x[i*ar]*t;
 }
}
void dlp_rvv_products64(const dlp_args *p){
 const double *a=p->a,*b=p->b;double *c=p->c;int n=p->n;
 for(int i=0;i<n;++i)c[i]=a[i]*b[i];
}
void dlp_rvv_waxpby64(const dlp_args *p){
 const double *x=p->a,*y=p->b;double *w=p->c;int n=p->n;double alpha=p->alpha,beta=p->beta;
 if(alpha==1.0)for(int i=0;i<n;++i)w[i]=x[i]+beta*y[i];
 else if(beta==1.0)for(int i=0;i<n;++i)w[i]=alpha*x[i]+y[i];
 else for(int i=0;i<n;++i)w[i]=alpha*x[i]+beta*y[i];
}
/* HPCG rows (row-pointer storage): per-row form, as in the reference. */
void dlp_rvv_spmv64(const dlp_args *p){
 const double *const *rows=p->a;const int *const *columns=p->indices;
 const char *counts=p->counts;const double *x=p->b;double *y=p->c;
 for(int r=0;r<p->n;++r){
  const double *row=rows[r];const int *column=columns[r];double sum=0;
  for(int j=0;j<counts[r];++j)sum+=row[j]*x[column[j]];
  y[r]=sum;
 }
}
/* One color of the multicolor sweep; the diagonal is read live (TestCG). */
void dlp_rvv_symgs64(const dlp_args *p){
 const double *const *rows=p->a;const int *const *columns=p->indices;const char *counts=p->counts;
 double *const *diagonal=p->diag;const int *list=p->list;const double *r=p->b;double *x=p->c;
 for(int g=0;g<p->n;++g){
  int i=list[g];const double *row=rows[i];const int *column=columns[i];
  double diag=diagonal[i][0],sum=r[i];
  for(int j=0;j<counts[i];++j)sum-=row[j]*x[column[j]];
  sum+=x[i]*diag;
  x[i]=sum/diag;
 }
}
