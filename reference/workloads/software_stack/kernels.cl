#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#include "abi.h"
/* Actual OpenCL C, compiled by Clang for RV32; no source-to-C substitution.
 * Kernel order is strict: no reassociation, no contraction, no split-K.
 * BLAS/HPCG kernels are grid-stride loops (ABI v2): work-item g owns outputs
 * g, g+G, g+2G, ... for global size G, so every output keeps one owner and its
 * original accumulation order. Offsets advance by strides; after setup no
 * output needs an integer multiply or divide. */
#define GRID_BEGIN int n=p->n,step=(int)get_global_size(0),g=(int)get_global_id(0); \
 if(g>=n)return;
/* g = i + j*m. Small g (below 8m) takes at most seven subtractions instead of
 * the software division (Zmmul has no divide); larger g divides once. */
#define DECOMPOSE int j=0,i=g; \
 if(g>=8*m){j=(int)((unsigned)g/(unsigned)m);i=g-j*m;} \
 else while(i>=m){i-=m;++j;}
#define DEFINE_BASIC(T,S) \
__kernel void dlp_copy##S(__global const dlp_args *p) { \
 GRID_BEGIN __global const T *a=p->a; __global T *c=p->c; \
 int ia=g*p->ar,ic=g*p->cr,as=step*p->ar,cs=step*p->cr; \
 for(;g<n;g+=step,ia+=as,ic+=cs)c[ic]=a[ia]; \
} \
__kernel void dlp_axpy##S(__global const dlp_args *p) { \
 GRID_BEGIN __global const T *a=p->a; __global T *c=p->c; T alpha=(T)p->alpha; \
 int ia=g*p->ar,ic=g*p->cr,as=step*p->ar,cs=step*p->cr; \
 for(;g<n;g+=step,ia+=as,ic+=cs)c[ic]+=alpha*a[ia]; \
} \
__kernel void dlp_gemv##S(__global const dlp_args *p) { \
 GRID_BEGIN __global const T *a=p->a,*x=p->b; __global T *y=p->c; \
 T alpha=(T)p->alpha,beta=(T)p->beta; int k=p->k,ac=p->ac,br=p->br; \
 int row=g*p->ar,iy=g*p->cr,rs=step*p->ar,ys=step*p->cr; \
 for(;g<n;g+=step,row+=rs,iy+=ys){ \
  T sum=0; \
  if(alpha!=0)for(int j=0,ia=row,ix=0;j<k;++j,ia+=ac,ix+=br)sum+=a[ia]*x[ix]; \
  T old=beta==0 ? (T)0 : beta*y[iy]; \
  y[iy]=alpha!=0 ? old+alpha*sum : old; \
 } \
} \
/* Output g = i + j*m (n = m*cols): row i of column j. */ \
__kernel void dlp_gemm##S(__global const dlp_args *p) { \
 GRID_BEGIN __global const T *a=p->a,*b=p->b; __global T *c=p->c; \
 T alpha=(T)p->alpha,beta=(T)p->beta; \
 int m=p->m,k=p->k,ac=p->ac,br=p->br,bc=p->bc,cc=p->cc; \
 DECOMPOSE \
 int ia0=i*p->ar,ib0=j*bc,o=i*p->cr+j*cc; \
 int sa=step*p->ar,so=step*p->cr,wa=m*p->ar,wo=m*p->cr; \
 for(;g<n;g+=step){ \
  T sum=0; \
  if(alpha!=0)for(int l=0,ia=ia0,ib=ib0;l<k;++l,ia+=ac,ib+=br)sum+=a[ia]*b[ib]; \
  T old=beta==0 ? (T)0 : beta*c[o]; \
  c[o]=alpha!=0 ? old+alpha*sum : old; \
  i+=step;ia0+=sa;o+=so; \
  while(i>=m){i-=m;++j;ia0-=wa;ib0+=bc;o+=cc-wo;} \
 } \
} \
__kernel void dlp_reduce##S(__global const dlp_args *p,__local T *scratch) { \
 unsigned i=get_global_id(0),l=get_local_id(0),size=get_local_size(0); \
 scratch[l]=i<(unsigned)p->n ? ((__global const T*)p->a)[i] : (T)0; \
 barrier(CLK_LOCAL_MEM_FENCE); \
 if(l==0){T sum=0;for(unsigned j=0;j<size;++j)sum+=scratch[j]; \
 ((__global T*)p->c)[get_group_id(0)]=sum;} \
 barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE); \
}
DEFINE_BASIC(double,64)
DEFINE_BASIC(float,32)

__kernel void dlp_ids(__global const dlp_args *p) {
 unsigned i=get_global_id(0); __global unsigned *out=p->c;
 if(i<(unsigned)p->n) {
  out[5*i]=get_global_id(0);out[5*i+1]=get_local_id(0);
  out[5*i+2]=get_group_id(0);out[5*i+3]=get_global_size(0);
  out[5*i+4]=get_local_size(0);
 }
}
__kernel void dlp_spmv64(__global const dlp_args *p) {
 GRID_BEGIN
 __global double * __global const *rows=p->a;
 __global int * __global const *columns=p->indices;
 __global const char *counts=p->counts;
 __global const double *x=p->b; __global double *y=p->c;
 for(;g<n;g+=step){
  __global const double *row=rows[g]; __global const int *column=columns[g];
  double sum=0; int count=counts[g];
  for(int j=0;j<count;++j)sum+=row[j]*x[column[j]];
  y[g]=sum;
 }
}
__kernel void dlp_waxpby64(__global const dlp_args *p) {
 GRID_BEGIN
 __global const double *x=p->a,*y=p->b; __global double *w=p->c;
 double alpha=p->alpha,beta=p->beta;
 if(alpha==1.0)for(;g<n;g+=step)w[g]=x[g]+beta*y[g];
 else if(beta==1.0)for(;g<n;g+=step)w[g]=alpha*x[g]+y[g];
 else for(;g<n;g+=step)w[g]=alpha*x[g]+beta*y[g];
}
__kernel void dlp_products64(__global const dlp_args *p) {
 GRID_BEGIN
 __global const double *a=p->a,*b=p->b; __global double *c=p->c;
 for(;g<n;g+=step)c[g]=a[g]*b[g];
}
__kernel void dlp_scal64(__global const dlp_args *p) {
 GRID_BEGIN __global double *c=p->c; double alpha=p->alpha;
 int ic=g*p->cr,cs=step*p->cr;
 for(;g<n;g+=step,ic+=cs)c[ic]*=alpha;
}
__kernel void dlp_swap64(__global const dlp_args *p) {
 GRID_BEGIN __global double *x=p->a,*y=p->c;
 int ia=g*p->ar,ic=g*p->cr,as=step*p->ar,cs=step*p->cr;
 for(;g<n;g+=step,ia+=as,ic+=cs){double v=x[ia];x[ia]=y[ic];y[ic]=v;}
}
__kernel void dlp_ger64(__global const dlp_args *p) {
 GRID_BEGIN
 __global const double *x=p->a,*y=p->b; __global double *a=p->c; double alpha=p->alpha;
 int m=p->m,br=p->br,cc=p->cc;
 DECOMPOSE
 int ix=i*p->ar,iy=j*br,o=i*p->cr+j*cc;
 int sx=step*p->ar,so=step*p->cr,wx=m*p->ar,wo=m*p->cr;
 for(;g<n;g+=step){
  a[o]+=x[ix]*(alpha*y[iy]);
  i+=step;ix+=sx;o+=so;
  while(i>=m){i-=m;++j;ix-=wx;iy+=br;o+=cc-wo;}
 }
}
/* One color of HPCG's symmetric Gauss-Seidel sweep. Rows of one color share no
 * matrix entry, so their order is irrelevant; each row repeats the reference
 * ComputeSYMGS_ref update. The diagonal is read live: TestCG rescales it. */
__kernel void dlp_symgs64(__global const dlp_args *p) {
 GRID_BEGIN
 __global double * __global const *rows=p->a;
 __global int * __global const *columns=p->indices;
 __global const char *counts=p->counts;
 __global double * __global const *diagonal=p->diag;
 __global const int *list=p->list;
 __global const double *r=p->b; __global double *x=p->c;
 for(;g<n;g+=step){
  int i=list[g];
  __global const double *row=rows[i]; __global const int *column=columns[i];
  double diag=diagonal[i][0],sum=r[i]; int count=counts[i];
  for(int j=0;j<count;++j)sum-=row[j]*x[column[j]];
  sum+=x[i]*diag;
  x[i]=sum/diag;
 }
}
