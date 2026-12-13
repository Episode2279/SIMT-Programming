/* Official optimization hooks. Convergence, validation and reporting unchanged.
 * SYMGS uses multicolor ordering (permitted by the HPCG optimization rules); the
 * coloring is upstream's greedy algorithm (OptimizeProblem.cpp), identical on all
 * cores, so every core computes the same bits. Reference phases keep _ref kernels. */
#include "ComputeSPMV.hpp"
#include "ComputeWAXPBY.hpp"
#include "ComputeDotProduct.hpp"
#include "ComputeSYMGS.hpp"
#include "ComputeMG.hpp"
#include "ComputeRestriction_ref.hpp"
#include "ComputeProlongation_ref.hpp"
#include "OptimizeProblem.hpp"
#include "official_platform.h"
#include "abi.h"
#include <cassert>
#include <vector>
#ifndef DLP_HPCG_DOT_CAPACITY
#define DLP_HPCG_DOT_CAPACITY 4096
#endif
#ifndef DLP_HPCG_COLOR_ROWS
#define DLP_HPCG_COLOR_ROWS (DLP_HPCG_DOT_CAPACITY+DLP_HPCG_DOT_CAPACITY/4)
#endif
#ifndef DLP_DIRECT_THRESHOLD
#define DLP_DIRECT_THRESHOLD 32
#endif
/* Per-class direct-path thresholds (experiment.json software_stack.tuning, per core): sparse rows (SpMV and
 * one SYMGS color) and L1 vector length (WAXPBY, dot product). */
#ifndef DLP_T_SPARSE
#define DLP_T_SPARSE DLP_DIRECT_THRESHOLD
#endif
#ifndef DLP_T_L1
#define DLP_T_L1 DLP_DIRECT_THRESHOLD
#endif
#define DLP_HPCG_LEVELS 8
#define DLP_HPCG_COLORS 32
/* ABI v3 grid stride: one work-item per resident context owns every local-th output. */
static void submit(unsigned operation,dlp_args &p){
 unsigned local=dlp_local_size();
 if(dlp_launch(operation,&p,local,local))official_platform_fail(0x53040001);
}
/* Reused operand products; the timed CG does not allocate per dot product. */
static double dot_products[DLP_HPCG_DOT_CAPACITY];
/* Rows of each color in increasing row order (a stable counting sort). Static:
 * DeleteMatrix does not release optimizationData, so nothing is leaked. */
struct ColorLevel{int colors;local_int_t offset[DLP_HPCG_COLORS+1];const local_int_t *rows;};
static local_int_t color_rows[DLP_HPCG_COLOR_ROWS];
static ColorLevel color_levels[DLP_HPCG_LEVELS];
static local_int_t color_rows_used;

/* Same arithmetic as ComputeSPMV_ref and ComputeSYMGS_ref, for small direct calls. */
static void spmv_rows(const SparseMatrix &A,const double *x,double *y,local_int_t n){
 for(local_int_t i=0;i<n;++i){
  const double *values=A.matrixValues[i];const local_int_t *columns=A.mtxIndL[i];
  double sum=0.0;for(int j=0;j<A.nonzerosInRow[i];++j)sum+=values[j]*x[columns[j]];
  y[i]=sum;
 }
}
static void symgs_rows(const SparseMatrix &A,const double *r,double *x,const local_int_t *rows,local_int_t n){
 for(local_int_t k=0;k<n;++k){
  local_int_t i=rows[k];const double *values=A.matrixValues[i];const local_int_t *columns=A.mtxIndL[i];
  const double diagonal=A.matrixDiagonal[i][0];double sum=r[i];
  for(int j=0;j<A.nonzerosInRow[i];++j)sum-=values[j]*x[columns[j]];
  sum+=x[i]*diagonal;x[i]=sum/diagonal;
 }
}

int ComputeSPMV(const SparseMatrix &A,Vector &x,Vector &y){
 assert(x.localLength>=A.localNumberOfColumns && y.localLength>=A.localNumberOfRows);
 if(A.localNumberOfRows<=DLP_T_SPARSE){spmv_rows(A,x.values,y.values,A.localNumberOfRows);return 0;}
 dlp_args p={};p.a=A.matrixValues;p.indices=A.mtxIndL;p.counts=A.nonzerosInRow;
 p.b=x.values;p.c=y.values;p.n=A.localNumberOfRows;submit(DLP_SPMV64,p);return 0;
}
int ComputeWAXPBY(const local_int_t n,const double alpha,const Vector &x,const double beta,
                 const Vector &y,Vector &w,bool &isOptimized){
 (void)isOptimized;assert(n>=0 && x.localLength>=n && y.localLength>=n && w.localLength>=n);
 if(n<=DLP_T_L1){ /* ComputeWAXPBY_ref, element for element */
  const double *xv=x.values,*yv=y.values;double *wv=w.values;
  if(alpha==1.0)for(local_int_t i=0;i<n;++i)wv[i]=xv[i]+beta*yv[i];
  else if(beta==1.0)for(local_int_t i=0;i<n;++i)wv[i]=alpha*xv[i]+yv[i];
  else for(local_int_t i=0;i<n;++i)wv[i]=alpha*xv[i]+beta*yv[i];
  return 0;
 }
 dlp_args p={};p.n=n;p.a=x.values;p.b=y.values;p.c=w.values;p.alpha=alpha;p.beta=beta;
 submit(DLP_WAXPBY64,p);return 0;
}
int ComputeDotProduct(const local_int_t n,const Vector &x,const Vector &y,double &result,
                     double &time_allreduce,bool &isOptimized){
 (void)isOptimized;assert(n>=0 && x.localLength>=n && y.localLength>=n);
 if(n<=DLP_T_L1){ /* same products, same left-to-right sum */
  double sum=0;for(local_int_t i=0;i<n;++i)sum+=x.values[i]*y.values[i];
  result=sum;time_allreduce+=0.0;return 0;
 }
 bool owned=n>DLP_HPCG_DOT_CAPACITY;
 double *products=owned?new double[(unsigned)n]:dot_products;dlp_args p={};
 p.n=n;p.a=x.values;p.b=y.values;p.c=products;submit(DLP_PRODUCTS64,p);
 /* Ordered owner reduction, not the separately tested grouped OpenCL reduction. */
 double sum=0;for(local_int_t i=0;i<n;++i)sum+=products[i];
 if(owned)delete[] products;
 result=sum;time_allreduce+=0.0;return 0;
}

/* Upstream HPCG greedy coloring in natural row order, then rows grouped by color. */
static void color_level(const SparseMatrix &A,ColorLevel &level){
 const local_int_t nrow=A.localNumberOfRows;
 if(nrow<1 || color_rows_used+nrow>DLP_HPCG_COLOR_ROWS)official_platform_fail(0x53040003);
 std::vector<local_int_t> colors(nrow,nrow);
 int total=1;colors[0]=0;
 for(local_int_t i=1;i<nrow;++i){
  int assigned[DLP_HPCG_COLORS]={0},used=0;
  for(int j=0;j<A.nonzerosInRow[i];++j){
   local_int_t column=A.mtxIndL[i][j];
   if(column<i){if(!assigned[colors[column]])++used;assigned[colors[column]]=1;}
  }
  if(used<total){for(int c=0;c<total;++c)if(!assigned[c]){colors[i]=c;break;}}
  else{if(total==DLP_HPCG_COLORS)official_platform_fail(0x53040004);colors[i]=total++;}
 }
 /* Reject any coloring with two adjacent rows of one color: parallel rows must be independent. */
 for(local_int_t i=0;i<nrow;++i)
  for(int j=0;j<A.nonzerosInRow[i];++j){
   local_int_t column=A.mtxIndL[i][j];
   if(column>=nrow || (column!=i && colors[column]==colors[i]))official_platform_fail(0x53040005);
  }
 level.colors=total;
 for(int c=0;c<=total;++c)level.offset[c]=0;
 for(local_int_t i=0;i<nrow;++i)++level.offset[colors[i]+1];
 for(int c=0;c<total;++c)level.offset[c+1]+=level.offset[c];
 local_int_t *rows=color_rows+color_rows_used,fill[DLP_HPCG_COLORS];
 for(int c=0;c<total;++c)fill[c]=level.offset[c];
 for(local_int_t i=0;i<nrow;++i)rows[fill[colors[i]]++]=i;
 level.rows=rows;color_rows_used+=nrow;
}
int OptimizeProblem(SparseMatrix &A,CGData &data,Vector &b,Vector &x,Vector &xexact){
 (void)data;(void)b;(void)x;(void)xexact;
 color_rows_used=0;int index=0;
 for(const SparseMatrix *level=&A;level;level=level->Ac){
  if(index>=DLP_HPCG_LEVELS)official_platform_fail(0x53040006);
  color_level(*level,color_levels[index]);
  const_cast<SparseMatrix*>(level)->optimizationData=&color_levels[index++];
 }
 return 0;
}
double OptimizeProblemMemoryUse(const SparseMatrix &A){
 (void)A;return (double)(sizeof(color_rows)+sizeof(color_levels));
}

/* Forward sweep in color order, backward sweep in reverse color order: still a
 * symmetric smoother. Within one color the row order cannot change any value. */
int ComputeSYMGS(const SparseMatrix &A,const Vector &r,Vector &x){
 assert(x.localLength==A.localNumberOfColumns);
 const ColorLevel *level=static_cast<const ColorLevel*>(A.optimizationData);
 if(!level)official_platform_fail(0x53040002);
 dlp_args p={};p.a=A.matrixValues;p.indices=A.mtxIndL;p.counts=A.nonzerosInRow;
 p.diag=A.matrixDiagonal;p.b=r.values;p.c=x.values;
 for(int pass=0;pass<2;++pass)
  for(int k=0;k<level->colors;++k){
   int c=pass?level->colors-1-k:k;
   const local_int_t *rows=level->rows+level->offset[c];local_int_t n=level->offset[c+1]-level->offset[c];
   if(n<=DLP_T_SPARSE){symgs_rows(A,r.values,x.values,rows,n);continue;}
   p.list=const_cast<local_int_t*>(rows);p.n=n;submit(DLP_SYMGS64,p);
  }
 return 0;
}
/* ComputeMG_ref's V-cycle with the optimized smoother and SpMV. */
int ComputeMG(const SparseMatrix &A,const Vector &r,Vector &x){
 assert(x.localLength==A.localNumberOfColumns);
 ZeroVector(x);
 int ierr=0;
 if(A.mgData!=0){
  int pre=A.mgData->numberOfPresmootherSteps;
  for(int i=0;i<pre;++i)ierr+=ComputeSYMGS(A,r,x);
  if(ierr!=0)return ierr;
  ierr=ComputeSPMV(A,x,*A.mgData->Axf);if(ierr!=0)return ierr;
  ierr=ComputeRestriction_ref(A,r);if(ierr!=0)return ierr;
  ierr=ComputeMG(*A.Ac,*A.mgData->rc,*A.mgData->xc);if(ierr!=0)return ierr;
  ierr=ComputeProlongation_ref(A,x);if(ierr!=0)return ierr;
  int post=A.mgData->numberOfPostsmootherSteps;
  for(int i=0;i<post;++i)ierr+=ComputeSYMGS(A,r,x);
  if(ierr!=0)return ierr;
 }else{
  ierr=ComputeSYMGS(A,r,x);if(ierr!=0)return ierr;
 }
 return 0;
}
