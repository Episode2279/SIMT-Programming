/* Tuning scan fixture (tune.py); not a benchmark result.
 * Every image runs the same calls on the same data. Thresholds forced by the
 * build select one route: all direct (scalar routine on the calling thread) or
 * all backend. Sparse rows switch on TUNE_ROUTE. Each measurement also records a
 * checksum of its output bits; all images of one core must agree exactly. */
#include "hpl.h"
#include "official_platform.h"
#include "official_runtime.h"
#include "benchmark_runtime.h"
#include "abi.h"
#include <stdlib.h>
#ifndef TUNE_ROUTE
#error "TUNE_ROUTE must be 0 (direct) or 1 (backend)"
#endif
const char __official_input_name[]="unused", __official_input_content[]="";
#define TUNE_MAX 64
volatile unsigned tune_cycles[TUNE_MAX],tune_hash[TUNE_MAX],tune_count,tune_done;

/* Shift/xor hash: no integer multiply on RVV. */
static unsigned hash_words(const void *data,unsigned words){
 const unsigned *w=data;unsigned h=2166136261u;
 for(unsigned i=0;i<words;++i)h=((h<<5)|(h>>27))^w[i];
 return h;
}
static unsigned t0;
static void begin(void){t0=(unsigned)official_cycle_read();}
static void finish(const void *out,unsigned doubles){
 tune_cycles[tune_count]=(unsigned)official_cycle_read()-t0;
 tune_hash[tune_count]=hash_words(out,2*doubles);++tune_count;
}
/* Non-dyadic fill from a wrapped counter (no software multiply/modulo). */
static void fill(double *v,unsigned n,int q,double scale){
 for(unsigned i=0;i<n;++i){v[i]=(double)(q-7)*scale;if((q+=5)>=17)q-=17;}
}

int official_program_entry(void){
 double *x=malloc(256*sizeof(double)),*y=malloc(256*sizeof(double));
 double *a=malloc(128*16*sizeof(double)),*b=malloc(16*128*sizeof(double)),*c=malloc(128*128*sizeof(double));
 if(!x || !y || !a || !b || !c)official_platform_fail(0x53050001);
 fill(x,256,1,1.0/13.0);fill(y,256,3,1.0/11.0);fill(a,128*16,5,1.0/7.0);fill(b,16*128,2,1.0/9.0);
 fill(c,128*128,4,1.0/5.0);
 cblas_daxpy(64,0.5,x,1,y,1);                      /* warm-up: first dispatch outside any window */
 static const int L1[]={8,16,32,64,128,256},SQ[]={2,4,8,16,32};
 for(unsigned s=0;s<6;++s){begin();cblas_dcopy(L1[s],x,1,y,1);finish(y,L1[s]);}
 for(unsigned s=0;s<6;++s){begin();cblas_daxpy(L1[s],-0.375,x,1,y,1);finish(y,L1[s]);}
 for(unsigned s=0;s<6;++s){begin();cblas_dscal(L1[s],0.96875,y,1);finish(y,L1[s]);}
 for(unsigned s=0;s<5;++s){
  int n=SQ[s];begin();cblas_dgemv(HplColumnMajor,HplNoTrans,n,n,-1.0,a,n,x,1,1.0,y,1);finish(y,n);
 }
 for(unsigned s=0;s<5;++s){
  int n=SQ[s];begin();cblas_dger(HplColumnMajor,n,n,-1.0,x,1,y,1,c,n);finish(c,n*n);
 }
 static const int GM[]={2,4,4,8,8,16},GK[]={2,2,4,2,4,4};
 for(unsigned s=0;s<6;++s){
  int n=GM[s],k=GK[s];begin();
  cblas_dgemm(HplColumnMajor,HplNoTrans,HplNoTrans,n,n,k,-1.0,a,n,b,k,1.0,c,n);finish(c,n*n);
 }
 /* Sparse rows: 8x8x8 27-point grid in HPCG storage; first r rows of an SpMV. */
 {
  double *values=malloc(512*27*sizeof(double));int *columns=malloc(512*27*sizeof(int));
  double **rows=malloc(512*sizeof(double*));int **cols=malloc(512*sizeof(int*));char *counts=malloc(512);
  if(!values || !columns || !rows || !cols || !counts)official_platform_fail(0x53050002);
  int row=0,q=0;
  for(int zz=0;zz<8;++zz)for(int yy=0;yy<8;++yy)for(int xx=0;xx<8;++xx,++row){
   int count=0;double *v=values+row*27;int *col=columns+row*27;
   for(int dz=-1;dz<=1;++dz)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
    if(xx+dx<0 || xx+dx>7 || yy+dy<0 || yy+dy>7 || zz+dz<0 || zz+dz>7)continue;
    v[count]=(!dx && !dy && !dz)?26.0:-1.0-(double)q*(1.0/17.0);if((q+=3)>=5)q-=5;
    col[count++]=row+dx+8*dy+64*dz;
   }
   rows[row]=v;cols[row]=col;counts[row]=(char)count;
  }
  double *in=malloc(512*sizeof(double)),*out=malloc(512*sizeof(double));
  if(!in || !out)official_platform_fail(0x53050003);
  fill(in,512,6,1.0/19.0);
  static const int SR[]={8,16,32,64,128,256};
  for(unsigned s=0;s<6;++s){
   int r=SR[s];begin();
#if TUNE_ROUTE
   dlp_args p={0};p.a=rows;p.indices=cols;p.counts=counts;p.b=in;p.c=out;p.n=r;
   if(dlp_launch(DLP_SPMV64,&p,dlp_local_size(),dlp_local_size()))official_platform_fail(0x53050004);
#else
   for(int i=0;i<r;++i){double sum=0.0;for(int j=0;j<counts[i];++j)sum+=rows[i][j]*in[cols[i][j]];out[i]=sum;}
#endif
   finish(out,r);
  }
 }
 tune_done=1;
 return 0;
}
