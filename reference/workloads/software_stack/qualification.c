#include "abi.h"
#include "official_platform.h"
const char __official_input_name[]="unused", __official_input_content[]="";
double stack_a[128],stack_b[128],stack_c[128],stack_reduce[64];
float stack_af[128],stack_bf[128],stack_cf[128],stack_reducef[64];
unsigned stack_ids[200];
double stack_copy[35],stack_axpy[35],stack_gemv[5],stack_gemm[15];
float stack_copyf[35],stack_axpyf[35],stack_gemvf[5],stack_gemmf[15];
double stack_strided[70],stack_strided_gemm[32],stack_spmv[5],stack_products[5],stack_waxpby[5];
double stack_rows[5][3];int stack_columns[5][3];char stack_counts[5];
double *stack_rowptrs[5];int *stack_colptrs[5];
double stack_nd_a[63],stack_nd_b[77],stack_nd_c[99],stack_nd_c2[99],stack_nd_x[7],stack_nd_y[9];
/* 5x5x4 27-point grid in HPCG storage for the multicolor SYMGS kernel. */
double stack_sg_values[100][27],stack_sg_r[100],stack_sg_x[100],*stack_sg_rowptrs[100],*stack_sg_diag[100];
int stack_sg_columns[100][27],*stack_sg_colptrs[100],stack_sg_list[100],stack_sg_offset[9];
char stack_sg_counts[100];
volatile unsigned stack_invalid[7],stack_done,stack_ticks[12];
/* Adapter geometry: one grid-stride work-item per context; IDS/REDUCE keep one per element. */
static void launch(unsigned kernel,dlp_args *p,unsigned local){
 unsigned global=DLP_GRID_STRIDE(kernel)?local:((unsigned)p->n+local-1)/local*local;
 if(dlp_launch(kernel,p,global,local))official_platform_fail(0x53020001);
}
/* A grid-stride kernel must also accept one work-item per output. */
static void launch_padded(unsigned kernel,dlp_args *p,unsigned local){
 unsigned global=((unsigned)p->n+local-1)/local*local;
 if(dlp_launch(kernel,p,global,local))official_platform_fail(0x53020002);
}
int official_program_entry(void){
 for(unsigned i=0;i<128;++i){
  stack_a[i]=(double)((int)(i%7)-3)*0.25;stack_b[i]=0.5;
  stack_af[i]=(float)stack_a[i];stack_bf[i]=0.5f;
  stack_c[i]=1;stack_cf[i]=1;
 }
 for(unsigned i=0;i<70;++i)stack_strided[i]=123;
 for(unsigned i=0;i<32;++i)stack_strided_gemm[i]=123;
 dlp_args p={0};p.a=stack_a;p.c=stack_copy;p.n=35;p.ar=1;p.cr=1;
 unsigned local=dlp_local_size();
 stack_ticks[0]=(unsigned)official_cycle_read();launch(DLP_COPY64,&p,local);
 p.a=stack_af;p.c=stack_copyf;launch(DLP_COPY32,&p,local);
 p.a=stack_a;p.c=stack_axpy;p.alpha=2;launch(DLP_AXPY64,&p,local);
 p.a=stack_af;p.c=stack_axpyf;launch(DLP_AXPY32,&p,local);
 stack_ticks[1]=(unsigned)official_cycle_read();
 p.a=stack_a;p.b=stack_b;p.c=stack_gemv;p.n=5;p.k=7;p.ar=1;p.ac=5;p.br=1;p.beta=0;
 stack_ticks[2]=(unsigned)official_cycle_read();launch(DLP_GEMV64,&p,local);
 p.a=stack_af;p.b=stack_bf;p.c=stack_gemvf;launch(DLP_GEMV32,&p,local);
 stack_ticks[3]=(unsigned)official_cycle_read();
 p.a=stack_a;p.b=stack_b;p.c=stack_gemm;p.n=15;p.m=5;p.cols=3;p.k=7;p.br=1;p.bc=7;p.cr=1;p.cc=5;
 stack_ticks[4]=(unsigned)official_cycle_read();launch(DLP_GEMM64,&p,local);
 p.a=stack_af;p.b=stack_bf;p.c=stack_gemmf;launch(DLP_GEMM32,&p,local);
 stack_ticks[5]=(unsigned)official_cycle_read();
 p.a=stack_a;p.c=stack_reduce;p.n=35;
 stack_ticks[6]=(unsigned)official_cycle_read();launch(DLP_REDUCE64,&p,local);
 p.a=stack_af;p.c=stack_reducef;launch(DLP_REDUCE32,&p,local);
 stack_ticks[7]=(unsigned)official_cycle_read();
 p.c=stack_ids;p.n=35;launch(DLP_IDS,&p,local);
 /* A second local size checks idle threads, generation reset and buffer reuse. */
 unsigned small=local>1?local/2:1;
 p.a=stack_a;p.c=stack_reduce;p.n=13;launch(DLP_REDUCE64,&p,small);
 p.a=stack_af;p.c=stack_reducef;launch(DLP_REDUCE32,&p,small);
 p.a=stack_a;p.c=stack_strided;p.n=35;p.ar=2;p.cr=2;
 stack_ticks[8]=(unsigned)official_cycle_read();launch_padded(DLP_COPY64,&p,local);
 p.a=stack_a;p.b=stack_b;p.c=stack_strided_gemm;p.n=15;p.m=5;p.cols=3;p.k=7;
 p.ar=7;p.ac=1;p.br=3;p.bc=1;p.cr=6;p.cc=2;p.alpha=2;p.beta=0;
 launch_padded(DLP_GEMM64,&p,local);stack_ticks[9]=(unsigned)official_cycle_read();
 /* Non-dyadic operands: the host replays the exact operation order bitwise.
  * Values are integers times compile-time reciprocals, not target divisions;
  * wrapped counters reproduce (i*s+o)%q without software multiply/modulo. */
 for(int i=0,ka=0,kb=3,kc=1,kx=1,ky=5;i<99;++i){
  if(i<63)stack_nd_a[i]=(double)(ka-11)*(1.0/17.0);
  if(i<77)stack_nd_b[i]=(double)(kb-9)*(1.0/13.0);
  stack_nd_c[i]=stack_nd_c2[i]=(double)(kc-14)*(1.0/11.0);
  if(i<7)stack_nd_x[i]=(double)(kx-4)*(1.0/7.0);
  if(i<9)stack_nd_y[i]=(double)(ky-5)*(1.0/3.0);
  if((ka+=7)>=23)ka-=23;
  if((kb+=5)>=19)kb-=19;
  if((kc+=3)>=29)kc-=29;
  if((kx+=4)>=9)kx-=9;
  if((ky+=2)>=11)ky-=11;
 }
 p.a=stack_nd_a;p.b=stack_nd_b;p.c=stack_nd_c;p.n=99;p.m=9;p.cols=11;p.k=7;
 p.ar=1;p.ac=9;p.br=1;p.bc=7;p.cr=1;p.cc=9;p.alpha=-1;p.beta=1;
 stack_ticks[10]=(unsigned)official_cycle_read();launch(DLP_GEMM64,&p,local);
 p.b=stack_nd_x;p.c=stack_nd_y;p.n=9;p.alpha=1.3;p.beta=-0.7;launch(DLP_GEMV64,&p,local);
 stack_ticks[11]=(unsigned)official_cycle_read();
 /* Same GEMM, one work-item per output: g >= 8m also covers the dividing decomposition. */
 p.b=stack_nd_b;p.c=stack_nd_c2;p.n=99;p.alpha=-1;p.beta=1;launch_padded(DLP_GEMM64,&p,local);
 for(unsigned i=0;i<5;++i){
  stack_rowptrs[i]=stack_rows[i];stack_colptrs[i]=stack_columns[i];stack_counts[i]=3;
  for(unsigned j=0;j<3;++j){stack_rows[i][j]=(double)(i+j)*0.25;stack_columns[i][j]=(int)(i+j);}
 }
 p.a=stack_rowptrs;p.b=stack_b;p.c=stack_spmv;p.indices=stack_colptrs;p.counts=stack_counts;p.n=5;
 launch(DLP_SPMV64,&p,local);
 p.a=stack_a;p.b=stack_b;p.c=stack_products;launch(DLP_PRODUCTS64,&p,local);
 p.c=stack_waxpby;p.alpha=1;p.beta=2;launch(DLP_WAXPBY64,&p,local);
 /* Multicolor SYMGS: parity colors, forward 0..7 then backward 7..0, non-dyadic
  * values from wrapped counters (no software multiply/modulo); host replays bitwise. */
 {
  int row=0,kv=0,kd=0,kr=0,kx=0,fill[8];
  for(int c=0;c<9;++c)stack_sg_offset[c]=0;
  for(int z=0;z<4;++z)for(int y=0;y<5;++y)for(int x=0;x<5;++x,++row){
   int count=0;
   for(int dz=-1;dz<=1;++dz)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
    if(x+dx<0 || x+dx>4 || y+dy<0 || y+dy>4 || z+dz<0 || z+dz>3)continue;
    if(!dx && !dy && !dz){
     stack_sg_values[row][count]=26.0+(double)kd*(1.0/13.0);stack_sg_diag[row]=&stack_sg_values[row][count];
     if(++kd>=7)kd=0;
    }else{stack_sg_values[row][count]=-1.0-(double)kv*(1.0/17.0);if((kv+=3)>=5)kv-=5;}
    stack_sg_columns[row][count++]=row+dx+5*dy+25*dz;
   }
   stack_sg_counts[row]=(char)count;stack_sg_rowptrs[row]=stack_sg_values[row];stack_sg_colptrs[row]=stack_sg_columns[row];
   stack_sg_r[row]=(double)(kr-5)*(1.0/7.0);if((kr+=4)>=11)kr-=11;
   stack_sg_x[row]=(double)(kx-6)*(1.0/19.0);if((kx+=5)>=13)kx-=13;
   ++stack_sg_offset[(x&1)+2*(y&1)+4*(z&1)+1];
  }
  for(int c=0;c<8;++c){stack_sg_offset[c+1]+=stack_sg_offset[c];fill[c]=stack_sg_offset[c];}
  row=0;
  for(int z=0;z<4;++z)for(int y=0;y<5;++y)for(int x=0;x<5;++x,++row)stack_sg_list[fill[(x&1)+2*(y&1)+4*(z&1)]++]=row;
  p.a=stack_sg_rowptrs;p.indices=stack_sg_colptrs;p.counts=stack_sg_counts;p.diag=stack_sg_diag;
  p.b=stack_sg_r;p.c=stack_sg_x;
  for(int pass=0;pass<2;++pass)for(int k=0;k<8;++k){
   int c=pass?7-k:k;p.list=stack_sg_list+stack_sg_offset[c];p.n=stack_sg_offset[c+1]-stack_sg_offset[c];
   launch(DLP_SYMGS64,&p,local);
  }
 }
 p.n=5;
 stack_invalid[0]=(unsigned)(dlp_launch(DLP_IDS,&p,8,0)!=0);
 stack_invalid[1]=(unsigned)(dlp_launch(DLP_IDS,&p,8,local+1)!=0);
 stack_invalid[2]=(unsigned)(dlp_launch(DLP_KERNEL_COUNT,&p,8,1)!=0);
 stack_invalid[3]=(unsigned)(dlp_launch(DLP_IDS,&p,3,1)!=0);
 stack_invalid[5]=(unsigned)(dlp_launch(DLP_COPY64,&p,0,local)!=0);
 p.m=2;p.cols=3;stack_invalid[6]=(unsigned)(dlp_launch(DLP_GEMM64,&p,local,local)!=0); /* n != m*cols */
 p.n=0;stack_invalid[4]=(unsigned)(dlp_launch(DLP_IDS,&p,0,1)==0);
#ifdef DLP_CORRUPT
 stack_gemm[0]+=1.0;
#endif
 stack_done=1;
 return 0;
}
