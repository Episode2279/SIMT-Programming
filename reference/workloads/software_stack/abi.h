#ifndef DLP_SOFTWARE_STACK_ABI_H
#define DLP_SOFTWARE_STACK_ABI_H
/* AOT ABI v3. OpenCL C and target C consume this same layout, not host pointers.
 * BLAS/HPCG kernels are grid-stride loops over p->n outputs, so any nonzero
 * global size covers them; IDS/REDUCE keep one work-item per element.
 * v3 appends the SYMGS color row list and diagonal-pointer fields, and the GEMM
 * column count (n = m*cols), so column loops need no division. */
#ifdef __OPENCL_C_VERSION__
#define DLP_GLOBAL __global
#else
#define DLP_GLOBAL
#endif
#define DLP_COPY64 0
#define DLP_AXPY64 1
#define DLP_GEMV64 2
#define DLP_GEMM64 3
#define DLP_COPY32 4
#define DLP_AXPY32 5
#define DLP_GEMV32 6
#define DLP_GEMM32 7
#define DLP_REDUCE64 8
#define DLP_REDUCE32 9
#define DLP_IDS 10
#define DLP_SPMV64 11
#define DLP_WAXPBY64 12
#define DLP_PRODUCTS64 13
#define DLP_SCAL64 14
#define DLP_SWAP64 15
#define DLP_GER64 16
#define DLP_SYMGS64 17
#define DLP_KERNEL_COUNT 18
#define DLP_GRID_STRIDE(k) ((k)!=DLP_REDUCE64 && (k)!=DLP_REDUCE32 && (k)!=DLP_IDS)
#define DLP_LOCAL_BYTES 256
typedef struct {
    DLP_GLOBAL void *a, *b, *c;
    int n, m, k;
    int ar, ac, br, bc, cr, cc;
    double alpha, beta;
    DLP_GLOBAL void *indices, *counts;
    DLP_GLOBAL void *list, *diag; /* SYMGS: rows of one color; matrixDiagonal */
    int cols;                     /* GEMM: output columns */
} dlp_args;
#ifndef __OPENCL_C_VERSION__
#ifdef __cplusplus
extern "C" {
#endif
/* Returns nonzero for unsupported geometry; no implicit host fallback. */
int dlp_launch(unsigned kernel, const dlp_args *, unsigned global, unsigned local);
unsigned dlp_local_size(void);
extern volatile unsigned dlp_thread_work[], dlp_launch_count;
#ifdef __cplusplus
}
#endif
#endif
#endif
