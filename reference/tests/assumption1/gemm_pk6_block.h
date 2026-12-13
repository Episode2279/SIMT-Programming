// The pk6 4 x 4 GEMM block of the GPU fair point (scaling.c GEMM_PEAK 6) on blocked operands, shared by the
// GPU's scratchpad GEMM gemm{n}tcpk6 (tcdm_kernels.c TC_GEMM_PK6, on the TCDM tiles), the packed cache-side
// control gemm{n}cbk (cache_packed_kernels.c, on the packed buffers) and the in-place control gemm{n}cbpk6
// (cache_blocked_kernels.c, on the arrays). Macros only, included inside the kernel function; the includer
// defines the layout of one call as for mimd_gemm_block.h:
//   TC_KB   k values per call (a multiple of 4)
//   TC_AST  words between the block's A rows (a_i = ar[i * TC_AST + k])
//   TC_BST  words between B rows k and k + 1
//   TC_CS   words between the block's four columns j (in B and in C)
//   TC_CST  words between the block's C rows
// PK6T_BLOCK(first) is one call on the pointers ar (A row 0 at the chunk's first k), bc (B row of the first
// k, column 0 of the block) and ct (C row 0, column 0 of the block): k unrolled by four, every A and B
// operand at an immediate offset of ar and bc, 16 FMAs per k on register accumulators; first: the first k
// chunk of a block, which starts from zero (its first k step adds the products to +0.0), otherwise from c_ij
// at ct[i * TC_CST + j * TC_CS], where the call stores them. Same FMAs in the same k order per accumulator as
// the assembly loop of mimd_gemm_block.h. The call advances ar and bc.
#define PK6T_ROW(i) c##i##0 = gpu_fma(c##i##0, a##i, b0); c##i##1 = gpu_fma(c##i##1, a##i, b1); \
                    c##i##2 = gpu_fma(c##i##2, a##i, b2); c##i##3 = gpu_fma(c##i##3, a##i, b3);
#define PK6T_STEP(u) { const float *br = bc + (u) * TC_BST; \
            float a0 = ar[(u)], a1 = ar[TC_AST + (u)], a2 = ar[2 * TC_AST + (u)], a3 = ar[3 * TC_AST + (u)]; \
            float b0 = br[0], b1 = br[TC_CS], b2 = br[2 * TC_CS], b3 = br[3 * TC_CS]; \
            PK6T_ROW(0) PK6T_ROW(1) PK6T_ROW(2) PK6T_ROW(3) }
#define PK6T_C(op) op(0, 0) op(0, 1) op(0, 2) op(0, 3) op(1, 0) op(1, 1) op(1, 2) op(1, 3) \
                   op(2, 0) op(2, 1) op(2, 2) op(2, 3) op(3, 0) op(3, 1) op(3, 2) op(3, 3)
#define PK6T_DECL(i, j) float c##i##j;
#define PK6T_LOAD(i, j) c##i##j = ct[(i) * TC_CST + (j) * TC_CS];
#define PK6T_STORE(i, j) ct[(i) * TC_CST + (j) * TC_CS] = c##i##j;
// PK6T_FZERO (set by the includer, default 0): the first k step of a first chunk adds its products to a register
// holding +0.0, c_ij = a_i * b_j + 0.0, which is the FMA the zeroed accumulators gave (the same n^3 FMAs,
// bit-identical results), so the block starts with one fmv.w.x instead of sixteen FP register writes; the first
// 4-step group runs in front of the loop on both paths.
#ifndef PK6T_FZERO
#define PK6T_FZERO 0
#endif
#if PK6T_FZERO
#define PK6T_ZROW(i) c##i##0 = gpu_fma_add(a##i, b0, z_); c##i##1 = gpu_fma_add(a##i, b1, z_); \
                     c##i##2 = gpu_fma_add(a##i, b2, z_); c##i##3 = gpu_fma_add(a##i, b3, z_);
#define PK6T_STEP0Z { const float *br = bc; const float z_ = gpu_fzero(); \
            float a0 = ar[0], a1 = ar[TC_AST], a2 = ar[2 * TC_AST], a3 = ar[3 * TC_AST]; \
            float b0 = br[0], b1 = br[TC_CS], b2 = br[2 * TC_CS], b3 = br[3 * TC_CS]; \
            PK6T_ZROW(0) PK6T_ZROW(1) PK6T_ZROW(2) PK6T_ZROW(3) }
#define PK6T_BLOCK(first) \
            PK6T_C(PK6T_DECL) \
            if (first) { PK6T_STEP0Z } else { PK6T_C(PK6T_LOAD) PK6T_STEP(0) } \
            PK6T_STEP(1) PK6T_STEP(2) PK6T_STEP(3) \
            ar += 4, bc += 4 * TC_BST; \
            for (unsigned k = 4; k < TC_KB; k += 4, ar += 4, bc += 4 * TC_BST) { \
                PK6T_STEP(0) PK6T_STEP(1) PK6T_STEP(2) PK6T_STEP(3) \
            } \
            PK6T_C(PK6T_STORE)
#else
#define PK6T_ZERO(i, j) c##i##j = 0.0f;
#define PK6T_BLOCK(first) \
            PK6T_C(PK6T_DECL) \
            if (first) { PK6T_C(PK6T_ZERO) } else { PK6T_C(PK6T_LOAD) } \
            for (unsigned k = 0; k < TC_KB; k += 4, ar += 4, bc += 4 * TC_BST) { \
                PK6T_STEP(0) PK6T_STEP(1) PK6T_STEP(2) PK6T_STEP(3) \
            } \
            PK6T_C(PK6T_STORE)
#endif
