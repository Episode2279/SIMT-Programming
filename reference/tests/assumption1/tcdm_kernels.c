// Double-buffered SPMD kernels of the MIMD cluster on the scratchpad organization (Mimd_cluster
// DSIDE = 3, rtl-common/tcdm): the data set lives in external memory; the threads compute on
// tiles that the cluster DMA has moved into the TCDM while the next tiles are being transferred
// (PULP style). Same data, oracle, markers and result check as scaling.c; the thread stacks are in
// the TCDM (scaling_start_tcdm.S). Compile-time tile parameters come from the image builder
// (tools/lib/kernel_images.py): TC_RB, TC_CB, TC_KB (GEMM) or TC_CHUNK (AXPY), and the apertures.
//
// GEMM (WORKLOAD 1, the pk6 4 x 4 block, software pipelined in assembly): a tile is TC_RB rows of A
// and C, a column group of CW = 4*TC_CB contiguous columns and TC_KB values of k. Thread tid owns
// one 4 x 4 block of C per tile: rows 4*(tid / TC_CB).., columns ic + j*TC_CB of the group (ic =
// tid % TC_CB, j < 4: the pk6 column mapping applied inside the group, so neighbouring threads read
// neighbouring B words); the tile holds TEST_THREADS blocks. Step order: column group, row block, k
// chunk; the A tile is loaded every step, the B tile only when the (group, k chunk) changes, so
// with a full-K chunk B stays resident over a column group. The A tile rows are padded by one word
// in the TCDM (row stride TC_KB + 1 words), so the four A rows of a block fall into four different
// banks. A, B and C tiles are double buffered; the C tile is written back by the DMA after the last
// k chunk of a block. The DMA commands are spread over the harts (command c by hart c mod
// TEST_THREADS); each issuing hart waits for its own commands before the barrier that publishes the
// next tile.
// AXPY (WORKLOAD 5): chunks of TC_CHUNK elements of a and b in, output chunks out, double buffered.
// TC_PER_CORE (tcdm.mapping per_core): the scratchpad is P private regions of TC_REGION_BYTES, one
// per core (a core reaches only its own region). Every core holds the tiles of its own threads and
// its first hart issues the DMA commands of its own tiles; nothing is broadcast, so data needed by
// several cores is moved once per core. GEMM: the T threads of a core take T neighbouring quads of
// one block row, columns 4t..4t+3 of the core's 4T contiguous columns, so the core's tiles are its
// four rows of A (padded) and 4T columns of B and C; the inner loop is the same pipelined assembly
// 4 x 4 block with B/C rows of 4T words and a column stride of one word. AXPY: core c takes elements [c * TC_CHUNK_CORE, (c + 1) * TC_CHUNK_CORE)
// of every chunk, its threads interleaved as all threads are in the shared version. Same steps and
// barriers as the shared version; the thread stacks are at the top of their core's region.
// TC_BCAST (tcdm.dma_broadcast, with TC_PER_CORE): the DMA writes one transfer into several regions,
// so every tile crosses the external memory once per cluster as in the shared version: the four A
// rows of a block row go to the CPR cores of that block row in one command (issued by the first of
// them), the B columns of a core's column position to the cores at that position in every block
// row (issued by the core in block row 0). Region layout, steps and barriers as without broadcast;
// each issuing hart waits for its own last command before the barrier that publishes the tiles.
// TC_B_SINGLE (chosen by the image builder for broadcast when a full-k chunk fits only with one B
// buffer): TC_KB = N, so the B columns stay resident over a column group; their single buffer is
// refilled after the compute barrier of the group's last step, before the next group starts.
// TC_ORG_C (organization C: SSR, FREP, SSR + FREP) replaces only the inner loop of a step; the tiles,
// the DMA commands (with or without broadcast, resident B) and the barriers are those of the mapping,
// and the stream bases point into the hart's tiles (with TC_PER_CORE, its core's own region). The GPU
// (TC_GPU, Gpu_partitionedCore DSIDE 3 with SSR, and FREP for SSR + FREP) runs the SSR and the SSR + FREP
// loops unchanged: every thread of a warp writes the same warp-uniform stream fields and its own bases
// (docs/ssr_frep.md section 5.2); the FREP-only loop needs frep.o with rd = 1, which the GPU does not have.
// TC_GPU (the GPU core on the scratchpad, Gpu_partitionedCore DSIDE = 3): the same SPMD kernels, steps,
// tiles and barriers. A request source is a partition (four lanes, its own staging copy of the DMA
// registers); TC_THREADS_PER_CORE is the threads per source. Shared mapping (organization B): command c is
// issued by the first thread of partition c mod sources (thread 4p: slice 0, lane 0 of partition p; the GPU
// numbers its threads 4 * partition + lane + P * slice). The issuing thread polls DONE for its own commands
// (never WAIT, which would hold its partition's in-order request stream) before the barrier that publishes a
// tile, also for the last outputs. With the warm-up pass (kernel_warmup.h) the measured pass is the second one. TC_GEMM_PK6 (GPU only) replaces the pipelined assembly GEMM
// loop by the GPU fair point's pk6 C loop (scaling.c GEMM_PEAK 6, gemm_pk6_block.h) on the same tiles.
// TC_GPU with TC_PER_CORE (organization D: one private region per partition, Gpu_partitionedCore
// TCDM_MAPPING; with TC_BCAST also the DMA broadcast): the per-core layout with the partition as the
// "core": thread tid belongs to partition (tid / 4) mod sources as its local thread tid mod 4 + 4 * (tid / P),
// so the partition's first thread (local thread 0, tid 4p) issues its commands. GEMM: a partition's block
// is TC_SBR block rows of quads (the shared-mapping tile of its threads, in its region, with the pk6 column
// mapping: the four lanes of a slice read neighbouring words), the partitions take neighbouring row blocks
// of the tile, so the A rows of a partition are its own and the B columns are those of every partition
// (with broadcast, one command of partition 0 writes them into every region). AXPY: as the MIMD's.
// TC_DMA_MODE 3 (tcdm.kernel_mode resident; every mapping, both cores): the window with the data already in the
// TCDM. The tiles of every step get buffers of their own (the resident layouts below, with the tile layouts'
// strides and padding); main() moves the whole data set in before the start marker and the outputs out after the
// end markers, with the issuing threads of the commands above, so the window runs the same steps, inner loops and
// compute barriers without a DMA beat.
// The window (both cores, every mapping and mode) has no other external access than the threads' marker stores:
// the AXPY reads alpha before the start marker and a barrier lets every thread's read complete before the first
// start marker; the window end (kernel_warmup.h KERNEL_WINDOW_END) keeps the done flags and the result check out of
// it (tools/lib/tcdm_config.py validate_tcdm_measurement checks the count).
#include <stddef.h>
#include <stdint.h>
#include "data.h"
#include "gpu_simt.h"
#include "mimd_dma.h"
#include "kernel_warmup.h"

#if defined(TEST_THREADS) && TEST_THREADS > 32
#define MARKER_SLOTS TEST_THREADS
#else
#define MARKER_SLOTS 32
#endif
static volatile uint32_t done[MARKER_SLOTS];
volatile uint32_t measurement_start[MARKER_SLOTS];
volatile uint32_t measurement_end[MARKER_SLOTS];
KERNEL_PASS_TABLE(MARKER_SLOTS);

#define TCF(byte_off) ((float *)(TCDM_BASE + (byte_off)))
#define TCA(p) ((uint32_t)(uintptr_t)(p))
#ifndef TC_PER_CORE
#define TC_PER_CORE 0
#endif
#ifndef TC_BCAST
#define TC_BCAST 0
#endif
// Staging registers are per physical core. Only its first hart programs them, including T>1.
#ifndef TC_THREADS_PER_CORE
#define TC_THREADS_PER_CORE 1
#endif
#ifndef TC_GPU
#define TC_GPU 0
#endif
#ifndef TC_GEMM_PK6
#define TC_GEMM_PK6 0
#endif
#ifndef TC_GEMM_SG
#define TC_GEMM_SG 0
#endif
// TC_SG_LEAN (with TC_GEMM_SG on organization B, double buffered): the step's tile pointers are kept per thread and
// toggled between the two buffers with an XOR (as the MIMD kernel does) instead of being recomputed from the step
// number; every warp executes the step code, so each saved integer instruction is WARP_SLICES execute slots per
// warp and step.
#ifndef TC_SG_LEAN
#define TC_SG_LEAN 0
#endif
#if TC_GPU
#if defined(TC_ORG_C) && TC_ORG_C == 2
#error "the FREP-only loop uses frep.o with rd = 1 (run-ahead operand supply), which the GPU's FREP does not have"
#endif
#if defined(TC_ORG_C) && (TC_GEMM_PK6 || TC_GEMM_SG)
#error "TC_GEMM_PK6 and TC_GEMM_SG replace the baseline loop; the organization C loops are their own"
#endif
#if TC_GEMM_PK6 && TC_GEMM_SG
#error "TC_GEMM_PK6 and TC_GEMM_SG are two inner loops"
#endif
#if TC_GEMM_SG && defined(TC_PER_CORE) && TC_PER_CORE
#error "TC_GEMM_SG is generated for the tile layout of the shared mapping"
#endif
// GPU: the staging registers are per partition (request source); its first thread programs them.
#define TC_SOURCES (TEST_THREADS / TC_THREADS_PER_CORE)
#define ISSUER(c) ((4 * ((c) % TC_SOURCES)) == tid)
#else
#if TC_GEMM_PK6 || TC_GEMM_SG
#error "TC_GEMM_PK6 and TC_GEMM_SG are GPU inner loops"
#endif
#define ISSUER(c) ((((c) * TC_THREADS_PER_CORE) % TEST_THREADS) == tid)
#endif
// Where double buffering pushes the next step's inputs. 0: at the start of step s, after the barrier that publishes
// its tiles, the inputs of step s + 1. 1 (the GPU's per-partition regions, organization D): at the end of step s - 1,
// after its waits and before that barrier, the same commands (one barrier latency earlier; their buffers are free
// since the compute barrier of step s - 1). The GPU starts the runnable thread with the smallest PC (GROUP_POLICY 1),
// so a diverged warp merges where the group that is behind reaches the others' PC: the issuing thread's commands
// before the compute merge with its warp only if the compiler lays them out in line before the compute loop. In the
// per-partition kernels it places them out of line at the loop's end (the loop header is copied into the latch);
// the warp's other threads then run the whole compute first and the issuing thread runs it alone afterwards (the
// warp executes the compute twice). Before the barrier, the barrier is the join, whatever the layout. The shared
// mapping keeps 0 (its issuer blocks are laid out in line).
#if TC_GPU && TC_PER_CORE
#define TC_PREFETCH_AT_BARRIER 1
#else
#define TC_PREFETCH_AT_BARRIER 0
#endif

// Organization C inner loops (docs/ssr_frep.md; the core built with SSR = 1, FREP = 1; the GPU: SSR = 1, and
// FREP = 1 for 3):
// 0 the software-pipelined baseline, 1 SSR-only, 2 FREP-only (GEMM; AXPY keeps the baseline),
// 3 SSR + FREP. Every mapping: the inner loops address the tiles with the layout's strides (TC_BQ,
// TC_CS), so with per-core regions (and broadcast) the streams read and write only the core's region.
#ifndef TC_ORG_C
#define TC_ORG_C 0
#endif
#define OC_SSR (TC_ORG_C == 1 || TC_ORG_C == 3)
#define OC_FREP (TC_ORG_C == 2 || TC_ORG_C == 3)
#define OC_CSRW(csr, v) __asm__ volatile("csrw " #csr ", %0" : : "r"(v))

// 0: overlap with two buffers (original schedule); 1: serial DMA/compute with the same
// two-buffer layout; 2: serial with one buffer. Tile dimensions are identical in all modes.
// 3 (TC_RESIDENT, tcdm.kernel_mode resident): the data already in the TCDM. Every tile of the steps has a
// buffer of its own (the resident layout below each workload); before the start marker the issuing threads
// move the whole data set in by DMA and wait for their commands, a barrier publishes it, and the window runs
// the same steps, inner loops and compute barriers without any DMA; after the end markers (a barrier: every
// marker is stored) the issuing threads move the outputs out and wait, so the result check reads external
// memory as in the other modes. The tile parameters are those of the double-buffered kernel.
#ifndef TC_DMA_MODE
#define TC_DMA_MODE 0
#endif
#define TC_RESIDENT (TC_DMA_MODE == 3)
#if TC_RESIDENT && !defined(TC_RESIDENT_BYTES)
#error "the resident layout's size TC_RESIDENT_BYTES is set by the image builder"
#endif
#if TC_DMA_MODE == 2
#define TC_BUFFERS 1
#define TC_BUF(i) 0u
#else
#define TC_BUFFERS 2
#define TC_BUF(i) ((i) & 1)
#endif

// TC_ONE_BARRIER_GPU (the GPU on the shared mapping with double buffering and the baseline or pk6 inner loop,
// organization B): one barrier per GEMM step instead of two, with the same DMA commands (sources, destinations,
// sizes, strides), issuing threads and waits. At the start of step s, after the barrier that ended step s - 1, the
// third issuing thread pushes the C tile of the block that step s - 1 completed (that barrier published its stores),
// then the inputs of step s + 1 are pushed (their buffers were last read by step s - 1); the commands enter the DMA
// queue in the order of the two-barrier schedule. After the compute the issuing threads wait for their inputs and,
// before a block's last barrier, for the C tile pushed at its start (whose buffer the next block reuses); the
// step's one barrier publishes the tiles of step s + 1, frees the buffers of step s and makes the C tile of step s
// complete. The C tile of the last block is pushed after the loop.
// The GPU starts the group with the smallest PC (above), so a push that the compiler lays out after the compute
// would make the warp run the compute twice, and address arithmetic outside the issuing thread's branch would be
// executed by every warp of every step. The pushes before the compute are therefore TC_TPUSH: one assembly block
// that the other threads skip with one forward branch, in which the issuing thread loads the command from a
// descriptor table (the step's SRC and DST, the command's ROW_BYTES, ROWS and strides) and makes the accesses of
// mimd_dma_2d (the six register stores, the store to CMD and the read of the command id, in that order); its warp
// merges at the end of the block whatever the compiler's block layout. The threads build the table in the TCDM
// after the C tiles before the first barrier: TC_TK, 4 words per command (A, B, C), then 6 words per step
// {A SRC, A DST, B SRC, B DST, C SRC, C DST} (SRC 0: no such command in the step; a source is never address 0).
#if TC_GPU && !TC_PER_CORE && TC_DMA_MODE == 0 && TC_ORG_C == 0
#define TC_ONE_BARRIER_GPU 1
// One command of the step record at TP_ (pair offset EO_) with the constants at KP_ (offset KO_), by the thread
// with ISSUE_ != 0: ID_ gets the command id and FLAG_ 1 when it pushed one.
#define TC_TPUSH(ISSUE_, ID_, FLAG_, TP_, EO_, KP_, KO_) do { \
        uint32_t t0_, t1_, t2_, t3_, t4_, t5_; \
        __asm__ volatile("beqz %[p], 1f\n\t" \
                         "lw %[t0], %[eo](%[tp])\n\tbeqz %[t0], 1f\n\tlw %[t1], %[eo]+4(%[tp])\n\t" \
                         "lw %[t2], %[ko](%[kp])\n\tlw %[t3], %[ko]+4(%[kp])\n\t" \
                         "lw %[t4], %[ko]+8(%[kp])\n\tlw %[t5], %[ko]+12(%[kp])\n\t" \
                         "sw %[t0], 0x00(%[base])\n\tsw %[t1], 0x04(%[base])\n\tsw %[t2], 0x08(%[base])\n\t" \
                         "sw %[t3], 0x0c(%[base])\n\tsw %[t4], 0x10(%[base])\n\tsw %[t5], 0x14(%[base])\n\t" \
                         "sw zero, 0x18(%[base])\n\tlw %[id], 0x18(%[base])\n\tli %[f], 1\n" \
                         "1:\n" \
                         : [id] "+r"(ID_), [f] "+r"(FLAG_), [t0] "=&r"(t0_), [t1] "=&r"(t1_), [t2] "=&r"(t2_), \
                           [t3] "=&r"(t3_), [t4] "=&r"(t4_), [t5] "=&r"(t5_) \
                         : [p] "r"(ISSUE_), [tp] "r"(TP_), [kp] "r"(KP_), [eo] "i"(EO_), [ko] "i"(KO_), \
                           [base] "r"(DMA_BASE) \
                         : "memory"); \
    } while (0)
#else
#define TC_ONE_BARRIER_GPU 0
#endif

#if WORKLOAD == 5
#define TC_KERNEL_PARAMS unsigned tid, float sc KERNEL_PARAMS
#else
#define TC_KERNEL_PARAMS unsigned tid KERNEL_PARAMS
#endif
#if TC_PER_CORE && TC_GPU
// This thread's partition (its region) and local thread: lane + 4 * slice (thread 4 * partition + lane + P * slice).
#define CORE ((tid / 4) % TC_SOURCES)
#define LT (tid % 4 + 4 * (tid / (4 * TC_SOURCES)))
#elif TC_PER_CORE
// This hart's core (its region) and thread on the core.
#define CORE (tid / TC_THREADS_PER_CORE)
#define LT (tid % TC_THREADS_PER_CORE)
#endif
__attribute__((noinline)) static void kernel(TC_KERNEL_PARAMS) {
#if WORKLOAD == 1
#define CW (4 * TC_CB)
#define NRB (MATRIX_N / TC_RB)
#define NCB (MATRIX_N / CW)
#define NKC (MATRIX_N / TC_KB)
#define STEPS (NCB * NRB * NKC)
#define AS (TC_KB + 1)
#if TC_PER_CORE
    // The source's block of the tile: SROWS rows (TC_SBR block rows; a MIMD core one) x CCOLS columns (SQ
    // quads), CPR sources per row of blocks; source CORE has block row CORE / CPR, position CORE % CPR.
#ifdef TC_SBR
#define SQ (TC_THREADS_PER_CORE / TC_SBR)
#define SROWS (4 * TC_SBR)
#else
#define SQ TC_THREADS_PER_CORE
#define SROWS 4
#endif
#define CPR (TC_CB / SQ)
#define CCOLS (4 * SQ)
#define RG(byte_off) TCF(CORE * TC_REGION_BYTES + (byte_off))
#define A_TILE (SROWS * AS)
#define B_TILE (TC_KB * CCOLS)
#define C_TILE (SROWS * CCOLS)
#ifndef TC_B_SINGLE
#define TC_B_SINGLE 0
#endif
#if TC_B_SINGLE && (!TC_BCAST || TC_DMA_MODE != 0 || MATRIX_N != TC_KB)
#error "TC_B_SINGLE needs broadcast, double buffering and a full-k chunk"
#endif
#define B_BUFFERS (TC_B_SINGLE ? 1 : TC_BUFFERS)
#define AT(buf) RG((buf) * A_TILE * 4)
#define BT(buf) RG((TC_BUFFERS * A_TILE + (TC_B_SINGLE ? 0 : (buf)) * B_TILE) * 4)
#define CT(buf) RG((TC_BUFFERS * A_TILE + B_BUFFERS * B_TILE + (buf) * C_TILE) * 4)
#define BROW CCOLS
#else
#define A_TILE (TC_RB * AS)
#define B_TILE (TC_KB * CW)
#define C_TILE (TC_RB * CW)
#define AT(buf) TCF((buf) * A_TILE * 4)
#define BT(buf) TCF((TC_BUFFERS * A_TILE + (buf) * B_TILE) * 4)
#define CT(buf) TCF((TC_BUFFERS * A_TILE + TC_BUFFERS * B_TILE + (buf) * C_TILE) * 4)
#define BROW CW
#endif
#if TC_RESIDENT
    // Resident layout: the tiles of every step in buffers of their own, with the strides of the tile layout (A rows
    // AS words apart, the padding included; B and C rows BROW words), as panels that one DMA command or one per tile
    // fills. A tile has TROWS rows (shared: TC_RB; a private region: the source's SROWS), a panel the PROWS rows of the
    // NRB row blocks. A panel kc: the k chunk's TC_KB columns of this source's A rows, the A tile (rb, kc) from its row
    // rb * TROWS on. B panel cb: every k row of the column group's BROW columns of this source, the B tile (cb, kc)
    // from its row kc * TC_KB on. C panel cb: this source's rows of the column group, the C tile (cb, rb) from its row
    // rb * TROWS on. The image builder computes the same size (kernel_images.tcdm_resident_layout).
#if TC_PER_CORE
#define TROWS SROWS
#define RES(byte_off) RG(byte_off)
#else
#define TROWS TC_RB
#define RES(byte_off) TCF(byte_off)
#endif
#define PROWS (NRB * TROWS)
#define AP(kc) RES((kc) * PROWS * AS * 4)
#define BP(cb) RES((NKC * PROWS * AS + (cb) * MATRIX_N * BROW) * 4)
#define CP(cb) RES((NKC * PROWS * AS + NCB * MATRIX_N * BROW + (cb) * PROWS * BROW) * 4)
#if 4 * (NKC * PROWS * AS + NCB * MATRIX_N * BROW + NCB * PROWS * BROW) != TC_RESIDENT_BYTES
#error "the resident GEMM layout differs from the image builder's (kernel_images.tcdm_resident_layout)"
#endif
#define STEP_A (AP(kc) + rb * TROWS * AS)
#define STEP_B (BP(cb) + kc * TC_KB * BROW)
#define STEP_C (CP(cb) + rb * TROWS * BROW)
#else
    // The tiles of step s in the double-buffered layout.
#define STEP_A AT(abuf)
#define STEP_B BT(bbuf)
#define STEP_C CT(cbuf)
#endif
#if TC_PER_CORE && TC_BCAST
    // Broadcast: the A rows of block row CORE / CPR from its first core (CORE % CPR == 0) to the CPR
    // cores of the row; the B columns of position CORE % CPR from the core in block row 0 to that
    // position in every block row. Destinations are the issuing core's own buffers (the same offsets
    // in every region). Sets last_id to the id of the hart's last command. (GPU: CPR = 1, so every
    // partition's A command has its own region as the mask, and partition 0 broadcasts the B columns.)
#define NBR (TC_RB / SROWS)
#define A_MASK(g) ((((1u << CPR) - 1u)) << ((g) * CPR))
#define B_MASK(j) (((1u << (NBR * CPR)) - 1u) / ((1u << CPR) - 1u) << (j))
#define ISSUE_IN(s, last_id, issued) do { \
        unsigned s_ = (s), cb_ = s_ / (NRB * NKC), rb_ = (s_ / NKC) % NRB, kc_ = s_ % NKC; \
        unsigned abuf_ = TC_BUF(s_), bbuf_ = (NKC == 1) ? TC_BUF(cb_) : TC_BUF(s_); \
        (issued) = 0; \
        if (LT == 0 && CORE % CPR == 0) { \
            (last_id) = mimd_dma_2d_bcast(A_MASK(CORE / CPR), \
                                          TCA(a + (rb_ * TC_RB + SROWS * (CORE / CPR)) * MATRIX_N + kc_ * TC_KB), \
                                          TCA(AT(abuf_)), TC_KB * 4, SROWS, MATRIX_N * 4, AS * 4); \
            (issued) = 1; \
        } \
        if (LT == 0 && CORE < CPR && (NKC > 1 || rb_ == 0) && (!TC_B_SINGLE || s_ == 0)) { \
            (last_id) = mimd_dma_2d_bcast(B_MASK(CORE), \
                                          TCA(b + (kc_ * TC_KB) * MATRIX_N + cb_ * CW + CORE * CCOLS), \
                                          TCA(BT(bbuf_)), CCOLS * 4, TC_KB, MATRIX_N * 4, CCOLS * 4); \
            (issued) = 1; \
        } \
    } while (0)
    // TC_B_SINGLE: the B columns of step s (the first step of a column group), issued once the
    // compute of the previous step is done (the single B buffer is free).
#define ISSUE_B_LATE(s, last_id, issued) do { \
        unsigned s_ = (s), cb_ = s_ / (NRB * NKC); \
        if (LT == 0 && CORE < CPR) { \
            (last_id) = mimd_dma_2d_bcast(B_MASK(CORE), TCA(b + cb_ * CW + CORE * CCOLS), TCA(BT(0)), \
                                          CCOLS * 4, TC_KB, MATRIX_N * 4, CCOLS * 4); \
            (issued) = 1; \
        } \
    } while (0)
#elif TC_PER_CORE
    // Issue the DMA commands of step s for this core (its SROWS A rows, and its B columns when they
    // change), by the core's first hart. Sets last_id to the id of its last command.
#define ISSUE_IN(s, last_id, issued) do { \
        unsigned s_ = (s), cb_ = s_ / (NRB * NKC), rb_ = (s_ / NKC) % NRB, kc_ = s_ % NKC; \
        unsigned abuf_ = TC_BUF(s_), bbuf_ = (NKC == 1) ? TC_BUF(cb_) : TC_BUF(s_); \
        (issued) = 0; \
        if (LT == 0) { \
            (last_id) = mimd_dma_2d(TCA(a + (rb_ * TC_RB + SROWS * (CORE / CPR)) * MATRIX_N + kc_ * TC_KB), \
                                    TCA(AT(abuf_)), TC_KB * 4, SROWS, MATRIX_N * 4, AS * 4); \
            if (NKC > 1 || rb_ == 0) \
                (last_id) = mimd_dma_2d(TCA(b + (kc_ * TC_KB) * MATRIX_N + cb_ * CW + (CORE % CPR) * CCOLS), \
                                        TCA(BT(bbuf_)), CCOLS * 4, TC_KB, MATRIX_N * 4, CCOLS * 4); \
            (issued) = 1; \
        } \
    } while (0)
#else
    // Issue the DMA commands of step s (the A tile, and the B tile when it changes): command 0 by
    // hart 0, command 1 by hart 1 mod TEST_THREADS. Sets last_id to this hart's command id.
#define ISSUE_IN(s, last_id, issued) do { \
        unsigned s_ = (s), cb_ = s_ / (NRB * NKC), rb_ = (s_ / NKC) % NRB, kc_ = s_ % NKC; \
        unsigned abuf_ = TC_BUF(s_), bbuf_ = (NKC == 1) ? TC_BUF(cb_) : TC_BUF(s_); \
        (issued) = 0; \
        if (ISSUER(0)) { \
            (last_id) = mimd_dma_2d(TCA(a + (rb_ * TC_RB) * MATRIX_N + kc_ * TC_KB), TCA(AT(abuf_)), \
                                    TC_KB * 4, TC_RB, MATRIX_N * 4, AS * 4); \
            (issued) = 1; \
        } \
        if ((NKC > 1 || rb_ == 0) && ISSUER(1)) { \
            (last_id) = mimd_dma_2d(TCA(b + (kc_ * TC_KB) * MATRIX_N + cb_ * CW), TCA(BT(bbuf_)), \
                                    CW * 4, TC_KB, MATRIX_N * 4, CW * 4); \
            (issued) = 1; \
        } \
    } while (0)
#endif
    // Inner loop: the software-pipelined 4 x 4 block of mimd_gemm_block.h on the tiles, A rows AS words
    // apart, B and C rows of BROW = 4 * TC_BQ words, TC_CS words between the four columns of a block. The
    // block accumulates in its C tile: a chunk stores c_ij there, the next k chunk of the block reloads
    // them.
#if TC_PER_CORE && TC_GPU
    // Per-partition tiles: B and C rows of CCOLS words (TC_BQ quads), the pk6 column mapping inside the block
    // (a thread's four columns SQ apart, the lanes of a slice on neighbouring columns, as in the shared tile).
#define TC_BQ SQ
#define TC_CS SQ
#elif TC_PER_CORE
    // Per-core tiles: B and C rows of 4T words (TC_BQ quads), the block's four columns contiguous.
#define TC_BQ TC_THREADS_PER_CORE
#define TC_CS 1
#else
#define TC_BQ TC_CB
#define TC_CS TC_CB
#endif
#define TC_AST AS
#define TC_BST BROW
#define TC_CST BROW
    // TC_MIMD_SCHED (the MIMD cores on the shared mapping with double buffering, organization B): the k loop with
    // two or four 4-step groups per iteration and one set of A registers (mimd_gemm_block.h TC_LOOP_UNROLL,
    // TC_ROTATE), one barrier per step and the DMA commands among the FMAs (TC_ONE_BARRIER below). The other
    // mappings and modes keep the loop and the steps below.
#if !TC_GPU && TC_ORG_C == 0 && TC_KB >= 16 && !TC_PER_CORE && TC_DMA_MODE == 0
#define TC_MIMD_SCHED 1
#define TC_LOOP_UNROLL 1
#define TC_ROTATE 1
#else
#define TC_MIMD_SCHED 0
#endif
    // TC_PC_SCHED (the MIMD cores on the per-core regions with double buffering, organizations D and Dbc): the same
    // k loop, one barrier per step and the DMA commands among the FMAs (TC_PC_ONE_BARRIER below).
#if !TC_GPU && TC_ORG_C == 0 && TC_KB >= 16 && TC_PER_CORE && TC_DMA_MODE == 0
#define TC_PC_SCHED 1
#define TC_LOOP_UNROLL 1
#define TC_ROTATE 1
#else
#define TC_PC_SCHED 0
#endif
#include "mimd_gemm_block.h"
#if TC_MIMD_SCHED && TC_LOOP_U > 1
#define TC_ONE_BARRIER 1
#else
#define TC_ONE_BARRIER 0
#endif
#if TC_PC_SCHED && TC_LOOP_U > 1
#define TC_PC_ONE_BARRIER 1
#else
#define TC_PC_ONE_BARRIER 0
#endif
#if TC_PER_CORE && TC_GPU
    const unsigned ir = LT / SQ, ic = LT % SQ;  // the partition's tiles hold only its own block
#elif TC_PER_CORE
    const unsigned ir = 0, ic = 4 * LT;     // the core's tiles hold only its own rows and columns
#else
    const unsigned ir = tid / TC_CB, ic = tid % TC_CB;
#endif
#if !TC_RESIDENT
    unsigned in_id = 0, in_issued = 0, out_id[2] = {0, 0}, out_issued[2] = {0, 0};
#endif
#if OC_SSR
    // Stream 0: a_i with repeat 3 (c_i0..c_i3), dimensions i (A row stride) and k. Stream 1: b_j
    // (dimension j), replayed for the four rows i from the stream buffer, then k (B row stride).
    // Each element crosses the port once: 2 B per FMA, as the register-blocked loop.
    OC_CSRW(0x7d1, 3u); OC_CSRW(0x7d2, 3u); OC_CSRW(0x7d3, (unsigned)(TC_KB - 1));
    OC_CSRW(0x7d6, (unsigned)(4 * AS)); OC_CSRW(0x7d7, 4u); OC_CSRW(0x7da, 1u);
    OC_CSRW(0x7e1, 0u); OC_CSRW(0x7e2, 3u); OC_CSRW(0x7e3, 3u); OC_CSRW(0x7e4, (unsigned)(TC_KB - 1));
    OC_CSRW(0x7e6, (unsigned)(4 * TC_CS)); OC_CSRW(0x7e7, 0u); OC_CSRW(0x7e8, (unsigned)(4 * BROW));
    OC_CSRW(0x7ea, 0x12u);
#endif
#if TC_ONE_BARRIER
    // One barrier per step, each DMA command among the FMAs of a step. Hart ISSUER(0) pushes the A tile of
    // step s + 1, ISSUER(1) the B tile of step s + 1 when it changes, ISSUER(2) the C tile of the block that
    // step s - 1 completed. The command of every role and step is a descriptor {pb, ps, pd} (the DMA register
    // window or the hart's stand-in block, SRC, DST) in a table in the TCDM after the C tiles; the harts build
    // the tables together before the first barrier. In every step every hart runs the same instructions:
    // three loads of its descriptor among the FMAs of the first k step, the push (SRC, DST, CMD, and the read
    // of the command id) among those of the second, the read of DONE in the last (mimd_gemm_block.h
    // TC_RLOOP), all pairing with FMAs; a hart without a command reads one stand-in descriptor that points to
    // its stand-in block, whose DONE word is far ahead of its command id. ROW_BYTES, ROWS and the strides of a
    // role's commands do not change, and every core has its own staging copy of them, which a push leaves in
    // place: they are written once (the prologue's commands, and for the C tiles below). An issuing hart
    // waits for its command (pushed a step earlier) only when the DONE it read is not past it. The step's one
    // barrier then publishes the tiles of step s + 1, frees the buffers of step s and finds the C buffer of
    // the block after next written back.
#if TEST_THREADS / TC_THREADS_PER_CORE < 3
#error "TC_ONE_BARRIER needs three cores for the three issuing harts (one staging copy each)"
#endif
#define TC_TBL_OFF (4 * (TC_BUFFERS * A_TILE + TC_BUFFERS * B_TILE + TC_BUFFERS * C_TILE))
#define TC_DMY 9                          /* words per stand-in block: SRC, DST, its descriptor, CMD, DONE */
#define TC_DMY_OFF (TC_TBL_OFF + 3 * STEPS * 12)
#if TC_DMY_OFF + 4 * TC_DMY * TEST_THREADS > TCDM_BYTES - (TEST_THREADS << TC_STACK_SHIFT)
#error "the descriptor tables do not fit the TCDM below the stacks"
#endif
#define TC_DMYA(h) (TCDM_BASE + TC_DMY_OFF + 4 * TC_DMY * (h))
#define ISSUER_TID(c) (((c) * TC_THREADS_PER_CORE) % TEST_THREADS)
    {
        uint32_t *const tbl = (uint32_t *)TCF(TC_TBL_OFF);
        volatile uint32_t *const dmy = (volatile uint32_t *)TC_DMYA(tid);
        const unsigned role = ISSUER(0) ? 1u : ISSUER(1) ? 2u : ISSUER(2) ? 3u : 0u;
        dmy[2] = TC_DMYA(tid);
        dmy[3] = 0u;
        dmy[4] = 0u;
        dmy[6] = 0u;
        dmy[7] = 0x40000000u;
        for (unsigned t = tid; t < STEPS; t += TEST_THREADS) {
            const unsigned q = t + 1, qkc = q % NKC, qrb = (q / NKC) % NRB, qcb = q / (NKC * NRB);
            uint32_t *e = tbl + 3 * t;
            e[0] = TC_DMYA(ISSUER_TID(0)); e[1] = 0u; e[2] = 0u;
            if (q < STEPS) {                  // role 1: the A tile of step t + 1
                e[0] = DMA_BASE;
                e[1] = TCA(a + (qrb * TC_RB) * MATRIX_N + qkc * TC_KB);
                e[2] = TCA(AT(TC_BUF(q)));
            }
            e += 3 * STEPS;
            e[0] = TC_DMYA(ISSUER_TID(1)); e[1] = 0u; e[2] = 0u;
            if (q < STEPS && (NKC > 1 || (qrb == 0 && qkc == 0))) {   // role 2: the B tile of step t + 1
                e[0] = DMA_BASE;
                e[1] = TCA(b + (qkc * TC_KB) * MATRIX_N + qcb * CW);
                e[2] = TCA(BT((NKC == 1) ? TC_BUF(qcb) : TC_BUF(q)));
            }
            e += 3 * STEPS;
            e[0] = TC_DMYA(ISSUER_TID(2)); e[1] = 0u; e[2] = 0u;
            if (t > 0 && t % NKC == 0) {      // role 3: the C tile of the block that step t - 1 completed
                const unsigned l = t - 1, lcb = l / (NKC * NRB), lrb = (l / NKC) % NRB;
                e[0] = DMA_BASE;
                e[1] = TCA(CT(TC_BUF(lcb * NRB + lrb)));
                e[2] = TCA(output + (lrb * TC_RB) * MATRIX_N + lcb * CW);
            }
        }
        ISSUE_IN(0, in_id, in_issued);
        if (role == 3u) {
            DMA_REG(DMA_ROW_BYTES) = CW * 4;
            DMA_REG(DMA_ROWS) = TC_RB;
            DMA_REG(DMA_SRC_STRIDE) = CW * 4;
            DMA_REG(DMA_DST_STRIDE) = MATRIX_N * 4;
        }
        if (in_issued) mimd_dma_wait_id(in_id);
        gpu_barrier_hw();
        // The hart's descriptors (an issuing hart steps through its table, the others stay on their own) and
        // its A, B and C pointers in buffer 0 of each tile with the XOR that toggles them to buffer 1.
        uint32_t tp = role ? TCA(tbl + 3 * STEPS * (role - 1)) : TC_DMYA(tid) + 8;
        const uint32_t tinc = role ? 12u : 0u;
        uint32_t ap = TCA(AT(0) + (ir * 4) * AS), bp = TCA(BT(0) + ic + TC_BBIAS), cp = TCA(CT(0) + (ir * 4) * BROW + ic);
        const uint32_t ax = ap ^ TCA(AT(1) + (ir * 4) * AS), bx = bp ^ TCA(BT(1) + ic + TC_BBIAS);
        const uint32_t cx = cp ^ TCA(CT(1) + (ir * 4) * BROW + ic);
#define TC_DX "lw %[pb],0(%[tp])\n\t", "lw %[ps],4(%[tp])\n\t", "lw %[pd],8(%[tp])\n\t", ""
#define TC_DY "sw %[ps],0(%[pb])\n\t", "sw %[pd],4(%[pb])\n\t", "sw zero,24(%[pb])\n\t", "lw %[pid],24(%[pb])\n\t"
#define TC_DZ "lw %[pdn],28(%[pb])\n\t"
        for (unsigned cb = 0; cb < NCB; cb++) {
            for (unsigned rb = 0; rb < NRB; rb++) {
                for (unsigned kc = 0; kc < NKC; kc++) {
                    uint32_t pb, ps, pd, pid, pdn;
                    const float *ar = (const float *)ap, *bc = (const float *)bp;
                    const float *aend = ar + TC_KB - TC_AEND_BACK;
                    const float *ct = (const float *)cp;
                    if (kc == 0) {
                        __asm__ volatile(TC_RLOOP_Z_(TC_DX, TC_DY, TC_DZ)
                                         : [ar] "+r"(ar), [bc] "+r"(bc), [pb] "=&r"(pb), [ps] "=&r"(ps), [pd] "=&r"(pd),
                                           [pid] "=&r"(pid), [pdn] "=&r"(pdn)
                                         : [aend] "r"(aend), [ct] "r"(ct), [tp] "r"(tp) TC_BSTEP_INPUT
                                         : TC_FREGS, "memory");
                    } else {
                        __asm__ volatile(TC_RLOOP_A_(TC_DX, TC_DY, TC_DZ)
                                         : [ar] "+r"(ar), [bc] "+r"(bc), [pb] "=&r"(pb), [ps] "=&r"(ps), [pd] "=&r"(pd),
                                           [pid] "=&r"(pid), [pdn] "=&r"(pdn)
                                         : [aend] "r"(aend), [ct] "r"(ct), [tp] "r"(tp) TC_BSTEP_INPUT
                                         : TC_FREGS, "memory");
                    }
                    if ((int)(pdn - pid) <= 0) mimd_dma_wait_id(pid);
                    gpu_barrier_hw();     // step done (C tile complete, buffers free), tiles of the next one in the TCDM
                    tp += tinc;
                    ap ^= ax;
                    if (NKC > 1) bp ^= bx;
                }
                cp ^= cx;
            }
            if (NKC == 1) bp ^= bx;
        }
#undef TC_DX
#undef TC_DY
#undef TC_DZ
        if (role == 3u) {                 // the C tile of the last block
            DMA_REG(DMA_SRC) = TCA(CT(TC_BUF(NCB * NRB - 1)));
            DMA_REG(DMA_DST) = TCA(output + ((NRB - 1) * TC_RB) * MATRIX_N + (NCB - 1) * CW);
            DMA_REG(DMA_CMD) = 0;
            mimd_dma_wait_id(DMA_REG(DMA_CMD));
        }
        if (tid == 0) mimd_dma_wait_all();
        gpu_barrier_hw();
    }
#elif TC_PC_ONE_BARRIER
    // The per-core regions (organizations D and Dbc) with one barrier per step and the k loop of the shared mapping
    // (the +0.0 first k step, the early C stores). The first hart of a core issues the commands of its core's
    // region: the A rows of step s + 1 (with broadcast only the first core of a block row, to its row's regions),
    // the B columns of step s + 1 when they change (with broadcast only the cores of block row 0, to their
    // column's regions) and the C tile of the block that step s - 1 completed. The inbound commands are pushed at
    // the very start of step s, right after the barrier: these organizations are bound by the DMA (every core
    // moves its own tiles), so a push among the FMAs, dozens of cycles later, would leave the engine idle each
    // step. The C tile is pushed late in the step, among the FMAs of the first two k steps after the loop, by
    // every hart (the others on a stand-in block of the region), so the cores' outbound commands do not crowd the
    // queue behind their inbound ones; its fields come from a constant block of the region (the core's one
    // staging copy serves all its commands). Before the step's barrier an issuing hart waits for its inbound
    // commands only; the C tile is waited for in the next step, after that step's inbound pushes and before its
    // buffer is written again (by the block after next). TC_B_SINGLE (one B
    // buffer): the B columns of a column group are pushed once the barrier that ends the group's last step has
    // freed the buffer, and a second barrier publishes them, as before.
    {
#if TC_BCAST
        const unsigned roleA = LT == 0 && CORE % CPR == 0, roleB = LT == 0 && CORE < CPR;
#else
        const unsigned roleA = LT == 0, roleB = LT == 0;
#endif
#define TC_PC_XOFF (4 * (TC_BUFFERS * A_TILE + B_BUFFERS * B_TILE + TC_BUFFERS * C_TILE))
#define TC_PC_SB 12                       /* words per stand-in block: the DMA register window up to BCAST */
#if TC_PC_XOFF + 64 + 4 * TC_PC_SB * TC_THREADS_PER_CORE > TC_REGION_BYTES - (TC_THREADS_PER_CORE << TC_STACK_SHIFT)
#error "the constant and stand-in blocks do not fit the core's region below the stacks"
#endif
        // The region's constant block: the C command's fields and DMA_BASE; the hart's stand-in block.
        volatile uint32_t *const ck = (volatile uint32_t *)RG(TC_PC_XOFF);
        const uint32_t dmy = TCA(RG(TC_PC_XOFF + 64 + 4 * TC_PC_SB * LT));
        if (LT == 0) {
            ck[0] = CCOLS * 4; ck[1] = SROWS; ck[2] = CCOLS * 4; ck[3] = MATRIX_N * 4; ck[4] = DMA_BASE;
        }
        const uint32_t baseC = LT == 0 ? DMA_BASE : dmy;
        ISSUE_IN(0, in_id, in_issued);
        if (in_issued) mimd_dma_wait_id(in_id);
        gpu_barrier_hw();
        const uint32_t a_core = TCA(a + SROWS * (CORE / CPR) * MATRIX_N), b_core = TCA(b + (CORE % CPR) * CCOLS);
        const uint32_t o_core = TCA(output + SROWS * (CORE / CPR) * MATRIX_N + (CORE % CPR) * CCOLS);
        volatile uint32_t *const bA = (volatile uint32_t *)(roleA ? DMA_BASE : dmy);
        volatile uint32_t *const bB = (volatile uint32_t *)(roleB ? DMA_BASE : dmy);
        volatile uint32_t *const sb = (volatile uint32_t *)dmy;
        uint32_t ap = TCA(AT(0) + (ir * 4) * AS), bp = TCA(BT(0) + ic + TC_BBIAS), cp = TCA(CT(0) + (ir * 4) * BROW + ic);
        const uint32_t ax = ap ^ TCA(AT(1) + (ir * 4) * AS), bx = bp ^ TCA(BT(1) + ic + TC_BBIAS);
        const uint32_t cx = cp ^ TCA(CT(1) + (ir * 4) * BROW + ic);
        // The next A buffer, the B buffer of the next B command and the C tile of the previous block.
        uint32_t an = TCA(AT(1)), bn = TCA(BT(1)), cprev = TCA(CT(1));
        const uint32_t anx = an ^ TCA(AT(0)), bnx = bn ^ TCA(BT(0)), cpx = cprev ^ TCA(CT(0));
        uint32_t pidc = 0u;               // the core's last command id after the C slot of the step before
        sb[6] = 0u;
        // Steps s (cb, rb, kc), s + 1 (ncb, nrb, nkc) and s + 2 (mcb, mrb, mkc).
#define TC_ADV(c_, r_, k_) do { if (++(k_) == NKC) { (k_) = 0; if (++(r_) == NRB) { (r_) = 0; ++(c_); } } } while (0)
        unsigned cb = 0, rb = 0, kc = 0, ncb = 0, nrb = 0, nkc = 0;
        TC_ADV(ncb, nrb, nkc);
        unsigned mcb = ncb, mrb = nrb, mkc = nkc;
        TC_ADV(mcb, mrb, mkc);
        // The inbound commands pushed at the start of a step for the next one: their sources and whether they
        // are pushed (every hart runs the pushes; the window is the DMA registers or its stand-in block).
        uint32_t sa = a_core + nrb * (TC_RB * MATRIX_N * 4) + nkc * (TC_KB * 4);
        uint32_t sbb = b_core + nkc * (TC_KB * MATRIX_N * 4) + ncb * (CW * 4);
        unsigned pushA = ncb < NCB, pushB = ncb < NCB && !TC_B_SINGLE && (NKC > 1 || nrb == 0);
#define TC_H00 "lw %[t0],0(%[ck])\n\t"
#define TC_H01 "lw %[t1],4(%[ck])\n\t"
#define TC_H02 "lw %[t2],8(%[ck])\n\t"
#define TC_H03 "lw %[t3],12(%[ck])\n\t"
#define TC_H04 "sw %[sc],0(%[pc])\n\t"
#define TC_H05 "sw %[dc],4(%[pc])\n\t"
#define TC_H06 "sw %[t0],8(%[pc])\n\t"
#define TC_H07 "sw %[t1],12(%[pc])\n\t"
#define TC_H08 "sw %[t2],16(%[pc])\n\t"
#define TC_H09 "sw %[t3],20(%[pc])\n\t"
#define TC_H10 "sw zero,24(%[pc])\n\t"
#define TC_H11 "lw %[t0],16(%[ck])\n\t"
#define TC_H12 ""
#define TC_H13 "lw %[pidc],24(%[t0])\n\t"
#define TC_H14 ""
#define TC_H15 ""
        for (unsigned s = 0; s < STEPS; s++) {
            // The inbound commands for step s + 1, right after the barrier: every hart the same instructions.
            unsigned pab = 0u;
            {
                volatile uint32_t *const wa = pushA ? bA : sb;
#if TC_BCAST
                wa[11] = A_MASK(CORE / CPR);
#endif
                wa[0] = sa; wa[1] = an; wa[2] = TC_KB * 4; wa[3] = SROWS; wa[4] = MATRIX_N * 4; wa[5] = AS * 4;
                wa[6] = 0u;
                volatile uint32_t *const wb = pushB ? bB : sb;
#if TC_BCAST
                wb[11] = B_MASK(CORE);
#endif
                wb[0] = sbb; wb[1] = bn; wb[2] = CCOLS * 4; wb[3] = TC_KB; wb[4] = MATRIX_N * 4; wb[5] = CCOLS * 4;
                wb[6] = 0u;
                pab = DMA_REG(DMA_CMD);   // the core's last command id (after the pushes of its issuing hart)
            }
            // The C tile pushed in the step before, after this step's inbound pushes and before this step's stores.
            if ((int)(DMA_REG(DMA_DONE) - pidc) <= 0) mimd_dma_wait_id(pidc);
            const unsigned prb = (rb + NRB - 1) % NRB, pcb = rb ? cb : cb - 1;
            const uint32_t pc = (kc == 0 && s > 0) ? baseC : dmy;
            const uint32_t dc = o_core + prb * (TC_RB * MATRIX_N * 4) + pcb * (CW * 4);
            uint32_t t0, t1, t2, t3;
            const float *ar = (const float *)ap, *bc = (const float *)bp;
            const float *aend = ar + TC_KB - TC_AEND_BACK;
            const float *ct = (const float *)cp;
#define TC_PC_ASM(LOOP) __asm__ volatile(LOOP \
        : [ar] "+r"(ar), [bc] "+r"(bc), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3), \
          [pidc] "=&r"(pidc) \
        : [aend] "r"(aend), [ct] "r"(ct), [ck] "r"(ck), [pc] "r"(pc), [sc] "r"(cprev), [dc] "r"(dc) TC_BSTEP_INPUT \
        : TC_FREGS, "memory")
            if (kc == 0) TC_PC_ASM(TC_RLOOPB_Z);
            else TC_PC_ASM(TC_RLOOPB_A);
            // The pushes at the start of step s + 1 (for step s + 2), computed while the step's DMA completes.
            const uint32_t sa2 = a_core + mrb * (TC_RB * MATRIX_N * 4) + mkc * (TC_KB * 4);
            const uint32_t sbb2 = b_core + mkc * (TC_KB * MATRIX_N * 4) + mcb * (CW * 4);
            const unsigned pushA2 = mcb < NCB, pushB2 = mcb < NCB && !TC_B_SINGLE && (NKC > 1 || mrb == 0);
            if ((int)(DMA_REG(DMA_DONE) - pab) <= 0) mimd_dma_wait_id(pab);
            gpu_barrier_hw();             // step done (C tile complete, buffers free), tiles of the next one in the TCDM
#if TC_B_SINGLE
            if (nkc == 0 && nrb == 0 && ncb < NCB) {     // the B columns of the next column group
                if (roleB) {
                    DMA_REG(DMA_BCAST) = B_MASK(CORE);
                    mimd_dma_wait_id(mimd_dma_2d(b_core + ncb * (CW * 4), TCA(BT(0)), CCOLS * 4, TC_KB,
                                                 MATRIX_N * 4, CCOLS * 4));
                }
                gpu_barrier_hw();
            }
#endif
            // Advance: step s + 1 becomes the current one.
            ap ^= ax;
            an ^= anx;
            if (NKC > 1 || (nkc == 0 && nrb == 0)) { bp ^= bx; bn ^= bnx; }
            if (nkc == 0) { cp ^= cx; cprev ^= cpx; }
            cb = ncb; rb = nrb; kc = nkc;
            ncb = mcb; nrb = mrb; nkc = mkc;
            TC_ADV(mcb, mrb, mkc);
            sa = sa2; sbb = sbb2; pushA = pushA2; pushB = pushB2;
        }
#undef TC_ADV
#undef TC_H00
#undef TC_H01
#undef TC_H02
#undef TC_H03
#undef TC_H04
#undef TC_H05
#undef TC_H06
#undef TC_H07
#undef TC_H08
#undef TC_H09
#undef TC_H10
#undef TC_H11
#undef TC_H12
#undef TC_H13
#undef TC_H14
#undef TC_H15
#undef TC_PC_ASM
        if (LT == 0) {                    // the C tile of the last block
            mimd_dma_wait_id(mimd_dma_2d(TCA(CT(TC_BUF(NCB * NRB - 1))),
                                         o_core + (NRB - 1) * (TC_RB * MATRIX_N * 4) + (NCB - 1) * (CW * 4),
                                         CCOLS * 4, SROWS, CCOLS * 4, MATRIX_N * 4));
        }
        if (tid == 0) mimd_dma_wait_all();
        gpu_barrier_hw();
    }
#else
#if TC_ONE_BARRIER_GPU
    // The descriptor table of TC_TPUSH (above), built by all threads; the prologue's barrier publishes it.
#define TC_TBL_OFF (4 * (TC_BUFFERS * A_TILE + TC_BUFFERS * B_TILE + TC_BUFFERS * C_TILE))
#if TC_TBL_OFF + 4 * (12 + 6 * STEPS) > TCDM_BYTES - (TEST_THREADS << TC_STACK_SHIFT)
#error "the DMA descriptor table does not fit the TCDM between the tiles and the stacks"
#endif
#if TC_SG_LEAN && !TC_GEMM_SG
#error "TC_SG_LEAN belongs to the SIMT loop TC_GEMM_SG"
#endif
#if TC_SG_LEAN
    // This thread's A, B and C pointers in buffer 0 of each tile and the XOR that toggles them to buffer 1.
    uint32_t sg_pa = TCA(AT(0) + (ir * 4) * AS), sg_pb = TCA(BT(0) + ic), sg_pc = TCA(CT(0) + (ir * 4) * BROW + ic);
    const uint32_t sg_xa = sg_pa ^ TCA(AT(1) + (ir * 4) * AS), sg_xb = sg_pb ^ TCA(BT(1) + ic);
    const uint32_t sg_xc = sg_pc ^ TCA(CT(1) + (ir * 4) * BROW + ic);
#endif
    uint32_t *const tk = (uint32_t *)TCF(TC_TBL_OFF), *tp = tk + 12;
    unsigned oid = 0, opend = 0;
    const unsigned i0 = ISSUER(0), i1 = ISSUER(1), i2 = ISSUER(2);
    if (tid == 0) {
        tk[0] = TC_KB * 4; tk[1] = TC_RB; tk[2] = MATRIX_N * 4; tk[3] = AS * 4;       // A tile
        tk[4] = CW * 4; tk[5] = TC_KB; tk[6] = MATRIX_N * 4; tk[7] = CW * 4;          // B tile
        tk[8] = CW * 4; tk[9] = TC_RB; tk[10] = CW * 4; tk[11] = MATRIX_N * 4;        // C tile
    }
    for (unsigned u = tid; u < STEPS; u += TEST_THREADS) {
        const unsigned q = u + 1, qcb = q / (NRB * NKC), qrb = (q / NKC) % NRB, qkc = q % NKC;
        uint32_t *const e = tp + 6 * u;
        e[0] = q < STEPS ? TCA(a + (qrb * TC_RB) * MATRIX_N + qkc * TC_KB) : 0u;            // A of step u + 1
        e[1] = TCA(AT(TC_BUF(q)));
        e[2] = q < STEPS && (NKC > 1 || qrb == 0) ? TCA(b + (qkc * TC_KB) * MATRIX_N + qcb * CW) : 0u;  // B of u + 1
        e[3] = TCA(BT((NKC == 1) ? TC_BUF(qcb) : TC_BUF(q)));
        e[4] = e[5] = 0u;
        if (u > 0 && u % NKC == 0) {      // the C tile of the block that step u - 1 completed
            const unsigned l = u - 1, lcb = l / (NRB * NKC), lrb = (l / NKC) % NRB;
            e[4] = TCA(CT(TC_BUF(u / NKC - 1)));
            e[5] = TCA(output + (lrb * TC_RB) * MATRIX_N + lcb * CW);
        }
    }
#endif
#if !TC_RESIDENT
    // Prologue: the first tiles.
    ISSUE_IN(0, in_id, in_issued);
    if (in_issued) mimd_dma_wait_id(in_id);
#if TC_DMA_MODE == 0 && TC_PREFETCH_AT_BARRIER
    if (STEPS > 1) ISSUE_IN(1, in_id, in_issued); else in_issued = 0;
#endif
    gpu_barrier_hw();
#endif
    for (unsigned s = 0; s < STEPS; s++) {
        const unsigned cb = s / (NRB * NKC), rb = (s / NKC) % NRB, kc = s % NKC;
#if !TC_RESIDENT
        const unsigned abuf = TC_BUF(s), bbuf = (NKC == 1) ? TC_BUF(cb) : TC_BUF(s);
        const unsigned blk = cb * NRB + rb, cbuf = TC_BUF(blk);
#endif
#if TC_ONE_BARRIER_GPU
        // The C tile of the block that step s - 1 completed, then the A and B tiles of step s + 1.
        TC_TPUSH(i2, oid, opend, tp, 16, tk, 32);
        TC_TPUSH(i0, in_id, in_issued, tp, 0, tk, 0);
        TC_TPUSH(i1, in_id, in_issued, tp, 8, tk, 16);
        tp += 6;
#elif TC_DMA_MODE == 0 && !TC_PREFETCH_AT_BARRIER
        if (s + 1 < STEPS) ISSUE_IN(s + 1, in_id, in_issued); else in_issued = 0;
#endif
        // Compute this hart's 4 x 4 block over the chunk's k values (pk6 inner loop on the tiles).
        {
#if TC_SG_LEAN
            const float *ar = (const float *)sg_pa, *bc = (const float *)sg_pb;
            float *ct = (float *)sg_pc;
            const float *aend = ar;
#else
            const float *ar = STEP_A + (ir * 4) * AS, *bc = STEP_B + ic;
            const float *aend = ar + TC_KB - 4;  // the last 4-step iteration runs after the loop
            float *ct = STEP_C + (ir * 4) * BROW + ic;
#endif
#if TC_ORG_C == 0 && TC_GEMM_PK6
            // The pk6 loop of the GPU fair point (scaling.c GEMM_PEAK 6) on the tiles (gemm_pk6_block.h with
            // the layout above): the first k chunk of a block starts from zero, a later one from the C tile
            // (c_ij at ct[i * BROW + j * TC_CS], as TC_SC stores it).
            (void)aend;
#define PK6T_FZERO TC_ONE_BARRIER_GPU     // organization B, double buffered: the first k step adds to +0.0
#include "gemm_pk6_block.h"
            PK6T_BLOCK(kc == 0)
#elif TC_ORG_C == 0 && TC_GEMM_SG
            // The SIMT software-pipelined loop (gpu_gemm_tc.h, written into the image by the image builder with
            // tests/assumption1/gen_gpu_gemm_asm.py for this tile layout): the pk6 loop's FMAs in the same order
            // per accumulator, so the results are those of gemm{n}tcpk6; the first k chunk of a block starts from
            // +0.0, a later one from the C tile.
#include "gpu_gemm_tc.h"
#if SG_KB != TC_KB
#error "gpu_gemm_tc.h was generated for another k chunk"
#endif
#if SG_ACC
#define SG_FIRST_INPUT , [first] "r"(kc == 0)
#else
#define SG_FIRST_INPUT
#endif
            {
                const float *sa = ar, *sb = bc + SG_BBIAS;
                __asm__ volatile(SG_ASM
                                 : [ar] "+r"(sa), [bc] "+r"(sb)
                                 : [ct] "r"(ct), [aend] "r"(ar + SG_AEND) SG_FIRST_INPUT SG_EXTRA_INPUTS
                                 : SG_FREGS, "memory");
            }
            (void)aend;
#elif TC_ORG_C == 0
            // Wide B rows (TC_BFAR: a 4-step iteration's B offsets exceed an immediate) run bc TC_BBIAS words
            // ahead and step it by a register (mimd_gemm_block.h); the tiles of rows within an immediate have
            // TC_BBIAS 0 and no step operand.
            bc += TC_BBIAS;
            if (kc == 0) {
                __asm__ volatile(TC_START_ZERO TC_LOOP(TC_SC)
                                 : [ar] "+r"(ar), [bc] "+r"(bc) : [aend] "r"(aend), [ct] "r"(ct) TC_BSTEP_INPUT
                                 : TC_FREGS, "memory");
            } else {
                __asm__ volatile(TC_START_ACC TC_LOOP(TC_SC)
                                 : [ar] "+r"(ar), [bc] "+r"(bc) : [aend] "r"(aend), [ct] "r"(ct) TC_BSTEP_INPUT
                                 : TC_FREGS, "memory");
            }
#else
            (void)aend;
            // c_ij offset in the C tile (as TC_SC) and the 16 accumulators (row-major).
#define OC_COFF(i, j) TC_COFF(i, j)
#define OC_C4(op, r0, r1, r2, r3, i) op " " r0 "," OC_COFF(i, 0) "(%[ct])\n\t" op " " r1 "," OC_COFF(i, 1) "(%[ct])\n\t" \
    op " " r2 "," OC_COFF(i, 2) "(%[ct])\n\t" op " " r3 "," OC_COFF(i, 3) "(%[ct])\n\t"
#if OC_SSR
            // Accumulators fs0..fs11, fa0..fa3 (ft0..ft2 are the streams).
#define OC_CREGS(op) OC_C4(op, "fs0", "fs1", "fs2", "fs3", 0) OC_C4(op, "fs4", "fs5", "fs6", "fs7", 1) \
    OC_C4(op, "fs8", "fs9", "fs10", "fs11", 2) OC_C4(op, "fa0", "fa1", "fa2", "fa3", 3)
#define OC_ZERO "fmv.w.x fs0,x0\n\tfmv.w.x fs1,x0\n\tfmv.w.x fs2,x0\n\tfmv.w.x fs3,x0\n\t" \
    "fmv.w.x fs4,x0\n\tfmv.w.x fs5,x0\n\tfmv.w.x fs6,x0\n\tfmv.w.x fs7,x0\n\t" \
    "fmv.w.x fs8,x0\n\tfmv.w.x fs9,x0\n\tfmv.w.x fs10,x0\n\tfmv.w.x fs11,x0\n\t" \
    "fmv.w.x fa0,x0\n\tfmv.w.x fa1,x0\n\tfmv.w.x fa2,x0\n\tfmv.w.x fa3,x0\n\t"
#define OC_F(c) "fmadd.s " c ",ft0,ft1," c "\n\t"
#define OC_BODY OC_F("fs0") OC_F("fs1") OC_F("fs2") OC_F("fs3") OC_F("fs4") OC_F("fs5") OC_F("fs6") \
    OC_F("fs7") OC_F("fs8") OC_F("fs9") OC_F("fs10") OC_F("fs11") OC_F("fa0") OC_F("fa1") OC_F("fa2") OC_F("fa3")
            OC_CSRW(0x7d0, (unsigned)(uintptr_t)ar);
            OC_CSRW(0x7e0, (unsigned)(uintptr_t)bc);
#if TC_ORG_C == 1
            unsigned n = TC_KB / 4;             // four k steps per loop iteration
            __asm__ volatile("beqz %[first], 1f\n\t" OC_ZERO "j 2f\n1:\n\t" OC_CREGS("flw") "2:\n\t"
                             "csrsi 0x7c0, 1\n3:\n\t" OC_BODY OC_BODY OC_BODY OC_BODY
                             "addi %[n], %[n], -1\n\tbnez %[n], 3b\n\t" "csrci 0x7c0, 1\n\t" OC_CREGS("fsw")
                             : [n] "+r"(n) : [ct] "r"(ct), [first] "r"(kc == 0)
                             : "ft0", "ft1", "ft2", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7",
                               "fs8", "fs9", "fs10", "fs11", "fa0", "fa1", "fa2", "fa3", "memory");
#else
            unsigned n = TC_KB - 1;             // repetitions after the first k step
            __asm__ volatile("beqz %[first], 1f\n\t" OC_ZERO "j 2f\n1:\n\t" OC_CREGS("flw") "2:\n\t"
                             "csrsi 0x7c0, 1\n\t" ".insn r 0x2b, 0, 0, x0, %[n], x15\n\t" OC_BODY
                             "csrci 0x7c0, 1\n\t" OC_CREGS("fsw")
                             : : [n] "r"(n), [ct] "r"(ct), [first] "r"(kc == 0)
                             : "ft0", "ft1", "ft2", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7",
                               "fs8", "fs9", "fs10", "fs11", "fa0", "fa1", "fa2", "fa3", "memory");
#endif
#else
            // FREP-only: a_i of step k in f(2i + k%2), b_j in f(8 + 2j + k%2); accumulators f16..f31.
            // Steps 0 and 1 are loaded before the FREP (frep.o, rd = 1: operand supply, rs1/rs2
            // staggered with maximum 1); the loads of steps 2.. run ahead of the replay and refill
            // the released register set.
#define OC_PCREGS(op) OC_C4(op, "f16", "f17", "f18", "f19", 0) OC_C4(op, "f20", "f21", "f22", "f23", 1) \
    OC_C4(op, "f24", "f25", "f26", "f27", 2) OC_C4(op, "f28", "f29", "f30", "f31", 3)
#define OC_PZERO "fmv.w.x f16,x0\n\tfmv.w.x f17,x0\n\tfmv.w.x f18,x0\n\tfmv.w.x f19,x0\n\t" \
    "fmv.w.x f20,x0\n\tfmv.w.x f21,x0\n\tfmv.w.x f22,x0\n\tfmv.w.x f23,x0\n\t" \
    "fmv.w.x f24,x0\n\tfmv.w.x f25,x0\n\tfmv.w.x f26,x0\n\tfmv.w.x f27,x0\n\t" \
    "fmv.w.x f28,x0\n\tfmv.w.x f29,x0\n\tfmv.w.x f30,x0\n\tfmv.w.x f31,x0\n\t"
#define OC_PL0(k) "flw f0," TC_AOFF(0, k) "(%[ar])\n\tflw f2," TC_AOFF(1, k) "(%[ar])\n\t" \
    "flw f4," TC_AOFF(2, k) "(%[ar])\n\tflw f6," TC_AOFF(3, k) "(%[ar])\n\t" \
    "flw f8," TC_BOFF(0, k) "(%[bc])\n\tflw f10," TC_BOFF(1, k) "(%[bc])\n\t" \
    "flw f12," TC_BOFF(2, k) "(%[bc])\n\tflw f14," TC_BOFF(3, k) "(%[bc])\n\t"
#define OC_PL1(k) "flw f1," TC_AOFF(0, k) "(%[ar])\n\tflw f3," TC_AOFF(1, k) "(%[ar])\n\t" \
    "flw f5," TC_AOFF(2, k) "(%[ar])\n\tflw f7," TC_AOFF(3, k) "(%[ar])\n\t" \
    "flw f9," TC_BOFF(0, k) "(%[bc])\n\tflw f11," TC_BOFF(1, k) "(%[bc])\n\t" \
    "flw f13," TC_BOFF(2, k) "(%[bc])\n\tflw f15," TC_BOFF(3, k) "(%[bc])\n\t"
#define OC_PF(c, a, b) "fmadd.s f" #c ",f" #a ",f" #b ",f" #c "\n\t"
#define OC_PBODY OC_PF(16, 0, 8) OC_PF(17, 0, 10) OC_PF(18, 0, 12) OC_PF(19, 0, 14) \
    OC_PF(20, 2, 8) OC_PF(21, 2, 10) OC_PF(22, 2, 12) OC_PF(23, 2, 14) \
    OC_PF(24, 4, 8) OC_PF(25, 4, 10) OC_PF(26, 4, 12) OC_PF(27, 4, 14) \
    OC_PF(28, 6, 8) OC_PF(29, 6, 10) OC_PF(30, 6, 12) OC_PF(31, 6, 14)
            // Refill loads of steps 2..TC_KB-1: four steps per loop iteration ((TC_KB - 2) / 4 times),
            // then the last two (TC_KB is a multiple of 4).
            unsigned n = TC_KB - 1, m = (TC_KB - 2) / 4;
            __asm__ volatile("beqz %[first], 1f\n\t" OC_PZERO "j 2f\n1:\n\t" OC_PCREGS("flw") "2:\n\t"
                             OC_PL0(0) OC_PL1(1)
                             ".insn r 0x2b, 0, 0x16, x1, %[n], x15\n\t" OC_PBODY
                             "beqz %[m], 4f\n3:\n\t"
                             "addi %[ar], %[ar], 16\n\t" "addi %[bc], %[bc], 64*" TC_STR(TC_BQ) "\n\t"
                             OC_PL0(-2) OC_PL1(-1) OC_PL0(0) OC_PL1(1)
                             "addi %[m], %[m], -1\n\tbnez %[m], 3b\n4:\n\t"
                             "addi %[ar], %[ar], 8\n\t" "addi %[bc], %[bc], 32*" TC_STR(TC_BQ) "\n\t"
                             OC_PL0(0) OC_PL1(1) OC_PCREGS("fsw")
                             : [ar] "+r"(ar), [bc] "+r"(bc), [m] "+r"(m) : [n] "r"(n), [ct] "r"(ct), [first] "r"(kc == 0)
                             : TC_FREGS, "memory");
#endif
#endif
        }
#if TC_ONE_BARRIER_GPU
#if TC_SG_LEAN
        // Step s + 1: the next A buffer; the next B buffer when the B tile changes (every step with k chunks,
        // else at a column group's end); the next C buffer at a block's end.
        sg_pa ^= sg_xa;
        if (NKC > 1 || (s + 1) % NRB == 0) sg_pb ^= sg_xb;
        if ((s + 1) % NKC == 0) sg_pc ^= sg_xc;
#endif
        if (in_issued) { mimd_dma_wait_id(in_id); in_issued = 0; }
        // Before a block's last barrier: the C tile pushed at its start (its buffer is the next block's).
        if ((s + 1) % NKC == 0 && opend) { mimd_dma_wait_id(oid); opend = 0; }
        gpu_barrier_hw();                 // step s done (C tile complete, A/B buffers free), tiles of step s + 1 in the TCDM
#else
        gpu_barrier_hw();                 // compute of step s done: C tile complete, A/B buffers free
#endif
#if !TC_RESIDENT && !TC_ONE_BARRIER_GPU
#if TC_B_SINGLE
        if (s + 1 < STEPS && ((s + 1) / NKC) % NRB == 0) ISSUE_B_LATE(s + 1, in_id, in_issued);
#endif
#if TC_PER_CORE
        if (kc == NKC - 1 && LT == 0) {
            out_id[cbuf] = mimd_dma_2d(TCA(CT(cbuf)),
                                       TCA(output + (rb * TC_RB + SROWS * (CORE / CPR)) * MATRIX_N + cb * CW + (CORE % CPR) * CCOLS),
                                       CCOLS * 4, SROWS, CCOLS * 4, MATRIX_N * 4);
            out_issued[cbuf] = 1;
        }
#else
        if (kc == NKC - 1 && ISSUER(2)) {
            out_id[cbuf] = mimd_dma_2d(TCA(CT(cbuf)), TCA(output + (rb * TC_RB) * MATRIX_N + cb * CW),
                                       CW * 4, TC_RB, CW * 4, MATRIX_N * 4);
            out_issued[cbuf] = 1;
        }
#endif
#if TC_DMA_MODE != 0
        // Every output completes before the next input is queued and compute resumes.
        if (out_issued[cbuf]) { mimd_dma_wait_id(out_id[cbuf]); out_issued[cbuf] = 0; }
        gpu_barrier_hw();
        if (s + 1 < STEPS) ISSUE_IN(s + 1, in_id, in_issued); else in_issued = 0;
#endif
        if (in_issued) mimd_dma_wait_id(in_id);
#if TC_DMA_MODE == 0
        // The C buffer that the next step starts accumulating in must have been written back.
        if (s + 1 < STEPS && ((s + 1) % NKC) == 0) {
            const unsigned nbuf = (((s + 1) / NKC)) & 1;
            if (out_issued[nbuf]) { mimd_dma_wait_id(out_id[nbuf]); out_issued[nbuf] = 0; }
        }
#endif
#if TC_DMA_MODE == 0 && TC_PREFETCH_AT_BARRIER
        // The inputs of step s + 2 (their buffers were read by step s, whose compute is done).
        if (s + 2 < STEPS) ISSUE_IN(s + 2, in_id, in_issued); else in_issued = 0;
#endif
        gpu_barrier_hw();                 // the tiles of step s + 1 are in the TCDM
#endif
    }
#if !TC_RESIDENT
#if TC_ONE_BARRIER_GPU
    if (i2) {                             // the C tile of the last block
        mimd_dma_wait_id(mimd_dma_2d(TCA(CT(TC_BUF(STEPS / NKC - 1))),
                                     TCA(output + ((NRB - 1) * TC_RB) * MATRIX_N + (NCB - 1) * CW),
                                     CW * 4, TC_RB, CW * 4, MATRIX_N * 4));
    }
#elif TC_GPU
    // The issuing threads poll DONE for their last outputs (no WAIT read on the GPU).
    for (unsigned i = 0; i < 2; i++)
        if (out_issued[i]) mimd_dma_wait_id(out_id[i]);
#else
    if (tid == 0) mimd_dma_wait_all();
#endif
    gpu_barrier_hw();
#endif
#endif  // TC_ONE_BARRIER, TC_PC_ONE_BARRIER
#elif WORKLOAD == 5
#define CH TC_CHUNK
#define STEPS (DATA_N / CH)
#if TC_PER_CORE
    // This core's (partition's) part of every chunk (offset OFF, SPAN elements) in its own region; its
    // threads (stride TS) as all threads in the shared version (GPU: the lanes of a slice on neighbouring
    // elements).
#define RG(byte_off) TCF(CORE * TC_REGION_BYTES + (byte_off))
#define SPAN TC_CHUNK_CORE
#define OFF (CORE * TC_CHUNK_CORE)
#define FIRST LT
#define TS TC_THREADS_PER_CORE
#define AB(buf) RG((buf) * SPAN * 4)
#define BB(buf) RG((TC_BUFFERS + (buf)) * SPAN * 4)
#define OB(buf) RG((2 * TC_BUFFERS + (buf)) * SPAN * 4)
#define ISSUE_IN(s, last_id, issued) do { \
        unsigned s_ = (s), buf_ = TC_BUF(s_); \
        (issued) = 0; \
        if (LT == 0) { \
            (last_id) = mimd_dma_1d(TCA(a + s_ * CH + OFF), TCA(AB(buf_)), SPAN * 4); \
            (last_id) = mimd_dma_1d(TCA(b + s_ * CH + OFF), TCA(BB(buf_)), SPAN * 4); \
            (issued) = 1; \
        } \
    } while (0)
#define OUT_ISSUER (LT == 0)
#else
#define SPAN CH
#define OFF 0u
#define FIRST tid
#define TS TEST_THREADS
#define AB(buf) TCF((buf) * CH * 4)
#define BB(buf) TCF((TC_BUFFERS + (buf)) * CH * 4)
#define OB(buf) TCF((2 * TC_BUFFERS + (buf)) * CH * 4)
#define ISSUE_IN(s, last_id, issued) do { \
        unsigned s_ = (s), buf_ = TC_BUF(s_); \
        (issued) = 0; \
        if (ISSUER(0)) { (last_id) = mimd_dma_1d(TCA(a + s_ * CH), TCA(AB(buf_)), CH * 4); (issued) = 1; } \
        if (ISSUER(1)) { (last_id) = mimd_dma_1d(TCA(b + s_ * CH), TCA(BB(buf_)), CH * 4); (issued) = 1; } \
    } while (0)
#define OUT_ISSUER ISSUER(2)
#endif
#if TC_RESIDENT
    // Resident layout: this source's SPAN elements of every step, the steps one after the other (step s from element
    // s * SPAN on), for a, b and the outputs. The image builder computes the same size
    // (kernel_images.tcdm_resident_layout).
#if TC_PER_CORE
#define RES(byte_off) RG(byte_off)
#else
#define RES(byte_off) TCF(byte_off)
#endif
#define RX(s) (RES(0) + (s) * SPAN)
#define RY(s) (RES(STEPS * SPAN * 4) + (s) * SPAN)
#define RO(s) (RES(2 * STEPS * SPAN * 4) + (s) * SPAN)
#if 4 * 3 * STEPS * SPAN != TC_RESIDENT_BYTES
#error "the resident AXPY layout differs from the image builder's (kernel_images.tcdm_resident_layout)"
#endif
#define STEP_X RX(s)
#define STEP_Y RY(s)
#define STEP_O RO(s)
#else
#define STEP_X AB(buf)
#define STEP_Y BB(buf)
#define STEP_O OB(buf)
#endif
#if !TC_RESIDENT
    unsigned in_id = 0, in_issued = 0, out_id[2] = {0, 0}, out_issued[2] = {0, 0};
#endif
#if OC_SSR
    // One dimension of SPAN / TS elements, stride TS words, for x, y and o.
    OC_CSRW(0x7d1, 0u); OC_CSRW(0x7d2, (unsigned)(SPAN / TS - 1)); OC_CSRW(0x7d6, (unsigned)(4 * TS)); OC_CSRW(0x7da, 0u);
    OC_CSRW(0x7e1, 0u); OC_CSRW(0x7e2, (unsigned)(SPAN / TS - 1)); OC_CSRW(0x7e6, (unsigned)(4 * TS)); OC_CSRW(0x7ea, 0u);
    OC_CSRW(0x7f2, (unsigned)(SPAN / TS - 1)); OC_CSRW(0x7f6, (unsigned)(4 * TS)); OC_CSRW(0x7fa, 0u);
#endif
#if !TC_RESIDENT
    ISSUE_IN(0, in_id, in_issued);
    if (in_issued) mimd_dma_wait_id(in_id);
#if TC_DMA_MODE == 0 && TC_PREFETCH_AT_BARRIER
    if (STEPS > 1) ISSUE_IN(1, in_id, in_issued); else in_issued = 0;
#endif
    gpu_barrier_hw();
#endif
    for (unsigned s = 0; s < STEPS; s++) {
#if !TC_RESIDENT
        const unsigned buf = TC_BUF(s);
#endif
#if TC_DMA_MODE == 0 && !TC_PREFETCH_AT_BARRIER
        if (s + 1 < STEPS) ISSUE_IN(s + 1, in_id, in_issued); else in_issued = 0;
#endif
        {
            const float *x = STEP_X, *y = STEP_Y;
            float *o = STEP_O;
#if OC_SSR
            // Streams x, y in, o out (this thread's elements FIRST + m*TS); o = sc*x + y as below.
            OC_CSRW(0x7d0, (unsigned)(uintptr_t)(x + FIRST));
            OC_CSRW(0x7e0, (unsigned)(uintptr_t)(y + FIRST));
            OC_CSRW(0x7f0, (unsigned)(uintptr_t)(o + FIRST));
#if TC_ORG_C == 1
            unsigned n = SPAN / TS / 4;
            __asm__ volatile("csrsi 0x7c0, 1\n1:\n\t"
                             "fmadd.s ft2, %[sc], ft0, ft1\n\tfmadd.s ft2, %[sc], ft0, ft1\n\t"
                             "fmadd.s ft2, %[sc], ft0, ft1\n\tfmadd.s ft2, %[sc], ft0, ft1\n\t"
                             "addi %[n], %[n], -1\n\tbnez %[n], 1b\n\tcsrci 0x7c0, 1"
                             : [n] "+r"(n) : [sc] "f"(sc) : "ft0", "ft1", "ft2", "memory");
#else
            unsigned n = SPAN / TS - 1;
            __asm__ volatile("csrsi 0x7c0, 1\n\t.insn r 0x2b, 0, 0, x0, %[n], x0\n\t"
                             "fmadd.s ft2, %[sc], ft0, ft1\n\tcsrci 0x7c0, 1"
                             : : [n] "r"(n), [sc] "f"(sc) : "ft0", "ft1", "ft2", "memory");
#endif
#else
            for (unsigned i = FIRST; i < SPAN; i += 4 * TS) {
                float x0 = x[i], x1 = x[i + TS], x2 = x[i + 2 * TS], x3 = x[i + 3 * TS];
                float y0 = y[i], y1 = y[i + TS], y2 = y[i + 2 * TS], y3 = y[i + 3 * TS];
                o[i] = gpu_fma(y0, sc, x0); o[i + TS] = gpu_fma(y1, sc, x1);
                o[i + 2 * TS] = gpu_fma(y2, sc, x2); o[i + 3 * TS] = gpu_fma(y3, sc, x3);
            }
#endif
        }
        gpu_barrier_hw();
#if !TC_RESIDENT
        if (OUT_ISSUER) { out_id[buf] = mimd_dma_1d(TCA(OB(buf)), TCA(output + s * CH + OFF), SPAN * 4); out_issued[buf] = 1; }
#if TC_DMA_MODE != 0
        if (out_issued[buf]) { mimd_dma_wait_id(out_id[buf]); out_issued[buf] = 0; }
        gpu_barrier_hw();
        if (s + 1 < STEPS) ISSUE_IN(s + 1, in_id, in_issued); else in_issued = 0;
#endif
        if (in_issued) mimd_dma_wait_id(in_id);
#if TC_DMA_MODE == 0
        if (s + 1 < STEPS && out_issued[(s + 1) & 1]) { mimd_dma_wait_id(out_id[(s + 1) & 1]); out_issued[(s + 1) & 1] = 0; }
#endif
#if TC_DMA_MODE == 0 && TC_PREFETCH_AT_BARRIER
        // The inputs of step s + 2 (their buffers were read by step s, whose compute is done).
        if (s + 2 < STEPS) ISSUE_IN(s + 2, in_id, in_issued); else in_issued = 0;
#endif
        gpu_barrier_hw();
#endif
    }
#if !TC_RESIDENT
#if TC_GPU
    // The issuing threads poll DONE for their last outputs (no WAIT read on the GPU).
    for (unsigned i = 0; i < 2; i++)
        if (out_issued[i]) mimd_dma_wait_id(out_id[i]);
#else
    if (tid == 0) mimd_dma_wait_all();
#endif
    gpu_barrier_hw();
#endif
#else
#error "tcdm_kernels.c implements WORKLOAD 1 (GEMM) and 5 (AXPY)"
#endif
}

#if TC_RESIDENT
// The data set into its resident buffers (before the start marker) and the outputs out of them (after the end
// markers), with the DMA commands of the issuing threads of the double-buffered kernel (shared mapping: command c by
// ISSUER(c); a private region: the source's first thread, with broadcast the A rows from the first source of a block
// row and the B columns from the sources of block row 0). Each issuing thread waits for its own last command (DONE
// counts completed commands, which complete in order); the caller's barrier publishes the data.
#define TC_RES_INLINE static inline __attribute__((always_inline))
#if WORKLOAD == 1
TC_RES_INLINE void tc_resident_in(unsigned tid, const float *a, const float *b) {
    unsigned id = 0, issued = 0;
#if TC_PER_CORE
    // This source's A rows of every row block (one command per tile) and its columns of every column group.
#if TC_BCAST
    if (LT == 0 && CORE % CPR == 0) {
        for (unsigned kc = 0; kc < NKC; kc++)
            for (unsigned rb = 0; rb < NRB; rb++)
                id = mimd_dma_2d_bcast(A_MASK(CORE / CPR), TCA(a + (rb * TC_RB + SROWS * (CORE / CPR)) * MATRIX_N + kc * TC_KB),
                                       TCA(AP(kc) + rb * SROWS * AS), TC_KB * 4, SROWS, MATRIX_N * 4, AS * 4);
        issued = 1;
    }
    if (LT == 0 && CORE < CPR) {
        for (unsigned cb = 0; cb < NCB; cb++)
            id = mimd_dma_2d_bcast(B_MASK(CORE), TCA(b + cb * CW + CORE * CCOLS), TCA(BP(cb)), CCOLS * 4, MATRIX_N,
                                   MATRIX_N * 4, CCOLS * 4);
        issued = 1;
    }
#else
    if (LT == 0) {
        for (unsigned kc = 0; kc < NKC; kc++)
            for (unsigned rb = 0; rb < NRB; rb++)
                id = mimd_dma_2d(TCA(a + (rb * TC_RB + SROWS * (CORE / CPR)) * MATRIX_N + kc * TC_KB),
                                 TCA(AP(kc) + rb * SROWS * AS), TC_KB * 4, SROWS, MATRIX_N * 4, AS * 4);
        for (unsigned cb = 0; cb < NCB; cb++)
            id = mimd_dma_2d(TCA(b + cb * CW + (CORE % CPR) * CCOLS), TCA(BP(cb)), CCOLS * 4, MATRIX_N, MATRIX_N * 4,
                             CCOLS * 4);
        issued = 1;
    }
#endif
#else
    // One command per A panel (every row of a k chunk) and per B panel (every k row of a column group).
    for (unsigned kc = 0; kc < NKC; kc++)
        if (ISSUER(kc)) {
            id = mimd_dma_2d(TCA(a + kc * TC_KB), TCA(AP(kc)), TC_KB * 4, MATRIX_N, MATRIX_N * 4, AS * 4);
            issued = 1;
        }
    for (unsigned cb = 0; cb < NCB; cb++)
        if (ISSUER(NKC + cb)) {
            id = mimd_dma_2d(TCA(b + cb * CW), TCA(BP(cb)), CW * 4, MATRIX_N, MATRIX_N * 4, CW * 4);
            issued = 1;
        }
#endif
    if (issued) mimd_dma_wait_id(id);
}

TC_RES_INLINE void tc_resident_out(unsigned tid, float *output) {
    unsigned id = 0, issued = 0;
#if TC_PER_CORE
    if (LT == 0) {
        for (unsigned cb = 0; cb < NCB; cb++)
            for (unsigned rb = 0; rb < NRB; rb++)
                id = mimd_dma_2d(TCA(CP(cb) + rb * SROWS * CCOLS),
                                 TCA(output + (rb * TC_RB + SROWS * (CORE / CPR)) * MATRIX_N + cb * CW + (CORE % CPR) * CCOLS),
                                 CCOLS * 4, SROWS, CCOLS * 4, MATRIX_N * 4);
        issued = 1;
    }
#else
    for (unsigned cb = 0; cb < NCB; cb++)
        if (ISSUER(cb)) {
            id = mimd_dma_2d(TCA(CP(cb)), TCA(output + cb * CW), CW * 4, MATRIX_N, CW * 4, MATRIX_N * 4);
            issued = 1;
        }
#endif
    if (issued) mimd_dma_wait_id(id);
}
#define TC_RESIDENT_IN(tid) tc_resident_in(tid, KERNEL_FIELD(a), KERNEL_FIELD(b))
#else
TC_RES_INLINE void tc_resident_in(unsigned tid, const float *a, const float *b) {
    unsigned id = 0, issued = 0;
#if TC_PER_CORE
    if (LT == 0) {
        id = mimd_dma_2d(TCA(a + OFF), TCA(RX(0)), SPAN * 4, STEPS, CH * 4, SPAN * 4);
        id = mimd_dma_2d(TCA(b + OFF), TCA(RY(0)), SPAN * 4, STEPS, CH * 4, SPAN * 4);
        issued = 1;
    }
#else
    if (ISSUER(0)) { id = mimd_dma_1d(TCA(a), TCA(RX(0)), DATA_N * 4); issued = 1; }
    if (ISSUER(1)) { id = mimd_dma_1d(TCA(b), TCA(RY(0)), DATA_N * 4); issued = 1; }
#endif
    if (issued) mimd_dma_wait_id(id);
}

TC_RES_INLINE void tc_resident_out(unsigned tid, float *output) {
    unsigned id = 0, issued = 0;
#if TC_PER_CORE
    if (LT == 0) { id = mimd_dma_2d(TCA(RO(0)), TCA(output + OFF), SPAN * 4, STEPS, SPAN * 4, CH * 4); issued = 1; }
#else
    if (ISSUER(0)) { id = mimd_dma_1d(TCA(RO(0)), TCA(output), DATA_N * 4); issued = 1; }
#endif
    if (issued) mimd_dma_wait_id(id);
}
#define TC_RESIDENT_IN(tid) tc_resident_in(tid, KERNEL_FIELD(a), KERNEL_FIELD(b))
#endif
#endif

int main(void) {
    unsigned tid;
    __asm__ volatile("csrr %0, mhartid" : "=r"(tid));
    // One pass, or the warm-up pass on the dummy data set and the measured pass (kernel_warmup.h).
    KERNEL_PASSES {
        KERNEL_PASS_BEGIN();
#if WORKLOAD == 5
        // Read before the window (a volatile read stays ahead of the marker store); the barrier lets every
        // thread's read complete before the first start marker opens the window.
        const float sc = *(volatile const float *)KERNEL_FIELD(alpha);
        gpu_barrier_hw();
#endif
#if TC_RESIDENT
        // The data set into the TCDM; the barrier publishes it (every issuing thread has seen its commands done).
        TC_RESIDENT_IN(tid);
        gpu_barrier_hw();
#endif
        KERNEL_START[tid] = 1;
        __asm__ volatile("" ::: "memory");
#if WORKLOAD == 5
        kernel(tid, sc KERNEL_ARGS);
#else
        kernel(tid KERNEL_ARGS);
#endif
        __asm__ volatile("" ::: "memory");
        KERNEL_END[tid] = 1;
#if TC_RESIDENT
        // The outputs out of the TCDM once every end marker is stored (the window end): the window has no DMA. The
        // issuing threads wait for their commands, so the outputs are in external memory before the next pass and
        // before the done flags.
        KERNEL_WINDOW_END();
        tc_resident_out(tid, KERNEL_FIELD(output));
#endif
    }
    KERNEL_WINDOW_END();
    done[tid] = 1;
    if (tid != 0) return 0;
    for (unsigned t = 1; t < TEST_THREADS; t++) while (!done[t]) {}
    __asm__ volatile("" ::: "memory");
    for (unsigned i = 0; i < OUTPUTS; i++) {
        union {float f; uint32_t u;} x;
        x.f = output[i];
        if (x.u != expected[i]) return (int)(0x40000000U | (i + 1));
    }
    return 1;
}
