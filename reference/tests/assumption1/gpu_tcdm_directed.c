// Directed self-checking SPMD tests of the GPU core on the scratchpad organization (Gpu_partitionedCore
// DSIDE = 3, rtl-common/tcdm), run by tools/checks/gpu/run_gpu_tcdm_checks.py on the external-memory
// harness (every thread runs this program; stacks in the TCDM, scaling_start_tcdm.S). TEST_THREADS
// threads, SOURCES partitions (request sources of four lanes, one staging copy of the DMA registers
// each); thread t is lane t % 4 of partition (t / 4) % SOURCES. The first thread of a partition
// (4 * partition: slice 0, lane 0) programs its DMA registers. Thread 0 returns 1 when every thread's
// check passed, otherwise 0x40000000 | (first failing thread << 16) | its code. CASE:
//   1 dma       every partition's first thread programs its own staging copy at the same time: a 2D
//               inbound transfer (rows starting inside an external beat, destination padding that
//               must stay untouched), DONE polling, a barrier, then every thread checks the other
//               partition's tile; the partition's threads fill a TCDM tile, a barrier, a 2D outbound
//               transfer to external memory, DONE polling, a barrier, every thread checks the other
//               partition's external result (the checker also checks the final memory dump); then a
//               burst of commands from every partition beyond the queue depth. Partition 0 queues long
//               transfers before its tile, so NO_POLL (the inbound check without the DONE poll, the
//               negative control) must fail.
//   2 barrier   rounds of TCDM and external stores, a barrier, and loads of another partition's words
//               (with an inbound DMA into another TCDM area in the background); rounds of one store
//               request whose four words share a bank, a barrier, and the loads of the last partition;
//               then a long inbound transfer issued directly before a barrier: right after the barrier
//               its command must still be incomplete (the barrier does not wait for the DMA; the
//               observation is stored in ext_seen[0] = ISSUED - DONE), then polled to completion and
//               checked.
//   3 apertures thread t < CASES3 performs access t of a table (alone in its lane): TCDM, DMA register
//               and external accesses that must pass (word, halfword, byte, FLW/FSW, FLD/FSD) and ones
//               that must fault (past the TCDM, the DMA window and the external memory; byte, halfword
//               and FLD accesses to the DMA registers). A faulting lane halts: its "after" flag stays 0.
//               The checker reads the flags from the memory dump.
//   4 merge     inside the measurement window every thread loads LOADS words through the TCDM: all
//               lanes of a request the same word (UNIFORM = 1: one access per request) or four
//               consecutive words (UNIFORM = 0); the checker compares the word-load counter.
//   5 multilane four lanes of one request read a DMA register (a simulation assertion must stop it).
// Private per-partition regions (Gpu_partitionedCore TCDM_MAPPING = 1 with TCDM_BROADCAST = 1, P >= 8; the stacks
// at the top of each partition's region, scaling_start_tcdm.S TC_PER_CORE): every access of a partition stays in
// its own region of TCDM_BYTES / SOURCES bytes.
//   6 regions   (a) the partition's threads write sentinels into its region; (b) every partition's first
//               thread moves a 2D tile into its own region (rows inside beats, untouched padding), polls DONE,
//               a barrier, the partition's threads check it; (c) thread 0 broadcasts a 2D tile and a long 1D
//               transfer into every region and then pushes an unmasked command into its own region, while the
//               other partitions' threads load their regions' banks (the broadcast lanes meet refusals in one
//               region and grants in another); a barrier, then every partition checks both broadcast tiles in
//               its region and that the unmasked command wrote only partition 0's region; (d) outbound from
//               every region as CASE 1 (checked by the other partition and in the memory dump); (e) a long
//               inbound transfer into partition 0's region issued directly before a barrier must be incomplete
//               right after it (ext_seen[0] = ISSUED - DONE); (f) no command so far was illegal, and a masked
//               command whose destination span crosses the region boundary is: it completes at once with the
//               error flag set and writes nothing.
//   7 escape    a lane of partition 1 loads a word of partition 0's region (the fabric's region assertion must
//               stop the run).
// Stream registers on the scratchpad (organization C: the core built with SSR = 1 and FREP = 1; docs/ssr_frep.md
// section 5). CASE 8 on the shared mapping, CASE 9 in the partition's own region (organization D): thread index x and
// thread count n are the thread's (shared) or its local thread's in its partition (private). Each thread checks its
// own results after the streams have stored them (ssr clear waits for the write stream) and a barrier:
//   (a) TCDM streams: o_i = 2 x_i + y_i over SK elements with stream 0 = x, 1 = y, 2 = o (one dimension, stride n
//       words), a loop of four fmadd.s ft2 per iteration;
//   (b) mixed latency under FREP: stream 0 alternates TCDM and external words (dimension 0: two elements, its stride
//       the distance from the TCDM area to the external one; dimension 1: stride n words), so a one-cycle TCDM
//       response of a slice follows its 50-cycle external one and must wait for it; stream 1 reads external
//       memory, the write stream alternates TCDM and external words like stream 0; frep.o repeats one
//       fmadd.s ft2 = 2 ft0 + ft1 SK times;
//   (c) bank conflicts, repeat and replay: stream 0 reads words that all lie in one TCDM bank (the four lanes of a
//       slice and every slice: stride of the bank count), each element delivered twice (repeat 1); stream 1 is a
//       two-element window replayed SK2 times (replay1); fmadd.s ft2 = ft0 * ft0 + ft1 names stream 0 twice (one
//       pop); the write stream stores into two other banks.
// BAD = 1 (negative control): the expected value of (a)'s first element is off by one, so the check must fail.
#include <stdint.h>
#include "gpu_simt.h"
#include "mimd_dma.h"

#ifndef TEST_THREADS
#define TEST_THREADS 32
#endif
#ifndef SOURCES
#define SOURCES 2
#endif
#ifndef CASE
#define CASE 1
#endif
#ifndef NO_POLL
#define NO_POLL 0
#endif
#ifndef MAIN_BYTES
#define MAIN_BYTES 1048576u   /* the end of the main memory (code region and data region) */
#endif
#define P (4 * SOURCES)
#define TW(off) (*(volatile uint32_t *)(TCDM_BASE + (off)))
#define TH(off) (*(volatile uint16_t *)(TCDM_BASE + (off)))
#define TB(off) (*(volatile uint8_t *)(TCDM_BASE + (off)))
#define BARRIER() gpu_barrier_hw()

#define MARKER_SLOTS (TEST_THREADS > 32 ? TEST_THREADS : 32)
volatile uint32_t measurement_start[MARKER_SLOTS];
volatile uint32_t measurement_end[MARKER_SLOTS];
static volatile uint32_t fail[TEST_THREADS];
static volatile uint32_t done[TEST_THREADS];
// External areas: per partition an inbound source and an outbound destination.
volatile uint32_t ext_in[SOURCES][512] __attribute__((aligned(64)));
volatile uint32_t ext_out[SOURCES][512] __attribute__((aligned(64)));
volatile uint32_t ext_words[TEST_THREADS] __attribute__((aligned(64)));
volatile uint32_t ext_seen[4] __attribute__((aligned(64)));
volatile uint32_t ext_flags[2][64] __attribute__((aligned(64)));
#define BIG_WORDS 2048
volatile uint32_t ext_big[BIG_WORDS] __attribute__((aligned(64)));
#if CASE >= 8
// CASE 8/9: the external words of the streams, per partition (index x + n * i of the thread's index x and count n).
#define SK 16
#define SK2 8
volatile uint32_t ext_x2[SOURCES][TEST_THREADS * SK / 2] __attribute__((aligned(64)));
volatile uint32_t ext_y[SOURCES][TEST_THREADS * SK] __attribute__((aligned(64)));
volatile uint32_t ext_o2[SOURCES][TEST_THREADS * SK / 2] __attribute__((aligned(64)));
#endif
#if CASE >= 6
// CASE 6: the broadcast source (the 2D tile from word 3, the long 1D transfer from word 0).
#define BC_BIG_WORDS 1024
volatile uint32_t ext_bc[BC_BIG_WORDS] __attribute__((aligned(64)));
static uint32_t bc_value(unsigned i) { return 0xb0000000u | i; }
#endif

static unsigned hart(void) { unsigned h; __asm__ volatile("csrr %0, mhartid" : "=r"(h)); return h; }
#define CHECK(cond, code) do { if (!(cond) && !f) f = (code); } while (0)

// TCDM layout (byte offsets): inbound tiles of the partitions at 0x0000 + 0x1000 * p (CASE 2: an 8 KiB
// destination at 0x0000), outbound tiles at 0x4000 + 0x1000 * p, per-thread words at 0x8000, a 12 KiB
// background area at 0x9000; the stacks (kernel_images.TCDM_STACK_BYTES per thread, 1 << TC_STACK_SHIFT) are
// below the top, above 0xc000 for 32 threads.
#define IN_TILE(p) (0x1000u * (p))
#define OUT_TILE(p) (0x4000u + 0x1000u * (p))
#define WORDS 0x8000u
#define BACKGROUND 0x9000u
// Inbound: ROWS rows of ROW_WORDS words from ext_in (source stride 24 words, first row at word 3 so it
// starts inside a beat) to rows of 16 words in the tile (DST stride; words ROW_WORDS..15 are padding).
// Every divisor in the program is a power of two: a division would call the software helper, whose
// loop would delay the checks by thousands of cycles.
#define ROWS 8
#define ROW_WORDS 11
#define IN_SRC_STRIDE 24
#define TILE_STRIDE 16
#define SENTINEL 0xdeadbeefu
static uint32_t in_value(unsigned p, unsigned i) { return 0x10000u * (p + 1) + i; }
static uint32_t out_value(unsigned p, unsigned r, unsigned c) { return 0xa0000000u | (p << 16) | (r << 8) | c; }

#if CASE == 3
// The access table of CASE 3 (volatile: the compiler must not move it to read-only data, which the image
// layout keeps beside the code). Kinds: 0 lw, 1 sw, 2 lh, 3 lb, 4 flw, 5 fsw, 6 fld, 7 fsd.
// Flags: ext_flags[0][t] before the access, ext_flags[1][t] after it. The first ten pass, the last ten fault.
static volatile struct { uint32_t addr; uint32_t kind; } table[] = {
    {TCDM_BASE, 1}, {TCDM_BASE + TCDM_BYTES - 4, 0}, {TCDM_BASE + 6, 2}, {TCDM_BASE + 7, 3},
    {TCDM_BASE + 16, 5}, {TCDM_BASE + TCDM_BYTES - 8, 6}, {TCDM_BASE + 24, 7}, {DMA_BASE + DMA_STATUS, 0},
    {DMA_BASE + DMA_ISSUED, 4}, {MAIN_BYTES - 4, 0},
    {TCDM_BASE + TCDM_BYTES, 0}, {TCDM_BASE - 4, 1}, {DMA_BASE + 0x100, 0}, {DMA_BASE - 4, 0},
    {DMA_BASE + DMA_STATUS, 3}, {DMA_BASE + DMA_STATUS, 2}, {DMA_BASE, 6}, {MAIN_BYTES, 0},
    {0x20000000u, 1}, {TCDM_BASE + 2, 0}};
#endif

int main(void) {
    const unsigned t = hart(), part = (t / 4) % SOURCES, lane = t % 4;
    const unsigned issuer = (t == 4 * part);
    const unsigned other = (part + 1) % SOURCES;
    unsigned f = 0;
#if CASE == 1
    // Prepare: the partition's threads write its inbound source and the tile's sentinels.
    for (unsigned i = lane + 4 * (t / P); i < 512; i += TEST_THREADS / SOURCES)
        ext_in[part][i] = in_value(part, i);
    for (unsigned i = lane + 4 * (t / P); i < 1024; i += TEST_THREADS / SOURCES)
        TW(IN_TILE(part) + 4 * i) = SENTINEL;
    BARRIER();
    if (issuer) {
        // Partition 0 first queues four long transfers (12 KiB each into the background area; the source
        // extends past ext_in, its content does not matter), so its tile arrives thousands of cycles after the
        // barrier unless DONE is polled.
        if (part == 0)
            for (unsigned k = 0; k < 4; k++)
                (void)mimd_dma_1d((uint32_t)(uintptr_t)&ext_in[0][0], TCDM_BASE + BACKGROUND, 12288);
        const unsigned id = mimd_dma_2d((uint32_t)(uintptr_t)&ext_in[part][3], TCDM_BASE + IN_TILE(part),
                                        4 * ROW_WORDS, ROWS, 4 * IN_SRC_STRIDE, 4 * TILE_STRIDE);
        CHECK(DMA_REG(DMA_ISSUED) > id, 1);
#if !NO_POLL
        mimd_dma_wait_id(id);
#endif
    }
    BARRIER();
#if NO_POLL
    if (t == 0) ext_seen[2] = DMA_REG(DMA_ISSUED) - DMA_REG(DMA_DONE);   // commands still incomplete
#endif
    // Every thread checks the other partition's inbound tile (a share of the rows) and its padding.
    for (unsigned r = t / SOURCES % ROWS; r < ROWS; r += ROWS)
        for (unsigned c = 0; c < TILE_STRIDE; c++) {
            const uint32_t v = TW(IN_TILE(other) + 4 * (r * TILE_STRIDE + c));
            CHECK(v == (c < ROW_WORDS ? in_value(other, 3 + r * IN_SRC_STRIDE + c) : SENTINEL), 0x100 + r * 16 + c);
        }
    // Outbound: the partition's threads fill its tile, the first thread moves it out (rows of 10 words).
    for (unsigned r = 0; r < 8; r++)
        for (unsigned c = lane + 4 * (t / P); c < 16; c += TEST_THREADS / SOURCES)
            TW(OUT_TILE(part) + 4 * (r * 16 + c)) = out_value(part, r, c);
    BARRIER();
    if (issuer) mimd_dma_wait_id(mimd_dma_2d(TCDM_BASE + OUT_TILE(part), (uint32_t)(uintptr_t)&ext_out[part][1],
                                             40, 8, 64, 4 * 20));
    BARRIER();
    for (unsigned r = t / SOURCES % 8; r < 8; r += 8)
        for (unsigned c = 0; c < 10; c++)
            CHECK(ext_out[other][1 + 20 * r + c] == out_value(other, r, c), 0x200 + r * 16 + c);
    BARRIER();
    // Every partition pushes 6 commands at once (more than the 8-entry queue holds for two partitions),
    // copies of its inbound source rows into the background area, then waits for its last one.
    if (issuer) {
        unsigned id = 0;
        for (unsigned k = 0; k < 6; k++)
            id = mimd_dma_1d((uint32_t)(uintptr_t)&ext_in[part][64 * k], TCDM_BASE + BACKGROUND + 0x800 * part + 0x100 * k, 256);
        mimd_dma_wait_id(id);
    }
    BARRIER();
    for (unsigned k = 0; k < 6; k++)
        for (unsigned i = lane; i < 64; i += 4)
            CHECK(TW(BACKGROUND + 0x800 * other + 0x100 * k + 4 * i) == in_value(other, 64 * k + i), 0x300 + k);
    if (issuer) CHECK((DMA_REG(DMA_STATUS) >> 31) == 0, 0x400);     // no command was illegal
#elif CASE == 2
    // The threads fill the external source (BIG_WORDS words) and the destination's sentinels.
    for (unsigned i = t; i < BIG_WORDS; i += TEST_THREADS) {
        ext_big[i] = 0x90000000u | i;
        TW(4 * i) = SENTINEL;
    }
    BARRIER();
    // (a) Rounds of stores, a barrier, loads of the words of a thread four places on (another partition
    // at P8), with an inbound DMA into the background area running.
    unsigned bg = 0;
    if (t == 0) bg = mimd_dma_1d((uint32_t)(uintptr_t)&ext_big[0], TCDM_BASE + BACKGROUND, 2048);
    for (unsigned r = 0; r < 6; r++) {
        TW(WORDS + 4 * t) = 0x5000u * (r + 1) + t;
        ext_words[t] = 0x7000u * (r + 1) + t;
        BARRIER();
        const unsigned u = (t + 4) % TEST_THREADS;
        CHECK(TW(WORDS + 4 * u) == 0x5000u * (r + 1) + u, 0x10 + r);
        CHECK(ext_words[u] == 0x7000u * (r + 1) + u, 0x20 + r);
        BARRIER();
    }
    // (c) The four lanes of slice 0 of partition 0 store one request whose words share a bank (stride 2P
    // words), last before the barrier, while the DMA writes the background area; then the first slice of
    // the last partition reads them.
    for (unsigned r = 0; r < 8; r++) {
        if (t < 4) TW(WORDS + 0x400 + 4 * (2 * P) * t) = 0x6000u * (r + 1) + t;
        BARRIER();
        if (t >= 4 * (SOURCES - 1) && t < 4 * SOURCES)
            CHECK(TW(WORDS + 0x400 + 4 * (2 * P) * lane) == 0x6000u * (r + 1) + lane, 0x50 + r);
        BARRIER();
    }
    if (t == 0) mimd_dma_wait_id(bg);
    for (unsigned i = t; i < 512; i += TEST_THREADS)
        CHECK(TW(BACKGROUND + 4 * i) == (0x90000000u | i), 0x28);
    // (b) A long inbound transfer (BIG_WORDS words to TCDM offset 0) issued directly before a barrier.
    unsigned id = 0;
    if (t == 0) id = mimd_dma_1d((uint32_t)(uintptr_t)&ext_big[0], TCDM_BASE, 4 * BIG_WORDS);
    BARRIER();
    if (t == 0) {
        ext_seen[0] = DMA_REG(DMA_ISSUED) - DMA_REG(DMA_DONE);   // commands not complete after the barrier
        ext_seen[1] = (DMA_REG(DMA_STATUS) >> 30) & 1u;             // busy
        CHECK(ext_seen[0] != 0, 0x30);
        mimd_dma_wait_id(id);
    }
    BARRIER();
    for (unsigned i = t; i < BIG_WORDS; i += TEST_THREADS)
        CHECK(TW(4 * i) == (0x90000000u | i), 0x40);
#elif CASE == 3
    // One access per thread, each in its own branch so that it is the only lane of its request (no switch:
    // its jump table would be read-only data in the instruction memory).
    const unsigned entries = sizeof(table) / sizeof(table[0]);
    if (t < entries) {
        const uint32_t a = table[t].addr;
        ext_flags[0][t] = 1;
        __asm__ volatile("" ::: "memory");
        const uint32_t k = table[t].kind;
        if (k == 0) __asm__ volatile("lw t1, 0(%0)" : : "r"(a) : "t1", "memory");
        else if (k == 1) __asm__ volatile("sw %0, 0(%1)" : : "r"(0x1234u), "r"(a) : "memory");
        else if (k == 2) __asm__ volatile("lh t1, 0(%0)" : : "r"(a) : "t1", "memory");
        else if (k == 3) __asm__ volatile("lb t1, 0(%0)" : : "r"(a) : "t1", "memory");
        else if (k == 4) __asm__ volatile("flw ft0, 0(%0)" : : "r"(a) : "ft0", "memory");
        else if (k == 5) __asm__ volatile("fsw ft0, 0(%0)" : : "r"(a) : "ft0", "memory");
        else if (k == 6) __asm__ volatile("fld ft0, 0(%0)" : : "r"(a) : "ft0", "memory");
        else __asm__ volatile("fsd ft0, 0(%0)" : : "r"(a) : "ft0", "memory");
        __asm__ volatile("" ::: "memory");
        ext_flags[1][t] = 1;
    }
    done[t] = 1;
    if (t != 0) return 0;
    // Thread 0 waits for every thread's "before" flag or done flag, then gives a faulting access time to
    // complete (it would set its "after" flag); the checker reads the flags from the dump.
    for (unsigned u = 1; u < TEST_THREADS; u++)
        while (!done[u] && !(u < entries && ext_flags[0][u])) {}
    for (volatile unsigned d = 0; d < 400; d++) {}
    return 1;
#elif CASE == 4
#ifndef UNIFORM
#define UNIFORM 1
#endif
#ifndef LOADS
#define LOADS 16
#endif
    // Every lane of a request the same word (UNIFORM) or four consecutive words.
    const uint32_t a = TCDM_BASE + WORDS + (UNIFORM ? 0u : 4u * lane);
    measurement_start[t] = 1;
    __asm__ volatile("li t0, %1\n1:\n\tlw t1, 0(%0)\n\taddi t0, t0, -1\n\tbnez t0, 1b"
                     : : "r"(a), "i"(LOADS) : "t0", "t1", "memory");
    measurement_end[t] = 1;
    BARRIER();
#elif CASE == 5
    // All four lanes of slice 0 of partition 0 read STATUS in one request.
    if (t < 4) { uint32_t v = DMA_REG(DMA_STATUS); (void)v; }
#elif CASE == 6
    // Region r: RB bytes from TCDM_BASE + r * RB. Areas (byte offsets in every region): sentinels over
    // [0, SENT_BYTES) holding the inbound tile, the broadcast tile, the long broadcast, the unmasked command's
    // destination and the crossing command's destination; the outbound tile, the loaded area and the long
    // transfer of (e) above; the stacks (16 x TCDM_STACK_BYTES at P8 N32) at the top.
#define RB (TCDM_BYTES / SOURCES)
#define RG(p, off) (TCDM_BASE + (p) * RB + (off))
#define RW(p, off) (*(volatile uint32_t *)RG(p, off))
#define R_IN 0x0000u
#define R_BC 0x0400u
#define R_BCBIG 0x0800u
#define R_NOMASK 0x1800u
#define NOMASK_WORDS 64
#define R_CROSS 0x1c00u
#define SENT_BYTES 0x2000u
#define R_OUT 0x2000u
#define R_LOAD 0x3000u
#define LOAD_ROUNDS 512
#define R_BIG 0x4000u
    const unsigned lt = lane + 4 * (t / P), lts = TEST_THREADS / SOURCES;   // local thread, threads per partition
    // (a) Sentinels in the partition's own region; the external sources.
    for (unsigned i = lt; i < SENT_BYTES / 4; i += lts) RW(part, 4 * i) = SENTINEL;
    for (unsigned i = lt; i < 512; i += lts) ext_in[part][i] = in_value(part, i);
    for (unsigned i = t; i < BC_BIG_WORDS; i += TEST_THREADS) ext_bc[i] = bc_value(i);
    for (unsigned i = t; i < BIG_WORDS; i += TEST_THREADS) ext_big[i] = 0x90000000u | i;
    BARRIER();
    // (b) Inbound into every region by its partition's first thread; the partition checks its own tile.
    if (issuer) mimd_dma_wait_id(mimd_dma_2d((uint32_t)(uintptr_t)&ext_in[part][3], RG(part, R_IN), 4 * ROW_WORDS,
                                             ROWS, 4 * IN_SRC_STRIDE, 4 * TILE_STRIDE));
    BARRIER();
    for (unsigned r = lt; r < ROWS; r += lts)
        for (unsigned c = 0; c < TILE_STRIDE; c++)
            CHECK(RW(part, R_IN + 4 * (r * TILE_STRIDE + c)) ==
                  (c < ROW_WORDS ? in_value(part, 3 + r * IN_SRC_STRIDE + c) : SENTINEL), 0x100 + r * 16 + c);
    BARRIER();
    // (c) Broadcasts into every region by thread 0, then an unmasked command into partition 0's region; the
    // threads of the other partitions keep loading their regions' banks meanwhile.
    if (t == 0) {
        (void)mimd_dma_2d_bcast((1u << SOURCES) - 1u, (uint32_t)(uintptr_t)&ext_bc[3], RG(0, R_BC), 4 * ROW_WORDS,
                                ROWS, 4 * IN_SRC_STRIDE, 4 * TILE_STRIDE);
        (void)mimd_dma_2d_bcast((1u << SOURCES) - 1u, (uint32_t)(uintptr_t)&ext_bc[0], RG(0, R_BCBIG),
                                4 * BC_BIG_WORDS, 1, 0, 0);
        mimd_dma_wait_id(mimd_dma_1d((uint32_t)(uintptr_t)&ext_in[0][0], RG(0, R_NOMASK), 4 * NOMASK_WORDS));
    } else if (part != 0) {
        uint32_t sum = 0;
        for (unsigned k = 0; k < LOAD_ROUNDS; k++) sum += RW(part, R_LOAD + 4 * ((lt + 4 * k) & 1023u));
        ext_words[t] = sum;
    }
    BARRIER();
    for (unsigned r = lt; r < ROWS; r += lts)
        for (unsigned c = 0; c < TILE_STRIDE; c++)
            CHECK(RW(part, R_BC + 4 * (r * TILE_STRIDE + c)) ==
                  (c < ROW_WORDS ? bc_value(3 + r * IN_SRC_STRIDE + c) : SENTINEL), 0x200 + r * 16 + c);
    for (unsigned i = lt; i < BC_BIG_WORDS; i += lts) CHECK(RW(part, R_BCBIG + 4 * i) == bc_value(i), 0x300);
    for (unsigned i = lt; i < NOMASK_WORDS; i += lts)
        CHECK(RW(part, R_NOMASK + 4 * i) == (part == 0 ? in_value(0, i) : SENTINEL), 0x310);
    // (d) Outbound from every region: the partition fills its tile, its first thread moves it out.
    for (unsigned r = 0; r < 8; r++)
        for (unsigned c = lt; c < 16; c += lts)
            RW(part, R_OUT + 4 * (r * 16 + c)) = out_value(part, r, c);
    BARRIER();
    if (issuer) mimd_dma_wait_id(mimd_dma_2d(RG(part, R_OUT), (uint32_t)(uintptr_t)&ext_out[part][1], 40, 8, 64, 4 * 20));
    BARRIER();
    for (unsigned r = t / SOURCES % 8; r < 8; r += 8)
        for (unsigned c = 0; c < 10; c++)
            CHECK(ext_out[other][1 + 20 * r + c] == out_value(other, r, c), 0x400 + r * 16 + c);
    BARRIER();
    // (e) A long inbound transfer into partition 0's region issued directly before a barrier.
    unsigned id = 0;
    if (t == 0) id = mimd_dma_1d((uint32_t)(uintptr_t)&ext_big[0], RG(0, R_BIG), 4 * BIG_WORDS);
    BARRIER();
    if (t == 0) {
        ext_seen[0] = DMA_REG(DMA_ISSUED) - DMA_REG(DMA_DONE);   // commands not complete after the barrier
        ext_seen[1] = (DMA_REG(DMA_STATUS) >> 30) & 1u;             // busy
        CHECK(ext_seen[0] != 0, 0x30);
        mimd_dma_wait_id(id);
    }
    BARRIER();
    if (part == 0)
        for (unsigned i = lt; i < BIG_WORDS; i += lts) CHECK(RW(0, R_BIG + 4 * i) == (0x90000000u | i), 0x40);
    // (f) No command so far was illegal; a masked command whose destination span crosses the boundary of
    // regions 0 and 1 (two rows one region apart) is.
    if (t == 0) {
        CHECK((DMA_REG(DMA_STATUS) >> 31) == 0, 0x500);
        mimd_dma_wait_id(mimd_dma_2d_bcast(1u, (uint32_t)(uintptr_t)&ext_bc[0], RG(0, R_CROSS), 4, 2, 4, RB));
        CHECK((DMA_REG(DMA_STATUS) >> 31) == 1, 0x501);
    }
    BARRIER();
    CHECK(RW(part, R_CROSS) == SENTINEL, 0x502);
#elif CASE == 7
    // Thread 4 (lane 0 of partition 1) loads the first word of partition 0's region.
    if (t == 4) { uint32_t v = TW(0); (void)v; }
#elif CASE == 8 || CASE == 9
#ifndef BAD
#define BAD 0
#endif
#if CASE == 8
    // The shared mapping: every thread's words interleaved over the TCDM; banks seen by the threads: all 2P.
    const unsigned x = t, nt = TEST_THREADS, nb = 2 * P;
#define AREA(off) (TCDM_BASE + (off))
#else
    // The partition's own region (TCDM_BYTES / SOURCES bytes in 2P / SOURCES banks); local thread and count.
    const unsigned x = lane + 4 * (t / P), nt = TEST_THREADS / SOURCES, nb = 2 * P / SOURCES;
#define AREA(off) (TCDM_BASE + part * (TCDM_BYTES / SOURCES) + (off))
#endif
    // Areas (byte offsets in the TCDM or the region): x, y, o of (a); the TCDM half of (b)'s stream 0 and of its
    // outputs; (c)'s window and its one-bank area (shared: 16 KiB, a region: 4 KiB; below the stacks).
#define S_X 0x0000u
#define S_Y 0x0800u
#define S_O 0x1000u
#define S_X2 0x1800u
#define S_O2 0x1c00u
#define S_W 0x2000u
#define S_C 0x2400u
#define FW(addr) (*(volatile float *)(addr))
#define CSRW(csr, v) __asm__ volatile("csrw " #csr ", %0" : : "r"(v))
#define BITS(fv) ({ union { float f; uint32_t u; } u_ = {.f = (fv)}; u_.u; })
    float two;
    __asm__ volatile("fmv.w.x %0, %1" : "=f"(two) : "r"(0x40000000u));    // 2.0 (no FP literal: .rodata is not data)
    // Inputs: small integers (exact in FP32, every result exact).
    for (unsigned i = 0; i < SK; i++) {
        FW(AREA(S_X) + 4 * (x + nt * i)) = (float)(x * SK + i + 1);
        FW(AREA(S_Y) + 4 * (x + nt * i)) = (float)(1000 + x + i);
        ext_y[part][x + nt * i] = BITS((float)(3000 + 2 * x + i));
    }
    for (unsigned j = 0; j < SK / 2; j++) {
        FW(AREA(S_X2) + 4 * (x + nt * j)) = (float)(x * SK + 2 * j + 7);
        ext_x2[part][x + nt * j] = BITS((float)(5000 + x * SK + 2 * j));
    }
    for (unsigned e = 0; e < 2; e++) FW(AREA(S_W) + 4 * (2 * x + e)) = (float)(100 * (e + 1) + x);
    for (unsigned i = 0; i < SK2; i++) FW(AREA(S_C) + 4 * nb * (x + nt * i)) = (float)(x + nt * i + 1);
    BARRIER();
    // (a) One dimension of SK elements, stride nt words, for x, y and o.
    CSRW(0x7d1, 0u); CSRW(0x7d2, SK - 1u); CSRW(0x7d6, 4u * nt); CSRW(0x7da, 0u);
    CSRW(0x7e1, 0u); CSRW(0x7e2, SK - 1u); CSRW(0x7e6, 4u * nt); CSRW(0x7ea, 0u);
    CSRW(0x7f1, 0u); CSRW(0x7f2, SK - 1u); CSRW(0x7f6, 4u * nt); CSRW(0x7fa, 0u);
    CSRW(0x7d0, AREA(S_X) + 4 * x); CSRW(0x7e0, AREA(S_Y) + 4 * x); CSRW(0x7f0, AREA(S_O) + 4 * x);
    __asm__ volatile("csrsi 0x7c0, 1\n\tli t0, %1\n1:\n\t"
                     "fmadd.s ft2, %0, ft0, ft1\n\tfmadd.s ft2, %0, ft0, ft1\n\t"
                     "fmadd.s ft2, %0, ft0, ft1\n\tfmadd.s ft2, %0, ft0, ft1\n\t"
                     "addi t0, t0, -1\n\tbnez t0, 1b\n\tcsrci 0x7c0, 1"
                     : : "f"(two), "i"(SK / 4) : "t0", "ft0", "ft1", "ft2", "memory");
    // (b) Stream 0: TCDM word, external word, ... (dimension 0 stride: the external area's distance); stream 1:
    // external; the write stream as stream 0. frep.o repeats the one fmadd.s SK times.
    {
        const uint32_t dx = (uint32_t)(uintptr_t)&ext_x2[part][0] - (AREA(S_X2));
        const uint32_t dout = (uint32_t)(uintptr_t)&ext_o2[part][0] - (AREA(S_O2));
        CSRW(0x7d2, 1u); CSRW(0x7d3, SK / 2 - 1u); CSRW(0x7d6, dx); CSRW(0x7d7, 4u * nt); CSRW(0x7da, 1u);
        CSRW(0x7f2, 1u); CSRW(0x7f3, SK / 2 - 1u); CSRW(0x7f6, dout); CSRW(0x7f7, 4u * nt); CSRW(0x7fa, 1u);
        CSRW(0x7d0, AREA(S_X2) + 4 * x); CSRW(0x7e0, (uint32_t)(uintptr_t)&ext_y[part][x]);
        CSRW(0x7f0, AREA(S_O2) + 4 * x);
        __asm__ volatile("csrsi 0x7c0, 1\n\tli t0, %1\n\t.insn r 0x2b, 0, 0, x0, t0, x0\n\t"
                         "fmadd.s ft2, %0, ft0, ft1\n\tcsrci 0x7c0, 1"
                         : : "f"(two), "i"(SK - 1) : "t0", "ft0", "ft1", "ft2", "memory");
    }
    // (c) Stream 0: one bank (stride nb words between the threads' and the elements' words), repeat 1; stream 1:
    // the two-element window of the thread replayed SK2 times; outputs in the two banks above, element k at word
    // nb * (x + nt * (k / 2)) + 1 + k % 2. fmadd.s ft2 = ft0 * ft0 + ft1, SK2 * 2 times.
    CSRW(0x7d1, 1u); CSRW(0x7d2, SK2 - 1u); CSRW(0x7d6, 4u * nb * nt); CSRW(0x7da, 0u);
    CSRW(0x7e2, 1u); CSRW(0x7e3, SK2 - 1u); CSRW(0x7e6, 4u); CSRW(0x7e7, 0u); CSRW(0x7ea, 0x11u);
    CSRW(0x7f2, 1u); CSRW(0x7f3, SK2 - 1u); CSRW(0x7f6, 4u); CSRW(0x7f7, 4u * nb * nt); CSRW(0x7fa, 1u);
    CSRW(0x7d0, AREA(S_C) + 4 * nb * x); CSRW(0x7e0, AREA(S_W) + 8 * x); CSRW(0x7f0, AREA(S_C) + 4 * nb * x + 4);
    __asm__ volatile("csrsi 0x7c0, 1\n\tli t0, %0\n1:\n\t"
                     "fmadd.s ft2, ft0, ft0, ft1\n\tfmadd.s ft2, ft0, ft0, ft1\n\t"
                     "fmadd.s ft2, ft0, ft0, ft1\n\tfmadd.s ft2, ft0, ft0, ft1\n\t"
                     "addi t0, t0, -1\n\tbnez t0, 1b\n\tcsrci 0x7c0, 1"
                     : : "i"(SK2 / 2) : "t0", "ft0", "ft1", "ft2", "memory");
    BARRIER();
    for (unsigned i = 0; i < SK; i++) {
        const unsigned want = 2 * (x * SK + i + 1) + 1000 + x + i + (BAD && i == 0);
        CHECK(BITS(FW(AREA(S_O) + 4 * (x + nt * i))) == BITS((float)want), 0x800 + i);
    }
    for (unsigned k = 0; k < SK; k++) {
        const unsigned j = k / 2, xk = (k % 2) ? 5000 + x * SK + 2 * j : x * SK + 2 * j + 7;
        const uint32_t got = (k % 2) ? ext_o2[part][x + nt * j] : BITS(FW(AREA(S_O2) + 4 * (x + nt * j)));
        CHECK(got == BITS((float)(2 * xk + 3000 + 2 * x + k)), 0x900 + k);
    }
    for (unsigned k = 0; k < 2 * SK2; k++) {
        const unsigned v = x + nt * (k / 2) + 1, w = 100 * (k % 2 + 1) + x;
        CHECK(BITS(FW(AREA(S_C) + 4 * (nb * (x + nt * (k / 2)) + 1 + k % 2))) == BITS((float)(v * v + w)), 0xa00 + k);
    }
#else
#error "CASE 1..9"
#endif
    fail[t] = f;
    done[t] = 1;
    BARRIER();
    if (t != 0) return 0;
    for (unsigned u = 0; u < TEST_THREADS; u++)
        if (fail[u]) return (int)(0x40000000u | (u << 16) | (fail[u] & 0xffffu));
    return 1;
}
