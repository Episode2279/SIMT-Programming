#ifndef KERNEL_WARMUP_H
#define KERNEL_WARMUP_H
// Measurement convention of the kernel images: where the measured window starts.
//
// One pass (no warm-up): main() stores the start markers, runs kernel() on the data set and stores
// the end markers. The window then starts with a cold instruction cache.
//
// Two passes (warm-up on a dummy data set; the image builder defines KERNEL_SET_FIELDS in data.h):
// pass 0 runs kernel() on a separate dummy data set between scratch markers that no measurement
// looks at; pass 1 is the measured run on the real data set between the measurement markers. Both
// passes are the same code: one call site of kernel(), the same marker stores. The window of pass 1
// therefore starts with the kernel's code in the instruction cache, while no word of the real data
// set has been read or written.
//
// The dummy problem has the shape of the real one: every trip count, stride and tile size stays a
// compile-time constant, so the loops of a two-pass image are those of the one-pass image. Only the
// base addresses of the kernel's arrays differ between the passes: inside kernel() the arrays are
// parameters with the names of the global arrays (they shadow them), so the kernel bodies are the
// same text in both conventions. The builder gives the dummy arrays one shared storage region,
// except the tables that steer addresses or control flow (index, partition and chain tables), which
// get valid copies of their own: the results of the warm-up pass are meaningless and never checked.
// main() reads the record of a pass (the marker arrays and the array addresses) before its start
// marker (the table is volatile, so every read stays ahead of the marker store) and passes it in
// registers: the window itself makes no access to the table.
//
// Before the start marker of a pass the machine is quiescent: no store of the previous pass is in
// flight anywhere (core, LSU, data-cache write buffer), on every core and organization.
//   - SPMD cores (GPU, MIMD): the hardware barrier (gpu_simt.h gpu_barrier_hw). It is released when
//     every thread has arrived and every store of every thread has been performed (the data cache
//     drained), so all threads start pass 1 together as they start pass 0 after reset.
//   - RVV (one instruction stream, no barrier): FENCE. It waits in decode until every older load
//     and store of the core has been performed: nothing in flight in the core, and the LSU drained,
//     with the data cache every bank's write buffer written to external memory (RVV-RTL/README.md,
//     "FENCE"). Every younger instruction follows it.
// A kernel that uses the DMA waits for its own commands before it returns.
//
// The end of the window: every kernel's main() states KERNEL_WINDOW_END() directly after its pass
// loop, before any other work (the done flags, the result check, a DMA of the outputs). On the SPMD
// cores it is the hardware barrier: no thread leaves it before every thread has stored its end
// marker and that store has been performed, so the window (first start marker to last end marker)
// holds no access of a thread that finished early. The RVV core has one instruction stream, whose
// accesses after its end marker follow the marker. tests/assumption1/test_kernel_warmup.py checks
// every kernel source.
//
// The dummy data set, the scratch markers and the pass table live in the .warmup section, which the
// image builder's link script places at the end of .data, in objects whose size is a multiple of
// KERNEL_WARMUP_ALIGN bytes (at least the span of one line in every data-cache bank): they share no
// block of that size (cache line, bank slice) with the real data. The real data keep the layout of
// the one-pass image: the initialized arrays their addresses, the uninitialized data their offsets (the link script pads after the blocks, so .bss
// moves by whole blocks).
//
// The data set in the data cache (simulation.warm_dcache; the image builder defines KERNEL_WARM_SET in data.h):
// before its start marker every pass loads its own data set into the data cache, so the window of the measured
// pass starts with the real data set resident in L1, as a scratchpad that holds it. KERNEL_WARM_SET(F) lists
// F(name, words) for every array of data.h that the kernel reads or writes (in the two-pass image the arrays of
// the pass's record: the warm-up pass loads its dummy data set, the measured pass the real one). Every word is
// loaded, so every line in either bank mapping (with word-interleaved banks a bank's line holds every BANKS-th
// word): SPMD thread t the words t, t + TEST_THREADS, ... of each array, the RVV core all of them; and the
// KERNEL_WARM_STACK_BYTES below main's stack pointer, where kernel() and its callees keep their frames (the
// image builder checks that its call chain needs no more). Every loaded value enters one XOR whose result an
// instruction reads: the in-order cores issue it only after the last load has returned, its line filled. The
// machine is quiescent as below (SPMD: the barrier after these loads, also in the one-pass image; RVV: the FENCE of
// the two-pass image before them).
#include <stdint.h>

#ifdef KERNEL_WARM_SET
#define KERNEL_WARM_STACK_BYTES 64
#ifdef BASELINE_RVV
#define KW_WARM_TID_DECL
#define KW_WARM_FIRST 0u
#define KW_WARM_STRIDE 1u
#else
#define KW_WARM_TID_DECL uint32_t kw_tid; __asm__ volatile("csrr %0, mhartid" : "=r"(kw_tid));
#define KW_WARM_FIRST kw_tid
#define KW_WARM_STRIDE ((uint32_t)TEST_THREADS)
#endif
#define KW_WARM(name, words) \
    for (uint32_t kw_i = KW_WARM_FIRST; kw_i < (uint32_t)(words); kw_i += KW_WARM_STRIDE) \
        kw_warm ^= ((const volatile uint32_t *)KERNEL_FIELD(name))[kw_i];
#define KERNEL_WARM_DATA() \
    do { \
        uint32_t kw_warm = 0; \
        const volatile uint32_t *kw_sp; \
        KW_WARM_TID_DECL \
        __asm__ volatile("mv %0, sp" : "=r"(kw_sp)); \
        KERNEL_WARM_SET(KW_WARM) \
        for (uint32_t kw_i = 1; kw_i <= KERNEL_WARM_STACK_BYTES / 4; kw_i++) kw_warm ^= kw_sp[-(int32_t)kw_i]; \
        __asm__ volatile("mv %0, %0" : "+r"(kw_warm)); \
    } while (0)
#define KERNEL_WARM_STEP KERNEL_WARM_DATA();
#else
#define KERNEL_WARM_STEP
#endif

// The window end (above). The SPMD sources include gpu_simt.h, whose gpu_barrier_hw is the hardware barrier.
#ifdef BASELINE_RVV
#define KERNEL_WINDOW_END() do {} while (0)
#else
#define KERNEL_WINDOW_END() gpu_barrier_hw()
#endif

#ifdef KERNEL_SET_FIELDS
#define KERNEL_WARMUP 1
#define KW_MEMBER(type, name) type name;
#define KW_PARAM(type, name) , type name
#define KW_LOCAL(type, name) type const kw_##name = kernel_passes[kernel_pass].name;
#define KW_ARG(type, name) , kw_##name
#define KW_FORWARD(type, name) , name
typedef struct {
    volatile uint32_t *start, *end;       // marker arrays of the pass
    KERNEL_SET_FIELDS(KW_MEMBER)
} __attribute__((aligned(KERNEL_WARMUP_ALIGN))) kernel_pass_t;
// Parameter list of kernel() after its own parameters, the arguments of its call in main(), and
// the same parameters handed on by name to a helper of the kernel.
#define KERNEL_PARAMS KERNEL_SET_FIELDS(KW_PARAM)
#define KERNEL_ARGS KERNEL_SET_FIELDS(KW_ARG)
#define KERNEL_FORWARD KERNEL_SET_FIELDS(KW_FORWARD)
// The same lists for a kernel() without parameters of its own.
#define KERNEL_ONLY_PARAMS unsigned kw_unused KERNEL_PARAMS
#define KERNEL_ONLY_ARGS 0 KERNEL_ARGS
// A field of the current pass's record in main() (a global of that name in the one-pass image).
#define KERNEL_FIELD(name) kw_##name
// Scratch markers of pass 0 and the pass table; slots is the number of marker slots of the image.
#define KERNEL_PASS_TABLE(slots) \
    static volatile struct { \
        uint32_t start[slots], end[slots]; \
    } __attribute__((aligned(KERNEL_WARMUP_ALIGN))) kernel_scratch_markers __attribute__((section(".warmup"))); \
    static volatile kernel_pass_t kernel_passes[2] __attribute__((section(".warmup"))) = { \
        {kernel_scratch_markers.start, kernel_scratch_markers.end, KERNEL_SET_WARM}, \
        {measurement_start, measurement_end, KERNEL_SET_REAL}}
#ifdef BASELINE_RVV
// FENCE (above), before the warm-up of the data cache.
#define KERNEL_QUIESCE() __asm__ volatile("fence" ::: "memory")
#define KW_QUIET_STEPS KERNEL_QUIESCE(); KERNEL_WARM_STEP
#else
#define KERNEL_QUIESCE() gpu_barrier_hw()
#define KW_QUIET_STEPS KERNEL_WARM_STEP KERNEL_QUIESCE()
#endif
// The passes of main(): KERNEL_PASSES { KERNEL_PASS_BEGIN(); start marker; kernel(); end marker; }
// KERNEL_WINDOW_END();
#define KERNEL_PASSES for (unsigned kernel_pass = 0; kernel_pass < 2; kernel_pass++)
#define KERNEL_PASS_BEGIN() \
    volatile uint32_t *const kw_start = kernel_passes[kernel_pass].start; \
    volatile uint32_t *const kw_end = kernel_passes[kernel_pass].end; \
    KERNEL_SET_FIELDS(KW_LOCAL) \
    KW_QUIET_STEPS
#define KERNEL_START kw_start
#define KERNEL_END kw_end
#else
#define KERNEL_PARAMS
#define KERNEL_ARGS
#define KERNEL_FORWARD
#define KERNEL_ONLY_PARAMS void
#define KERNEL_ONLY_ARGS
#define KERNEL_FIELD(name) name
#define KERNEL_PASS_TABLE(slots) struct kernel_pass_table_unused
#define KERNEL_PASSES
#if defined(KERNEL_WARM_SET) && defined(BASELINE_RVV)
#define KERNEL_PASS_BEGIN() KERNEL_WARM_DATA()
#elif defined(KERNEL_WARM_SET)
#define KERNEL_PASS_BEGIN() KERNEL_WARM_DATA(); gpu_barrier_hw()
#else
#define KERNEL_PASS_BEGIN()
#endif
#define KERNEL_START measurement_start
#define KERNEL_END measurement_end
#endif

#endif
