# Assumption 1: four-task baseline

The external-memory ASIC preflight and its profile tests have been retired;
external-memory experiments now run through `make sim` with
the root `experiment.json`.
The older baseline below remains a separate built-in-memory reference and is not mixed with
ASIC cycle results.

The baseline runner has also been retired. It used the
`riscv64-linux-gnu-` toolchain and the local OSS CAD Suite Verilator, and invoked
no commercial EDA.

The runner built explicitly configured simulators, generated independent reference
data, compiled two images per workload, and ran RVV C1, Carillon T4, and GPU W1.
Carillon and GPU used the **same scalar ELF and memory images**. RVV used C vector
intrinsics; the scalar version used a C inline-assembly `fmadd.s` wrapper. The runner
saved disassembly to confirm the expected FMA family and loop structure.

| Case | Definition | Output checks | Useful kernel FMAs |
|---|---|---:|---:|
| fma256 | `output[i] = a[i] * b[i] + c[i]` | 256 | 256 |
| gemm16 | Row-major 16 × 16 GEMM | 256 | 4,096 |
| gemm32 | Row-major 32 × 32 GEMM | 1,024 | 32,768 |

Task `t` owns indices/columns congruent to `t mod 4`. RVV maps these four streams
to `e32,m1,vl=4`; scalar threads stride by four. GEMM uses one accumulator per
stream, increasing-k accumulation, no row blocking, and no shared-memory tiling.
There is no data-dependent branch inside the kernel. Startup, verification, and
thread completion contain control flow and are included in the measured cycles.

Input integers are scaled by 1/4. Python computes references using integer
products/sums before scaling, so these small dyadic results and all intermediates
are exactly representable in FP32. Each output is checked bit-for-bit on the
simulated processor; no integer truncation or tolerance is used. Output storage
starts with a sentinel, not the expected result. Every run also corrupts one bit
of the final reference in a separate image and must fail at that exact index.

The FMA totals above follow audited loop bounds; they are not hardware event
counters. Native instructions include startup, verification, completion polling,
and parked worker loops. GPU counts thread retirements, not only warp groups.
Memory transaction counters cover the same whole-job interval. These counts must
not be interpreted as kernel-only IPC or isolated front-end cost.

Artifacts included source and binary hashes, explicit simulator parameters, image
hashes, compiler versions, build logs, ELF/map/disassembly files, positive and
negative simulation logs, `manifest.json`, and `summary.md`.

Note: this test aligns the three architectures on the same four resident data streams with four
fixed physical execution lanes, and compares element-wise FMA and a single-accumulator GEMM at
global-memory latency 1. These are functional and whole-job cycle results; they do not show that
the area-efficiency claim of Assumption 1 has been validated.

## Two-pass images: the warm-up pass

With `warmup="dummy"` the image builders (`tools/lib/kernel_images.py`, `workloads/compiler/fp64_build.py`)
produce a two-pass image; `kernel_warmup.h` holds the mechanism and its contract.
`main()` runs one loop of two passes over a volatile pass table: pass 0 calls `kernel()` on the dummy
data set with scratch markers, pass 1 on the real data set with `measurement_start` and
`measurement_end`. The kernel's arrays are parameters that carry the names of the global arrays, so
each kernel body is one text for both conventions; trip counts, strides and tile sizes stay
compile-time constants (the dummy problem has the shape of the real one), and the one-pass image
(`warmup="none"`, the builders' default) is byte for byte the earlier image. The builders check
that `kernel()` exists once and has one call site, that every array of `data.h` but the oracle is a
field of the pass table, and that the dummy data set, the scratch markers and the pass table are
whole blocks after the real data. A two-pass image is linked against the
data order of its one-pass twin, so the real data set has the same layout under both conventions
(every initialized object at the same address, the uninitialized data moved together by whole
blocks); the builder fails otherwise.

Dummy storage: one region of the size of the largest array of the kernel, which every array aliases
(the warm-up results are never checked), plus copies of the tables that steer addresses or control
flow: the gather offsets, the random forest's feature offsets, and the partition, CSR and chain tables
of the desynchronized kernels (generator copies). Node indices, k-means labels and partial-sum slots
come from comparisons and stay in range whatever the values are. The FP64 kernels use copies of their
own (small) arrays.

## RVV GEMM with the A values two steps ahead: `gemm{n}pk7`

`gemm{32,64,128}pk7` (RVV only, `scaling.c` `GEMM_PEAK` 7, `rvv_gemm_pk7.h`) is the hand-scheduled block
kernel `gemm{n}pk5` with one change: step q loads the A values of step q+2 instead of step q+1, into the
scalar set that step q-1 read (the same three sets, fifteen FP registers; B stays triple-buffered, two
steps ahead). Data, oracle, markers, result check and warm-up convention are those of `gemm{n}pk5`.
It exists for organization A (no on-chip data store) at a long memory latency. There every scalar load of
an A value is a line of external memory, a `vfmacc.vf` stays in decode until its scalar arrived, and the
scalar loads of the next step follow that `vfmacc.vf`; with the values one step ahead a k step therefore
lasts one memory latency. Both headers come from `gen_rvv_gemm_asm.py` (`Gen(..., ahead=1 or 2)`), and
`test_rvv_gemm_ahead.py` runs every generated block symbolically (each accumulator receives
a[r][k] * b[k] for k = 0..n-1 in order; every A value is loaded the stated number of steps before its use).
The experiments `rvvA_p{4,8}_gemm` run both kernels on organization A at latency 50, with a load lookahead of
16 and a scalar load queue of 12: the kernel keeps about twelve lines in flight, and the lookahead bounds the
requests in flight.

## Cache-blocked kernels

`cache_blocked_kernels.c` (MIMD cluster and GPU core) and `cache_blocked_kernels_rvv.c` (RVV core) are the
control of the scratchpad kernels (`tcdm_kernels.c`, `tcdm_kernels_rvv.c`) on the cache organization:
`gemm{32,64,128}cb` and `axpy{1024,4096,16384}cb` take the blocking, the loop order and the inner loops
of the `*tc` kernel of the same core, N and thread count (the tiles of the default 64 KiB scratchpad,
shared mapping, from the same tile rule: `kernel_images.tcdm_tile_params`, `rvv_tcdm_tile_params`), but
work in place: the threads read A and B and accumulate C directly in their arrays through the data cache,
with no copies, no DMA and no padding (the SPMD threads keep the barrier after the compute of every step).
The inner loops are the scratchpad kernels' own code: the pipelined 4 x 4 block of `mimd_gemm_block.h`
with the strides of the arrays, the pk5 tile kernels of `gen_rvv_gemm_asm.py tile_header` generated with
the strides of the arrays (`rvv_gemm_cb.h` in the image), the chunk loop of `rvv_axpy_chunk.h`. A GEMM
whose k is split into chunks reloads the partial sums from the output array (the write-through data cache
allocates no line on a store). Data, oracle, markers, result check and warm-up convention are those of
`scaling.c`; alpha is read inside the window, so no line of the real data set is in the data cache when
the window opens. The runner accepts these kernels only with the data cache (MIMD `DSIDE` 1 or 2); the experiments
`cache_blocked_{mimd_t1,mimd_t4,rvv_p4,rvv_p8,gpu_p4,gpu_p8}` run them. With `simulation.warm_dcache` the in-place
controls are the cache's counterpart of the scratchpad's resident mode: the image loads the real data set (a, b,
the output and alpha) and the stack of `kernel()` into the data cache before the start marker, the runner accepts
them where that fits the data cache, and their window must fetch no line (no load miss and no fill).
The image builder compiles the GEMMs with the pk6 C loop (`gemm{n}pk6` of `scaling.c` on the GPU and the MIMD cluster,
the GPU's `gemm{n}cbk` and `gemm{n}cbpk6`) with `GEMM_FZERO`: the first k step of a block adds its products to a
register holding +0.0 instead of zeroed accumulators (`PK6T_FZERO` of `gemm_pk6_block.h`, the peeled first step in
`scaling.c`), the same FMAs with bit-identical results (the counterpart of the RVV kernels' `vfmul.vf` first k step).
Carillon shares `scaling.c` and keeps the zeroed accumulators, as does the assembly block of `mimd_gemm_block.h`
(`gemm{n}cb`, the MIMD's `gemm{n}cbk`), which uses all 32 FP registers.

## Packed cache-side GEMM controls

`gemm{32,64,128}cbk` (`cache_packed_kernels.c` for the MIMD cluster and the GPU core, `cache_packed_kernels_rvv.c`
for the RVV core) separate the software technique of the scratchpad GEMM from the organization: they are the
`gemm{n}tc` kernel of the same core, N and thread count with its tiles as packed buffers in external memory,
reached through the data cache and filled by the cores themselves instead of the DMA. Same tile rule, blocking,
loop order and tile layout (A rows padded by one word on the SPMD cores, the B block of the column group, the C
tile), one buffer set (an in-order core cannot overlap its own copy with its compute, so the reference point is
`gemm{n}tc` in mode `serial`), and the same inner loop: the assembly block of `mimd_gemm_block.h` (MIMD), the
pk6 C loop of `gemm{n}tcpk6` (GPU, `gemm_pk6_block.h`), the pk5 tile kernels generated for the tile strides
(RVV, `rvv_gemm_tc.h`). Per step the threads copy the step's A block, and the B block when it changes, with
plain loads and stores (SPMD: word e of a block by thread e mod N, four words per trip; RVV: unit-stride vector
loads and stores at LMUL 4), a barrier, the compute, a barrier, and after the last k chunk of a block the copy
of the C tile to the output array; the copies are inside the measured window. The packed buffers are a
workspace of the kernel, like the scratchpad: the same storage in both passes of a two-pass image, so the
warm-up pass leaves dummy values in them and no real data. `gemm{n}cbpk6` (GPU only) is the in-place control
`gemm{n}cb` with the pk6 loop, `gemm{n}cbx11` and `gemm{n}cbx21` (GPU only) the same control with the SIMT loop of
`gemm{n}tcsg` (`gen_gpu_gemm_asm.py` for rows of n words: one 4-step group per loop iteration; 1: the loads after
the first eight FMAs of a step, 2: after every second FMA). Data, oracle, markers, result check and warm-up convention are those of the
other kernels; the runner accepts them on the cache organization only, like `*cb`. The experiments
`cache_packed_{mimd_t1,mimd_t4,rvv_p4,rvv_p8,gpu_p4_n16,gpu_p4,gpu_p8}` run them (the GPU at N = 4P, the
thread count of its scratchpad point, and at its cache-side fair point N32 at P4).

## Irregular kernels on the three organizations

The gather (`out[i] = c[i] + a[off[i] / 4] * b[i]`, the data and oracle of `gather{n}`) and the CSR SpMV
(`y = A x`, the data set and oracle of `dsspmv{n}`: rows of 1..15 nonzeros, mean 8) run on organization A
(the LSU without a data cache), A2 (the 64 KiB data cache) and B (the TCDM and the DMA) with the same inner
loops. `spmd_irregular_loops.h` (`GATHER_LOOP`, `CSR_ROWS`: one indexed word access per element or nonzero)
is the loop of `scaling.c` GATHER and `desync_kernels.c` DSSPMV on the arrays in place and of
`tcdm_irregular_kernels.c` on the scratchpad chunks; `rvv_gather_strips.h` (vluxei32 with the byte offsets)
that of the RVV gather in both; `rvv_csr_rows.h` that of the RVV SpMV `spmv{n}` (`irregular_kernels_rvv.c`)
and of `spmv{n}tc`. The RVV SpMV has two mappings, candidates of the same cell (the fastest is the cell's
kernel). Row-wise (`spmv{n}`, `spmv{n}tc`): one strip per row (vl = its nonzeros) with unit-stride loads
of the row's column offsets and values, one vluxei32 of x, one FMA per nonzero (vfmadd.vv with a zero
addend) and vfredusum.vs from +0; the row sums are collected by vslideup and stored as one full register
per VLMAX(e32, m1) rows, so the next row pointer (a scalar load) waits for a vector store once per group.
One row per element (`spmv{n}re`, `spmv{n}tcre`; `CSR_ROW_PER_ELEMENT`), the CSR-scalar mapping of the
SPMD cores' one row per thread: a strip is VLMAX(e32, LMUL) rows, loaded as two unit-stride vectors of row
pointers; step i adds, in every row with more than i nonzeros (vmsgtu.vx mask), its i-th value times the x
it selects (three masked vluxei32: column offset, value, x; a masked vfmacc.vv), up to the strip's longest
row (vredmaxu.vs), so each row adds its nonzeros in ascending order from +0; one vse32 per strip. Both
mappings take the same data, oracle, chunks and DMA transfers.

The scratchpad kernels `gather{1024,4096,16384}tc` and `spmv{512,4096}tc` (MIMD cluster and GPU core: the
SPMD source `tcdm_irregular_kernels.c`, the GPU with `TC_GPU`: a partition is a request source and its
first thread issues the commands, as in `tcdm_kernels.c`; RVV core: `tcdm_irregular_kernels_rvv.c`) stream their operands in
double-buffered chunks, as the AXPY of `tcdm_kernels.c`: gather chunks of off, b and c in and of the output
out; the table a is moved into the TCDM inside the measured window when it fits beside the stream buffers
(1024, 4096 on 64 KiB), otherwise (16384) the indexed loads read it directly from external memory through
the external aperture, the scratchpad without a cache (one external access per element in the window; the
reads in flight are bounded by the core's own load tags or completion slots, the latency and the bandwidth,
`rtl-common/tcdm/README.md`, "External memory").
SpMV: x resident, chunks of rows (ending at row boundaries) of row pointers, column offsets and values in
and y out; the row pointers run one chunk ahead (three buffers) because a chunk's col/val transfer needs its
first and last row pointer. Chunk sizes come from the tile rule `irregular_kernels.tile_params` (at most
1024 elements or about 1024 nonzeros per chunk, halved until the buffers, the resident array and the
stacks of `kernel_images.tcdm_stack_bytes` fit; the col/val buffers hold the largest chunk of the matrix).
The runner checks in every scratchpad window the exact FP32 FMA count, the DMA beats of the kernel's
transfers (`irregular_kernels.dma_transfers`) and the external accesses (the marker stores, plus one per
element for the out-of-capacity gather); on A and A2 the FMA count where the core counts it. The
experiments `irregular_{mimd_t1,mimd_t4,rvv_p4,rvv_p8,gpu_p4,gpu_p8}_{a,a2,b}` run them at backing latency 50
with `memory.data_bytes` 1 MiB (the two-pass images of gather16384 and spmv4096 do not fit 512 KiB); the GPU
at P4 runs N16 (its scratchpad point) and N32 (its cache-side fair point) on every organization.

On the private mapping (organization D: `tcdm.mapping` `per_core` on the MIMD cluster, `per_source` on the GPU
at P8; with `tcdm.dma_broadcast` D with broadcast) the SPMD source runs its per-source variant
(`TC_PER_CORE`, `TC_BCAST`), with double buffering, the same data, oracle, markers and inner loops. A chunk is
split into one part per request source (MIMD core, GPU partition): source c takes the elements
`[c * TC_CHUNK_SRC, (c + 1) * TC_CHUNK_SRC)` of every gather chunk and `TC_ROWS_SRC` consecutive rows of every
SpMV chunk, its threads interleaved inside the part, so every element and row is computed once. A source keeps
its part of every buffer in its own region (the layout of the shared mapping, the stacks of its threads at the
top), and its first thread issues the DMA commands of that part: off, b, c and the output of a gather part;
the row pointers, column offsets, values and y of its rows (the col/val command reads the source's own row
pointers). The sources are not connected: each reaches only its region and, through the DMA and the external
aperture, the main memory. The operand that every thread reads (the gather table a, the SpMV vector x) gets a
copy in every region when it fits beside the region's buffers and stacks: one inbound command per source
(the external traffic of one copy per source), or with broadcast one command of thread 0 whose mask names
every region (the traffic of one copy). Otherwise every thread reads it through the external aperture
(`TC_TABLE 0`, `TC_X 0`: one external access per element or nonzero in the window). A GPU partition cannot
read x that way with an exact access count (its lanes that read the same word in one request share one
access), so on the GPU an x that does not fit a region is rejected with the sizes; the gather's offsets are a
permutation, so its table can be external on both cores. The tile rule works on one region
(`irregular_kernels.spmd_tile_params` with the sources: the shared limits divided by the sources, halved
until the part's buffers, the copy and the stacks of the source's threads fit; the col/val buffers hold the
largest part of the matrix), the image's `tiles.json` and the result record the sources, the region size,
the broadcast and whether the operand is resident (`table_resident`), and the window checks use the
per-source transfers. On the default 64 KiB scratchpad the MIMD regions (8 KiB) hold the table of
gather1024 and the x of spmv512 and read the larger ones through the aperture; the GPU regions at P8
(32 KiB) hold the tables of gather1024 and gather4096 (the latter with chunks of 512 elements) and x of
both SpMV sizes. As in `tcdm_kernels.c`, the GPU's per-partition kernels push the inputs of the next step
before the barrier that publishes a step (`TC_PREFETCH_AT_BARRIER`). The experiments
`irregular_{mimd_t1,mimd_t4,gpu_p8}_{d,dbc}` are the B experiments with the mapping changed.

## The data already in L1: resident scratchpad and warm data cache

`tcdm.kernel_mode resident` (`tcdm_kernels.c`, `tcdm_kernels_rvv.c`, `TC_DMA_MODE` 3; `rtl-common/tcdm/README.md`)
runs the `*tc` kernels with the whole data set moved into the TCDM before the start marker: the steps, tile
parameters, inner loops and compute barriers of `double`, every tile in a buffer of its own, no DMA in the window.
Its counterpart on the cache organization is `simulation.warm_dcache` with the in-place controls `gemm{n}cb`,
`gemm{n}cbpk6` and `axpy{n}cb`: the image loads the real data set and the stack of `kernel()` into the data cache
before the start marker (`kernel_warmup.h`), and the window must fetch no line. The experiments `<entry>_resident`
(MIMD P8 `B_t1`, `B_t4`, `D_t4`, `Dbc_t4`; RVV `rvvB_p4`, `rvvB_p8`; GPU `gpuB_p4` N16, `gpuB_p8` N32, `gpuD_p8`,
`gpuDbc_p8`) list the kernels of gemm32, gemm64, axpy1024 and axpy4096 whose data set fits.

Measured at external latency 50 with the warm-up convention (window cycles):

- With the data in L1 the two organizations compute GEMM in nearly the same time. Scratchpad / warm cache: RVV
  0.99-1.00 at P4 and P8, GPU 1.00 at P4 N16 and P8 N32 with both inner loops, MIMD 0.97-1.00 at one thread per
  core. These GEMMs are bound by their instruction streams, not by the L1: the RVV core reaches 85% of the FMA peak on
  GEMM64 in both. The GPU issues the same number of instructions in both (52070 and 52010 at P8 N32), and about a
  third of its issue slots are empty. Each MIMD core issues one instruction per cycle, and the GEMM has 1.6
  instructions per FMA. At four threads per core the MIMD cache is 6.8% slower on GEMM64 (57149 against 53499
  cycles).
- AXPY on the RVV and GPU cores: within 7% (the RVV cache 4-6% slower, the GPU cache 3% faster at P4 and 1-6% slower
  at P8). The MIMD cluster at four threads per core takes 1.9-2.2 times as long on the cache (axpy4096: 6485 against
  2974 cycles):
  its port layer, one 32 B port, serves the cores' same-cycle accesses only within one line. With four threads per
  core the cores leave their lockstep, so 12382 lane accesses take 6187 port cycles (2.0 per cycle, the port busy 95%
  of the window). The 16 word banks of the TCDM serve any distinct words (503 of 12320 requests refused). At one
  thread per core the cores stay in lockstep (8.0 lanes per port cycle) and the cache is 4-5% slower.
- The DMA cost that double buffering does not hide (double / resident): GEMM 1.04-1.22, AXPY 1.19-2.69 (the largest
  on the MIMD at four threads per core, axpy1024 2390 against 890 cycles).
- Private regions: the MIMD AXPY resident on per-core regions takes 810 against 890 cycles (no refused request
  against 223); broadcast changes only the moves before the window (Dbc resident = D resident). The GPU's
  per-partition regions are within 3% of the shared mapping for AXPY. GEMM64 fits neither the MIMD core region
  (15616 B of 8 KiB) nor the GPU partition region (36992 B of 32 KiB).

## Batch-1 kernels

`batch1_kernels.c` holds seven further FP32 kernels from the CF'26 kernel table, selected by
`WORKLOAD` 10-16 as in `scaling.c`: GEMV (y = A x) and GEMVT (y = A^T x) with A row-major,
forward substitution for a lower-triangular system (the LU-solve kernel), random-forest inference
(16 complete trees of depth 6, 16 features), one k-means iteration (K = 8, D = 4, assignment and
update), GELU in sigmoid form (x / (1 + EXP(-1.702 x)) with the project's EXP instruction) and
layer normalization. Case names give the size: `gemv64`/`gemv256`, `gemvt64`/`gemvt256`,
`trsv64`/`trsv256`, `rforest256`/`rforest4096` (samples), `kmeans1024`/`kmeans16384` (points),
`gelu1024`/`gelu16384`, `layernorm32x256`/`layernorm256x256`. The large cases and
`layernorm32x256` need `memory.data_bytes` of 512 KiB (`layernorm256x256`: 1 MiB); with 64 GPU
threads `kmeans1024` also needs 512 KiB, because its per-thread partial sums and the thread stacks
do not fit the 64 KiB layout.

Each core has one implementation per kernel with the same algorithm: RVV uses vector intrinsics
(and inline assembly for the custom EXP); GPU and Carillon run plain SPMD C (one thread per
hardware thread, thread-strided loops) in which threads exchange data only through the hardware
sum-reduction collective. Variants, each aimed at the bottleneck of its base case: `gemv{n}s`
(RVV only: one matrix row per vector element with strided column loads instead of one reduction
per row) and `kmeans{n}b` (GPU/Carillon: a branch-free first-minimum update instead of the
divergent `if`).

The inputs are fixed-seed small dyadic values for which every sum, product and comparison is exact
in FP32 in any order, so every oracle (`tools/lib/kernel_images.batch1_reference`) is bit exact.
The only rounded steps are single IEEE divisions, square roots and multiplications, and GELU's EXP,
which the reference models bit for bit (`exp_approx_bits`, a port of the faithful FP32Exp in
`third_party/hard-arith/fp32_exp/fp32_exp.sv` behind `rtl-common/fp/CommonFpExpApprox.sv`); every
GELU output must in addition lie within 2e-6 (relative) + 1e-7 of the exact GELU. As for the other kernels, hart 0 checks every output word on
the core, the host checks the output memory again, and a negative control with one corrupted
expected word must fail at that word.

## Desynchronized kernels

`desync_kernels.c` holds four SPMD kernels (`WORKLOAD` 20-23) in which the threads' memory accesses
are not in lockstep, for the D-side organization experiments: the stitching of same-cycle accesses
onto a wide port (the shared LSU, the port layer) finds little to stitch when the cores are on
different lines or out of phase. SPMD cores only (GPU, Carillon, MIMD); there is no RVV version, and
the experiment flow rejects them for `rvv`. Cases: `dsaxpy1024`/`dsaxpy16384` (AXPY over contiguous
unequal blocks; `dsaxpy{n}e`: equal blocks, the layout effect alone), `dsgather1024`/`dsgather16384`
(the gather of `scaling.c` over the same blocks), `dsspmv512`/`dsspmv4096` (CSR y = A x, rows thread
strided, 1..15 nonzeros per row with mean 8, column indices as byte offsets) and
`dschase1024`/`dschase16384` (pointer chasing: a fixed random permutation of the nodes cut into one
chain of unequal length per thread; each step's loads depend on the previous step). The large cases
need `memory.data_bytes` of 512 KiB. Blocks and chains follow `kernel_images.desync_partition`: thread
t of N gets a share proportional to N + t (the last block is 2 - 1/N times the first), so threads
also finish at different times; `dsaxpy{n}`/`dsgather{n}` use the data and references of
`axpy{n}`/`gather{n}`, so each pair compares a blocked, imbalanced partition with the thread-strided
one. Every input is a small dyadic value (sums and products exact in FP32 in any order), so the
oracles (`kernel_images.desync_reference`) are bit exact and independent of the partition
(`dschase` has one output per thread). `test_desync_kernels.py` checks the data rules and the work
model and compiles the kernel source for the host (`gpu_fma` as `fmaf`), which must reproduce every
reference word; the images get the usual negative control (one corrupted expected word).
