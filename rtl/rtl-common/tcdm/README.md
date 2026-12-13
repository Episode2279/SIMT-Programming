# Scratchpad and DMA organization

`Mimd_cluster.DSIDE=3` selects a shared word-interleaved scratchpad, a queued
two-dimensional DMA engine, and an external memory model. Each core retains
one 32-bit request port. The default scratchpad has 64 KiB in 2P banks; DMA
and core accesses compete at those banks. The external beat defaults to 4P
bytes, with 50-cycle read latency; the external memory has no request cap (the
DMA keeps up to eight burst reads in flight, the cores' direct reads are bounded
by their own hardware: [External memory](#external-memory)). Other D-side
organizations keep their existing interfaces and default behavior.

The RTL has two layers. `Common_tcdmFabric` (`CommonTcdmFabric.sv`) is independent of the request
sources: NRQ 32-bit word requesters, the aperture decode (scratchpad, DMA registers, external
memory), `Common_tcdm`, `Common_tcdmDma`, the external read and write arbitration and
`Common_l2Model`. Every `REG_STRIDE` consecutive requesters form one source: it has one DMA
register port (one staging copy) and its external stores wait for its own external loads.
`RQ_PER_REGION` maps requesters to private regions (requester i belongs to region
i / RQ_PER_REGION). Loads answer on a one-cycle channel per requester (scratchpad or register read
of the previous cycle) and a tagged external channel (one word per cycle); both return the
requester's opaque tag. `idle` includes DMA work; `core_idle` covers only the requesters' external
loads, so a barrier that waits for it does not wait for a prefetch. `Common_tcdmL1` is the MIMD
source layer on top: one requester per core port (`REG_STRIDE = 1`, `RQ_PER_REGION = 1`) and the
per-core completion buffer below. The wide sources (RVV, GPU) reach the same fabric through
`Common_dsideWideL1` with `BACKEND = 1` (`rtl-common/dside/README.md`): one requester per lane,
`REG_STRIDE = RQ_PER_REGION = LANES`, so the DMA has one staging copy per source and private regions
(`PER_SOURCE`) are per source.
The configurable external beat supports powers of two from 4 through 64 bytes;
the cluster simulation harness limits its write-strobe field to 64 bits.

`Rvv_core.DSIDE=3` (`core_overrides.rvv.DSIDE = 3`, the same `tcdm` block and address map) puts the
RVV core on the same organization: `Common_globalLsu` with `DSIDE = 3` passes its request group, one
source of P lanes behind the LSU's request FIFO, to `Common_dsideWideL1` with `BACKEND = 1` (P word
requesters, one DMA register port, `DCACHE_LSU_SLOTS` completion slots (`memory.completion_slots`,
default 16), in-order responses). The scalar core
programs the DMA with the MMIO interface of `mimd_dma.h`; it is the only thread, so there is no
barrier. The core's address checks accept the TCDM and the register window next to its external
memory: scalar word accesses may reach the registers, vector accesses and byte, halfword or FLD/FSD
accesses to them fault, as does any address outside the three apertures. A WAIT read holds the
in-order source, so the kernels poll `DONE`; a scalar memory access leaves the core only after every
older vector store, so an outbound command reads the stored tile, and a vector load of an inbound
tile follows the poll that saw it by control dependence. The window of the RVV kernels
(`tests/assumption1/tcdm_kernels_rvv.c`) has no other external access than the end marker's store.
FENCE waits for the core's outstanding LSU requests, which never include the DMA; the host-port store
waits for the DMA too. Through the LSU the core reports the fabric's counter set `tcdm` and adds
`dma_overlap` (its FP32 FMA-family element operations and admitted instructions against the DMA's
busy flag), the two sets of the cluster ([`rtl-common/measure`](../measure/README.md)). The RVV `*tc` kernels use the pk5 GEMM blocks and the `axpy{n}a` AXPY on the same tile
rule as the cluster (largest k chunk whose double-buffered tiles fit below the one stack): GEMM tiles
are 10 rows by one LMUL-4 register group of columns, unpadded (the first k chunk starts every output
element with a multiply, the others are FMAs); AXPY chunks are the cluster's chunks of one thread.
With double buffering and the full k chunk the GEMM is one scheduled assembly kernel
(`tests/assumption1/gen_rvv_gemm_asm.py` `sched_header`, `TC_RVV_SCHED`): the same tiles, DMA commands
and k order, with the step's scalar work where it costs the FMAs least. A scalar store waits in decode
until the vector backend has drained (and for pending scalar loads), so the DMA register stores of a
step go in one group at the end of its first block, and a block loads the next block's first A values
and B rows in its last k steps while the next block stores the previous accumulators among its first
multiplies; the 8-row last row tile of GEMM128 runs as two 4-row blocks (a 3-row block updates each
accumulator faster than the FMA chain allows).

`Gpu_partitionedCore.DSIDE=3` (`core_overrides.gpu.DSIDE = 3`, organization B: the same `tcdm` block,
address map and shared mapping) puts the GPU core on the same organization: its P/4 partitions are the
sources of `Common_dsideWideL1` with `BACKEND = 1` (four word requesters each, P in all; one DMA
register port, i.e. one staging copy of the registers, per partition; ceil(`DCACHE_LSU_SLOTS` / (P/4))
completion slots per partition, `memory.completion_slots`, default 16 per core; responses in request
order per partition). Same-word lanes of one request merge (a load reaches all of them, a store carries all their bytes, the higher lane wins on overlap); lanes of
different partitions never merge. The memory admission unit of a partition accepts the TCDM and the
register window next to the external memory: register accesses must be 32-bit words (byte, halfword
and FLD/FSD accesses to them fault, as does any address outside the three apertures) and the only lane
of their request (simulation assertion). A partition's memory is idle for its barriers, collectives,
FENCE and halt when its own source has no current request and no completion slot in use (an external
load keeps its request's slot until it returns, `Common_dsideWideL1` `src_count`); the DMA is not part
of it, so a barrier does not wait for a prefetch. The first thread of a partition (slice 0, lane 0:
thread 4p) programs its staging registers with the MMIO interface of `mimd_dma.h` and polls `DONE` for
its own commands before the barrier that publishes a tile (a `WAIT` read would hold the partition's
in-order request stream). The GPU `*tc` kernels are the cluster's (`tests/assumption1/tcdm_kernels.c`,
`TC_GPU`) on the cluster's tile rule with N threads; on both cores their window has no other external
access than the threads' marker stores (alpha is read before the start marker and a barrier lets every
thread's read complete before the first start marker; the window end of `kernel_warmup.h` keeps the done
flags out of it; with the warm-up convention the measured pass is the second pass of `kernel_warmup.h`).
`gemm{n}tcpk6` replaces the pipelined assembly GEMM loop by the pk6 C loop of the GPU fair point on
the same tiles; it is the GPU's scratchpad GEMM, and `gemm{n}tc` (the cluster's loop) stays as the
control. Measured both ways (warm-up convention, latency 50, P4 N16 and P8 N32, P8 N16 for
gemm32, modes double/serial/single), the pk6 loop has the shorter kernel span by 2% or more at 5 of
the 18 points, among them every P8 double-buffered point (gemm64 -5.7%, gemm128 -3.4%, gemm32 at N16
-36%); the assembly loop is ahead by 2% or more at one point (P8 N32 gemm64 single, +2.1% for pk6),
and the other 12 points are within 2%. The partitions export their FP32 FMA-family lane operations
and admitted instructions for the core's `dma_overlap` counters, after the fabric's `tcdm` set.
With double buffering on the shared mapping (organization B, `TC_ONE_BARRIER_GPU`) the GPU GEMM steps have one
barrier each instead of two, with the same DMA commands, issuing threads and waits: after the barrier that ends step
s - 1, the C tile of the block that step s - 1 completed and the A and B tiles of step s + 1 are pushed (in the queue
order of the two-barrier schedule), and after the compute the issuing threads wait for their inputs and, before a
block's last barrier, for the C tile pushed at its start. Because the min-PC scheduler would make a warp run its
compute twice behind an issuer block laid out after the compute, and address arithmetic outside the issuing thread's
branch costs every warp two execute slots per instruction, a push before the compute is one assembly block
(`TC_TPUSH`) that the other threads skip with one forward branch; in it the issuing thread loads the command from a
descriptor table that the threads build in the TCDM after the tiles before the first barrier, and makes the MMIO
accesses of `mimd_dma_2d`. In `gemm{n}tcpk6` the first k step of a block adds its products to a register holding
+0.0 (`PK6T_FZERO` of `tests/assumption1/gemm_pk6_block.h`): the same FMAs and bit-identical results without writing
the zero into the sixteen accumulators. The assembly loop of `gemm{n}tc` keeps its zeroed accumulators: it uses all 32
FP registers, and the variant that holds the zero in the accumulator written last (c33) is slower at two warps per
partition.
`gemm{n}tcsg` is the GPU's scratchpad GEMM with a software-pipelined SIMT loop in place of the pk6 C loop (organization
B, double buffering; `tests/assumption1/gen_gpu_gemm_asm.py` writes the loop into the image as `gpu_gemm_tc.h` for the
tile's strides, `tcdm_kernels.c` `TC_GEMM_SG`). Each k step reads one of two operand register sets and loads the
next step's eight operands into the other one, one load after every second FMA, so a warp's loads leave through the
memory admission unit while it and the other warps keep presenting FMAs, and no loaded register was read less than
five FMAs earlier (no wait for an older pipelined reader); k runs as four 4-step groups per loop iteration (one
`addi`/`add`/`bne` per 256 FMAs); the last step stores c_ij six FMAs after its FMA, ten of the sixteen stores among
FMAs; the zero of a block's first k step is the accumulator written last in that step. The tile is that of every
shared-mapping GEMM of the SPMD cores (`kernel_images.shared_gemm_tile`, also the MIMD's and the cache-side controls'):
the shape with the largest k chunk among the plain tile and its taller shapes of the same threads (GEMM128: 16 x 32
with a full-k chunk at N32, 32 x 32 with chunks of 64 at N64, unchanged at N16), so there are fewer, longer steps, each
B tile crosses the external memory fewer times, and the per-step code, the barrier and the k loop's start and end are
spread over more FMAs. The step's tile pointers are toggled between the two buffers with an XOR (`TC_SG_LEAN`): every
warp executes the step code, two execute slots per integer instruction. The FMAs, their order per accumulator, the
data and the oracle are those of `gemm{n}tcpk6`, so the results are bit-identical. The ablation cases
`gemm{n}tcx{L}{U}{T}[2]` take these choices one by one: L 0 the pk6 C loop, 1 the SIMT loop with the loads after the
first eight FMAs of a step, 2 after every second FMA; U the 4-step groups per loop iteration (1, 2, 4; where the B
offsets of an iteration do not fit an immediate the build is rejected); T 1 the tile of the rule, 0 its plain tile
without the taller shapes; a trailing 2 the XOR pointers. `gemm{n}tcsg` is `gemm{n}tcx2412`, with two or one groups per loop
iteration where the B offsets of four do not fit (GEMM64 at N32).

`tcdm.mapping` selects how the capacity is organized. `word_interleaved` (default) is the
cluster-shared scratchpad above. `per_core` gives each of the P cores a private local memory of
`capacity_bytes / P` bytes in its own `banks / P` banks (core i owns the contiguous region starting
at `base + i * capacity_bytes / P`, word-interleaved inside the region). A core may only access its
own region (a simulation assertion stops the run otherwise); the DMA reaches every region, so the
DMA, queue and external memory are the same as for the shared scratchpad. Cores never meet at a
bank; only the DMA and the owning core share a region's banks. Nothing is broadcast: data that
several cores need is moved once per core, and the DMA beat counter shows that traffic. The `*tc`
kernels have a per-core variant (`TC_PER_CORE`): each core holds the tiles of its own threads and
its first hart issues the DMA commands of its own tiles; stacks are at the top of each core's
region. The tile dimensions follow from the region size, so the k chunk can be smaller than in the
shared scratchpad of the same total capacity.

`tcdm.dma_broadcast` (with `per_core`; `Mimd_cluster.TCDM_BROADCAST=1`) adds DMA broadcast: a core
writes a region mask (bit r = region r) to the `BCAST` register (offset `0x2c`) before pushing an
inbound command, and the DMA writes every beat at the destination's offset inside its region in each
region of the mask. The mask applies to that one command (the push clears it). A broadcast lane is
offered to its bank in every remaining region in the same cycle; regions whose bank is busy with the
owning core refuse it and are retried in later cycles, granted regions are not written again, and
the beat leaves the DMA buffer when every lane is written in every region. A masked command must be
inbound with its whole destination span inside one region; otherwise it is illegal. The external
traffic of a broadcast command is that of one copy. Added state: a mask of P bits per core staging
copy, per queue entry and for the running command, and P completion bits per DMA lane (instead of
one); the interconnect carries the lane's mask to the banks and returns one grant per region. With
`TC_BCAST`, the per-core GEMM sends the four A rows of a block row to that row's cores in one command
and a core position's B columns to that position in every block row, so each tile crosses the
external memory once per cluster, as in the shared scratchpad. Tile sizes and region layout are those
of `per_core`, except where k chunks would re-fetch B for every row block and a full-k chunk fits with
one B buffer (`TC_B_SINGLE`, at P8 only GEMM128 with one thread per core): there the B columns stay
resident over a column group and are reloaded after the compute of the group's last step.
The organization C inner loops (`*tc{s,f,sf}`, SSR and FREP) run on both per-core variants with the
same tiles and DMA commands; their streams address only the core's own region.

`per_source` is the general name of the private mapping: one region per request source
(`tcdm_config.tcdm_sources`), `per_core` its MIMD name. The GPU at P >= 8 takes it as organization D
(`Gpu_partitionedCore.TCDM_MAPPING=1`, with `tcdm.dma_broadcast` also `TCDM_BROADCAST=1`; the
`Common_dsideWideL1` parameters `PER_SOURCE` and `DMA_BROADCAST`): P/4 regions of `capacity_bytes / (P/4)`
bytes in `banks / (P/4)` banks, partition p in region p (its four word requesters, `RQ_PER_REGION = 4`;
the region assertion judges the requester by its source). At P4 the GPU has one partition, so the private
mapping is rejected there (its one region is organization B). The DMA, its staging copies (one per
partition) and its broadcast are those of the MIMD cluster: the mask bit r is partition r's region. The
`*tc` kernels on it (`TC_GPU` with `TC_PER_CORE`) use the per-core layout with the partition as the core:
thread `tid` is local thread `tid % 4 + 4 * (tid / P)` of partition `(tid / 4) % (P/4)` (the start code
places the stacks at the top of that region), and local thread 0 (`tid = 4p`) issues the partition's
commands and polls `DONE` as in organization B. A partition's GEMM block is the shared tile of its own
threads (two block rows of T/2 quads, `TC_SBR = 2`, with the pk6 column mapping inside the block, so the
four lanes of a slice read neighbouring words), and the partitions take neighbouring row blocks of the
tile: the A rows of a partition are its own, the B columns are those of every partition, and with
broadcast partition 0 writes them into every region with one command (`TC_B_SINGLE` where a full-k chunk
fits with one B buffer only). AXPY gives each partition its part of every chunk. With double buffering the
per-partition kernels push the next step's inputs at the end of the previous step, after its waits and before the
barrier that publishes the tiles (`TC_PREFETCH_AT_BARRIER`), not after that barrier: the GPU's min-PC scheduler
merges a diverged warp where the group behind reaches the others' PC, and the compiler lays the per-partition
issuer block out of line behind the compute loop, so after the barrier the issuing thread's warp mates would run
the whole compute first and the issuing thread alone afterwards (P8 N32 gemm64tc: 48,346 of 77,934
issued instructions partial, against 1,704 of 53,824 in organization B); before the barrier, the barrier is the join.
Measured at P8 N32 (latency 50, warm-up convention, experiments `gpuB_p8_*`, `gpuD_p8_*`, `gpuDbc_p8_*`):
the partition tile (16 rows x 32 columns) moves A once per 32-column group, twice the A traffic of the shared
8 x 64 tile, but its B tile is half as wide, so with broadcast GEMM128 keeps a full-k B resident (`TC_B_SINGLE`):
12,288 DMA beats against 38,912 (B) and 43,008 (D without broadcast), and with double buffering a kernel span
8.0% (pipelined loop) and 4.1% (pk6 loop) below organization B. Without broadcast D is 1.8% (pipelined) and 1.7%
(pk6) above B at GEMM128, and at GEMM64 4.4% below (pipelined) and 1.6% above (pk6) with 2,560 beats against 1,536.
AXPY has no shared data (D and D + broadcast take the same time): 4.0 to 13.3% below B in double buffering, its
partitions never meeting at a bank (TCDM requests refused, AXPY16384: 4,281 against 8,614). Every run has the exact FMA count, the analytic DMA beats and only the
2N - 1 marker stores outside the TCDM in its window.

Organization C on the GPU (`ssr.gpu` with `core_overrides.gpu.DSIDE = 3`, `core_overrides.gpu.FREP = 1`
for SSR + FREP; every mapping, with or without `dma_broadcast`): the GPU's stream registers and FREP loop
(`docs/ssr_frep.md` section 5) on this organization. The stream element commands of a partition leave through its
memory admission unit into its own source of the wide front end, which answers in request order (only the oldest
completion slot is exposed, so a one-cycle TCDM response waits behind an older external one): the order in which
the SSR engine matches its responses. The kernels `gemm{n}tcs`, `gemm{n}tcsf`, `axpy{n}tcs` and `axpy{n}tcsf` are
the cluster's organization C inner loops on the GPU's tiles, DMA commands and barriers (`TC_GPU` with `TC_ORG_C`
1 and 3; the streams address only the thread's tiles, with a private mapping its partition's region); the
FREP-only `*tcf` loops use `frep.o` with rd = 1, which the GPU does not have, and are rejected. Directed checks:
`tools/checks/gpu/run_gpu_tcdm_checks.py --ssr`. Measured at backing latency 50: `docs/ssr_frep.md` section 5.8.

`tcdm.dma_concurrency` (`Mimd_cluster.DMA_CONC`; RTL default 1, experiment default 4 with an 8-entry
queue) is the number of DMA commands the engine keeps in flight. With 1 the engine drains between commands: a command starts after the
previous one has completed, so every command pays the external latency once. With M > 1 the next
command starts as soon as the previous one has issued its last external read (inbound) or its last
scratchpad read (outbound), provided it has the same direction as every command in flight; up to M
commands then overlap their external latencies, under the same external bandwidth and the same DMA
budget of burst reads in flight ([External memory](#external-memory)). A command of the other direction waits until every command in flight has completed.
Same-direction commands still write their destinations in command order (the inbound beat buffer
and the outbound write ring are in order), and commands complete in start order (illegal ones
included), so `DONE` keeps its meaning and software waits exactly as before. Added state: M command
trackers (direction, illegal, last-request-issued and an outstanding-beat count) and a tracker index
on every external request descriptor, buffered inbound beat and outbound ring entry (with broadcast,
also the command's region mask on descriptors and buffered beats). The queue still holds only the
commands not yet started. It is an organization-level DMA feature: it applies to the shared and the
per-core scratchpad alike.

The experiment runner accepts a `tcdm` configuration block. Capacity, banks,
apertures, DMA queue/burst/FIFO sizes, the DMA's burst reads in flight
(`dma_outstanding_bursts`) and backing parameters are validated by
`tools/lib/tcdm_config.py`. This organization runs as a MIMD-only experiment
without a data cache. `MIMD-RTL/filelist_tcdm.f` contains its RTL dependencies.

DMA registers occupy 256 bytes at `DMA_BASE` (default `0x11000000`). The source,
destination, row length/count and two strides have **per-core** staging copies;
the command queue is shared. Harts on one core must serialize programming those
registers. `tests/dlpbench/mimd_dma.h` documents the command and completion API.
Transfers must have one side in the scratchpad and one in external memory, with
word-aligned addresses, lengths and unsigned strides. Row length and count must
be positive. For each side, the entire bounding span
`[start, start + (rows - 1) * stride + row_bytes)` must remain in its aperture
without 32-bit address wrap. An external span must fit below `2^DATA_ADDR` and
exclude both the scratchpad and DMA apertures, including any gaps between rows.
Zero strides and overlapping rows are allowed. The DMA checks the whole command
(both spans exactly, without 32-bit wrap) in the cycle after its push and stores
the result with the queue entry; the engine takes only a checked head. A command
therefore starts at the earliest in the second cycle after its push: a command
pushed into an empty queue of an idle engine (or one that the engine reaches in
the cycle after its push) starts, or as an illegal command completes, one cycle
later than the engine could take it; a command that was already checked when the
engine reaches it starts at once. Running transfers, loads and stores are not
affected. Illegal commands complete
without any transfer and set the sticky error flag. Commands start and complete in
queue order (with `dma_concurrency` > 1, same-direction commands overlap; see above).

The `gemm{32,64,128}tc` and `axpy{1024,4096,16384}tc` kernels use the same data and
independent output oracles as their ordinary counterparts. The irregular kernels
`gather{1024,4096,16384}tc` and `spmv{512,4096}tc` (MIMD, RVV, GPU; `tests/assumption1/README.md`) keep
the indexed table (the gather's a, the SpMV's x) resident in the TCDM when it fits and stream the rest;
the gather whose table does not fit reads it through the external aperture, one core external access per
element (bounded by the core's own hardware, not by the memory: [External memory](#external-memory)). On the private mapping (MIMD cluster, GPU at P >= 8; with or without `dma_broadcast`) every
source streams its own part of each chunk into its region with its own DMA commands, and the indexed
table is copied into every region when it fits there (one command per source, or one broadcast command
whose mask names every region) and read through the external aperture otherwise (a region may reach
the external aperture; only the scratchpad of another region is closed to it). Stacks occupy 512
bytes per hart at the top of the scratchpad. Only the first hart of each core
programs DMA registers. `tcdm.kernel_mode` selects software scheduling:

| Mode | Tile buffers | Schedule |
| --- | --- | --- |
| `double` (default) | Two each for A, B and output | Prefetch the next tile while computing |
| `serial` | Same layout as `double` | Complete output DMA, then input DMA, then compute |
| `single` | One each | Same serial phases, half the tile storage |
| `resident` | One per tile of every step (the whole data set) | Data moved in before the window, outputs out after it |

All modes use the tile dimensions chosen for the double-buffer footprint.
Single buffering does not spend the freed capacity on larger tiles. For GEMM,
tile storage in bytes is `buffers * 4 * (RB*(KB+1) + KB*4*CB + RB*4*CB)`;
for AXPY it is `buffers * 12 * CHUNK`. Add `512*P*T` bytes for stacks. This is
allocated storage, not silicon area or a claim of equal-area cache comparison.

`resident` answers a different question than the other modes: with the data already in the L1, which L1
organization computes faster. Before the start marker the issuing threads of the double-buffered kernel
move the whole data set into the TCDM and wait for their commands, and a barrier publishes it (the RVV
core polls `DONE`); the window runs the same steps, tile parameters, inner loops and (SPMD) compute
barriers as `double`, without a DMA command; after the end markers (SPMD: a barrier, so every marker is
stored) the outputs move out, so the result check reads external memory as in the other modes. The
resident layout keeps the tile layout's strides and padding: A panels per k chunk (the source's rows,
`KB+1` words per row on the MIMD and GPU, `KB` on the RVV), B panels per column group (every k row of the
source's columns), C panels per column group; AXPY the source's part of every step of a, b and the
output (every core reads alpha before the start marker). The mode exists where the layout and the stacks fit the TCDM (a
private mapping: every source's region); `kernel_images.tcdm_resident_layout` computes the size, the
kernels check it at compile time, and the runner rejects a case that does not fit with the sizes. Its
window must have zero DMA beats and DMA busy cycles, the exact FMA count and only the `2N - 1` marker
stores outside the TCDM (RVV: one).

With measurement enabled, DSIDE=3 exports two counter sets, sampled over the same marker window:
`tcdm`, counted by `Common_tcdmFabric` (TCDM grants and refusals, loads, stores, DMA beats, DMA busy
cycles, core external accesses, DMA lane refusals), and `dma_overlap`, counted by
`Common_dmaOverlapCounters` from the core's events (FP32 FMA issues, cycles with one, the same two while
the DMA is busy, issued instructions). Names, units and meanings: [`rtl-common/measure`](../measure/README.md).
FMA includes FMADD/FMSUB/FNMSUB/FNMADD with format S. Busy includes waiting for memory or banks.
Same-cycle overlap establishes concurrency; saved cycles must be measured using the serial software
control.

`tools/checks/tcdm/run_tcdm_checks.py` checks randomized RTL/reference traffic,
DMA status, mutations and directed multi-hart programs; its `*pc` parameter sets run the random
traffic on private per-core regions, a mutant that drops the region from the bank mapping must be
caught, and a run in which a source leaves its region must stop at the region assertion; its
`*pcbc` sets add broadcast commands, and broadcast mutants (a dropped target region, a mask that is
not cleared, a lane completed at its first region, a region-crossing command accepted) must be caught;
its `*cc<M>` sets keep up to M commands in flight with overlapping and read-after-write command pairs,
and concurrency mutants (a lost completion, a later command's completion visible before earlier ones,
a command of the other direction started while commands are in flight) must be caught; its `*if`
set issues only external word loads while the DMA runs and must keep more of them in flight than the
DMA's budget while the DMA keeps that budget ([External memory](#external-memory); every set checks that
the DMA never exceeds it), and mutants that size the memory's read queue to the DMA's budget, cap a
core's external loads in the fabric, let the DMA exceed its budget or understate a core's bound must be
caught. The
directed multi-hart program shares scratchpad words between harts, so it runs only on the shared
mapping. The MIMD kernel checker
accepts `--dside 3 --tcdm-kernel-mode double|serial|single|resident`, and with `--tcdm-mapping per_core`
(and `--dma-broadcast`) builds the cluster and the kernels for the private mapping. It validates outputs,
bad-expected negative controls, exact algorithmic FMA counts and overlap bounds;
both serial modes require zero DMA/FMA overlap, the resident mode no DMA activity in the window. Model reuse requires matching
hardware and harness provenance; software mode alone does not change the RTL.

`tools/checks/tcdm/run_tcdm_wide_checks.py` qualifies the wide front end on the fabric
(`tests/rtl/tcdm_wide_tb.sv`, `Common_dsideWideL1` with `BACKEND = 1`): RVV-like (one source of 4 or 8
lanes) and GPU-like (two or four sources of four lanes) sets, with unit-stride, strided (including
power-of-two strides), random indexed and repeated addresses, byte/half/word elements, partial masks,
the three apertures, faults and a concurrent random DMA program, against a byte-addressed reference.
It checks data, in-order responses per source, the high-lane-wins store merge, that every lane is
granted exactly once and that the granted ports carry exactly the distinct words of a source's lanes
(no merge across words or sources), `core_idle` against the outstanding requests also while the DMA
is busy, and the per-source region assertion (`*ps` sets; a run in which a source leaves its region
must stop at it). Mutants of the front end and the fabric (a refused lane counted as granted, merges
across words or sources, the lower lane winning a store merge, a younger response exposed first, a
shifted member mask, `core_idle` missing a store or waiting for the DMA, external responses to the
wrong source, a store expected to answer, a dropped range fault, regions judged per port, register
ports of the wrong source, a one-cycle response with the wrong tag, an external store overtaking an
older load) must be caught. Its `*if` sets (one source of eight lanes, two of four) are the in-flight
check of the external memory with the same four mutants as `run_tcdm_checks.py` (the source's bound
understated as its completion slots without its lanes).

## External bandwidth limit

`Common_l2Model` takes `EXT_BW_BYTES` (0: no limit; `memory.bandwidth_bytes_per_cycle`), the
sustained bandwidth of its read data and, separately, its write data in bytes per cycle, applied by
the shared limiter `Common_bwLimiter` (rule and measurement: `rtl-common/lsu/README.md`). A read beat
(DMA burst beat or a core's direct external word read) is addressed only in a cycle the read limiter
allows. Writes now have a ready: `wreq_ready` is high only in a cycle the write limiter allows, and
the fabric's external write arbiter (`Common_tcdmFabric`) grants a DMA beat or a core's external store
only then; without a limit `wreq_ready` is constant 1 and the arbiter behaves as before. The latency
and the read queue ([External memory](#external-memory)) are unchanged. `Common_tcdmL1` and `Common_dsideWideL1` (`BACKEND = 1`) pass
the parameter through.

## External memory

`Common_l2Model` is the main memory of this organization (a model of memory: synthesis leaves it out):
the read latency `tcdm.backing.refill_latency_cycles` (in a comparison the main memory's, 50 cycles), one
4P-byte beat per access and the bandwidth limits above. It has no request cap. The reads in flight are
bounded by the requesters, as on the other organizations (Direct: the LSU's response depth; D-cache: its
MSHRs):

- The DMA keeps at most `tcdm.dma_outstanding_bursts` (default 8) burst reads in flight: its descriptor
  table (`Common_tcdmDma` `L2_OUTSTANDING`, the fabric's `DMA_OUTSTANDING`, the top parameter
  `DCACHE_MAX_OUTSTANDING`), as pulp_cluster's DMA keeps eight bursts outstanding by default. Eight
  bursts of up to `dma_burst_beats` beats keep the 8 B/cycle limit busy at a 50-cycle latency.
- A core's direct word reads through the external aperture are bounded by the core: a MIMD core by its
  `LOAD_TAGS` load tags (8), an RVV or GPU source by its completion slots times its lanes
  (`Common_dsideWideL1` `SLOTS * LANES`; with `memory.completion_slots` 16: RVV 16P words, GPU 64 words per
  core at P4 and P8). The fabric counts each source's external loads (`SRC_LOADS`; a simulation assertion
  stops a source that exceeds its bound). The latency and the read bandwidth bound them too: every word
  read is one external beat of 4P bytes charged to the read budget, so at 8 B/cycle a P8 core reads at
  most one external word every four cycles (P4: every two).

The model takes one read request per cycle (the fabric's external read arbiter grants one per cycle) and
serves them in arrival order, so a read accepted before a write is performed before it, and a source's
external stores still wait for its own external loads. Its queue holds a request until its last beat is
addressed and is sized to the sum of the bounds (`READ_QUEUE = DMA_OUTSTANDING + sources * SRC_LOADS`); a
request that finds it full stops the simulation, so a mis-sized queue cannot become a hidden cap.

Reason: the model used to accept at most eight read requests, the DMA's bursts and the cores' word reads
together (`tcdm.backing.max_outstanding`, retired; the data cache's backing parameter). That suffices for
the DMA, but it capped the cores' word reads at eight per latency for the whole core (0.64 B/cycle at 50
cycles), whatever the number of cores, lanes or threads, which no other organization does: the gather
whose table does not fit the scratchpad (`gather16384tc`) measured that cap instead of the core.
`tools/checks/tcdm/run_tcdm_wide_checks.py` and `tools/checks/tcdm/run_tcdm_checks.py` check the rule
(their `*if` sets: more core word reads in flight than the DMA's budget while the DMA keeps that budget,
and never more DMA bursts than the budget), and `tools/checks/rvv/run_rvv_load_mlp_checks.py` bounds the
RVV core's independent indexed loads from main memory on this organization.
