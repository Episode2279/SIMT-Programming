# GPU-RTL: Four-Lane Multi-Warp SIMT Research Core

`GPU-RTL` is the GPU SIMT core of the three-core comparison (README): `Gpu_partitionedCore`, one
four-lane partition per four physical lanes, each with resident warps of `WARP_SLICES` four-thread
slices that share the partition's lanes, on the data-memory organizations of the comparison (the shared
LSU, the data cache, the scratchpad with DMA). The sections below describe its mechanisms in the order
they were added; the settings of the comparison are those of `tools/lib/fair_point.py`.

This directory does not use the experimental hybrid RTL. Its FP datapaths reuse
the common, already-tested RVV FMA, EXP, and FP32 DIV/SQRT
blocks listed in [`filelist_pwidth.f`](filelist_pwidth.f).

**Terminology.** A *warp* is the group of threads that shares one fetch context (one
instruction buffer, one PC-group scheduler entry) and executes an instruction together: `4 * WARP_SLICES`
threads. A *slice* is four threads of a warp, the ones that execute in the same cycle on the partition's
four lanes; an instruction of a warp executes in `WARP_SLICES` beats, one slice per beat. A partition holds
`SLICE_COUNT` slices, that is `SLICE_COUNT / WARP_SLICES` warps; with `WARP_SLICES=1` a warp is one slice.
At the fair point, P8 N64 has four warps of 8 threads (2 slices) per partition and P8 N128 four warps of
16 threads (4 slices).

| Term | Parameters | Inside the RTL |
|---|---|---|
| slice (four threads, one beat) | `SLICE_COUNT`, and `SLICES` / `SLICE_W` of the submodules | signals named `warp`, `warp_id`, `warp_w` index slices |
| warp (threads of one fetch context) | `WARP_SLICES` (slices per warp) | `STREAMS`, `STREAM_W`, `stream*`; `WARPS` / `WARP_W` of `Gpu_warpScheduler` and `Gpu_warpIBuffer` |
| beat (the cycle of one slice) | | `BEATS`, `beat*` |
| loads in flight per slice | `LOADS_PER_SLICE` | |
| integer or control instruction at the fetch head before a replay | `HEAD_INT_PRIORITY` | |
| FIFO depth of the FP write-back per lane | `RF_LANE_WB_DEPTH` (`rf.lane_writeback_depth`) | |

Earlier names: `WARP_COUNT` / `WARPS` / `WARP_W` (now `SLICE_*`), `WARP_BEATS` (`WARP_SLICES`),
`LOADS_PER_THREAD` (`LOADS_PER_SLICE`), `RAW_PRIORITY` (`HEAD_INT_PRIORITY`), `RF_WB_DEPTH`
(`RF_LANE_WB_DEPTH`), and "instruction stream" for what is now a warp. Results and configurations recorded
before the rename use the old names. Sections below that describe the earlier profiles with one slice per
warp say "warp" for both.

**Pruning (core restructure step 3).** The only GPU top is
`Gpu_partitionedCore` ([`GpuPartitionedCore.sv`](GpuPartitionedCore.sv)); each
four-lane partition is a `Gpu_partitionCore` ([`GpuCore.sv`](GpuCore.sv),
compiled once from the filelist, no `GPU_PARTITION_CORE` macro or include).
The design is fixed to the instruction-buffer front end (static prediction and
bypass; `FETCH_IBUF_DEPTH`/`FETCH_IBUF_WIDTH` remain), the common banked FP RF,
the cluster LSU (no scratchpad shared memory) and the private pipelined FCVT
backend. The optional partition-local FP64 (`ENABLE_FP64`, see the end of this
file) is kept. Removed (archived outside the repository): the standalone P4 `Gpu_core`
MVP (`GpuLsu`, `GpuMemReqQueue`, coalescers, shared-memory banks,
`GpuFpRegFile`, single-entry `GpuWarpFetch`, `filelist.f`), `COMMON_RF_ENABLE`,
`FETCH_IBUF`, `FETCH_IBUF_PREDICT`/`_BYPASS`, `ENABLE_SHARED_MEM`, `COMPUTE_CREDITS` and the
`DUAL_ISSUE` control (it was kept only as a control and is not a fair mode). The switches
`RF_COLLECT_OVERLAP`, `WARP_SLICES`, `HEAD_INT_PRIORITY`, `LOADS_PER_SLICE` and
`RF_BANK_WRITE_PORTS` remain parameters. Since the restructure step 5 ablation
the fair point sets all of them on (the former wbfull mode):
`RF_COLLECT_OVERLAP=1`, `WARP_SLICES=2`, `RF_BANK_WRITE_PORTS=2`,
`HEAD_INT_PRIORITY=1`, `LOADS_PER_SLICE=4`. Removing any one of them slows GEMM or
AXPY by more than 2% at P4 or P8, so all are part of the fixed design; the
parameters and their defaults (off) are kept only to reproduce the ablation.
The ablation's other two switches, `RF_MEM_DUAL` and `RF_SPLIT_WRITES`, were
removed with the legacy backend (below); the split FP load write
channel is now always present.
`WARP_SLICES=2` requires `RF_COLLECT_OVERLAP=1` (simulation assertion).

`WARP_SLICES=4` (measured, not part of the fair point): four 4-thread slices
form one 16-thread warp; one instruction still leaves the fetch per
partition per cycle and executes in four beats on the four lanes. Plain FP
arithmetic collects its sources for the presented beat and every later beat that
can join (lanes present, FP scoreboards clear, load policy) in one 48-item RF
command; the presentation continues at the first later beat that cannot join.
Other instructions execute beat by beat, and a D instruction runs the engine once
per beat (FP64 works unchanged). It needs `RF_COLLECT_OVERLAP=1` and a slice count
per partition divisible by 4, i.e. N a multiple of 4P. `WARP_SLICES` must be 1, 2
or 4; `tools/workflows/run_experiment.py` rejects other values and these
dependencies at plan time (as it does `HEAD_INT_PRIORITY` without `RF_COLLECT_OVERLAP`
and `LOADS_PER_SLICE` > 1 without NON_BLOCKING). With
`WARP_SLICES=4` each collector slot holds 48 operand words and the fabric has 48
read ingresses per partition; the instruction buffers and the scheduler see half
as many warps as with `WARP_SLICES=2`.

**Fair point** (`tools/lib/fair_point.py`, the one place that lists it; RTL defaults
unchanged): the switches above and `WARP_SLICES` chosen by N: 4 when N >= 16P (at least four
16-thread warps per partition), otherwise 2. The FP register file is part of the fair point
(`fair_point.rf_point`): one bank per lane (`RF_BANKS` = P) with 3 read and 2 write ports, the lane-major
mapping M1 (`RF_BANK_MAPPING=1`), grouped read and write networks with one group per lane
(`RF_NETWORK_GROUPS` = P, so each lane reaches only its own bank) and 4 collector slots
(`RF_COLLECTOR_SLOTS`). Three read ports serve any three-source instruction whatever its register
allocation; banks with one read port need a bank-aware allocation (`gemm{n}tcsgb` on the scratchpad). Also min-PC group scheduling
(`GROUP_POLICY=1`, `MINPC_GUARD=64`; see below). `FP_MOVE_PRIORITY` stays at the RTL default 0 in the
fair point; only organization C sets 1 (see below). With `WARP_SLICES=4` and 6 or more slots the collector's
operand-buffer reset (`values_q`, slots x 48 x 32 bits) exceeds Verilator's default
`--replication-limit` of 8,192 bits (WIDTHCONCAT); the RTL is unchanged, simulation builds use
`-Wno-fatal`, and the directed checks raise the limit for exactly those configurations
(`tools/lib/verilator_limits.py`).

**PC-group scheduling policy (`GROUP_POLICY`; the RTL default keeps 0 for
reproduction, the fair point uses 1 with `MINPC_GUARD=64`).** Every thread has its own PC; the scheduler (`Gpu_warpScheduler`)
starts a stream for the group of runnable threads of a warp that share the leader's PC
(`Gpu_pcGroup`), and the instruction buffer recomputes the issue mask from the thread PCs at
every head, so threads that reach the head PC join it. There is no reconvergence stack:
diverged groups merge when their PCs meet. `GROUP_POLICY=0` picks the leader round-robin
(the next pick starts at a thread outside the group just started). `GROUP_POLICY=1` picks the
runnable thread with the smallest PC: in structured code the group that is behind runs first,
so the others wait at the join (or the loop exit) and merge there. A group that is behind can
wait for one that is ahead (a spin on a flag set at a higher PC), which min-PC alone never
schedules; after `MINPC_GUARD` (default 64, 0 disables it) consecutive min-PC starts of a
diverged warp, the next start takes the round-robin leader. Cost: a comparison of every pair
of the warp's thread PCs (all at once, so the depth does not grow with the thread count) and one
guard counter per warp. Directed checks:
`tools/checks/gpu/run_gpu_divergence_checks.py` (reconvergence and spin-wait, both policies;
min-PC without the guard must time out on the spin-wait); `run_gpu_ibuf_checks.py` and
`run_gpu_fp64_checks.py` take `--group-policy`. Kernel runs report issue and divergence
statistics in their `[measure]` record (`tests/assumption1/gpu_issue_observer.hpp`: threads
per issue, partial issues, PC groups alive per warp; `GPU_ISSUE_TRACE` writes an issue trace).

**Memory admission unit and issue-width axis (the legacy backend is retired).** Both issue widths have the same backend: an independent memory
context and FP store/load RF paths. With `ISSUE_SLOTS=1`, at most one new
architectural instruction is admitted each cycle; memory from another warp
can progress during an already admitted FP32 or FP64 operation. With
`ISSUE_SLOTS=2`, a new FP operation and a new LOAD/STORE may be admitted together.
FP operations include FMA, other arithmetic, helpers and conversions in FP32 and
FP64. Integer/control instructions use one slot. Both modes preserve WB2/WB4
semantics and distinguish first instruction admission from temporal beats and
replay. A runtime assertion checks the admission limit every cycle.

The legacy backend (primary-path loads and stores, `RF_MEM_DUAL` loads beside collector
replays, the FP64 D engine's own memory microsequence and the single FP write channel) was
removed together with its parameters `BACKEND_DECOUPLE`, `RF_MEM_DUAL` and
`RF_SPLIT_WRITES`; it reproduces from commit `ce79c6c`. `tools/workflows/run_experiment.py`
rejects these names in `core_overrides.gpu`. `GpuCommonFpRf` keeps its `SPLIT_WRITES`
parameter for its unit tests; the GPU top sets it. Every GPU configuration, including the
defaults and archived experiments that did not select the decoupled backend, now runs this
backend, so their cycle counts differ from results recorded with the legacy backend. Two slots require
at least two instruction words per fetch window. FMA count and data-memory width stay unchanged.

Every memory instruction (integer loads and stores, FLW, FSW, FLD, FSD) leaves the instruction
buffer through its second output and enters the partition's memory admission unit
(`issue/GpuIssueMem.sv`); the primary path never presents one (an assertion checks this). A memory head
with no lane at its PC (stale after a taken branch) still takes the primary output, which
flushes it. The unit admits an instruction only when its first beat can start (the same operand
and load-occupancy checks it applies to every beat), so a store waiting for its data does not
hold other warps' loads back; a refused offer moves the buffer's round-robin past that warp.

Word, half and byte accesses and FLW issue one request per beat in the beat's address cycle,
through the existing integer read port, and the instruction is released when its last beat's
request is accepted. A load reserves its destination in the core's load scoreboard and counts
toward `LOADS_PER_SLICE` on that acceptance, exactly as a primary-path load does, and its
response returns through the partition's tagged load path; several loads of a slice may
therefore be in flight. FSW reads its source word through the store-read collector, which
shares the RF banks and the physical bank-port budget, once the per-register scoreboards show no
older writer; it does not wait for the whole RF write path to drain. FLD/FSD issue two word
transactions per active four-thread beat and keep the unit until both halves complete (FLD
merges them into one pair write of `rd` and `rd|1`; FSD reads `rs2` and `rs2|1` once the
per-register scoreboards show no older writer of either word). Their responses carry a side tag in
the LSU metadata and return to the unit. The unit reports an instruction in the cycle its last beat
completes and may accept the next one in that cycle; an idle unit already drives the operand
port for an offered load whose first beat can start, so that beat leaves in its accept cycle
(stores start one cycle later, after the host-port check). Address checks remove faulting lanes before
any request, so no LSU response faults (asserted); faulting lanes are halted when the
instruction is reported, before any younger instruction of the warp is admitted. FP64
arithmetic never owns the LSU, so memory requests progress during D arithmetic at both issue
widths.

The backend resources, identical at one and two issue slots, are explicit: one memory admission unit per partition,
four store-read ingresses per partition and one-slot store operand collectors. With P physical
lanes and B temporal beats, the fabric has `3*P*B+P` read ingresses and `2*P` write ingresses
(result and load channels), in FP32 and FP64 builds alike; physical bank read/write port counts
remain the configured values. The store-read collectors hold `32*P` data bits in an FP32 build and
`64*P` in an FP64 build (FSD reads both words of a pair over the same ingress), plus masks,
addresses and control. The memory context stores `160*4` address/data/result bits per partition,
full-stream active/fault masks, and its decode/PC/stream control. In an FP64 build every lane of
each write channel also has a one-entry FIFO for the odd word of a pair write (a 32-bit word, RF
address, byte enables and the acknowledgement tag) on the lane's existing write ingress (see the
FP64 section). A side-owner bit is added to each partition's LSU metadata payload, including its
queued and response copies.
Admission counters distinguish new instruction pairs
from FMA replay and LSU word transactions. `[gpu-issue]` records are explicitly
whole-program observations, separate from kernel-window utilization.

Qualification of the memory admission unit: the full-core FP64/mixed checks pass
19 checks at each issue width for WB2, WB4 and P8 with the shared FP64 DIV/SQRT; the two-slot
cases, run together, pair every class (FLW, FSW, FLD, FSD with an FP operation). The fault checks
(misaligned LW/FLW, partial-lane faults, a faulting load beside an older outstanding one, held
store requests) find no memory write from a faulted lane and every surviving lane's store; the
faulting lanes are removed at the address check, so no LSU response faults. FP32-only common-RF
checks pass at both issue widths; the exact-cycle writeback arbitration check passes.

Retiring the legacy backend is cycle-identical for every configuration that already
used the memory admission unit: the GPU issue-width presets of that time (since removed), twelve FP32
kernels at P8/N32 with one slot (kernel window, whole program, oracle and negative control), and the FP64,
FP32 common-RF and writeback directed checks above. Configurations that ran the legacy backend
(RTL defaults, the experiments now named `archived_kernels`, `archived_fp64`, `archived_hpc` and
`archived_workloads_first_round`, the FP64 check
modes without `ISSUE_SLOTS`, the instruction-buffer checks) now run the admission unit and their
cycle counts change; for example the instruction-buffer checks change by -0.2% to +2.6%.

Reproduce using `tools/checks/gpu/run_gpu_fp64_checks.py` (`--cases p4_backend1_wb2
p4_backend1_wb4`, `--cases p8_backend1_wb2_shared`, and `--cases p4_issue2_wb2 p4_issue2_wb4
p8_issue2_wb2_shared --require-issue-coverage`, each with `--keep-build`; one P8 FP64 testbench
build per job stays within a 16 GB memory cap), `run_gpu_common_rf_checks.py`,
`run_gpu_writeback_checks.py` and `run_gpu_ibuf_checks.py`, each with `--out-dir`. The `issue_helpers`
image adds continuous direct FMV pressure beside the memory stream. These are directed
correctness/admission checks, not GEMM benchmark, complete ISA-conformance or PPA results.

`FP_MOVE_PRIORITY` (the RTL default 0 is the fair point; organization C uses 1; 2 is measured only): the
FP-register write of a simple instruction in the execute slot (FMV.W.X, sign injection, min/max; not a
conversion) normally waits while the FP backend presents a result, so an `fmv.w.x` at the fetch head is
turned away (it yields) again and again behind streams of FMA results while it also blocks the single
fetch output. 1: that write goes first on the FP result channel and the backend's response waits a cycle
in its completion queue. 2 (needs `HEAD_INT_PRIORITY`): as 1, and an FMV.W.X at the fetch head that can
execute now also goes before a pending replay, as a plain integer instruction does (simulation assertion:
it then executes in that cycle).
Value 1 was in the fair point and left it because the thesis GEMM kernels no longer meet the inclusion
rule with it (removing a switch must slow GEMM by 2% or more at P4 or P8): in the rerun of every thesis
row the rows with value 0 were at most 1.6% slower than the fair point (window ratios 1.000-1.013 on
the Local organization and 1.000-1.016 on the data cache at P4 and P8 with N16 to N64;
`tools/lib/fair_point.py` lists them). The ratio that had kept it, 1.029 on the data cache at P4 N32,
was measured before the D-cache GEMM's k-chunk rule. The deviation `gpu_fp_move_priority_off` is
retired (it would be the fair point itself). Organization C (`fair_point.organization_keys`, a
reference only) keeps value 1: the switch was adopted there for the SSR GEMM kernels at P4 N128, where
without it the block's `fmv.w.x` yields behind the FMA results of the eight warps and the kernel is
slower than its explicit-load baseline (`docs/ssr_frep.md`, section 5.7), and its results were measured
with it. The directed checks take the value through
`--fp-move-priority` (`run_gpu_fp64_checks.py`, `run_gpu_divergence_checks.py`, `run_gpu_ibuf_checks.py`,
`run_gpu_ssr_checks.py`, `run_gpu_frep_checks.py`); the FP64, SSR and FREP testbenches count the cycles
in which such a write went first while a backend result waited (`move_first`). The directed SSR test
`move_first` (simple writes after stream-fed and register FMAs) must produce that event in every
configuration, and with a value of 1 or 2 `run_gpu_ssr_checks.py` also runs two mutants of the result
channel (the waiting result is dropped; the simple write is dropped), which this test detects.

Instruction cache (research axis; `ICACHE=0` keeps the ideal instruction port): `ICACHE=1`
places `rtl-common/icache/CommonIcache` (one fetch unit per partition, windows of `FETCH_IBUF_WIDTH`
words, 32-byte lines, 2 ways) between the instruction buffers and the external instruction port;
`ICACHE_SHARE` 1 gives each partition a private cache, `PARTITIONS` one shared cache; `ICACHE_BANKS`,
`ICACHE_MERGE`, `ICACHE_CAPACITY` (bytes per instance), `ICACHE_MSHRS` and the refill port
(`ICACHE_REFILL_LATENCY`, the main memory's latency; `ICACHE_REFILL_BYTES`, `ICACHE_MAX_OUTSTANDING`) as in
the cache's README; the refill beats share the main memory's read budget with the data side. The
instruction buffer (`Gpu_warpIBuffer` `FETCH_HANDSHAKE`) holds its A-stage request until the cache
accepts it; the window reaches the B stage one cycle later, as with the ideal memory. The external port
then carries the cache's refill beats. GPU-specific options: `ICACHE_L0_PER_STREAM`, one line buffer per
warp (`SLICE_COUNT/WARP_SLICES` per partition) instead of one per partition, and
`FETCH_ALIGN`, fetch windows aligned to `4*FETCH_IBUF_WIDTH` bytes (the slots below the PC are dropped;
also usable on the ideal memory), so that no window spans two lines. Experiments set them with the
`icache` block (`tools/lib/icache_config.py`, `l0_per_stream`) and `frontend.gpu_fetch_align`; with the
cache on, `+ICACHE_STATS` prints whole-run and kernel-window event totals (`[icache-gpu]`,
`[icache-gpu-kernel]`).

Stream semantic registers (research axis; `SSR=0` keeps the core unchanged): `SSR=1` adds
the SSR engine [`ssr/GpuSsr.sv`](ssr/GpuSsr.sv) to every partition, with the CSRs and semantics of
[`docs/ssr_frep.md`](../docs/ssr_frep.md), whose section 5 holds the SIMT rules and implementation
and section 6 the differences from the MIMD core. Each warp (`WARP_SLICES` slices) has two read streams (ft0,
ft1; `SSR_DEPTH` = 8 elements of all its lanes) and one write stream (ft2; `SSR_WDEPTH` = 4). Element
requests are synthesized FLW/SW commands of the memory admission unit, alternating with the buffer's
memory instructions on its command port; they share the slices' load budget (`LOADS_PER_SLICE`) and the
partition's memory port, so SSR adds no memory bandwidth. Read responses are matched in request order (per
four-thread slice, one response per request), so SSR needs a memory port that keeps that order: the cache-less
shared LSU (`DSIDE` 0) or the partition's source on the scratchpad (`DSIDE` 3, below); the data-cache
configurations are rejected. Elements are consumed per lane when the consuming instruction retires
from the instruction buffer (all its beats executed), whatever the number of source fields naming the
stream register. Experiments select it with the `ssr` block (`{"gpu": true}`) of
`tools/workflows/run_experiment.py`; the SSR kernels are `gemm{64,128}ssr` and `axpy{1024,4096,16384}ssr`
(`tests/assumption1/scaling.c` `GEMM_SSR`, `AXPY_SSR`; the oracles of `gemm{n}pk6` and `axpy{n}`).
Directed, random and mutant checks: `tools/checks/gpu/run_gpu_ssr_checks.py` (testbench
`tests/rtl/gpu_ssr_tb.sv`). With markers, every GPU run prints the kernel-window record `[gpu-kernel]`
(FMA lane operations accepted by the FP backend, instructions, memory and SSR events, execute-slot
loss classes), which `run_experiment.py` stores as `gpu_kernel_events`; it is simulation-only.

**FREP (`FREP=1`; 0, the default, keeps custom-1 illegal and the core cycle-identical).**
`frep.o` and `frep.i` of the common SSR/FREP ISA (`docs/ssr_frep.md`; opcode `0x2b`, funct3 000/001,
rd 0, x[rs1] = repeat - 1, instr[24:20] = body length - 1 up to 15, instr[31:25] = stagger: [3:0] the
rd/rs1/rs2/rs3 fields, [6:4] smax) repeat a body of FP arithmetic per warp (context);
SIMT details are in section 5.3 of `docs/ssr_frep.md`. The FREP executes beat by beat on
the primary path; x[rs1] must be equal over all its lanes and beats, otherwise it is illegal for all of
them (the earlier beats' lanes are halted at the FREP as well). The FREP ends the instruction stream
(`Gpu_warpIBuffer`), and when it leaves the buffer the loop of its lanes becomes active in the core
(`g_frep`: start, end, x[rs1], remaining iterations or repetitions, stagger, iteration mod (smax + 1),
lane mask). Every stream start copies that state into the buffer, which redirects the body's last slot
to its first (`frep.o`) or each body slot to itself (`frep.i`) and rewrites the buffered words: the
stagger offset is added to the selected register fields that name registers (rs2 not in the unary forms,
rs3 only in R4), and a word that is not FP arithmetic becomes the illegal word 0. The lane-PC update and
the pop of a body instruction advance the core's state the same way. Every iteration is therefore
fetched, decoded, collected and scheduled again and reads the latest register values through the normal
scoreboards; nothing is kept from an earlier collection. While a loop runs, the other lanes of its stream
wait; with `WARP_SLICES` a body instruction that keeps its PC (`frep.i`, or a one-instruction `frep.o`
body) does not yield after one of its beats executed (it waits, as `beat_hold` does). A loop ends after
its last iteration or when all its lanes have halted. Added state per context: 110 + SL bits in the core
and 36 in the instruction buffer (SL = 4 * `WARP_SLICES` threads). `[gpu-frep]` and `[gpu-frep-kernel]`
(simulation only, always printed) give whole-run and kernel-window totals of FP32 FMA lane accepts, FP
arithmetic accepts, instruction admissions, fetch requests, fetched words, re-fetched body words, loops,
body completions and replayed completions. Checks: `tools/checks/gpu/run_gpu_frep_checks.py` (directed and
random programs against their FREP-expanded references, exact oracles, injected stale-head flushes, a
FREP=0 negative control); kernels `gemm{n}frep` and `axpy{n}frep` (`core_overrides.gpu.FREP=1`).

**Scratchpad organization (`DSIDE=3`; organization B).** The partitions are the request
sources of the wide front end on the scratchpad fabric (`Common_dsideWideL1` `BACKEND = 1`,
`rtl-common/tcdm/README.md`): a 64 KiB word-interleaved TCDM in 2P banks, the DMA engine with one staging
copy of its registers per partition, and the external memory model. The memory admission unit
(`issue/GpuIssueMem.sv`) accepts the TCDM aperture and the DMA register window next to the external memory
(register accesses: single-lane 32-bit words); a partition's memory idle (barriers, collectives, FENCE,
halt) is its own source drained, without the DMA. With `MEASURE_ENABLE`, `o_measure` holds the fabric's
counter set `tcdm` and the core's `dma_overlap` (the partitions export `o_fma_lanes` and
`o_admitted` for it); `o_measure_layout` names the sets (`rtl-common/measure`). Kernels: `gemm{n}tcpk6` (the GPU's scratchpad GEMM: the fair point's pk6 loop
on the cluster's tiles), `gemm{n}tcsg` (the same GEMM with a software-pipelined SIMT loop and the
ablation cases `gemm{n}tcx...`), `gemm{n}tc` (the cluster's assembly loop, the control), `axpy{n}tc`
(`tests/assumption1/tcdm_kernels.c` with `TC_GPU`; the measured comparison of the two GEMM loops is in
`rtl-common/tcdm/README.md`); directed checks: `tools/checks/gpu/run_gpu_tcdm_checks.py`.
Organization D (`TCDM_MAPPING=1`, P >= 8; `tcdm.mapping per_source`): the same TCDM as one private
region per partition (the wide front end's `PER_SOURCE`), `TCDM_BROADCAST=1` adds the DMA broadcast;
elaboration rejects private regions with one partition and broadcast without them. The kernels, the
directed checks of the regions and the broadcast, and the experiments `gpuD_p8_*` and `gpuDbc_p8_*` are
described in `rtl-common/tcdm/README.md`.
Organization C on the scratchpad (`SSR=1`, and `FREP=1` for SSR + FREP, with `DSIDE=3`; every
mapping): the same SSR engine and FREP loop. A stream element command leaves through the partition's memory
admission unit as on the shared LSU, with the same address check (TCDM, DMA register window, external
memory), into the partition's own source of the wide front end, which answers its requests in order (it
exposes only its oldest completion slot: a one-cycle TCDM response waits behind an older external one), so
the engine's in-order matching holds unchanged; no RTL of the engine or the core changes. Kernels
`gemm{n}tcs` and `gemm{n}tcsf`, `axpy{n}tcs` and `axpy{n}tcsf` (the cluster's organization C loops on the GPU's
tiles; the FREP-only `*tcf` loops need `frep.o` with rd = 1 and are rejected); directed checks:
`run_gpu_tcdm_checks.py --ssr`. Measurements: `docs/ssr_frep.md` section 5.8. Organization C with
round-robin PC-group leaders (`GROUP_POLICY` 0) is not supported: the stream set-up of the C kernels relies
on a converged warp, which min-PC grouping (`GROUP_POLICY` 1, the fair point) provides (`docs/ssr_frep.md`
section 5.2, "PC-group policy").

Loss trace (simulation only): `+LOSS_TRACE` (optionally `+LOSS_TRACE_FROM=a`,
`+LOSS_TRACE_TO=b`, harness cycles) makes `Gpu_partitionedCore` print one line per
partition and cycle with the execute-slot and fetch-head state, the collector
occupancy and bank waits and the instruction-buffer stream states (field list in
`GpuPartitionedCore.sv`); it has no effect on the design. `+ISSUE_TRACE` (GpuCore)
is unchanged.
Sections below that describe removed options are historical.

`LOAD_POLICY=0` (BLOCKING) is the shared three-core default;
`LOAD_POLICY=1` (NON_BLOCKING) permits younger independent register computation.
Both modes allow one pending load instruction per slice, including divergent
groups (`LOADS_PER_SLICE` > 1 raises this per slice in NON_BLOCKING mode since
11-06), and wait for actual RF completion before later memory/control work.
Historical measurements below predate this change.

## Architecture

### Common banked FP register file

`Gpu_partitionedCore` keeps all FPRs in one
[`GpuCommonFpRf`](backend/GpuCommonFpRf.sv) with one common bank pool (since
11-07 unconditionally; the partition-private FPR arrays and
`COMMON_RF_ENABLE` were removed). GPRs stay in a private flip-flop RF per
partition. This is a functional RF integration, not a new area or timing result.

The initial P8 configuration is two independent four-lane partitions,
`RF_BANKS=8`, `RF_BANK_READ_PORTS=3`, one write port per bank, 32-bit bank words,
and synchronous one-cycle bank reads. Each partition has its own collector
(`RF_COLLECTOR_SLOTS=4`, twelve operand words per slot, 24 with
`WARP_SLICES=2`, 48 with `WARP_SLICES=4`); the shared fabric has `PARTITIONS*12*WARP_SLICES` read and
`2P` write request ports (result and load channels), i.e. 48/16 at P8 with
`WARP_SLICES=2`, plus `P` store-read ports of the memory admission units. `RF_LANE_WB_DEPTH=2` is the FIFO depth per physical lane and
write channel, in addition to its acknowledgement slot. The fabric read/write
networks are parameters (`RF_READ_NETWORK`, `RF_WRITE_NETWORK`,
`RF_NETWORK_GROUPS`); the per-partition collector stays a crossbar.

For local slice `w`, FPR `r`, partition `p`, and lane `l`, the word address is
`a=(w*32+r)*P+p*4+l`, where `P=PARTITIONS*4`; the common decoder uses
`bank=a%RF_BANKS` and `row=a/RF_BANKS`. Thus P8/B8 assigns one bank to each
physical lane and distinct rows to its resident slices. All 32 FPRs, including
writable f0, remain available per thread. P8 with W1/W2/W4 **per partition**
has N8/N16/N32 threads and 8,192/16,384/32,768 FP data bits respectively.
Additional collectors, snapshots, scoreboards and write queues are separate
hardware costs; those totals are not the complete RF-subsystem storage.

The adapter snapshots instruction, PC, warp, mask and both GPR operands before
releasing fetch. The pending-lane ownership remains until the collected
instruction executes (a pipelined instruction releases its warp at collection,
see "Intra-warp pipelining"), so other contexts can progress without rereading a
different instruction's operands. Completed reads share the existing execution
slot with new fetch responses; they do not add issue width or a ROB. A held LSU
request cannot be preempted. Group writeback is admitted atomically, with
masked lanes consuming no FIFO entries. RAW/WAW protection extends until each
bank-write acknowledgement; FP loads retain their load-policy restriction
until those acknowledgements arrive. FENCE, HALT and tohost drain outstanding
RF work. Reset cancels captured commands and pending writes.

Synchronous collection and delayed write acknowledgement change cycle counts.
The existing debug retirement/writeback pulses denote producer acceptance,
not physical bank commit. Capacity-only LSU response readiness also
conservatively stalls integer responses when the FP write queues are full;
this is an implementation cost, not a SIMT requirement. The two collectors
contain 96 operand words in total, not the 192 words of the independent common
subsystem's default 8-by-24-word collector; do not equate those buffer budgets.

License-free reproduction from the repository root (fresh output directories):

```sh
python3 tools/checks/gpu/run_gpu_common_fp_rf_unit_checks.py \
  --out-dir build/gpu-common-rf-unit-local
python3 tools/checks/gpu/run_gpu_common_rf_checks.py \
  --out-dir build/gpu-common-rf-integration-local --slices 1 2 4
```

The first flow checks the bank adapter independently; the second checks
directed ISA execution and final memory (add `--collect-overlap --mem-dual` and
`--core-param NAME=VALUE` for the fair modes).
The legacy/banked comparison below is historical (private RF, removed 11-07). The workload comparison below used
identical compiled GEMM32, REDUCE1024 and SOFTMAX1024 images for legacy/banked
P8/N8 at L1 with NON_BLOCKING loads; its runner has since been retired. Their manifests record parameters, source hashes and
results. No runner invokes commercial EDA or synthesis.

The adapter qualification passed five adapter configurations, thirty normal
ISA scenarios and twenty illegal-encoding drain checks across ten core
configurations, and all six compiled workload runs with their negative controls.
The tested legacy W1/W2/W4 cycles
match the pre-integration snapshot. Kernel cycles for P8/N8, L1, NON_BLOCKING:

| Workload | Private RF | Common banked RF | Cycle increase |
|---|---:|---:|---:|
| GEMM32 | 120,196 | 157,700 | 31.20% |
| REDUCE1024 | 2,411 | 3,312 | 37.37% |
| SOFTMAX1024 | 18,958 | 24,986 | 31.80% |

All three paired workloads have bit-identical complete final data region.
These increases measure the entire new RF path, including collection and
write-completion latency; they are not measurements of bank conflicts alone.
The workload manifest
records the final-source run. The directed manifest
and adapter manifest
provide the remaining primary evidence. No area improvement or 2 ns closure
has been established for this path.

### Integer register file storage (`RF_SRAM`)

`RF_SRAM` (top parameter, default 0; the experiment's `rf.storage`, "ff" or "sram") selects the storage of
each partition's integer register file (`Gpu_regFile`, [`backend/GpuRegFile.sv`](backend/GpuRegFile.sv)).
0 is the flip-flop file read combinationally: the register selects and the slice of a cycle pick the words
in that cycle. 1 replaces it by synchronous-read arrays, the register-file leaf
[`CommonRfSram`](../rtl-common/rf/CommonRfSram.sv) (an SRAM macro in synthesis): the address is sampled at
a clock edge and the data appear after it, with no path from an address to the data within a cycle.

- **Arrays.** `WARP_SLICES` arrays per partition (one with `WARP_SLICES=1`); array j holds slice j of every
  warp of the partition: `SLICE_COUNT/WARP_SLICES * 32` words of 128 bits (the four lanes' 32-bit registers,
  a 32-bit write mask per lane), two read ports (rs1, rs2) and one write port, the ports of the flip-flop
  file. The address is {warp, register}; the slice (the beat) is selected after the arrays, as the
  flip-flop file selects the slice after the register. x0 is neither written nor read (its output is 0).
  Storage has no reset; `RESET_STORAGE` clears it in simulation only, as in every register file.
- **Read one cycle ahead.** The read of a cycle is addressed in the cycle before, for the consumer of that
  cycle. The memory admission unit keeps its priority on the port: when it will be in its address state with
  an instruction's beat (`Gpu_issueMem` `next_operands`, the state and instruction after the edge), the read
  is its rs1 (and rs2 of an integer store) in its warp, for a beat with live lanes. Otherwise it is the
  instruction buffer's head of the next cycle (`Gpu_warpIBuffer` `o_next_rsp_*`, the output register's next
  state), with the ports its decode reads; a port not read is not enabled. With `WARP_SLICES` > 1 an idle
  unit starts a load's first beat in the cycle it accepts the load; for that, when the unit will be idle and
  the buffer's predicted memory offer of the next cycle (`o_next_rsp2_*`, the offer's round-robin on the
  next state) is a load with lanes in its first beat, the read is that load's rs1: before the head when the
  load looks admissible now (the admission check on the current scoreboards), otherwise only when the head
  reads no integer register. The unit starts the first beat in the accept cycle only when the read holds
  the load's operands or the beat has no live lane (`Gpu_issueMem` `cmd_operands`), otherwise one cycle
  later. The register file reports which warp and registers its
  outputs hold; a consumer uses them only when they are its operands. A presented instruction whose
  operands are not held waits, as it waits for the memory admission unit's use of the port in the
  flip-flop file (`load_policy_block`); this happens only while that unit has the port or a predicted
  load took the read (simulation assertions check that the unit always finds its operands and that the
  head finds its own otherwise). A replay takes its integer operands from the collector snapshot, as before.
- **Bypass.** The arrays read first; the write of the edge at which an address is sampled is kept in a
  write-bypass register (warp, register, lane mask, data) and replaces the lanes it wrote. The outputs
  therefore equal a combinational read in the cycle of use. The read data path is: array output, the
  bypass and x0 multiplexer (its selects are registers), the slice multiplexer (the raw head's beat or the
  memory admission unit's beat, both from registers), then the consumers of the flip-flop file (ALU and
  branch compare, the memory address adder, CSR and FREP sources, conversions and the FP64 engine).
- **Cycle cost.** Every read is addressed for the instruction that uses it, so the arrays add no pipeline
  stage. Cycles differ from the flip-flop file only where the port use of a cycle differs from its rule
  (the memory admission unit's use blocks an integer-reading head): an idle unit whose load was not
  predicted starts its first beat one cycle after acceptance, and a predicted load that is not admitted
  after all has taken the read from the head. The thesis kernels with one warp per partition measured the
  same cycles as with the flip-flop file; with several warps such a cycle can change the later schedule.

### Intra-warp pipelining

Several independent FP32 arithmetic instructions of one warp can be between collection and their FP
results; they issue in program order and their hazards are resolved by the per-register scoreboards.
Without it a warp had one instruction between collection and execution (its stream stayed parked in the
instruction buffer until the replay) and every four-thread slice one FP request in the backend, so a warp
issued one FP instruction every six cycles or so.

- **Pipelined instructions** (`GpuCore.sv`, `pipe_*`): plain FP32 arithmetic (FMA family, FADD/FSUB/FMUL,
  FDIV/FSQRT, EXP; FP operands and an FP result only) whose RF command takes the whole instruction (every
  beat with lanes; no beat of it executed or collected before, also not in an earlier presentation that ended
  in a yield). Such an instruction leaves the instruction buffer when the
  command is accepted (the buffer's third pop, `i_pop3`): its lanes move to the next instruction and its
  destination is reserved then (`f_fp_busy_q`), so the next instruction of the warp is presented in the
  next cycle and may be collected while the first waits for its replay, also beside that replay (the
  overlapped collection of `RF_COLLECT_OVERLAP` then admits the replaying warp's own head when both are
  pipelined). The replay comes from the collector snapshot, which carries a pipelined marker and the index
  of the instruction's entry; it skips the hazard and load-policy checks (done at collection), neither pops
  nor moves lane PCs, never yields, and executes every lane it was collected with (a younger memory or FP64
  fault may have halted some of them meanwhile; the older instruction completes, as one already in the FP
  backend does).
- **WAR.** The sources of a pipelined instruction stay protected until each beat's replay: one entry per
  collector slot holds its stream, the lanes of the beats still to replay and its three source registers.
  Every younger writer of an f register compares its destination with these entries (5-bit comparators;
  `pipe_war`): the presented instruction (`dependency_hazard`, both words of a pair result), the raw head
  collected beside a replay (`raw_hazard`), a later beat joining a wide command, and the memory admission
  unit for FLW/FLD (`mem_beat_ready`, `rd` and `rd|1` of FLD). Collected instructions are checked at
  collection only, so a replay never waits for an entry behind it in the collector. An FP CSR access waits
  for its lanes' pipelined instructions (they read `frm` and accrue `fflags` at their replay). A
  simulation check asserts that no RF write (result or load channel, both words of a pair write) reaches a
  word an older pipelined instruction still has to read.
- **Kept on the one-instruction-per-warp path:** FP64 instructions (the D engine stays blocking; its RAW,
  WAW and WAR checks cover `rd|1` of a pair), helpers, conversions, collectives and every instruction with an
  integer operand; with `SSR`, instructions naming f0-f2 whether `ssr` is set or not (their stream operands
  are substituted at the replay and their elements consumed at the pop); instructions of a warp whose FREP
  loop is active. Organization C's stream FMAs therefore keep their behaviour and legality.
- **FP backend** (`GpuFpBackend.sv`): fixed-latency requests (FMA family, EXP) of one slice may be in flight
  together; they complete in request order. A DIV/SQRT needs its slice empty and keeps it until its response,
  and an empty-mask request (it completes in its accept cycle) also needs its slice empty, so every slice's
  responses leave in request order (simulation check). The completion credits are `FP_MAX_INFLIGHT` =
  max(`SLICE_COUNT`, 8) per partition (before: max(`SLICE_COUNT`, 4)).
- **Added state per partition:** `RF_COLLECTOR_SLOTS` entries of log2(`SLICE_COUNT`/`WARP_SLICES`) + 4 *
  `WARP_SLICES` + 18 bits (stream, lanes, three 5-bit sources and their read bits: 6 x 28 bits at P8 N64), a per-slice request
  count (log2(`FP_MAX_INFLIGHT` + 1) bits) and DIV/SQRT bit in the backend instead of one in-flight bit,
  1 + log2(`RF_COLLECTOR_SLOTS`) bits per collector slot for the marker and the entry index, and four more
  completion-queue entries at the points with fewer than eight slices per partition.
- **Checks:** `tools/checks/gpu/run_gpu_pipeline_checks.py` (directed WAR, RAW and WAW cases under overlap,
  credit exhaustion, DIV/SQRT beside FMAs of its slice, FP64 pairs interleaved with pipelined FP32, SSR and
  FREP instructions on the old path, each with a mutant that must fail), the backend testbench and the
  directed checks of the other sections.

### Block FP32 maximum

The P8 comparison uses two four-lane partitions and N=8/16/32 resident
threads, not a single widened warp. `gpu_reduce_max_hw()` now provides a
live-block FP32 maximum-and-broadcast instruction (OP-FP `funct7=0x7c`,
`funct3=0`, `rs2=0`); `gpu_max_number()` uses ordinary `fmax.s` locally.
The max collective blocks arriving lanes, reuses two scalar comparators in
four-lane steps, and stores cross-slice partials in private collective scratch.
It introduces neither an N-wide max tree nor a general SHFL ISA/addressable
shared-memory facility, and works with `ENABLE_SHARED_MEM=0`.
All live lanes must reach the same collective generation/kind; there are no
named barriers or arbitrary subgroup collectives. FP CSR-enabled profiles
accrue collective exception flags at response/writeback. The historical MVP
CSR limitations below do not describe those profiles.

## Implemented Instruction Profile

The GPU DLPBench and scaling builds use
`-march=rv32if_zicsr_zmmul -mabi=ilp32f`.
Older RV32IF binaries remain supported. The decoder
implements the subset needed by the bring-up programs:

| Class | Implemented operations |
|---|---|
| RV32I | Integer register/immediate ALU operations, LUI, AUIPC, JAL/JALR, and all six standard branch conditions. |
| Zmmul | MUL, MULH, MULHSU, MULHU; integer DIV/DIVU/REM/REMU remain illegal (`tools/checks/gpu/run_gpu_zmmul_checks.py`: products on sign corner cases, and the divisions and invalid funct7 values halt the lanes that execute them). |
| Integer memory | LB/LBU, LH/LHU, LW, and SB/SH/SW. Misaligned accesses fault the participating lane. |
| Control/system | FENCE/FENCE.I as local no-ops; reads of `mhartid`; ECALL/EBREAK halt the active PC group. |
| FP memory | FLW and FSW. |
| Multi-cycle FP | FADD.S, FSUB.S, FMUL.S, FMADD.S, FDIV.S, and FSQRT.S. |
| Lightweight FP | FSGNJ.S/FSGNJN.S/FSGNJX.S, FEQ.S/FLT.S/FLE.S, FCLASS.S, FMV.X.W/FMV.W.X, FCVT.W[U].S, and FCVT.S.W[U]. |
| Project extension | Approximate FP32 EXP at OP-FP `funct7=0x7a`; FP32 sum reduction at `funct7=0x7b`; block FP32 max at `funct7=0x7c`; live-lane barrier at custom-0 opcode `0x0b`. |
| FREP (`FREP=1`) | `frep.o`/`frep.i` at custom-1 opcode `0x2b` (see the FREP paragraph above). |

The integer multiply backend has one exact unsigned 32x32-to-64 primitive per
physical lane, shared by all resident slices. Stage 1 registers the product and
signed-correction operands; stage 2 selects the low half or corrects the high
half. It holds two PC groups and accepts one group per cycle without
backpressure; this is a backend capacity, not a promise that the front end
sustains that issue rate. Slice/rd/lane-mask tags accompany both stages.
Per-slice/per-register/per-lane multiply scoreboards protect RAW and WAW hazards.
The asynchronous completion port prioritizes LSU, integer multiply, FP, then
collective responses. FENCE, termination, and `tohost` drain pending multiplies.
A collective generation (barrier, reduction, block maximum) is block-wide and collects arrivals until every
live lane has arrived. A FENCE and the start of an FP64 instruction wait for the collective unit only
while a generation computes or responds, not while it collects: a lane group that reaches a
FENCE or an FP64 instruction after another group arrived at a barrier would otherwise wait for a
generation that waits for it (`run_gpu_divergence_checks.py` CASE 2 and 3). Halts and illegal
instructions (ECALL, EBREAK, an illegal encoding) follow the same rule, and the unit completes a
collecting generation as soon as every live lane has arrived, also without an arrival when the lanes it
still waited for have halted: a lane group may halt while its warp-mates still have to reach a barrier,
or as the last lanes a barrier waits for (CASE 4 and 5, ECALL and an illegal word; a halt that waited for
the generation would wait for a generation that waits for the halting lanes).
The existing `o_dbg_load_scoreboard_stall` tap also includes multiply hazards.

The historical `gpu-integer-check` target (since retired)
ran a decoder/backend randomized test and compiled GPU W1/W2/W4/W8 plus RVV
reference checks.
RVV has not yet migrated to the common integer primitive: this aligns basic
32-bit multiply functionality, not the complete integer execution hardware.

Each lane has its own FMA datapath. FADD, FSUB, FMUL, and FMADD use that
datapath directly. FDIV and FSQRT use the lane's FP32 DIV/SQRT unit
(`Common_fp32DivSqrt`, a HardFloat digit-recurrence divider without a multiplier,
24 to 26 cycles); while it is busy the lane's FMA accepts no new operation. EXP uses the six-stage
FP32 exp pipeline (the faithful FP32Exp).
The backend carries `{warp_id, rd, active_mask}` beside the five-stage FMA and
six-stage EXP data, and its completion queue of `FP_MAX_INFLIGHT` entries
(max(`SLICE_COUNT`, 8) per partition) absorbs register-file backpressure.
Fixed-latency requests of one slice may be in flight together and complete in
request order; a DIV/SQRT needs its slice empty and keeps it until its response,
so completion order within a slice remains request order ("Intra-warp
pipelining"). FP32 DIV/SQRT remains globally exclusive. The collective
unit accepts divergent PC groups lane-by-lane. A barrier releases them once
every live lane has arrived. For a reduction, participating slices enter one
shared four-lane balanced FP-add tree on consecutive cycles. Their partial sums
are retained per slice, then the same physical tree is reused for the cross-slice
sum before the result is broadcast. This avoids a full `SLICES*LANES` FP tree
while keeping the common slice-local path pipelined. Both collective operations
wait for older memory traffic before acceptance.

Rounding and exception flags (unified semantics, `COMMON_FP_SEMANTICS = 2`, the default, or
`ENABLE_FP64`): every thread has its own `frm`, `fflags` and `fcsr` (`Common_fpCsr`). Static
rounding modes `0..4` are used as encoded and the reserved static encodings `5/6` are illegal
instructions (decoder). DYN resolves per lane through that lane's `frm`; while `frm` holds a
reserved value (5, 6 or 7) a DYN instruction is illegal for that lane, as on the RVV and MIMD
cores: the lane leaves the operation (no result, no flags, no destination reservation) and halts,
while the other lanes of the group execute it. FP32 arithmetic and conversions take the lane out
of the request (`rm_fault`, `GpuCore.sv`); the FP64 units flag the reserved mode themselves and
the lane halts through the FP64 fault path (`tools/checks/gpu/run_gpu_reserved_rm_checks.py`).
Such an instruction is a halting instruction: while a lane of its stream holds a reserved `frm`,
a DYN FP instruction is not pipelined (no younger instruction of a halting lane runs) and, with
SSR, it starts only when no push of its stream is in flight and nothing is left to store, as an
illegal instruction does (`docs/ssr_frep.md`, "Drains"; the `reserved_rm_pop` and
`reserved_rm_push` cases of `tools/checks/gpu/run_gpu_ssr_checks.py`).
The flags of the FMA family, DIV/SQRT, EXP (its contract:
[rtl-common/fp/README.md](../rtl-common/fp/README.md#fp32-exp-exception-flags), checked by
`tools/checks/gpu/run_gpu_exp_flags_checks.py`),
conversions, helpers and FP64 operations accrue in each active lane's `fflags` when the
result retires, also for an x0 destination; inactive lanes accrue none, and an FP CSR access
waits for the older FP instructions of its lanes. The custom collectives (sum and max) round to
nearest-even by encoding and accrue the exception flags of the whole reduction into the fflags of
every participating lane, under the same FP-semantics switch as every other FP unit: the response
carries the flags of every add of the sum (NV, OF, NX) or of the max (NV for a signaling NaN), and
each recipient lane accrues them when it is written
(`tools/checks/gpu/run_gpu_collective_checks.py`). The historical semantics
0 and 1 without FP64 have no writable `frm`: DYN resolves to RNE and flags are not
accumulated.

## Top-Level Interface

The synthesis and simulation top is `Gpu_partitionedCore` in
[`GpuPartitionedCore.sv`](GpuPartitionedCore.sv) (the table below was written for
the removed `Gpu_core`; port widths now scale with `PARTITIONS`,
`FETCH_IBUF_WIDTH` and `MEM_LINE_BYTES`, and the shared-memory debug taps are gone).
`i_rst` is active low despite its concise name.

| Port group | Contract |
|---|---|
| Clock/reset | `i_clk`, active-low `i_rst`. |
| Bench-memory preload (instruction side) | `i_imem_we`, `i_imem_waddr`, `i_imem_wdata`; the address is a 32-bit word index. Only loads the in-core bench memory of `EXTERNAL_MEM=0`, while reset is asserted. |
| Bench-memory preload (data side) | `i_dmem_we`, `i_dmem_waddr`, `i_dmem_wdata`; the address is a byte address. Only loads the in-core bench memory of `EXTERNAL_MEM=0`, while reset is asserted. |
| Main memory, instruction port | `o_ext_imem_raddr` and `i_ext_imem_rdata`, with a word-addressed synchronous-BRAM response and no ready/valid handshake. The core holds the address through the BRAM read edge before sampling data. |
| Main memory, data port | 16-byte-line-addressed synchronous SRAM ports of the same main memory: `o_ext_dmem_raddr`/`o_ext_dmem_waddr` select a line, `i_ext_dmem_rdata`/`o_ext_dmem_wdata` are 128-bit, and `o_ext_dmem_wstrb[15:0]` supplies one write enable per byte. There is no ready/valid handshake. |
| Completion | A store to byte address `TOHOST_ADDR` (default `0x0000fff8`; the experiment flow sets `DATA_BASE + 0xfff8`) pulses `o_tohost_valid` and places the stored value on `o_tohost_data`; value `1` means PASS in the supplied harness. |
| Debug | Per-lane PCs/halt bits, two retirement masks, last masked writeback, LSU transaction taps, request-queue occupancy, load-scoreboard stall, and global-memory wait. |

Important parameters are `LANES=4`, `SLICE_COUNT=1`, `2`, or `4`, `XLEN=32`, 16-bit default
instruction/data addresses, `GLOBAL_MEM_LATENCY`, `EXTERNAL_MEM`, and
`RESET_STORAGE`. `GLOBAL_MEM_LATENCY=1` preserves the original internal-memory
timing. Values above one insert the same fixed request-to-service delay before
each global load or store; shared-memory accesses are unaffected. Register and
memory storage is not reset (`RESET_STORAGE=0`, the RTL default of every core and
shared module; no profile or flow sets it, `tests/assumption1/test_reset_storage.py`);
software initializes all architecturally used registers, and only unit benches that
reset in the middle of a run set it to 1. `EXTERNAL_MEM=1` is intended for synthesis
wrappers with memories outside the measured core.

## Build and Simulate

Run commands from the repository root. The license-free functional flow needs
Verilator, Python, and a RISC-V GNU toolchain (prefix set by
`defaults.tools.riscv_prefix` in the root `experiment.json`). It does not
invoke VCS or Design Compiler.

`make sim [EXPERIMENT=name]` builds and runs the workloads configured in the
root `experiment.json` with Verilator. The historical `legacy.mk` DLPBench
targets for the standalone `Gpu_core` (`gpucheck`, `dlp-sim`, `build`, `run`
and the `compare*` flows) have been retired.

The retired simulator reported `global_memory_wait_cycles`. A latency of `L` adds
`L-1` serialized wait cycles per serviced global transaction in this initial
single-outstanding model.

Run the license-free core-only Yosys elaboration check with a fresh output
directory:

```sh
python3 tools/synthesis/run_yosys_synth.py \
  --design gpu --flow rtl --top-mode core \
  --out-dir build/yosys/gpu-rtl-smoke-local --timeout-sec 1800
```

The current 4-lane/1-warp profile passes `check -assert`; this is a structural
smoke test with abstract memories, not an ASAP7 mapped timing result. See
[`tools/synthesis/ASAP7_WORKFLOW.md`](../tools/synthesis/ASAP7_WORKFLOW.md) for the mapping and STA
workflow.

Use `--gpu-slices 2` or `--gpu-slices 4` and distinct output directories for
the multi-warp structural profiles.

GPU pipeline trace generation is not connected.

### RTL and FP Block Checks

Lint the complete core:

```sh
verilator --lint-only -Wall -Wno-fatal -Wno-UNUSEDPARAM \
  --top-module Gpu_partitionedCore -f GPU-RTL/filelist_pwidth.f
```

The two focused FP tests run inside the checks of the shared units they adapt:
`tests/rtl/gpu_fp_helper_tb.sv` in `tools/checks/common/run_fp_helper_checks.py` and
`tests/rtl/gpu_fp_backend_tb.sv` in `tools/checks/common/run_fp32_divsqrt_checks.py`, each with a
mutant of the GPU module that must fail.

The helper test covers bit moves, sign injection, comparisons (FLT and FLE of equal
operands, NV for FLE with a quiet NaN), FMIN/FMAX of signed zeros,
classification, and the FCVT classification (FCVT values come from the
pipelined `Gpu_fpConvertBackend`). The backend test covers masking,
response backpressure, FMADD, EXP, normal and special-case divide, square
root, exception flags, an empty active mask, and tagged slice groups
occupying the FMA pipeline together. Its overlap tests (sixteen slices) cover
FMA-family requests of other slices during a DIV/SQRT and a DIV/SQRT behind
outstanding FMAs, an FMA completion in the cycle a DIV/SQRT result completes,
a DIV/SQRT result under a saturating FMA stream (bounded latency),
back-to-back DIV/SQRT of different slices, same-slice ordering, fixed-latency
requests of one slice back to back, a DIV/SQRT that waits for its slice's FMAs
and keeps the slice, an empty-mask request behind FMAs of its slice, completion
credits exhausted by one slice, and a random mix with exactly representable
results under response backpressure (several requests per slice in flight).

The `Gpu_core`-only checks of its private LSU, shared-memory banks and request
queue (`tests/rtl/gpu_external_mem_tb.sv`, `gpu_mem_queue_tb.sv`) were archived
with that core on 11-07; the cluster LSU is covered by the common LSU checks
(`tools/checks/common/run_lsu_alignment_checks.py`).

The historical `gpu-multiwarp-check` and `gpu-collective-check` targets,
also retired in that cleanup, checked two- and four-warp scheduling,
warp-tagged asynchronous loads, FP destination scoreboarding, and useful
worker-warp retirement while warp 0 waits on FDIV; and cross-warp FP32
reduction/broadcast and a barrier reached through two divergent PC groups.

## Optional partition-local RV32D extension

`ENABLE_FP64=1` adds RV32D with FP64 in 32-bit register pairs (below); the f registers stay 32
words of 32 bits per thread. `FP64_FMA_UNITS` and `FP64_DIVSQRT_UNITS` count physical units **per partition**.
For example, two partitions configured as `2/1` contain four FP64 FMA pipelines
and two iterative DIV/SQRT units in total. No partition can borrow another
partition's arithmetic resources, except with `FP64_DIVSQRT_SHARED=1`
(fp_resources `pool_scope` `core_shared`, 11-08): then `FP64_DIVSQRT_UNITS`
counts the DIV/SQRT workers of one pool per core (`Gpu_fp64DivSqrtPool` in
`Gpu_partitionedCore`, round-robin over the partition*4+lane request ports,
`CommonFp64Serial` DIV/SQRT-only workers), each partition's engine sends its
DIV/SQRT lane requests there, and its local `CommonFp64Cluster` has no
DIV/SQRT worker; FMA units stay per partition. These are SM-like ownership boundaries,
not a claim that this research core implements a complete NVIDIA SM.

`Gpu_fp64Decoder` uses the shared `CommonFp64Decode` RV32D contract. The ordinary
instruction stream supports FLD/FSD, the four fused operations, ADD/SUB/MUL,
DIV/SQRT, sign injection, MIN/MAX, comparison/classification, RV32 integer
conversions, and S/D conversion. Per-thread `frm` and accrued `fflags` remain
architectural state. RV64-only 64-bit integer conversions and moves are not accepted. Existing
custom EXP and collective instructions remain FP32 operations.

### FP64 in register pairs

Every f register is one 32-bit word (`GpuCommonFpRf`: one fabric of `P*W*32` words, the FLEN 32
layout, address `(slice*32+f)*P + partition*4+lane`); there is no other FP storage and no NaN-box
tag. A double lives in the aligned pair `{f[r+1], f[r]}` named by an even register r: `f[r]` holds
bits 31:0 and `f[r+1]` bits 63:32 (the order of Zdinx on RV32), as GPUs hold FP64.

- F instructions (FLW/FSW, FMV.W.X/FMV.X.W, FP32 arithmetic, sign injection, MIN/MAX, comparisons,
  FCLASS.S, conversions between S and integers) read and write exactly one word `f[r]`. Every word
  counts as a properly NaN-boxed single: there is no NaN-box check and no other word is written.
- D instructions: every register specifier that names a double operand or a double result must be
  even. A D result and FLD write both words; FSD and every D source read both words. FCVT.S.D reads
  a pair and writes one word; FCVT.D.S reads one word (no unboxing) and writes a pair; FCVT.D.W/WU
  write a pair; FCVT.W/WU.D, FEQ/FLT/FLE.D and FCLASS.D read pairs and write an x register.
- **Illegal odd specifier.** A D instruction with an odd register in a double position (rd of FLD
  and of every D result except FCVT.S.D, rs2 of FSD, every f source except the one of FCVT.D.S) is
  an illegal instruction: `Gpu_fp64Decoder` decodes it with `legal = 0` and no register use, and
  `Gpu_types::gpu_memory_insn` keeps such an FLD/FSD off the memory admission unit. The core then
  handles it like every other illegal encoding: the instruction waits until the partition's older
  operations have drained and halts its lanes, with no register or memory side effect (the GPU has
  no trap; the directed `ODD_*` checks below). A FREP stagger that makes a D specifier odd makes
  that iteration's instruction illegal in the same way.

Reads. A D instruction is collected by one RF command of one beat (the D engine runs once per
beat), which names the even registers and marks its pair sources (`cmd_pair`). With
`WARP_SLICES=2` or `4` the odd word of item (source, beat j, lane) is read into the item of the
partner beat `j^1`, which a one-beat command leaves free; with `WARP_SLICES=1` the collector has
`3*4` more items per slot (`ITEMS + source*4 + lane`) on the ingresses of items 0 to 11. The
collector returns the odd words beside the even ones (`done_high`), so the D engine receives
complete doubles at its start and has no read of its own. No read ingress is added; the odd word
takes a bank read port like any other item (with P8 at 8 banks the two words of a lane share a bank,
so a three-source D operand takes at least two bank cycles). FSD reads `rs2` and `rs2|1` as two
items on each lane's store-read ingress.

Writes. A D result with a double destination (`wb_pair`) and FLD (`lw_pair`) enqueue both words
in one cycle: the even word into the lane's FIFO of its channel, the odd word into a one-entry FIFO
per lane and channel that shares that FIFO's write ingress and goes when the FIFO has no write to
offer. Its acknowledgement returns on the channel's acknowledgement port with register `rd|1`. No
write ingress is added, and FP32 writes see the same ingress, priorities and arbitration as before.

Hazards. A pair write makes both words busy (`f_rf_busy_q` of `rd` and `rd|1`, each cleared by its
own acknowledgement); a D instruction checks both words of every double source and of a double
destination (`pair_hazard`, beside the checks of the named registers) before it is collected and
before it starts; the memory admission unit checks `rs2|1` for FSD and `rd|1` for FLD. So an F
instruction that touches `f[r+1]` after a D write to pair r sees the new odd word, and a D read after
an F write of `f[r+1]` sees the F result. The D start and the FSD source read no longer wait for
every RF write of the partition to drain. Simulation-only checks in `GpuCommonFpRf` (`g_pair_checks`)
assert, per word, that no read is admitted with a write of the word pending and that no write is
enqueued beside a pending write or read of it.

FP32 timing does not change: an FP32 command has no pair source, an FP32 write uses no odd-word
FIFO, and every fabric ingress, collector item and arbitration order of FP32 work is the FLEN 32 one
(the odd-word FIFOs are idle, and the BEATS 1 extra items are never requested). FP32-only programs
run on FP64 hardware cycle for cycle as on FLEN 32 hardware; FP64 operations may take extra cycles
for the second word.

FLD/FSD issue two word-sized requests through the existing common global LSU.
The memory admission unit checks the full eight-byte range/alignment before either request,
then combines load returns and commits one architectural result. This is not
an atomic 64-bit store on the RV32 memory interface.

FP64 runs in every mode of the directed checks. The load channel's write ports follow all
result-channel ports (`TOTAL_LANES+p*4+l`); they carry the FLW word and the FLD pair.
With `WARP_SLICES=2` or `4` a D instruction runs the blocking engine once per beat
(each beat collected separately). Directed coverage: `tests/rtl/gpu_fp64_mix.S`
(the `wbfull4` cases of `run_gpu_fp64_checks.py` for `WARP_SLICES=4`) and the register-pair
rules in `tests/rtl/gpu_fp64_pair.S` (FLD/FSD, FP32 access to either word of a pair, every
conversion, the hazards of the odd word) and the `ODD_*` illegal variants of the built-in program.

The first integration is intentionally conservative: each partition holds its
current D PC-group until all lane arithmetic responses are collected (FLD/FSD
go through the memory admission unit),
and ordinary scoreboards retain ownership of both words of a pair through their RF commits. Other
partitions remain independent. No ROB, speculative retirement, or out-of-order
instruction issue is introduced. Although the common FMA pipeline can accept
one lane operation per cycle, this adapter does not yet overlap multiple D
PC-groups; report that distinction when comparing application throughput.

Unit start priority. Some instructions start only when the partition's FP32, multiply, conversion
and collective units are idle: a D instruction (`d_start`) and FENCE, halts and illegal instructions
(they wait for every operation of the partition to drain). A waiting
one yields like any other blocked instruction (a D instruction without an FP source, FCVT.D.W[U], is
not collected), so other warps could keep those units busy indefinitely. When such an instruction has
every other start condition, memory aside, and waits for those units, it raises one sticky request
(`unit_req_q`, per partition, first requester wins) that holds the admission and the collection of new
FP32, multiply, conversion and collective instructions of the partition until the requester starts, as
the drain request does for memory; replays of collected instructions and later beats of an instruction
in progress are not held. The start then follows within the latency of the admitted work and one round
of the scheduler: the `start` images of `run_gpu_fp64_checks.py` (FCVT.D.W/FCVT.D.WU, FENCE, a halt
and an illegal instruction beside FMA streams) bound each (`START_BOUND`). The store to the host port
also waits for idle units but cannot be starved: while it waits, the memory admission unit holds the
integer operand port, which stops the branches of every other warp's loop.

The reusable directed qualification runs numeric, bank-conflict, mixed FP32/D, register-pair,
fault/illegal (odd specifier included) halt-drain, active-reset and corrupt-reference controls, and
counts elaborated arithmetic instances (banked RF and instruction buffer only since 11-07):

```bash
python3 tools/checks/gpu/run_gpu_fp64_checks.py \
  --out-dir build/<date>/gpu_fp64_checks
```

These checks are not exhaustive RV32D conformance, post-layout PPA, or a claim
of 2 ns timing closure. `ENABLE_FP64=0` remains the original FP32 baseline.
