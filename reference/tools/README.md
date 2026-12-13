# Tools

Research tooling for the RVV / GPU SIMT / MIMD cores (and the archived Carillon SPMD core). Everything here
uses the open-source flow only (Verilator, GCC/LLVM, Yosys/ABC, OpenSTA), with the tools of the configuration
(`tools` of `experiment.json`, read through `lib/experiment_config.py`); raw outputs go to `build/`, run records
and generated figures to `reports/` (not tracked). Commercial EDA scripts and results are not part of the
repository; commercial tools run only on explicit request.

Run tools from the repository root, e.g. `python3 tools/workflows/run_experiment.py check`,
or through the `Makefile` targets.

## Configuration

Every workflow reads the root `experiment.json` (`lib/experiment_config.py`).
A comparison experiment (an entry with an `organization`) states only its
choices, and `lib/fair_point.py` resolves every hardware and memory key of its
rows: `fair_point.rows` gives one single-core configuration per core, task count
and deviation variant, which `workflows/run_experiment.py` validates, plans and
runs (`run_rows`; each row's run directory keeps its configuration as
`experiment.json`). An archived experiment (`archived_*`) overrides the
`defaults` (null removes a key) at the conditions of the archived results it
reproduces. Every entry
point takes `--config` and `--experiment` and runs the active experiment when
none is named (make: `EXPERIMENT=<name>`); a workflow that cannot run the
selected experiment fails with the missing fields instead of choosing another.
The other sections hold the settings of the archived flows (README, "Archived flows": official HPL/HPCG
in `official_hpc`, software-stack tuning), workload definitions, unit-check and SRAM
settings, and where run records go (`recording`). Fixed core parameters derive
from P (`lib/base_profile.py`). Each tool reads a view in the shape it
validates, and each run directory keeps the resolved copy it used, so runs stay
reproducible after the file changes.

### Instruction admission width

The optional top-level `issue_slots` field is the single configuration entry
for instruction admission width on RVV, GPU SIMT and MIMD. It accepts integer
`1` or `2`; `core_overrides.<core>.ISSUE_SLOTS` is rejected. The fair-point
baseline uses one slot with backend decoupling; the comparison resolves each core's
width (`fair_point.ISSUE_SLOTS`: RVV 1, GPU 1, MIMD 2), and a comparison experiment
cannot state it (the earlier MIMD studies name the deviation `mimd_single_issue`).
Two slots allow one load/store instruction and one FP
instruction, including FP32 and FP64, subject to dependencies and backend
capacity. The scope is each RVV frontend, GPU partition or MIMD physical core.
Collector replays, vector/warp beats and memory transactions are not additional
architectural instruction admissions.

### D-side completion slots

The optional key `memory.completion_slots` (a positive integer, default 16) is the single
configuration entry for the D-side completion slots, the request groups a core has accepted whose
response was not taken yet. It sets the top parameter `DCACHE_LSU_SLOTS` of the RVV, GPU and MIMD
tops; `core_overrides.<core>.DCACHE_LSU_SLOTS` is rejected, and so is the key with Carillon selected.
RVV: the one source of the common LSU (its cached engine, or the wide layer with DSIDE 2 and 3). GPU:
`ceil(total / partitions)` slots per partition source with DSIDE 2 and 3, the total in the shared
LSU's cached engine with DSIDE 0. MIMD: the shared LSU of DSIDE 1; with DSIDE 2 and 3 a core's loads
in flight are bounded by its own `LOAD_TAGS` instead and the value has no effect. Omitting the key adds
no parameter, so archived experiments resolve to the same parameter set; an explicit value is recorded
in `root_configuration` (`lib/slots_config.py`).

### Main-memory external bandwidth

The optional key `memory.bandwidth_bytes_per_cycle` (a positive integer, bytes per cycle; omitted: no
limit) is one sustained-bandwidth limit for the main memory of every core and organization. It
sets the top parameter `EXT_BW_BYTES` of the RVV, GPU and MIMD tops, which pass it to every
external-memory model: the cache-less shared LSU (organization A), the data cache's backing model and
the scratchpad's external-memory model (`rtl-common/lsu/README.md`). Read data and write data each get
the rate (a token bucket in bytes that holds at most one beat); a rate of at least the beat width is
cycle-identical to no limit. `core_overrides.<core>.EXT_BW_BYTES` is rejected, and so is the key with
Carillon, with `IDEAL_MEM`, with the MIMD cluster's ideal ports (DSIDE 0) and, for the GPU, with the
serial LSU engine. Each core has one main memory: with the instruction cache (`icache`) its refill beats
draw on the same read budget as the data side's reads (alternating with them while both wait), and its
refill latency is the data side's external-memory latency (`memory.latency_cycles` for the cache-less
LSU, `cache.backing` or `tcdm.backing` of the organization; `lib/icache_config.py`); `icache.backing`
sets only the refill port (`beat_bytes`, `max_outstanding`), and a block that gives the instruction side
its own latency or bandwidth is rejected. With the ideal instruction port (no `icache` block) nothing
changes. Omitting the key adds no parameter, so
archived experiments resolve to the same parameter set; an explicit value is recorded in
`root_configuration.external_bandwidth_bytes_per_cycle` (`lib/bandwidth_config.py`).
Every row of a comparison experiment runs on the research-default main memory, latency 50 and 8 bytes per
cycle (`fair_point.MAIN_MEMORY`; the backing latency of the data cache and the scratchpad is derived from
it): one fixed 64-bit external data port per core, the same for every lane count, which is 0.5 bytes per
FLOP at 8 FP32 FMAs per cycle. The archived experiments (latency 1) and Carillon leave the key out.
The scratchpad configurations with the highest GEMM FMA utilization of each core are experiments of their
own at this condition (64 KiB TCDM and DMA, double buffering, GEMM64 and GEMM128): `mimd_t1_c` and
`mimd_t4_c` (MIMD P8 with SSR and FREP, `gemm{n}tcsf`), `mimd_t4_b` (the same without them, `gemm{n}tc`),
`gpu_p4n32_b_sf` and `gpu_p8n64_b_sf` (GPU with SSR and FREP; 64 threads do not tile N = 64); the RVV
ones are the `gemm{n}tc` rows of the thesis GEMM table (`gemm_local_p4`, `gemm_local_p8`).
The RVV fair point has one request window on every organization: `memory.rvv_load_lookahead` 16 and
`core_overrides.rvv.SCALAR_LOAD_QUEUE` 12 (`RVV_LOAD_LOOKAHEAD` and `RVV_SCALAR_LOAD_QUEUE` of
`lib/fair_point.py`). It is sized for organization A (the cache-less LSU, `DSIDE` 0) at latency 50
(`rvvA_p{4,8}_gemm`, `irregular_rvv_p{4,8}_a`, `irregular_direct_p{4,8}`): with no on-chip data store every
load, scalar or vector, is a line of external memory in flight for the whole latency, and four of each kept
only about 3.6 lines in flight (`gemm{n}pk5` 16% FMA utilization). Their GEMM kernels are `gemm{n}pk5` and
`gemm{n}pk7`, the same block schedule with the A values loaded two k steps ahead
(`tests/assumption1/README.md`). The lookahead also bounds the requests in flight, and `gemm{n}pk7` keeps
about twelve lines in flight: with 8 and 8 both kernels reach 29 to 31%; with 16 and 12 `gemm64pk7` reaches
47% (P8) and 53% (P4), and larger values add less than one point. The synthesis points are the experiments'
synthesis rows (`lib/synth_points.py`), so the synthesized hardware carries the window it simulates on every
organization.
Every run (except on the ideal memory) reports the window's external bytes, counted at the limiters
by the same rule for all organizations: `ext_read_bytes`, `ext_write_bytes` and `ext_bytes_per_cycle`
(data side) and `ext_iread_bytes` (instruction refills) of the window, and the whole-program totals
`ext_read_bytes_program`, `ext_write_bytes_program` and `ext_iread_bytes_program`, in `[measure]` and
`result.json`, and the `external_memory` record (bytes per cycle per direction, the instruction refill
bytes and the limit) in `result.json`; a limited run whose window exceeds the limit fails.
The negative control of a run must measure what the target run measured: the two `[measure]` records are equal
except for the whole-program fields (`*_program`), for every core and program alike
(`lib/sim_results.py`, `same_kernel_measurement`). The run that reports a wrong result executes other code after
the window: it can refill an instruction-cache line the passing path never fetches, stop before a later check
(fewer reads) or poll the completion flags of other harts a different number of times. Every field of the window
is compared.

`fair_point.fair_point(core, p, n, issue_slots=1)` selects the baseline resources;
selecting `2` changes the issue axis without increasing the FMA count or shared
data-memory bandwidth. `fair_point.resolve(core, p, n, organization, deviations)` adds
the comparison's issue width, main memory and organization to it. All three baselines use the decoupled memory backend so
that FP64 backend overlap is available with either admission width (the GPU,
RVV and MIMD cores have no other backend). RVV's additional
e64 streaming path is restricted to legal full-group, unmasked unit-stride
accesses; general memory instructions retain their functional fallback.
Omitted `issue_slots` preserves archived Carillon profiles; the other cores then run their
decoupled single-issue backend. Explicit values appear in plans, resolved hardware profiles and
result records, and distinguish compiled model identities. The legacy
Carillon core does not implement this axis.
The retired backend parameters are rejected: the GPU's `BACKEND_DECOUPLE`, `RF_MEM_DUAL` and
`RF_SPLIT_WRITES` (legacy backend: commit `ce79c6c`) and `BACKEND_DECOUPLE` of the RVV and MIMD
cores (legacy backends: commit `445f6cb`).

Dual-issue RVV and MIMD use two-word instruction supply; GPU requires
`frontend.gpu_fetch_width >= 2` (selected by the named comparison presets) and
retains its existing multiword fetch.
Additional fetch, decode, queues and register-file resources must be included
in resource accounting. Configuration validity alone does not establish RTL
qualification or a performance improvement.

The FP64 kernels run on every current core (`workloads/compiler/fp64_build.py`; MIMD FP64 pairing is
checked by its directed programs). A full FP64 RVV model can take more than 30 minutes to generate and
compile with two build workers, so a run of one needs `simulation.timeout_seconds` of an hour or more.
Resolved `root_configuration.issue_rf_fabrics` records the actual logical
banked-RF clients, including GPU temporal beats and RVV store read
ports, separately from the physical bank-port budget.
The GPU memory-side register-file clients are present in every configuration; FP64 adds no client (the GPU's f
registers are 32-bit words and a double is an even/odd register pair).
Every simulation run freezes its C++ harness and repository-local include dependencies into the run
directory. A model's `model.json` records its build identity (tools/lib/model_identity.py): the Verilator
command with the digest of every input file (staged RTL, extra and ideal-memory sources, the frozen harness
and its includes), the tool versions and the build environment. `--reuse-model-root` compares that identity
in full and the binary's digest, so a changed header, probe source, C flag or tool cannot silently reuse an
older model; a `model.json` without an identity is never reused.

### RVV hardware-N qualification

`checks/rvv/run_rvv_spike_checks.py --hw-elements N` runs an independent
Spike comparison at `VLEN=32*N`. `--n-axis-directed` covers SEW/LMUL/VL
boundaries, mask scans, bounded whole-register/index buffers, and permutes
whose sources cross eight physical tiles. `--zvf-directed` covers masked and
unmasked half/BF16 conversions and widening BF16 FMA: the SEW/LMUL/VL boundary
cases, then every conversion and the BF16 FMA in all five rounding modes over
halfway, overflow, underflow, tininess-boundary and NaN sources, and flag
isolation (one class of exceptional values, active or masked off, so `fflags`
must equal that class's flags or stay clear), and `vfwmaccbf16.vf` with an f
register that does not NaN-box a 16-bit value. `--fp-reduction-directed` covers
`vfredusum`/`vfredosum` at SEW 32 and 64 in all five rounding modes where the
inactive elements and an empty reduction decide the result: signed-zero sums
with masked or tail elements, `vl = 0` with a signaling-NaN seed, no active
element with a NaN-payload seed, signaling NaNs only in masked-off elements
(`rvv_n_axis_programs.FpReductionPrograms`; their inputs make every summation
order exact, so `vfredusum` is kept). `--estimate-directed` covers
`vfrec7.v`/`vfrsqrt7.v` at SEW 32 and 64 in all five rounding modes: the
`vfrec7` overflow of subnormal operands below 2^-(B+1) (infinity or the largest
finite value by mode, with OF and NX), subnormal operands and results at the
exponent bounds of both tables, and zeros, infinities and NaNs, one class per
program so that `fflags` isolates it (`rvv_n_axis_programs.EstimatePrograms`).
`--int-div-directed`
covers the sequential vector integer divide: `vdivu`/`vdiv`/`vremu`/`vrem` at
SEW 8 to 64, `.vv` and `.vx`, masked and unmasked, with `vl` not a multiple of
the lane count, division by zero and signed overflow in every program
(`rvv_int_div_programs.py`). An existing model may
be reused with `--binary` only when its hardware parameters match exactly.

`checks/rvv/run_rvv_load_mlp_checks.py` checks the vector loads that the load unit keeps in flight
(RVV-RTL/README.md, "Vector loads in flight"): directed programs of `rvv_load_mlp_programs.py` with an exact
in-program oracle (indexed loads with 8- to 64-bit indices at LMUL 1 to 8, masked and partial unit-stride and
strided loads, a faulting element's `vstart`, `mtval` and written prefix, masked-off faulting elements, the
TCDM and the DMA register window), on the scratchpad and the Direct organization, and a bound on K
independent indexed loads of B request groups on each: Direct, below half of their request groups served one
after another; Local, where every element is one external word read, below the time of those word reads served
eight at a time (the DMA's budget, which the memory used to impose on the cores' reads as well; the memory has
no request cap: `rtl-common/tcdm/README.md`, "External memory"); `--reference-source-root` also compares the
final memory with another tree's models. `checks/rvv/run_rvv_fence_checks.py` checks FENCE on the data-cache organization:
the encodings, FENCE.I illegal, and the external-write order of a store after FENCE, with a negative control
without it.

The shared divider itself (`Common_intDiv`) has a unit check at widths 8 to 64,
`checks/common/run_common_int_div_checks.py`, and the 64-bit element unit is
checked together with it by `checks/rvv/run_rvv_int64_element_checks.py`.

`checks/rvv/run_rvv_n_axis_checks.py` supplies scalar oracles and corrupted
expectations for arithmetic restart, EEW64 indices, whole-register restart,
and an indexed-load fault in a later eight-tile block. These complement the
configured RV32 Spike, which rejects EEW64 indices and nonzero arithmetic
`vstart`; its mapped fault boundary also differs from the RTL memory range.
`tests/assumption1/run_rvv_fp_capture_mask.py` independently checks the compact
FP32 capture boundary against global mask bits through the maximum legal LMUL.

Every word of the output region, `fflags` included, must match Spike; there is
no tolerated difference. The converter itself (`Rvv_fp16Convert`, HardFloat: the
recode, round and unpack steps that the vector unit runs in helper stages 1 to 3)
has a unit check, `checks/rvv/run_rvv_fp16_convert_checks.py`: every binary16 and
bfloat16 widening, a class-exhaustive narrowing set and random narrowing inputs
in all five rounding modes and round-to-odd (`--exhaustive`: every FP32
encoding) against an exact integer reference, which an exact rational model
cross-checks, with mutants that must fail. The hand-written FP units have unit
checks of the same kind: `checks/common/run_fp_helper_checks.py` checks
`Common_fpHelper` (sign injection, FCLASS, FEQ/FLT/FLE and FMIN/FMAX of every
core) on every ordered pair of an edge set and on random pairs for every
operation code (`--exhaustive`: every FP32 encoding against six partners), and
`checks/rvv/run_rvv_fp_estimate7_checks.py` checks the FP32 `vfrec7`/`vfrsqrt7`
unit `Rvv_fpEstimate7` against the specification's algorithm with both tables
derived from their definition, on every sign, exponent and table index in all
five rounding modes (`--exhaustive`: every FP32 encoding). Cycle counts describe
the supplied simulation harness; neither tool establishes clock frequency, SRAM
area, or peak performance.

## Image guard

Every core implements RV32I (FENCE included) with Zmmul (multiply, no integer
division), F, D and Zicsr, without A and C; the SPMD cores add Zifencei, the RVV
core adds V and has no Zifencei (its ISA string `RVV_MARCH`, `rv32ifdv_zicsr_zmmul`,
and RVV-RTL/README.md, "FENCE"). Every builder of an
experiment or workload image (`lib/kernel_images.py`, `workloads/compiler/`)
gives the image's disassembly to one guard, `kernel_images.check_image_isa`,
which fails the build on an instruction outside the ISA of the image's core:
the M divisions, A, C, another OP or shift encoding, a MISC-MEM encoding other
than FENCE and FENCE.I, FENCE.I on RVV, and V on GPU, Carillon and MIMD. It
judges the encoding, so it also catches an instruction that came in with a linked library member built for another `-march`. Words that the
assembler marked as data are skipped. `checks/common/run_image_isa_guard_checks.py`
builds accepted and rejected programs for every core;
`tests/assumption1/test_image_isa_guard.py` covers the decoding.

The GPU and MIMD cores keep FP64 values in even/odd pairs of 32-bit f registers (an odd register in a
double position is an illegal instruction; `MIMD-RTL/README.md`). Their FP64 programs
(`workloads/compiler/fp64_build.py`, also the reduced HPC programs of `hpc_build.py`) are therefore built
with GCC for the `ilp32` ABI with the odd f registers reserved (`-ffixed-f1 ... -ffixed-f31`), runtime
objects included, and the FP64 audit (`workloads/compiler/fp64_isa.py`) rejects any odd f register and any
ELF float ABI other than `ilp32` in their images. RVV and Carillon keep clang with `ilp32d`. The FP32
kernel images (`lib/kernel_images.py`, `ilp32f`) are not affected.

A program that divides integers by a variable gets software division: the
kernel and compiler-workload links name `kernel_images.integer_runtime`, a
static library of the reviewed helpers of
`workloads/runtime/official/integer_helpers.c` compiled as plain RV32I for the
image's ABI (the installed RV64 Linux toolchain has no RV32 libgcc). An image
that calls no helper is unchanged by it.

## Run records

Every completed RTL simulation of `make sim`, the official HPL/HPCG RTL runners
and the software-stack campaign appends one CSV row to `reports/log.txt` (core,
experiment or mode, benchmark, the variant: for `make sim` the result's row, `row_name` of
`workflows/run_experiment.py`, which also names its run directory and identifies it in `cycles.csv`,
cycles, status, run directory).
A new invocation first moves the previous rows to `reports/records.txt`, which
also keeps the older records. Only runs under `build/` are recorded.

## Synthesis with SRAM macros

`make synth` / `workflows/run_experiment.py synth` synthesize every architecture of the experiment,
the MIMD cluster included, with the open flow (Yosys, ABC, OpenSTA) and, by default, with SRAM macros:

- macros: the instruction- and data-cache data arrays and the TCDM banks are black boxes; their
  area comes from the macro area table (`lib/sram_area_model.py`: a fitted model, replaced shape by shape
  by a file of measured macros given as `synthesis.macro_area_table` or `--macro-area-table`). All of
  them are single-port with a synchronous read; the open questions for an SRAM compiler are their write
  masks (byte strobes of the data-cache data and the TCDM banks) and the wide words (256 bits). The
  configured file (`defaults.synthesis.macro_area_table` of `experiment.json`)
  `synthesis/macro_areas_openfinram_asap7.json` gives every shape of the synthesis points as
  a composition of verified OpenFinRAM ASAP7 macros (outline area, glue logic not included;
  `synthesis/compose_sram_macros.py`);
- cache tags, register files, FIFOs and buffers stay flip-flops;
- the memory models (`CommonIcacheBacking`, `Common_dcacheBacking`, `Common_l2Model`) are excluded from
  the area and listed with their instance paths;
- each run writes `<design>_area.json` and the tables in `summary.md` (in the run's report directory):
  standard-cell area, macros by shape, excluded models, total;
- `synthesis.macro_mode: "off"` (or `run_yosys_synth.py` without `--macro-mode sram`) maps every array
  to standard cells, the earlier flow. A design without caches or TCDM is the same in both modes.
  `"all-arrays"` is a comparison that also black-boxes the cache tags.

Yosys runs with one worker thread (`YOSYS_MAX_THREADS=1` unless the environment sets it): with its
default thread pool the installed build is not reproducible from run to run and occasionally drops live
logic (`synthesis/ASAP7_WORKFLOW.md`, section "Reproducibility: one Yosys thread").

`lib/synth_points.py` lists the synthesis points (the experiments' synthesis rows), `synthesis/list_sram_macros.py`
lists their macro shapes for the SRAM compiler, and `synthesis/stage_sources.py --macros` stages the
sources, black-box stubs and macro manifest for a commercial flow without running one. All three use the
macro mode of the row's own synthesis (`run_experiment.synth_macro_mode`: `sram`, or `sram-rf` for a row
with `rf.storage` `"sram"`, whose register-file arrays are macros too). Details and
commands: `synthesis/ASAP7_WORKFLOW.md`, section "Synthesis with SRAM macros (macro mode)".

## Layout

| Directory | Contents |
| --- | --- |
| `workflows/` | Entry points: `run_experiment.py` (`make sim/synth/config-check/config-plan`; `synth` is the whole-core synthesis and timing of every row of an experiment), `run_rvv_experiment.py` (standalone RVV ISA development), the archived `run_official_hpc.py` (official HPL/HPCG on the host), `run_official_hpc_rtl.py` and `run_official_hpc_campaign.py` (official HPL/HPCG on the RVV and Carillon RTL), `run_detached_job.py` (SSH-independent, stoppable process trees) |
| `synthesis/` | `run_yosys_synth.py` (Yosys/ABC mapping and OpenSTA for the RVV and GPU cores, the MIMD cluster and the archived Carillon core; flip-flops keep their RTL register-bit names, so STA paths name RTL state; `--macro-mode sram` black-boxes the SRAM macros and the memory models and reports standard-cell, macro and total area, `--flow elab` only elaborates), `list_sram_macros.py` (macro shapes of the synthesis points for the SRAM compiler, from elaboration), `compose_sram_macros.py` (those shapes composed from verified OpenFinRAM ASAP7 base macros, written as the opt-in measured-macro file `macro_areas_openfinram_asap7.json`), `stage_sources.py` (staged sources of one design for simulation and synthesis; `--macros` adds the black-box stubs and the macro manifest for a commercial flow, which it never runs), `analyze_timing_paths.py` (re-runs STA on a finished run and groups every violating endpoint's worst path by RTL register, with logic depth), `prepare_rvv_full_sources.py`, `setup_asap7.py` and `merge_asap7_liberty.py` (ASAP7 collateral), `abc_new_fast.script`, `ASAP7_WORKFLOW.md` |
| `checks/` | Directed RTL qualification, by core: `rvv/` (V 1.0 development, FP64, common RF/collector, and `run_rvv_kernel_isa_checks.py`: the instructions of the batch-1 kernels at an experiment's hardware point), `gpu/`, `carillon/`, `mimd/` (MIMD core and cluster against Spike, thread axis, D-side organizations, riscv-tests, kernels, cycle identity with a reference tree, storage list), `icache/` (shared instruction cache: lockstep reference model, trace replay study, storage list), `dside/` (D-side port layer: lockstep reference model, port layer on the data cache, negative controls), and `common/` (shared FP64/integer/RF/LSU units, operand collection, the archived official HPL/HPCG runtime and numerical controls) |
| `reporting/` | `export_official_hpl.py`, `export_hpl_diagnosis.py` (report data sets from verified runs), `plot_theoretical_scaling.py`, `plot_area_cycles.py` (archived P4 area–cycle trade-off per workload with the non-dominated set) |
| `lib/` | Shared modules (below) |
| `maintenance/` | `clean_generated.py` (`make clean-plan` / `make clean`), `project_storage.py` (Verilator PCH cache pruning) |

## Shared library (`lib/`)

| Module | Role |
| --- | --- |
| `experiment_config.py` | Loads `experiment.json`, the selected experiment (a comparison experiment's choices checked by `fair_point.check_choices`) and its per-workflow views |
| `base_profile.py` | Fixed core parameters of P8/P16, derived from P |
| `repo.py` | Repository root, SHA-256 digests, logged command execution (`run`, `execute`); generated images go to `reports/material/` |
| `kernel_images.py` | Images of the classic FP32 kernels (GEMM/reduction/FMA, stable softmax), of the batch-1 kernels (`tests/assumption1/batch1_kernels.c`: GEMV, GEMVT, triangular solve, random forest, k-means, GELU, layer norm; fixed-seed data, bit-exact references, a bit-exact model of the custom EXP, the faithful FP32Exp), of the desynchronized SPMD kernels (`tests/assumption1/desync_kernels.c`: blocked imbalanced AXPY and gather, irregular CSR SpMV, pointer chasing) and of standalone assembly tests, with host oracles' input data |
| `sim_results.py` | Symbol addresses, output memory, completion/measurement lines and the classic, batch-1 and desynchronized kernels' host oracles |
| `irregular_kernels.py` | The irregular kernels (gather, CSR SpMV) on the organizations: the tile rule of the scratchpad kernels `gather{n}tc`/`spmv{n}tc` for the shared mapping and for the private one (`spmd_tile_params` with the request sources: one part of every chunk per region; the gather table and x resident in every region where they fit, otherwise read through the external aperture), the record of the choice (`scratchpad_tiles`, the image's `tiles.json`: sources, region size, broadcast, `table_resident`), the image builder (`compile_irregular`) and the analytic checks of the measured window (`dma_transfers` per chunk and source, with one copy of a resident operand per source or one with broadcast; `window_external_accesses`; `validate_tcdm_window`: exact FMA count, DMA beats and external accesses) |
| `asic_profile.py`, `load_policy.py`, `fp_resources.py`, `memory_config.py`, `common_rf_config.py` | Hardware profile loading and validated configuration contracts |
| `fair_point.py`, `issue_config.py` | The comparison resolver (`resolve`, `rows`): decoupled RVV/GPU/MIMD baseline resources, the comparison's issue widths, the research-default main memory, the data-memory organizations, the named deviations and the choices a comparison experiment may state; the optional `issue_slots=1/2` admission-width axis; baseline selection is distinct from archived RTL defaults |
| `slots_config.py` | The optional `memory.completion_slots` key (D-side completion slots per core) and its `DCACHE_LSU_SLOTS` top parameter |
| `bandwidth_config.py` | The optional `memory.bandwidth_bytes_per_cycle` key (data-side external bandwidth), its `EXT_BW_BYTES` top parameter and the window's external-bytes record |
| `icache_config.py` | The optional `icache` block (instruction cache), its `ICACHE_*` RTL parameters (GPU: `gpu_icache_params`) and the refills' main-memory latency (`bind_main_memory`) |
| `verilator_limits.py` | Verilator limits that legal configurations exceed (`--replication-limit` for the GPU collector with WARP_SLICES 4 and 6 or more slots) |
| `build_layout.py` | Dated result directories and `build/latest/` links |
| `verilator_cached.py`, `tool_sources.py` | Content-addressed Verilator build cache; static Python dependency closure for frozen tool snapshots |
| `process_tree.py` | Atomic JSON publication and ownership of a worker's process tree |
| `yosys_cells.py` | Elaborated instance hierarchy from Verilator's linked JSON |
| `sram_arrays.py` | Registry of the SRAM leaf arrays (`*Sram` modules, `rtl-common/sram`): file, ports, defaults, whether the main synthesis flow makes the module a macro (`default_macro`), and the shape of an instance (words, bits, read/write ports, write-mask granularity, sync or combinational read) from its parameters; black-box options for `read_slang` |
| `sram_area_model.py` | The macro area table: the fitted single-port model with its multi-port rules, and an optional JSON file of measured macros that replaces it shape by shape (words, bits, ports, write-mask granularity) |
| `synth_blackbox.py` | Black boxes of the synthesis macro mode: the SRAM macros of the registry and the memory models (`MEMORY_MODELS`), per-shape stub modules bound before `hierarchy`, the stub Liberty view for OpenSTA, and the area accounting (standard cells, macros by shape, excluded models, total) |
| `synth_points.py` | Synthesis points: the synthesis rows of the experiments (`run_experiment.plan`), named `<experiment>/<row>` (for example `comparison/gpu-p8-n32`), each distinct synthesis run once, with its configuration and synthesis profile; no point of its own |
| `bench_log.py` | Run records (`reports/log.txt`, archived to `reports/records.txt`) |

## Conventions

Timing-repair validation tools:

- `checks/common/run_timing_selection_checks.py`: old/new RF arbiter SAT cuts and
  optional ASAP7 STA; `--partition-pointer` covers every cursor encoding separately.
- `checks/carillon/run_reservation_timing_checks.py`: extracted allocator SAT,
  seeded larger lockstep tests and optional isolated STA.
- `checks/common/run_timing_model_comparison.py`: immutable old/new RTL archives,
  identical kernel harness/images, numerical/negative checks and cycle deltas.

- Tools never edit RTL. Runs freeze their inputs (source, model and image hashes)
  before and after execution and fail on drift.
- A passing check qualifies only the stated scope; docstrings say what is not claimed.
- Positive runs are paired with negative controls (corrupted outputs or images)
  wherever a checker could otherwise pass vacuously.
