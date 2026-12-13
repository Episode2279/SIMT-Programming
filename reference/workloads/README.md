# Compiled ML and HPC workloads

**Archived** (README, [Archived flows](../README.md#archived-flows)): the first-round compiled
workloads, the IREE/Turbine path, the official HPL/HPCG port and the software stack below run only in
the archived experiments, on RVV, GPU and Carillon; MIMD was never connected. The current kernel images
come from `tools/lib/kernel_images.py` and, for the FP64 kernels, `workloads/compiler/fp64_build.py`.

This directory connects small, static FP32 workloads to the existing RVV, GPU
SIMT and Carillon RTL comparison runner. The first round supports **PyTorch
GEMM32** and **PolyBench-derived Jacobi 2D**, with immutable input-derived host
checks and deliberately corrupted target-reference controls.

## Software-stack roadmap

The [three-architecture software-stack plan](software_stack/README.md) records the
proposed RVV BLIS/microkernel path and a shared OpenCL C frontend with separate
GPU SIMT and Carillon SPMD execution backends. It defines staged qualification,
synchronization limits, numerical contracts and comparison accounting. This is
a roadmap, not a claim of implemented OpenCL support; existing workflows remain
unchanged.

## Run the first round

From the repository root, using the configured tools (`tools.clang`, `tools.riscv_prefix`,
`tools.verilator`):

```sh
# One-time local CPU-only dependency setup; downloads require network access.
python3 workloads/toolchain/bootstrap.py

# Validate without invoking a compiler, simulator or EDA tool.
make config-check EXPERIMENT=archived_workloads_first_round

# Build and run both workloads on RVV, GPU and Carillon.
make sim EXPERIMENT=archived_workloads_first_round
```

The `archived_workloads_first_round` experiment of [experiment.json](../experiment.json)
uses P8/N8, B8 with 3R1W per bank, the decoupled operand collector, native K0,
NON_BLOCKING loads, a 16-byte common LSU transaction, L1 and Q4. RVV uses e32/m1,
GPU uses two four-lane execution partitions with one warp each, and Carillon uses
eight threads. `experiment.json` and its original three kernels are unchanged.
`make sim` does not synthesize hardware or contact commercial EDA.

Results appear under `build/sim/<date>/experiment-sim-*/`. Each core directory
contains `images/`, target positive/negative logs, independent output checks,
per-workload `result.json`, and a retained Verilator model. The root run stores
its frozen configuration, resolved profiles and summary. Images include the
exported graph, normalized MLIR, generated C, target LLVM IR, ELF/disassembly,
input/reference data and a hashed compiler manifest.

Compile one target image without RTL simulation:

```sh
python3 -m workloads.compiler.build --workload torch_gemm32 --core rvv \
  --tasks 8 --physical-lanes 8 --out-dir build/workloads/my-compile
```

The definition comes from `--config` (default: the repository's experiment.json, any of its
`workload_definitions`; a frozen run copy gives the definitions it carries). Use a new output directory
for each compilation; existing image directories are not silently overwritten. Select `hpc_jacobi32`
and/or `gpu` or `carillon` for the other cases. Other shapes can be declared in a new validated manifest; they are
not automatically qualified by the first-round results.

## Parallel IREE/Turbine workflow

This separate workflow executes **IREE-generated arithmetic kernels** on all
three architectures, with explicit output ownership and a small static-dispatch
runtime. It does not use the first-round C/intrinsic arithmetic generator and
does not port the complete IREE VM/HAL runtime. The existing `make sim`,
`make synthesis`, `experiment.json` and first-round workload paths are unchanged.

```sh
# One-time isolated, pinned CPU-only IREE/Turbine installation.
python3 workloads/toolchain/bootstrap_iree.py

# Fresh exports, host checks, target compilation, native Verilator models,
# and RTL positive/negative checks. Always choose a new output directory.
.workload-iree-env/bin/python -m workloads.compiler.iree_parallel \
  --out-dir build/workloads/iree-parallel-example
```

The default matrix is **three architectures × N8/N16/N32 × two workloads × two
tiling variants = 36 points**, using input seed 11; each point runs both a positive
test and a deliberately corrupted-reference negative control. This describes the
requested matrix, not a guarantee that a run passed: check its final
`results.json` status and individual records. `--tasks`, `--cores`, `--cases`,
`--variants`, `--seeds` and `--jobs` select subsets; `--seeds 11 29 97` adds
independent input qualification. These commands use Verilator only: they neither
modify RTL nor run synthesis or commercial EDA.

| Workload | Fixed FP32 computation | Useful work |
|---|---|---|
| `gemm32` | `A[32,32] @ B[32,32]` | 32,768 FMA, or 65,536 FMA-equivalent FLOPs |
| `mlp32` | Batch 32; `Linear(8,32) → ReLU → Linear(32,32)` | 40,960 FMA; separately, 2,048 bias additions and 1,024 ReLU comparisons |

The larger MLP is a new workload, **not** the earlier batch-four `tiny_mlp`.
Its immutable weights are stored in the same contiguous `(input features,
output features)` layout on all
three targets; the original PyTorch `nn.Linear` graph remains the independent
oracle. `model.pt2` records that oracle, while `compiled_model.pt2` and
`turbine.mlir` record the equivalent, layout-adjusted compiled graph.

P stays at eight physical execution lanes; N has architecture-specific meaning:

| Architecture | N8 / N16 / N32 mapping |
|---|---|
| RVV | One scalar control hart; vector element capacity capped at N, FP32 VL ≤ N and LMUL ≤ N/8 with 256-bit vector registers |
| GPU SIMT | N logical threads, or W2/W4/W8 four-thread warps, scheduled over the unchanged P8 datapaths |
| Carillon SPMD | T8/T16/T32 independent thread contexts scheduled over the unchanged P8 datapaths |

IREE tiles only the output dimensions: each task performs its output's complete
K reduction, with **no split-K**. The compiler flattens output tiles into a
column-fastest workgroup ID. GPU/Carillon assign IDs cyclically as
`tid + k × N`, giving adjacent threads adjacent output columns; RVV executes
one vector-width tile per workgroup invocation. Actual workgroup-ID reads,
disjoint ownership, emitted grids and RVV vector configurations are audited.

`baseline` computes one row segment per output tile; `reuse2` computes two rows and
reuses the same B/weight values across their accumulators. The same row-tiling
change applies to all three architectures: scalar tiles are `1×1` versus `2×1`,
and RVV tiles are `1×N` versus `2×N`. GPU and Carillon share the same
scalar arithmetic object; RVV uses an N-capped vector object. Every target is
compiled with scalar Zmmul and without the M divisions (no core has an integer
divider); generated objects are checked against the supported subset rather than
enabling extra RTL features.

The comparison profile disables vector permutation, including `vid.v` and mask
prefix operations in this RTL. Some non-divisible N8 output tiles therefore
fail the compiler ISA audit before simulation; they are not qualified by the
main GEMM32/MLP32 matrix. Wider constant-VL tails and scalar idle-worker cases
have separate directed checks. Do not infer arbitrary-shape or full-RVV support
from these fixed graphs.

Each participating hart receives a private **1 KiB stack**, including a 64-byte
sentinel guard. The linker checks tensors, metadata and all thread stacks against
the 64 KiB data region; memory capacity is not expanded. Per-thread
completion counts, all outputs, stack guards and the matched negative control
must pass. Empty workers still participate in synchronization.

The marked interval spans the first participant's start through the last
participant's end. Library lookup and dispatch preparation occur **before** the
interval; task-dispatch loops, completion bookkeeping and graph barriers are
**inside** it. Startup and final numeric checking are outside. Thus the results
measure generated software, runtime and architecture together, not isolated
arithmetic latency or a pure hardware ranking. MLP's two dispatches synchronize
before the second layer consumes the first layer's output.

Reuse a completed export and verified models from the example run:

```sh
.workload-iree-env/bin/python -m workloads.compiler.iree_parallel \
  --frontend build/workloads/iree-parallel-example/frontend \
  --model-root build/workloads/iree-parallel-example/models \
  --out-dir build/workloads/iree-parallel-repeat
```

The model directory must contain the selected `{core}-p8-n{N}` subdirectories.
A native model is reused only when the build identity recorded in its
`model.json` (RTL, parameters, the frozen harness with its local includes,
C flags and tools; `tools/lib/model_identity.py`) equals that of the requested
build. Frontend objects, staged RTL, profiles and image artifacts are
hash-verified; stale evidence is rejected. The run retains `images/`, `runs/`,
per-N configurations, compiler manifests, positive/negative logs, memory dumps
and per-point measurements. Image generation is serialized around PyTorch's
shared deserializer; RTL simulations can run concurrently.

After a complete 36-point PASS run, export CSV and measured line charts:

```sh
python3 -m workloads.analysis.iree_parallel_report \
  --results build/workloads/iree-parallel-example/results.json \
  --out-dir reports/new/iree-parallel-example
```

The exporter plots marked cycles, useful FMA/cycle and LSU line transactions
against N, using solid baseline and dashed `reuse2` curves. It verifies input
provenance and requires the complete selected-seed matrix; failed or incomplete
batches cannot supply performance points. Optional `--history <results.json> [...]`
records excluded historical batches without deleting or merging them.

## What the first-round make workflow compiles

The ML path is:

```text
PyTorch module and deterministic FP32 inputs
    -> torch.export ATen graph
    -> project-specific static matmul translation to Linalg MLIR
    -> mlir-opt validation and normalization
    -> strict extraction of the supported operation from the normalized MLIR
    -> architecture-specific generated C and intrinsics
    -> target LLVM IR -> Clang RISC-V object -> GNU link -> RTL memory images
```

The normalized Linalg module is **also** lowered through MLIR to LLVM, compiled
as a host shared library and executed against PyTorch. This independently checks
the frontend's translation. The target branch uses a narrow semantic-IR/C bridge;
it does not claim direct general-purpose MLIR-to-custom-GPU lowering. The project
does not use the optional IREE path, torch-mlir, TensorFlow, CUDA, or a model
runtime on RTL in this first-round target path.
Only a single static rank-two FP32 matmul graph is supported; additional graph
operators, dynamic shapes and other dtypes are rejected.

The HPC path starts with a validated Jacobi semantic description and shares the
C/intrinsic generator, LLVM backend, runtime, image builder and result checker.
It does not pass through PyTorch. GPU and Carillon run RISC-V scalar/SIMT code,
not NVIDIA PTX. GNU tools assemble startup, link and produce memory images;
LLVM generates the workload's machine code.

## Workload contracts

| ID | Algorithm | Useful arithmetic | Mapping |
|---|---|---|---|
| `torch_gemm32` | FP32 `C=A@B`, 32×32×32, zero initial accumulator | 32,768 fused FMAs = 65,536 FLOPs | RVV vectorizes adjacent output columns; threaded cores distribute linear output indices cyclically |
| `hpc_jacobi32` | FP32 32×32 five-point stencil, 4 time steps, two sweeps per step | 7,200 interior updates × 5 FLOPs = 36,000 FLOPs | RVV vectorizes interior row segments; threaded cores distribute interior cells and synchronize after every sweep |

GEMM uses explicit FP32 FMA. Jacobi performs four separately rounded additions
and a multiplication by `0.2f`, preserving the initialized boundary of each of
its two grids. Both use `atol=2e-5`, `rtol=2e-5` and reject nonfinite outputs.
Fast-math, implicit FMA contraction and automatic vectorization are disabled;
RVV vectorization and threaded work assignment are explicit. See
[HPC provenance](hpc/PROVENANCE.md) and [runtime rules](runtime/README.md).

Kernel timing runs from the first participant's start marker to the final
participant's end marker, including marker overhead. It includes Jacobi's
initial copy and software barriers, but excludes final output checking.
GPU and Carillon use the same correctness-first software phase barrier; its
polling traffic and scheduling interaction must be separated before drawing
optimized-HPC architecture conclusions. No loop tiling or automatic tuning is
included in this first compiler version.

The host checker recomputes results from immutable canonical inputs instead of
trusting target `expected[]`. Each negative control changes the last expected
word to a large finite value and must report exactly that failing index while
preserving the positive run's output and measured cycles. Static stack reports,
data-image fit and forbidden GOT sections are checked before execution. The
64 KiB target memories and existing 512-byte per-thread stack are not enlarged.

## Layout and verification

| Path | Purpose |
|---|---|
| `manifests/` and `registry.py` | Fixed workload identities, dimensions, numeric contracts and validation |
| `ml/` and `compiler/frontend.py` | PyTorch model, export and narrow ATen/Linalg frontend |
| `compiler/backends.py` and `compiler/build.py` | Shared mappings, LLVM compilation, image/provenance generation and result checks |
| `compiler/iree_verify.py`, `compiler/iree_end_to_end.py` and `runtime/iree/` | Legacy upstream probe and single-hart compiler/ABI compatibility checkpoint |
| `compiler/iree_parallel*.py` and `runtime/iree_parallel/` | Controlled distributed IREE kernels, per-hart runtime, P8/N8–N32 RTL qualification and baseline/reuse2 experiment |
| `analysis/iree_parallel_report.py` | Strict completed-result aggregation, CSV export and measured performance/traffic figures |
| `hpc/` | Jacobi semantic builder, independent Python/C references and source license |
| [`software_stack/`](software_stack/README.md) | Opt-in BLIS/RVV and shared OpenCL C AOT backends for official HPL/HPCG; qualification and full-program status are reported separately |
| `runtime/` | Local startup/linker/helpers/image packer/RTL harness, original-source provenance and measurement contract |
| `toolchain/` | Separate pinned CPU-only bootstraps for the first round and the optional IREE probe |
| `tests/` | Mapping/compilation tests and cross-checked HPC references |

```sh
python3 -m unittest discover -s tests/assumption1 -p test_workload_registry.py -v
python3 -m unittest discover -s workloads/tests -v
.workload-env/bin/python -m unittest workloads.compiler.test_frontend -v
.workload-iree-env/bin/python -m unittest workloads.tests.test_iree_verify -v
python3 -m unittest discover -s tests/assumption1 -p test_root_experiment.py -v
```

Local dependencies occupy approximately 1.2 GB in ignored `.workload-env/` and
`.workload-toolchain/` before the optional 1.3 GiB IREE environment; the latter
includes the downloaded MLIR package. They are
separate from generated build results and require neither sudo nor CUDA. See the
[toolchain instructions](toolchain/README.md) for host prerequisites and pinned
versions. This initial supported subset is a starting point for larger operator
graphs and HPC cases, not yet a general ML compiler or the complete design-space
workload suite.
