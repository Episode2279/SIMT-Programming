# Target software backends

**Archived** (README, [Archived flows](../../README.md#archived-flows)): the software stack builds images
only for RVV and Carillon; the GPU and MIMD cores keep FP64 values in even/odd f-register pairs, so their
images must be `ilp32` with the odd f registers reserved, which this OpenCL path through Clang cannot
produce, and the official builders refuse them. MIMD was never connected. The GPU rows below describe the
stack before the register pairs.

This opt-in implementation follows the software-stack plan.
It leaves the existing official benchmark ports, production runtime, RTL and
default Make targets unchanged. Compilation happens on the host; the official
solver, kernels and checks execute on the target RTL.

## Implemented scope

| Path | Implementation | Deliberate limits |
| --- | --- | --- |
| RVV | Plain C kernels vectorized by LLVM 20 only (output index innermost, `vsetvli` strip-mining); no intrinsics, no BLIS | Some emitted vector instructions still await RTL qualification (see *RVV audit status*); SYMGS stays scalar by the compiler's choice |
| GPU | Actual OpenCL C source, LLVM 20 AOT compilation with the same kernel flags as RVV, target work-item launcher | Existing SIMT scheduling and partition resources remain unchanged |
| Carillon | The same OpenCL C source and launch contract | Existing independent-thread scheduling remains unchanged |
| HPL | CBLAS wrappers for COPY, AXPY, SWAP, SCAL, GEMV, GEMM and GER | TRSM retains the whole scalar routine and its dependency order; small operations use per-core direct-path thresholds |
| HPCG | SpMV, WAXPBY, dot-product operand products, multicolor SYMGS and the optimized MG V-cycle | Dot products accumulate in the original order; coloring is upstream's greedy algorithm, identical on all cores; the reference timing phases keep the upstream `_ref` kernels |

The OpenCL path is a **reviewed OpenCL C 1.2 kernel subset with a custom AOT
backend**, not a complete OpenCL host runtime, PoCL integration, CLBlast port or
conformance-certified device. It supports the fixed kernel registry in `abi.h`,
not arbitrary user-supplied OpenCL programs.

### Execution contract

- One-dimensional NDRange, zero global offset, one active launch, at most one
  cooperating group per set of resident contexts. Workers execute successive
  logical work-items without a generic BLAS call per element.
- ABI v2: the BLAS/HPCG kernels are **grid-stride loops**. Work-item `g` owns
  outputs `g, g+G, g+2G, ...` for global size `G`, so every output still has one
  owner and its original accumulation order. The adapters launch one work-item
  per resident context (`G = local_size`); offsets advance by strides, and GEMM/GER
  decompose the output index once per work-item instead of dividing per output.
  IDS/REDUCE keep one work-item per element.
- ABI v3 appends the SYMGS color row list and diagonal-pointer array, and the
  GEMM column count (`n = m*cols`, checked at launch), so column loops need no
  division.
- `global_size` is a multiple of `local_size`; kernels guard the logical element
  count to support padded tails. A zero-sized launch is a valid no-op; a
  nonzero output count with zero work-items is rejected, as are GER with `m <= 0`
  and GEMM whose `n != m*cols`.
- GPU/Carillon compile **every** target source (official framework, runtime,
  libc, adapters, kernels) for each core's implemented scalar ISA
  (`rv32ifd_zicsr_zmmul`, from the FP64 audit table), in both reference and
  parallel modes, so the multiplier counted in the core area is used. RVV compiles
  its scalar sources for `rv32ifd_zicsr_zmmul` (vector sources add V).
- Kernel code is **compiler-generated only**: no intrinsics, no manual register
  blocking or unrolling. Every target source of all three cores is compiled by
  one LLVM (20.1.8, `tools.clang` of the configuration, whose path every image
  manifest records). The kernel translation units (`kernels.cl` on GPU/Carillon,
  `rvv_kernels.c` on RVV) share `-O2 -fvectorize -fslp-vectorize
  -funroll-loops`; framework, runtime and launchers keep the builder's `-O1`.
  Each programming model uses its standard form of the same algorithm: one
  output per work-item for OpenCL; output index innermost for the vectorizer
  (partial sums of a GEMV/GEMM column in a static 8 KiB array).
- RVV kernel flags follow the RTL configuration: `zve64d`, the exact VLEN
  (`32*P`, `-mrvv-vector-bits`, so no `vlenb` reads), LMUL `2N/P` (one
  instruction covers N doubles) and EVL tail folding (`vsetvli` strip-mining
  instead of whole-register VLMAX blocks plus a scalar remainder; not LLVM 20's
  default). `DLP_RVV_VLEN`/`DLP_RVV_LMUL` come from `hpc_config.point_defines`.
- Direct-path thresholds are per core and per class (`DLP_T_L1`, `DLP_T_L2`,
  `DLP_T_GEMM`, `DLP_T_SPARSE`), the only tuned values. Values come from
  `software_stack.tuning` in [experiment.json](../../experiment.json). Selection rule, fixed
  before the scan and identical for the three cores: for each core and class, sum the cycles of
  all operations of the class at each grid size s for the direct path D(s) and the parallel path
  P(s); the threshold is the largest s with D(s) <= P(s), 0 if the parallel path is faster at every
  size, and the grid maximum (no extrapolation) if the direct path is never slower on the grid.
- `dlp_thread_work` counts the outputs assigned to each context (padding
  excluded), not FLOPs. RVV adds the outputs of each launch; its
  `hpl_vector_*` counters (aliased by `hpcg_vector_*`) count launches, outputs
  and products routed to the vectorized translation unit. Which instructions
  that unit contains is checked statically, not counted.
- GPU/Carillon local size is at most the configured resident thread count
  (eight in the qualified configuration). Oversized groups are rejected, not
  silently split across a barrier. RVV uses its separate vector backend.
- Work-group scratch is 256 bytes in the existing unified, uncached target
  memory. It is **not** a newly implemented physical shared-memory SRAM.
- The supplied reduction kernels use explicit local storage, repeated barriers
  and target `fence rw,rw`. Private values use per-thread stacks. The runtime
  does not promise support for arbitrary local-memory kernel lifetimes.
- FP32/FP64 arithmetic uses strict source order without implicit FMA
  contraction; HPL does not switch to tree reductions. BLAS outputs are bitwise
  equal to the project's scalar C CBLAS backend: native tests compile the same
  OpenCL and RVV kernel sources at the target kernel flags (host vectorizer on)
  with non-dyadic data; RTL qualification replays a non-dyadic GEMM/GEMV.
- HPCG multicolor SYMGS: `OptimizeProblem` colors every MG level with upstream's
  greedy algorithm (8 colors on the 27-point grids) and stores the rows of each
  color in static arrays; each sweep runs colors forward, then backward. Rows of
  one color are independent, so all cores compute identical bits; the result
  differs from the natural-order reference SYMGS, as the HPCG rules allow, and
  the official validators accept it (55 instead of 50 optimized iterations per
  set at nx=8 on the host). The diagonal is read live because TestCG rescales it.
  On RVV the compiler vectorizes the per-row SpMV with `vluxei32` gathers and an
  ordered `vfredosum` (order-preserving); it leaves SYMGS scalar.
- HPCG dot products reuse a static 4096-element operand array (32 KiB) and the
  coloring a static row array; only larger problems fall back to the heap or fail
  explicitly.
- RTL qualification evidence exists only for the previous kernels (RVV
  intrinsics plus BLIS components, manual GEMM blocking, Clang 18) at P8/N8.
  The compiler-only kernels have none yet; they are to be qualified on the
  models rebuilt after the RTL timing round.

### RVV audit status

The frozen RVV audit admits only RTL-qualified vector instructions. LLVM 20
emits, for the dense BLAS kernels HPL uses (GEMV/GEMM columns, AXPY, SCAL, GER,
PRODUCTS, WAXPBY), only `vsetvli` (e64), `vle64`, `vse64`, `vfadd`, `vfmul` and
`vmv.v.i`, all inside the audit. Still outside it, and therefore pending RTL
qualification before the audit may admit them:

- COPY/SWAP: `vsetvli` with SEW=8 (`m1` at LMUL 8, `mf2`/`mf4` at LMUL 4/2)
  that only sets VL for EEW-64 `vle64`/`vse64`;
- SpMV: `vfredosum.vs`, `vfmv.s.f`, `vfmv.f.s` (the RTL implements ordered
  reductions one element per beat; FP64 `vluxei32` must also be confirmed);
- FP32 qualification kernels: `vse32.v`.

Until then every RVV parallel image fails the build audit (first at the COPY
`vsetvli`). `RvvCompilerOutputTests` fails if the compiler output leaves this
documented set.

## Commands

Run from the repository root. The existing official upstream dependencies,
LLVM 20.1.8 (`tools.clang`), RISC-V binutils/GCC (`tools.riscv_prefix`) for linking
and frozen RTL models must already be available;
this directory does not bootstrap the entire official benchmark environment.

```sh
# Native numerical/ABI tests; these do not replace RTL validation.
python3 -m unittest workloads.tests.test_software_stack -v

# Three architectures, positive and actual output-corruption controls.
# Output directories must be fresh.
python3 -m workloads.software_stack.qualify \
  --out-dir build/software-stack-qualification --negative

# Exact earlier HPL microdiagnostic with the new backend.
python3 -m workloads.software_stack.compare \
  --out-dir build/software-stack-comparison

# Official HPCG on the host with multicolor SYMGS (official validators), plus
# the same native build without the adapter as the upstream reference.
python3 -m workloads.software_stack.native_hpcg \
  --out-dir build/software-stack-native-hpcg --reference

# Per-core RTL scans that select the direct-path thresholds.
python3 -m workloads.software_stack.tune --out-dir build/software-stack-tune --jobs 3

# Full official HPL positive/negative, then full HPCG positive per architecture.
python3 tools/workflows/run_detached_job.py launch \
  --out-dir build/software-stack-official-job --timeout 172800 -- \
  python3 -m workloads.software_stack.run_official \
  --qualification build/software-stack-qualification/manifest.json \
  --out-dir build/software-stack-official
```

The runners default to `experiment.json` (its `official_hpc` hardware, P8/N32) and the
models of its (P, N) in `hpc_config.DEFAULT_MODELS`. `run_official` accepts `--model-root`,
`--cores`, `--benchmarks`, `--modes` (`reference` and/or `parallel`, default both;
both modes use the native scalar ISA), `--direct-threshold` (fallback only;
`software_stack.tuning` sets the per-core classes), `--hpl-timeout`/`--hpcg-timeout`
(default 86,400 s each), `--hpl-max-cycles` (default 1e9), `--hpcg-max-cycles`
(default 2e9) and `--build-only`. Modes run concurrently per core. The timeouts are per-case
wall-clock safety limits, not runtime estimates.
Do not substitute a different model/configuration without matching the
qualification and memory layout.

Inspect the detached job's `status.json`, `command.log` and the campaign
`manifest.json`. Disconnecting SSH does not terminate this detached supervisor;
machine shutdown, process termination and timeouts still can. A campaign marked
`RUNNING` or `BUILT_NOT_EXECUTED` is **not** a completed benchmark result.

## Evidence and validation boundaries

The ABI v2 checkpoint (previous kernels; superseded by the
compiler-only rewrite, kept as history) has:

- 17 native tests using actual OpenCL C compilation, pinned Netlib BLAS
  references (tolerance) and the project's scalar C CBLAS backend (bitwise,
  non-dyadic data, grid strides above eight contexts). The native serial
  transport is a numerical oracle only; it rejects barriers and supplies no
  parallel performance data.
- Six passing RTL qualification cases: three positive runs and three deliberately
  corrupted target outputs correctly rejected by the host checker. Positive runs
  include a non-dyadic GEMM (`alpha=-1`, `beta=1`) and GEMV replayed bitwise by
  the host, and the same GEMM in one-work-item-per-output geometry.
- Three passing like-for-like HPL microdiagnostics, including exact output
  checks, completion, participant and stack-guard checks.
- Six full-program HPL images built and statically audited; their separate RTL
  campaign is not recorded as complete. HPCG is not in
  this campaign: its reference MG/SYMGS is unchanged and exceeds the per-case limit.
  Passing microkernels does not establish full HPL/HPCG acceptance.

The run manifests of these checkpoints (`qualification_v5`, `comparison_v3`, `official_v3`; the
first-round `qualification_v3` and `comparison_v1` as their baseline) are run outputs, not part of
the repository; `official_v2` was stopped and is not PASS evidence.

Builds retain source/configuration hashes, ELF, disassembly and memory images.
Qualification checks frozen inputs before and after simulation; full-program
launch rejects stale qualification inputs. Timing is target cycles, not host
compile time or simulation wall time. Performance regressions are reported,
not hidden by renaming the baseline.

## Source map

| File | Responsibility |
| --- | --- |
| `abi.h`, `kernels.cl` | Kernel registry, parameter ABI and shared OpenCL C computation |
| `opencl_runtime.c` | Target IDs, work-item dispatch, scratch, barriers and fences |
| `rvv_backend.c`, `rvv_kernels.c` | Scalar RVV launcher; plain C kernels, the only vector translation unit |
| `hpl_adapter.c`, `hpcg_adapter.cpp` | Opt-in official benchmark computation hooks |
| `build.py`, `isa.py` | Compiler and kernel flags, isolated build specification and mixed FP ISA audit |
| `qualification.c`, `qualify.py` | Target functional qualification and host checks |
| `compare.py`, `run_official.py` | Controlled microcomparison and full-program campaign |
| `native_oracle_transport.c` | Host-only numerical test transport |

