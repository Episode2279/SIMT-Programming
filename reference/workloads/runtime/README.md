# First-round bare-metal runtime contract

Generated programs use the workload-local startup, main-memory linker script,
instruction helpers and image packer in this directory. They were copied from
the existing test runtime without changing generated instructions or memory
contents; `provenance.json` records original paths and both source hashes.
The originals remain available to the legacy tests. That original profile has
no libc, dynamic allocation, host fallback, GPU PTX runtime or implicit ML
framework execution on the RTL target; the separate common FP64 runtime below
adds a bounded initialization-only arena, not a general allocator.

Every run uses this local harness (its original copy in `tests/assumption1` was removed, as no flow
built it any more); it names the `[measure]` counters from
[`rtl-common/measure/counter_sets.hpp`](../../rtl-common/measure/README.md). The workload harness
accepts the configured main memory (one array of `MAIN_BYTES`; the default 64 KiB
code and 64 KiB data regions give 128 KiB). Native model reuse still verifies
hardware, source, harness and executable hashes before accepting a measurement.
Shared hardware settings remain in the root experiment configuration rather
than introducing a second hardware-parameter authority here.

| Workload-local source | Role | Original source |
| --- | --- | --- |
| `startup.s` | Per-hart stack and thread-0 `tohost` completion | `tests/assumption1/scaling_start.s` |
| `link.ld` | 64 KiB `CODE` region at 0, 64 KiB `DATA` region at `0x10000`, host-word symbols | `tests/link.ld` |
| `include/gpu_simt.h` | RV32 thread IDs, explicit FMA and custom collective helpers | `tests/dlpbench/gpu_simt.h` |
| `bin2words.py` | Little-endian 32-bit hex images, zero-padded to the given size | `tests/bin2words.py` |
| `external_sim.cpp` | Open-source RTL harness, ROI markers and memory dumps | `tests/assumption1/external_sim.cpp` (removed) |
| `rf_stage1_{observer,common,adapters,rvv}.hpp` | Optional read-only RF observers | Matching files under `tests/assumption1/` |
| `passive_lsu_audit.h` | Optional read-only P4/16-byte LSU observer | `tests/assumption1/passive_lsu_audit.h` |

The linker script is identical after newline normalization. Its legacy
`__stack_stride = 0x800` symbol is **unused**: `startup.s` explicitly computes
`sp = __stack_top - (mhartid << 9)`, so the active ABI is **512 bytes per hart**.
The compiler checks the actual 512-byte stack bound and reserves space for 32
harts below `__stack_top = 0x1ffc0`; changing a linker symbol alone would not
change this ABI. The script retains the unused symbol to preserve its snapshot.

The harness's optional `RF_STAGE1_OBSERVE` and `PASSIVE_AUDIT` headers are also
local snapshots. The latter still requires **generated** `audit_taps.h`, which
must come from the same frozen Verilator model and be supplied through an
explicit include directory; it is not a reusable source file and no historical
generated taps were copied. Its existing P4/16-byte/non-partitioned-GPU limits
remain unchanged. Optional instrumentation is not enabled by the default
workload profile and requires its existing separate qualification.

- RVV executes one architectural thread; GPU and Carillon execute all configured
  resident thread IDs. GPU warp width remains the hardware's four lanes.
- `input_a`, `input_b`, `expected` and `output` are initialized arrays in the
  data region, not `const` data in the code region's `.rodata`.
- `measurement_start[tid]` and `measurement_end[tid]` are memory-visible markers.
  The kernel measurement includes marker overhead and Jacobi's initialization
  copy and sweep barriers; host oracle creation and target final checking are
  outside the marked kernel interval.
- `expected[]` stores binary32 bit patterns. The target checks every output using
  finite-value guards and the manifest's absolute-plus-relative tolerance.
- `main` returns 1 for pass, or `0x40000000 | (index+1)` for the first failing
  output. The workload startup writes only thread 0's result to `tohost`. The runner's
  negative control changes the final oracle element and must return the encoded
  final index. A timeout or arbitrary failure is not a passing negative control.
- Threaded kernels wait for every participant before thread 0 validates output.
  Jacobi additionally uses identical monotonic generation barriers for GPU and
  Carillon. Boundary-only/idle threads still participate in every generation.
- Compiler options must disable fast-math and FMA contraction. GEMM uses explicit
  fused scalar/vector FMA; Jacobi uses ordered additions and a separate multiply.
- Stack/image fit must be checked before simulation. The local startup reserves
  512 bytes per resident thread, and this runtime does not enlarge target memory.

These rules are the first supported execution profile, not a general concurrent
memory model or a full-featured compiler runtime.

## FP64 qualification profile

`compiler/fp64_build.py` now uses the [common benchmark runtime](common/README.md)
with a generated configuration header and main-memory linker script. The older
`fp64_link.ld` is retained only as a historical reference and is no longer the
active FP64 linker. The original FP32 startup/linker snapshot is unchanged.
The root FP64 configuration selects a 128 KiB code region, a 256 KiB data region and 1024-byte
per-hart stacks, including a 64-byte bottom guard. Root capacities support
64 KiB through 1 MiB; the same configuration drives RTL, linker and harness.
Constants reside in the data region; larger data regions reserve their low 64 KiB so
initialized data, heap and stacks never cross the fixed MMIO hole.
Each architectural double occupies two little-endian 32-bit image words; the
target's failure index and poisoned-oracle check count those words, not doubles.
Runtime-file hashes accompany the C, LLVM IR, ELF and image hashes in each fresh
FP64 compiler manifest.

Every final ELF is checked by `compiler/fp64_isa.py` and `fp64_memory.py` before
packing. Unsupported machine encodings, software arithmetic helpers and unknown
allocated sections fail the build. In particular, integer DIV/REM are not
supported by any core (RVV, GPU and Carillon implement Zmmul), and Carillon
does not implement LBU/LHU. The configured `-march` is only a compiler hint;
the emitted-code profile is intentionally narrower than a full ISA.
All thread completions and stack guards are checked both on target and in host
dump validation. The compiler's sum of static function frames is a conservative
bound **only for the reviewed nonrecursive source profile**, not arbitrary C.

`make sim EXPERIMENT=archived_fp64` builds the configured workload matrix.
For focused runtime/capacity qualification (P8/N8, three kernels, poisoned oracles,
repeated barriers, guard/worker negatives and >64 KiB addresses):

```sh
python3 tools/checks/common/run_fp64_runtime_checks.py \
  --out-dir build/fp64-runtime-checks
```

DGEMM16, DOT256 and five-entry-per-row SpMV32 are bounded binary64 qualification
kernels using exact dyadic inputs. They use real scalar D or RVV e64 operations,
not a soft-float library, general FP64 framework lowering, or complete HPL/HPCG.
See [the FP64 integration contract](../../rtl-common/fp/FP64_REFERENCE.md) for
resource scope and the conservative initial adapter scheduling restrictions.

The separate `compiler/hpc_build.py` and the `archived_hpc` experiment reuse this runtime
for [complete reduced HPL/HPCG numerical solves](../hpc/README.md). Their results
are checked by residual tolerances, saved factorization/progress and independent
host algorithms, not the dyadic kernels' bitwise oracle. Their one-word check
sentinel always fails with `0x40000001` when poisoned; it is not an output-word
count. All target double values still occupy two image words. Solver ROI excludes
final numerical validation, and every participant must complete with intact
stack guards. These algorithms do not add MPI, libc or general dynamic allocation.

## Separate IREE static-dispatch profile

`iree_startup.s`, `iree_link.ld` and `iree/` provide a separate, single-hart
profile for the two fixed graphs in `iree/model_schedules.json`. All other
harts halt before accessing a stack; hart 0 has 4 KiB, with a 64-byte lower
guard. The first-round 512-byte-per-hart ABI above is unchanged. Constants,
library query tables and tensors occupy the 64 KiB data region from `0x10100`,
while code occupies the 64 KiB code region at 0; the linker checks each region's
bounds.

`iree/static_dispatch.c` validates the pinned IREE executable-library ABI and
looks up exports by name. It rejects unsupported imports, constants, scratch
requirements and dispatch attributes instead of silently supplying placeholders.
On RV32, common metadata readers use `LB`/`LH` plus masks because Carillon lacks
`LBU`/`LHU` support; linked-image checks reject those unsigned narrow loads.
The vendored header's commit, license and hashes are recorded in
`iree/provenance.json`. This adapter neither implements the model's arithmetic
nor embeds the IREE VM/HAL runtime.
