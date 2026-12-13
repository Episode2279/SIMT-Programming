# Common floating-point implementation contract

## Scope and status

The cores (RVV, GPU, Carillon and MIMD) instantiate the same **pipelined FMA, EXP and
balanced reduction-tree RTL**, through ISA-specific adapters. This is source
reuse across separately synthesized cores, not physical sharing between cores.
The FP32 FMA is the pipelined IEEE binary32 datapath in every core by
default (see [IEEE binary32 FMA](#ieee-binary32-fma)).
The original FMA/EXP compatibility policy remains available. An earlier
compute update intentionally changed FCVT and added reachable SQRT/MIN/MAX/FMA
variants.
RVV's default shared-reduction mode
changes reduction scheduling; older frozen profiles retain dedicated reduction.
This work does **not** establish equal total arithmetic
resources, complete ISA equivalence, IEEE-754 conformance of the units other than the
FP32 FMA family, or 2 ns timing closure.

| Work package | Implemented | Still required |
|---|---|---|
| Separate synthesis/IP and cell-library layers | The DC script (now kept outside this project) enables `dw_foundation.sldb` and maps to ASAP7 TT cells; source/profile hashes are recorded | Audit actual inferred/instantiated resources when commercial runs are authorized |
| Avoid assuming automatic FP-IP replacement | Architecture-neutral FMA operation interface and explicit backend selection; unsupported backend fails closed | Qualify a concrete local DW component/version and its numerical semantics |
| Interchangeable arithmetic implementations | `PORTABLE_RTL` is implemented and integrated into RVV, Carillon and GPU | `DESIGNWARE` is reserved, **not implemented or validated** |
| Preserve architecture-level resource planning | Shared tree source; RVV ordered/seed reuse of lane 0 FMA with reservation, owner tags and variable-latency completion; cycles remeasured | New mapped area/timing measurement; full numerical qualification |

No commercial EDA, license-manager query, or synthesis is invoked by the checks
described here.

## Files and layering

| File | Responsibility |
|---|---|
| `CommonFpConfig.sv` | Backend, FMA-semantics and IEEE-FMA compile-time defaults; `COMMON_FMA_STAGES` (5), the FP32 FMA pipeline depth every core uses |
| `CommonFpTypes.sv` | Architecture-neutral operation encodings and rounding helpers |
| `CommonFpConvert.sv` | Common FP32 ↔ INT32/UINT32, four real elastic arithmetic stages, tags, optional outer response alignment |
| `CommonFpHelper.sv` | Shared FP32 compare/min/max/classify/sign/move functions and flags |
| `CommonComputeQueue.sv` | Reserved in-flight plus completed-result budget; tagged data/flags storage; release on consumption |
| `CommonFpCsr.sv` | GPU/Carillon per-thread frm/fflags and older-FP ordering counter |
| `CommonFpFma.sv` | `Common_fpFma`: one shared ADD/SUB/MUL/FMA interface, 4 or 5 real pipeline stages; selects `Common_fpFmaIeeePipe` (pipelined IEEE binary32, the default, same file) or the portable datapath |
| `CommonFpFmaIeee.sv` | Combinational HardFloat binary32 FMA plus output registers; bit-exact reference of `Common_fpFmaIeeePipe`, not instantiated by any core |
| `CommonFpExpApprox.sv` | FP32 exp of the custom EXP instruction: input register, the faithful combinational FP32Exp of hard-arith (`third_party/hard-arith`), result delay registers; 4/5/6 stages (latency unchanged), the flags of the EXP contract ([FP32 exp exception flags](#fp32-exp-exception-flags)) |
| `CommonFp32DivSqrt.sv` | `Common_fp32DivSqrt`: FP32 DIV/SQRT, HardFloat `divSqrtRecFN_small` (binary32, one bit per cycle) between `fNToRecFN` and `recFNToFN`; one operation at a time, no FMA |
| `CommonFpTreeReducePipe.sv` | Power-of-two tree with `LANES-1` add nodes, lane mask and rounding/flag transport |
| `CommonFpReductionSequencer.sv` | One tagged reduction context; private tree, external FMA service for ordered/seed adds, buffered completion |
| `RvvFpFma.sv`, `CarillonFpFma.sv` | ISA opcode translation and native/profile policy; GPU uses the RVV adapter |
| Architecture-specific reduction adapters | RVV seed handling; Carillon issue-slot mapping; GPU collective/barrier ownership |

`RvvFpFmaComb.sv` and `CarillonFpFmaComb.sv` remain legacy combinational helpers /
references, not substitutes for the common pipelined backend. Their historical
RNE/reference behaviour must not be mistaken for the dynamic-rounding contract.

## Numerical configurations

The JSON `arithmetic` section applies to **all three** designs. Per-core
`COMMON_FP_*` overrides are rejected to prevent accidental mixed comparisons.
Both source-staging paths apply the same package overrides; functional preflight
uses the staged sources and records their hashes.

| FMA semantics | Behaviour |
|---|---|
| `NATIVE_COMPAT` (historical, 0) | RVV/GPU retain the existing rounding/flag datapath; Carillon retains RNE, discarded flags and its historical zero/overflow packing |
| `ALIGNED_RNE_NOFLAGS` (historical, 1) | All FMA adapters use the existing RVV-style portable arithmetic at RNE, no legacy-Carillon packing, and zero FMA flags; common tree nodes use the same policy |
| `COMMON_RM_FLAGS` (default, 2: `COMMON_FP_SEMANTICS` of `CommonFpConfig.sv`) | Shared FMA/helper/FCVT/DIV/SQRT numerical policy, resolved per-context rounding and architectural flags; the custom collectives round by encoding and EXP takes no rounding mode (below) |

The historical `ALIGNED_RNE_NOFLAGS` setting is a **FMA-family / tree-node experiment**, not a complete
RNE-only ISA implementation. Conversions, comparisons, estimates, DIV/SQRT final
rounding and architectural exception accumulation have not been globally
rewritten. In particular, `NATIVE_COMPAT` GPU flag outputs are not consumed architecturally
at its top level, whereas RVV does accumulate exceptions. In these historical
native/legacy modes, Carillon exposes architectural SQRT through its DIV/SQRT
unit but uses RNE for final rounding and discards flags. These differences
must remain explicit in any whole-core area comparison.

FCVT now honors all five explicit rounding modes through the same implementation
in all three backends. RVV resolves DYN through `frm`; in native/legacy modes
GPU/Carillon resolve DYN to RNE. Native GPU conversion has a separate four-group elastic backend and GPR/FPR
scoreboards; RVV and Carillon retain their architecture-owned result alignment.
Only the four arithmetic stages are called the converter pipeline, not the
additional result-delay stages. The signed/unsigned clip and NV/NX contract is
checked against an independent integer/rational oracle. In particular, a small
negative FP number rounded to unsigned zero reports NX, not NV; Carillon no
longer forces every FP-to-integer conversion to RTZ.

`threeway_compute_candidate_t*.json` explicitly enables RVV scalar FMA/DIV/FCVT
reuse of vector lane 0. Legacy `threeway_t*.json` profiles keep private scalar
paths; this does not refer to the new `threeway_compute_native_t*.json`
(K0 completion) profiles, which retain scalar sharing and `COMMON_RM_FLAGS`. The candidate
is still **partial**: source reuse and matching main-unit counts do not establish
equal total ALU/helper resources, completion credits or architectural flags.

With the portable datapath (`STRICT_IEEE=0`), the modes inherit its NaN, subnormal,
signed zero and overflow behaviours. Differential tests demonstrate compatibility, not
an independent exhaustive IEEE-754 proof. A future DW adapter must be validated
against an independent numerical oracle; disagreements must not be hidden by
changing the expected outputs to match whichever backend was selected.

## IEEE binary32 FMA

`Common_fp_config::COMMON_FP_STRICT_IEEE = 1` (the default) makes the IEEE datapath the
default of `STRICT_IEEE` and `TININESS_AFTER_ROUNDING` in `Common_fpFma`,
`Common_fpTreeReducePipe`, `Rvv_fpFma` and `Rvv_fpSharedFma`, through the derived
`COMMON_FP_IEEE_FMA` (which also requires `COMMON_FP_SEMANTICS = 2`). FADD, FSUB, FMUL and
the four FMA forms and the reduction-tree adders therefore round and raise flags as IEEE 754 binary32 with the RISC-V conventions
(canonical NaN, NV for inf*0 with a quiet-NaN addend, tininess after rounding) in RVV (with
or without `ENABLE_V10_SEMANTICS`), GPU, Carillon and MIMD. Before, only RVV with
`ENABLE_V10_SEMANTICS` used IEEE (the combinational `Common_fpFmaIeee`); the portable
datapath differs from IEEE for addend-dominant sums (unrounded, without NX/UF), total
underflow (no flags), overflow under directed rounding near the largest finite value,
fma(NaN, inf, -inf) (NV) and detects tininess before rounding.

- `COMMON_FP_STRICT_IEEE = 0` restores the earlier selection (portable datapath,
  IEEE only for RVV with `ENABLE_V10_SEMANTICS` and MIMD with `VERIFY_IEEE_FP32`); it exists
  for reproduction only.
- Both staging paths write the value into the staged `CommonFpConfig.sv` and record it
  (transformation `common_fp_parameter`) together with the source hashes. It is not a JSON
  profile field; `fp_package_params` always stages the repository value.
- The historical semantics 0 and 1 keep their portable arithmetic. `LEGACY_CARILLON` packing
  exists only in the portable datapath; `STRICT_IEEE=1` together with `LEGACY_CARILLON=1`
  fails elaboration.
- `Common_fp32DivSqrt` is correctly rounded in all five modes (HardFloat, RISC-V specialization:
  canonical NaN); each wrapper passes the tininess setting of its FMA (`TININESS_AFTER_ROUNDING`,
  the HardFloat control bit). Instances that do not pass it (Carillon) keep its default, tininess
  before rounding.

## FP32 exp exception flags

The custom EXP instruction (`fexp.approx.s` on GPU and MIMD, `vfexp.approx.v` on RVV) is an approximation
that defines its own result, as the RVV estimates `vfrec7.v` and `vfrsqrt7.v` do: the faithful FP32Exp
(`CommonFpExpApprox.sv`), whose ordinary results are therefore not inexact. It takes no rounding mode. On GPU
and MIMD the rounding-mode position of OP-FP (funct3) is fixed to 0 by the encoding and every other value is
illegal; `vfexp.approx.v` is a vector FP instruction and, as every one, illegal while `frm` holds a reserved
value ([docs/conventions.md](../../docs/conventions.md) 6.4). `Common_fpExpApprox` returns the flags with the
result (`o_fflags`, zero while `o_valid` is low):

| Operand | Result | Flags |
| --- | --- | --- |
| signaling NaN | canonical quiet NaN | NV |
| quiet NaN | canonical quiet NaN | none |
| zero, subnormal or any other x with \|x\| < 2^-25 | 1.0 | none |
| +Inf, -Inf | +Inf, +0 | none |
| finite, result +Inf (overflow) | +Inf | OF, NX |
| finite, result +0 or subnormal (underflow) | +0 or subnormal | UF, NX |
| finite, normal result | the faithful e^x | none |

One row differs from the estimate precedent: `vfrec7.v` raises nothing for a subnormal result, which keeps the
full 7-bit estimate, whereas a subnormal EXP result has fewer significant bits than the faithful binary32 result
of the normal range; that loss is what UF and NX report under IEEE 754, so EXP raises them, as for +0. The flags
are produced under the FP-semantics switch of every other FP unit (none only in the historical
`ALIGNED_RNE_NOFLAGS`) and accrue like the core's other FP results: into the fflags of the executing GPU lane or
MIMD thread when the result retires, and on RVV as the OR over the active elements (masked-off and tail elements
contribute none). Checked by `tools/checks/common/run_fp32_exp_checks.py` (the unit against the flag oracle,
every input with `--full`, mutants of the flag logic) and on the cores by
`tools/checks/rvv/run_rvv_kernel_isa_checks.py` (the `exp-flags` cases), `tools/checks/gpu/run_gpu_exp_flags_checks.py`
and the MIMD SPMD test `tests/mimd/spmd/exp_flags.S` (`tools/checks/mimd/run_mimd_cluster_checks.py`).

## FP32 divide and square root

Every FP32 FMA lane (RVV vector lanes, through `Rvv_fpSharedFma` also the RVV scalar unit and the
GPU lanes, `Mimd_fpFmaDivSqrt`, Carillon's execution units) has one `Common_fp32DivSqrt`. It owns
its datapath; it replaced a Newton/Markstein sequencer that ran its micro-operations on the
lane's FMA (62 cycles from the accepting edge to the response for a division, 74 for a square
root). The unit takes 25 or 26 cycles for a finite division and 24 or 25 for a finite square
root (accepting edge to response cycle) and one cycle for special operands; the wrappers add
one cycle to hand the result over. Kernels without FDIV/FSQRT run cycle-identically.

Since the second step the FMA and the DIV/SQRT unit of a lane overlap, as with
FPnew's per-operation-group ready (Snitch): both wrappers (`Rvv_fpSharedFma`, `Mimd_fpFmaDivSqrt`)
accept an FMA-family operation in every cycle, also while a DIV/SQRT is in progress or its result
is held. A DIV/SQRT request is accepted when the unit is idle and its result register is empty or
is being taken in that cycle (the structural hazard only). The result is registered and held until
the consumer takes it (`o_iter_valid`/`i_iter_ready`), so it cannot be lost against an FMA
completion; the consumer arbitrates its write ports and orders completions:

| Core | Result port and order | Overlap |
|---|---|---|
| MIMD | FP write port B (first priority; FMA results use port A); the scoreboard orders RAW/WAW | FMA-family instructions of every thread launch while a division runs |
| GPU | `Gpu_fpBackend` gathers the lane results and holds the slice result until the completion FIFO's enqueue port is free (fixed-latency completions first; a waiting result stops FMA/EXP admission, so it enqueues within six cycles); one request per warp in flight | Other warps' FMA/EXP requests issue and complete during a warp's DIV/SQRT; a DIV/SQRT no longer waits for outstanding FMA work |
| RVV | A lane result is taken only when the lane's FMA pipeline is empty (`o_fma_busy`): the scalar FP writeback takes lane 0's FMA and DIV/SQRT results through one port in issue order | None: the RVV pipeline stalls while a scalar or vector DIV/SQRT is in progress, and its vector FP backend executes one vector instruction at a time |

Checked by `tools/checks/common/run_fp32_divsqrt_checks.py` (the unit against an independent
exact-rational oracle, handshake, latency; both wrappers under overlapping random traffic with each
consumer policy; negative controls and mutants of the unit and of the wrappers).

`Common_fpFmaIeeePipe` is the HardFloat Release 1 `mulAddRecFN` algorithm (binary32,
RISC-V specialization) rewritten with explicit widths and split into segments:

| Segment | Work | Five stages | Four stages |
|---|---|---|---|
| A | Operation mapping, recoding (subnormal normalization), exponent sums, special cases | R1 | R1 |
| B | Addend dominance, alignment distance, shift and sticky beside the 24x24 multiplier; 49-bit multiply-add | R2 | R2 |
| C | Sum assembly, addend-dominant path, magnitude, compression and leading zeros of the other path | R3 | |
| D | Normalization shift and sticky, raw result selection | | R3 |
| E | Rounding: mask, increment, overflow, underflow and tininess | R4 | |
| U | Recoded result to binary32 (subnormal denormalization) | output | output |

It keeps the interface, latency, II=1, early tap (the combinational output of the last
segment, one cycle before `o_valid`) and bubble/reset contract below. Only validity and the
output register are reset. Equivalence with the combinational HardFloat backend (values and
flags, both depths and tininess settings) is checked by
`tools/checks/common/run_fp32_fma_ieee_pipe_checks.py`; `tools/checks/rvv/run_rvv_fp32_ieee_checks.py`
checks the default FMA against an independent exact-rational oracle.

## Cycle/interface contract

The earlier research baseline was the `threeway_compute_native_t*.json` profiles
(since retired): `COMMON_RM_FLAGS`, all round-2 common-unit
sharing, and `COMPUTE_CREDITS=0`. Only completion policy changes; architectural
GPR/FPR/VRF contexts and per-thread rounding/flags remain. K4/K8 below are
optional controls.

K0 bypasses the extra common queue in RVV/Carillon. GPU retains its native
main FP queue with `max(4, SLICE_COUNT)` group credits, one main FP request per
slice, and a separate four-group elastic FCVT backend. RVV retains native
vector/scalar completion; Carillon retains native lane-local alignment and
eligible early forwarding (also subject to `AREA_OPT_FORWARDING`). These are
different finite buffering organizations, not equal completion capacity.
The internal `Common_computeQueue` itself still requires positive K.

The round-2 profiles select `COMMON_RM_FLAGS` and a common completion budget
K=4 (K=8 is measured separately). All three cores have four main FMA, EXP,
FCVT and helper lanes. RVV scalar FMA/DIV/FCVT/helper reuse those lanes.
GPU/Carillon implement per-thread `frm`, `fflags` and `fcsr`; DYN resolves per
active thread, including different GPU lanes in one group. CSR access waits
for older same-thread FP results. Flags retire with consumed completions,
including x0 destinations. EXP raises the flags of its contract
([FP32 exp exception flags](#fp32-exp-exception-flags)).
Custom collectives (sum and max) round to nearest-even by encoding and accrue the
exception flags of the whole reduction into the fflags of every participating lane,
under the same FP-semantics switch as every other FP unit; this holds for the GPU and
MIMD cores (GPU: `tools/checks/gpu/run_gpu_collective_checks.py`), while the archived
Carillon core reproduces archived results with its earlier collectives, which raise no
flags, and with its EXP adapter, which leaves the flags of `Common_fpExpApprox` unconnected.
RVV architectural reductions preserve seed, order, rounding and flags.

The common queue reserves before launch and holds credits until consumption.
RVV/GPU use K four-lane entries; Carillon uses K scalar entries per execution
lane: K=4 stores 512 result-data bits in each core, excluding tags/flags and
existing pipeline alignment state. GPU FCVT shares this pool. RVV scalar FP
drains older vector work for single-port completion ownership. Queueing changes
end-to-end latency/contention; it does not make all pipelines identical.

- Reset is asynchronous active-low (`i_rst` or `i_rst_n`). Reset flushes validity.
- FMA accepts one valid supported operation per cycle (II=1). A request sampled
  at rising edge `t` produces registered completion at `t + PIPE_STAGES - 1`.
- A bubble or unsupported operation produces no valid completion. Result bits
  when invalid are unspecified; consumers must gate on valid.
- `o_early_*` is the **combinational pre-output-register tap**, not an additional
  registered completion. Native Carillon forwarding is preserved; its queued
  common mode disables this early forwarding and uses consumed completion.
- FMA has no backpressure or transaction tags internally. Existing wrappers
  retain reservation, owner tags and response buffering. A future backend with
  different flow control requires an explicit adapter; it cannot silently drop
  requests or change the core's scheduling assumptions.
- Common tree latency is `clog2(LANES) * PIPE_STAGES`, II=1. Inactive tree leaves
  contribute the additive identity, `-0.0` (`+0.0` when rounding down), so inactive lanes never
  change a sum, the sign of a zero sum included. An unordered reduction without an active lane
  returns its seed unchanged and raises no flag: for `vl = 0` the V specification requires no
  operation (no flag, and the core writes no destination); without an active element it is one of
  the two results the specification allows
  (copy the seed, or add the additive identity, as Spike does; only a NaN seed tells them apart).
  Its latency does not depend on the lane mask.
- RVV with `SHARE_FP_REDUCTION=1` uses the registered lane 0 FMA completion for
  ordered adds and the final tree/seed add. Inactive ordered elements are skipped
  bit-exactly. The sequencer accepts one outstanding context and holds its output
  until consumed; its overall initiation interval is **not** the tree's II=1.
  The core drains older fixed vector operations before launch and reserves vector
  issue until long completion. DOT products and service adds have separate owner
  pipelines; DIV/SQRT cannot acquire the same lanes during this reservation.
- With `SHARE_FP_REDUCTION=0`, RVV keeps the dedicated seed stage and ordered
  chain. Both settings preserve ordered summation order; a tree is not a
  numerically interchangeable implementation of ordered summation.
- EXP keeps its actual internal 4/5/6-stage boundaries. Adding output-delay
  registers to a combinational IP is not equivalent to internal pipelining.

## Implemented RVV resource reuse

For the four-physical-lane vector backend, elaboration confirms:

| Arithmetic instances | Dedicated (`0`) | Shared (`1`) |
|---|---:|---:|
| Lane FMA | 4 | 4 |
| Balanced-tree add nodes | 3 | 3 |
| Dedicated seed add | 1 | 0 |
| Dedicated ordered adds | 4 | 0 |
| Total FMA/FADD nodes | 12 | 7 |

These are elaborated arithmetic nodes, **not standard-cell counts or area**.
The scalar FP path is outside this historical reduction-only table. The new
round-2 profile additionally shares scalar arithmetic with vector lane zero.
The shared implementation adds control/state and a lane-0 input mux; mapped
whole-core results are in the dated reports, not inferred from node counts.
Tree nodes with constant ADD operations need not have the same mapped cost as
fully programmable lane FMAs.

The historical `asic_2ns_shared_reduce_native.json` and `asic_2ns_shared_reduce_rne.json`
profiles enabled reuse. Earlier `asic_2ns_four_task.json` and `asic_2ns_common_fp_*.json` explicitly
set the parameter to zero, preserving their original hardware selection
(these `config/` profiles have since been retired).
The RTL defaults to one, and the RVV designs in the root `experiment.json`
(`profiles.p8`, `profiles.p16`) set it to one; `SHARE_FP_REDUCTION=0` selects the dedicated comparison.

Unit, vector-backend and whole-core results and cycle tradeoffs were recorded in
local-only implementation notes that are no longer kept in this project.
The legacy LMUL failure was traced to an omitted GOT in the test image, not the
reduction RTL; the image entry point is fixed and the expanded full-core matrix
passes.

Keep GPU barrier/partial-sum storage, RVV mask/completion handling and Carillon
thread coordination in each core's area. Those are architectural costs, not
unfair differences to remove from the accounting.

## DesignWare qualification gate

`COMMON_FP_BACKEND=0` / `PORTABLE_RTL` is the only available backend. Selecting
`DESIGNWARE` in a JSON profile is rejected before invoking any tools. A direct
nonzero RTL selection deliberately fails elaboration; there is no fabricated
DW model, black-box area estimate, or silent portable fallback.

After **explicit commercial-tool authorization**, qualify one unit first:

1. Pin the installed IP version and licensed component, precision and parameters.
   Verify fused single-rounding semantics; a multiply followed by a separately
   rounded add is not an FMA replacement. Check NaNs, gradual underflow, tininess
   policy, signed zero, rounding modes and vendor-status to `NV/DZ/OF/UF/NX` mapping.
2. Implement a real pipeline/handshake adapter satisfying the contract above,
   or explicitly create a new latency profile and remeasure cycles. Do not assume
   the local IP supports a requested stage count or guarantees 2 ns.
3. Run numerical and cycle tests against an independent oracle and the portable
   backend with stated tolerances only for non-IEEE operations (EXP is faithful, not
   correctly rounded: compare it bit for bit with its model and check the faithful bracket).
4. Synthesize the isolated unit, inspect `resources*.rpt`, `references*.rpt`,
   mapped area and timing, then integrate the same qualified backend into all
   three cores. Preserve ASAP7 corner, loads and constraints across comparisons.

DW source/models remain in their licensed installation; never copy proprietary
library contents into this public repository. Keep portable and DW result tables
separate. Do not combine portable cycles with a different DW pipeline's area/WNS.

## Reproduction (open-source tools only)

The historical reproduction commands (`common-fp-check`, `shared-reduce-check`,
the ASIC preflight and its profile tests) have been retired.
The FP32 FMA checks are:

```bash
python3 tools/checks/common/run_fp32_fma_ieee_pipe_checks.py --out build/checks/fp32_fma_ieee_pipe
python3 tools/checks/rvv/run_rvv_fp32_ieee_checks.py --out build/checks/fp32_ieee_oracle
python3 tools/checks/common/run_fp32_zero_sign_checks.py --out build/checks/fp32_zero_sign
python3 tools/checks/common/run_fp32_divsqrt_checks.py --out build/checks/fp32_divsqrt
```

The FP32 helper unit (`Common_fpHelper`: sign injection, FCLASS, FEQ/FLT/FLE, FMIN/FMAX) against an
exact reference of the RISC-V rules, with a rational cross-check and mutants that must fail
(`--exhaustive`: every FP32 encoding against six partners):

```bash
python3 tools/checks/common/run_fp_helper_checks.py --out build/checks/fp_helper --exhaustive
```

The FP32 exp (FP32Exp behind `Common_fpExpApprox`) check: RTL against the C model
`tests/rtl/fp32_exp_model.h` bit for bit, faithfulness and ULP error against exp(x) (MPFR when
available), monotonicity, the 4/5/6-stage latency and handshake, the exception flags against the flag
oracle of the model, and the Python models `tools/lib/kernel_images.exp_approx_bits` and `exp_approx_flags`
against the C model (`--full`: all 2^32 inputs, also for the flags; `--upstream`: also the vendored upstream
exhaustive test):

```bash
python3 tools/checks/common/run_fp32_exp_checks.py --out build/checks/fp32_exp --full --threads 8
```

The common unit test covered native/reference and aligned-RNE FMA comparison,
4/5-stage latency, early forwarding, bubbles, reset with work in flight, EXP,
iterative DIV/SQRT, 2/4/8-lane tree comparison and unavailable-backend rejection.
The frozen pre-refactor references were test-only and absent from all core filelists.
Shared-reduction checks enabled Verilator assertions, exercised backpressure,
in-flight reset, masks, flags, tags and ordered/unordered/DOT equivalence, and
inventoried elaborated instances. The inventory step used a system Verilator
5.020 (`--xml-only`); simulation used OSS-suite Verilator.
