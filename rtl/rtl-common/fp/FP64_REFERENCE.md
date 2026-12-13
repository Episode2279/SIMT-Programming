# Shared FP64 arithmetic and three-core integration

`CommonFp64Cluster` now defaults to `PIPELINED_FMA=1`, selecting the real
five-stage `CommonFp64FmaPipe` through `CommonFp64Lane`. `CommonFp64Serial`
remains the reference implementation and supplies iterative DIV/SQRT and
non-FMA helpers. Legacy serial mode is available with `PIPELINED_FMA=0`.
Pipelined arithmetic is integrated into all three opt-in core adapters; this
does not establish end-to-end peak throughput, 2 ns timing or full HPL/HPCG
compatibility. The old FP32 root configuration leaves FP64 disabled.

The arithmetic pipeline registers pre-multiply alignment, 53×53 multiplication,
product/addend accumulation, normalization, and rounding/result separately.
With no backpressure its latency is five cycles and FMA initiation interval is
one cycle; it is not a combinational FMA followed by output-delay registers.

## Numerical contract

`Common_fp64_types::fp64_op_t` preserves the existing RVV FP64 operation encodings.
The implementation uses vendored HardFloat for binary64 arithmetic, conversion,
comparison and iterative DIV/SQRT. RISC-V exception bits, canonical arithmetic
NaNs, tininess after rounding, rounding modes 0–4, and directed round-to-odd
FP64-to-FP32 conversion follow the original standalone RVV backend.

Inputs are raw encodings. Core adapters remain responsible for NaN boxing,
instruction legality, dynamic-rounding resolution, destination selection,
architectural flags, and scalar/vector dependency bookkeeping.

## Request and response protocol

- A request transfers only on `i_valid && o_ready` at a rising edge.
- Accepted operands and metadata may change immediately after acceptance.
- A response transfers only on `o_valid && i_ready`.
- Result, flags, illegal status and tag remain stable under backpressure.
- Reset discards every pending operation and response.
- Each serial worker accepts at most one outstanding operation; iterative
  DIV/SQRT has variable latency. Each FMA pipeline can hold five operations.
- A serial worker registers an accepted request before any arithmetic and works
  in registered steps (request, operand recoding and integer normalization,
  execution, response): a helper response is valid three cycles after
  acceptance, and a DIV/SQRT starts iterating two cycles after acceptance.
  Helper requests share their lane's arbitration and can reduce the accepted
  FMA rate; II=1 refers to an uninterrupted FMA stream, not arbitrary op mixes.

## Partition-local resource counts

The cluster's `NUM_FMA_UNITS` instantiates exactly that many FMA/helper lanes.
`NUM_DIVSQRT_UNITS` independently instantiates that many iterative workers whose
FMA and helper generate branches are disabled. A DIV/SQRT worker therefore does
not silently add another FMA. Helper/conversion logic is replicated per FMA
lane in this implementation and must be included in area
accounting; helper-resource sharing is not implemented here.

For GPU use, instantiate one cluster per partition and connect only that
partition's requesters. There is no global cross-partition arbitration. Total
FMA count is `partitions * NUM_FMA_UNITS`; DIV/SQRT count is calculated similarly.
Do not instantiate a zero-FMA cluster to represent disabled FP64: prune the
whole cluster in the enclosing adapter instead. A zero-DIV/SQRT cluster returns
an explicit illegal response for DIV/SQRT, rather than accepting and deadlocking.

Within a cluster, requesters arbitrate fairly for available appropriate workers.
There is one independently backpressured tagged response port per requester;
responses from different resource classes can finish in a different order from
their requests. This is not an instruction reorder buffer: a core adapter must
retain its native issue, dependency and architectural-completion constraints.
Response arbitration locks a selected response while it is backpressured.

## Validation

Run the bounded, open-source-only checks with a fresh output directory:

```sh
python3 tools/checks/common/run_common_fp64_checks.py \
  --out-dir build/common_fp64_reference_checks
```

The serial numerical test reuses the existing independent host IEEE/fenv oracle;
the pipeline has separate special/random/rounding/flags and sustained-rate tests.
Pool tests exercise tagged ownership, FMA/DIV concurrency,
arbitration, bounded progress, result stability, exceptions, unsupported capacity
and reset with multiple FMA/DIV resource configurations, including a four-requester
partition with four FMA workers and one DIV/SQRT worker. These tests do not
replace core-level mixed-precision, RF/LSU or compiler validation. Verilator's
elaborated hierarchy is also checked against the requested FMA/DIV counts, so
the test detects hidden or missing arithmetic workers without an EDA run.

## Integration boundaries

The `experiments.fp64` entry of the root `experiment.json` selects P8, four aggregate FMA64 and two DIV/SQRT64
units, retaining eight FMA32 units. GPU owns two separate local pools, each with
two FMA64 and one DIV/SQRT64; scalar/vector RVV share one aggregate pool, while
Carillon threads share one aggregate pool. Requested counts are physical
instances, not artificially limited dispatch rates.

The GPU and MIMD cores have 32 x 32-bit f words per thread: a double lives in an
aligned even/odd register pair {f[r+1], f[r]} (an odd double specifier is an
illegal instruction), and FP32 instructions read and write one word with no
NaN-box check (`GPU-RTL/README.md`, `MIMD-RTL/README.md`). Carillon FPRs are
FLEN64 with two physical 32-bit words per architectural register and NaN-boxed
FP32 values; RVV consumes existing VRF word pairs and retains a separate scalar
FLEN64 register context. Both words of a double result must physically commit
before the enclosing dependency clears.
LSU requests use the existing common physical service and configured 16-byte
lines, not a parallel hidden memory path.

Current integration deliberately serializes some adapter operations: GPU holds
one D group and stalls the partition until completion; RVV processes one ordered
P/2-element tile at a time; Carillon admits at most one new D instruction per
cycle and has one three-word D collector plus one paired-write ingress. Carillon
packs only one thread's D memory operation per common-LSU request. These are
implementation restrictions, not unavoidable architectural characteristics.
Native `LOAD_POLICY=NON_BLOCKING` is not a claim of nonblocking D loads in all
three new adapters. Further overlap/packing work is needed before an equal-policy
FP64 latency-hiding comparison.

The compiler emits real scalar D or RVV e64 instructions for three bounded
dyadic-data kernels. Host rational results, target bitwise checks, image hashes,
and deliberately corrupted expected results are checked independently. These
inputs avoid accumulation-rounding ambiguity; the separate arithmetic tests cover
rounding/NaNs/subnormals/exception flags. RVV DGEMM16 only uses up to 16 columns
at once, so N16 versus N32 is not a meaningful concurrency scaling experiment
for this particular kernel.
