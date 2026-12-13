# Stream registers (SSR) and FP repetition (FREP)

Organization C (a reference organization, not part of the main comparison: README, "Comparison
experiments"): stream semantic registers and FP instruction repetition, inspired by Snitch (Schuiki et al., arXiv:1911.08356; Zaruba et al.,
arXiv:2002.10143), with this project's own encodings. The encodings and the architectural
semantics below are common to the MIMD core and the SIMT (GPU) core. Core-specific
implementation notes are in sections 4 (MIMD) and 5 (SIMT); section 6 lists the points where the two
implementations differ.

## 1. Encodings

| Item | Encoding |
| --- | --- |
| `ssr` (enable) | CSR `0x7C0`, bit 0. Other bits read as zero and ignore writes |
| Stream configuration | CSR `0x7D0 + 16*s + f`, stream `s` in {0, 1, 2}, field `f` below |
| `frep.o rs1, n` | opcode `0x2b` (custom-1), funct3 `000`, rd = 0 (rd = 1: FREP-only operand supply), instr[24:20] = n - 1, instr[31:25] = stagger |
| `frep.i rs1, n` | opcode `0x2b`, funct3 `001`, otherwise as `frep.o` |

Stream configuration fields:

| f | Name | Width used | Meaning |
| --- | --- | --- | --- |
| 0 | `base` | 32 | Write: base byte address; arms and starts the stream. Read: bit 0 = done |
| 1 | `repeat` | 8 | Each element is delivered `repeat + 1` times (read streams) |
| 2..5 | `bound[0..3]` | 16 | Iterations - 1 of dimension 0..3 |
| 6..9 | `stride[0..3]` | 32 | Byte stride of dimension 0..3 (two's complement) |
| 10 | `shape` | 9 | [2:0] dimensions - 1 (1..4 dimensions); [4] `replay1`; [8] 64-bit elements |

Streams 0 and 1 read memory; stream 2 writes memory. Unused CSR numbers in `0x7C0`-`0x7FF`
are illegal. With the stagger field instr[31:25]: bits [3:0] select the register fields that
are staggered (bit 0 rd, bit 1 rs1, bit 2 rs2, bit 3 rs3; rs3 only for the R4 FMA formats) and
bits [6:4] are the stagger maximum `smax`. Iteration `i` (counting from 0) adds
`i mod (smax + 1)` to every selected register number (modulo 32); only fields that the
instruction uses as register operands are staggered (for example not the fixed rs2 field of
`fsqrt.s`).

## 2. Stream semantics

* **Element order.** A stream visits `idx3, idx2, idx1, idx0` in nested order (`idx0`
  innermost) for the configured number of dimensions; element address =
  `base + sum(idx_d * stride[d])`. Each element is delivered `repeat + 1` consecutive times.
* **`replay1` (read streams, at least two dimensions).** Dimension 1 re-delivers the elements
  of dimension 0 from the stream buffer instead of reading memory again (its stride is ignored).
  The block of dimension 0 (`bound[0] + 1` elements) must fit in half the stream buffer (see the
  implementation sections). This is the reuse mechanism that keeps a register-blocked GEMM at
  2 B per FMA: one operand streams with `repeat`, the other with `replay1`.
* **Mapping.** While `ssr` = 1, an FP arithmetic instruction that names `ft0` (`ft1`) as a
  source receives the next delivery of stream 0 (1) and pops it when it starts executing; if it
  names the same stream register in several source fields, every field sees the same element
  and the stream is popped once. A read-stream source takes an element of its operand's width (an
  FP32 source a 32-bit element, a D source a 64-bit element); a source of the other width is
  illegal. An FP arithmetic result written to `ft2` is pushed to stream 2
  instead of the register file (FP32 results as 32-bit elements, FP64 results as 64-bit
  elements; the element width of the stream must match). FP arithmetic means every instruction
  executed by the FP units, including moves, compares, conversions and FP64 operations.
* **Illegal while `ssr` = 1** (the thread halts with the illegal flag): reading `ft2`, writing
  `ft0` or `ft1`, FP loads and stores naming `ft0`-`ft2`, collectives with a stream source,
  and popping or pushing a stream that is not armed or is done.
* **`ssr` writes** wait until the thread has no outstanding FP operation that reads or writes
  `ft0`-`ft2`, so the mapping of every in-flight operation is the one at its issue.
* **Configuration writes** to a stream that is armed and not done are illegal. A read of
  field 0 returns the done bit; the other fields read back their configured value.
* **Done.** A read stream is done when every delivery has been popped; the write stream when
  every element has been accepted by the memory port. Arming a stream clears done.
* **Ordering.** Stream accesses are not ordered with the thread's ordinary loads and stores or
  with other streams. FENCE, FENCE.I, barrier arrival and collectives of a thread wait until its
  write stream holds no pending element and the store-pending condition of the core is clear.
  Read streams are not drained by them: arm a read stream after the barrier that publishes its
  data.

## 3. FREP semantics

* **Body.** The `n` instructions (1..16) following the FREP in program order; each must be FP
  arithmetic (FP destination register, FP source registers only: FMA family, add, subtract,
  multiply, divide, square root, minimum/maximum, sign injection, `fexp.approx.s`, FP32/FP64
  conversions and FP64 arithmetic). Any other instruction in the body is illegal.
* **Execution.** The body executes `x[rs1] + 1` times. `frep.o` repeats the block; `frep.i`
  repeats every instruction `x[rs1] + 1` times before the next one. Iteration 0 issues from the
  instruction stream; how later iterations are supplied is not architecturally visible (the MIMD core
  replays them from an FP sequencer without fetching, the SIMT core fetches them again).
* **Instructions after the body** observe program order, with exceptions that let the integer
  side run ahead during a replay: integer computation, branches and jumps (no FP register, no
  CSR), integer loads and stores (not FENCE), and the run-ahead FP loads of the FREP-only
  supply (below).
* **FREP-only operand supply (`frep.o` with rd = 1 and rs1/rs2 staggering).** Without rd = 1
  staggered sources are ordinary registers (cyclic reuse of the sets). The distinct registers that
  the body names in its staggered rs1/rs2 fields at offset 0, and that no body instruction
  writes, form set 0; set `s` adds `s` to each. Sets `0..smax` are full when the FREP starts
  (software loads them before it). The last body instruction of iteration `i` releases set
  `i mod (smax + 1)` when it starts executing. An FP load after the body whose destination lies
  in a released set may execute while the replay runs; the set becomes full again after as many
  such loads as it has registers, and iteration `i` waits until its set is full. Contract: the
  run-ahead loads fill the sets in iteration order, one load per register per fill.
* **Counting.** Utilization counts actual FMA launches of the backend (replayed FMAs
  included), never front-end instructions.

## 4. MIMD implementation (`MIMD-RTL`)

Parameters `SSR` and `FREP` of `Mimd_core`/`Mimd_cluster`/`Mimd_coreTop` (0 by default: the
logic is not generated and the core is cycle-identical to the core without them).

* **Streams.** Three streams per hardware thread (state per thread context). Read streams
  have an 8-element buffer (64-bit elements, two 32-bit beats for 64-bit elements), so a
  `replay1` block has at most 4 elements; the write stream has a 4-element buffer. Every
  request reserves its buffer slot, so stream responses are always accepted.
* **Element width.** A read stream has 32- or 64-bit elements (`shape` bit 8). A source operand
  takes an element of its own width: an FP32 source (also the single source of `fcvt.d.s`) a
  32-bit element, a D source (a register pair, `MIMD-RTL/README.md`) a 64-bit element. An
  instruction with a stream source of the other width is illegal (the thread halts with the
  illegal flag, as for the reserved encodings of `docs/conventions.md`, rule 6.4); no element is
  reinterpreted or NaN-boxed into the other width.
* **Memory port.** Streams use the core's single 32-bit D-side port (no added bandwidth): the
  core's own load and buffered store requests go first, then one stream request per cycle,
  round robin over the streams of all threads. Stream loads use `SSR_TAGS` (8) extra port tags
  `LOAD_TAGS..LOAD_TAGS+SSR_TAGS-1`, so the port tag is one bit wider. `SSR_PORT = 1` (a
  separately labeled comparison, scratchpad organization only) gives the streams a second port.
* **Pipeline.** Operand substitution and pops happen when the instruction launches in X; the
  D stage admits a stream consumer only when its delivery is available. Stream-2 results are
  redirected at the FP write ports; a write-stream credit is taken at launch.
* **FREP.** One sequencer per core (16-entry body buffer), owned by one thread at a time; a
  thread's FREP waits in D while another thread owns it. The FREP instruction reads rs1 in X
  and starts the sequencer when it leaves X (its thread issues nothing else meanwhile).
  Replayed instructions are decoded and checked by the normal D-stage hazard logic and launched
  through X. A run-ahead integer instruction goes before the replay; with `ISSUE_SLOTS=2` a
  run-ahead memory instruction of the same thread pairs with a replayed FP instruction.

## 5. SIMT implementation (`GPU-RTL`)

Parameters `SSR` and `FREP` of `Gpu_partitionedCore`/`Gpu_partitionCore` (0 by default: the logic is not
generated, the stream CSRs and custom-1 stay illegal, and the core is cycle-identical to the core without
them). Experiments select SSR with the `ssr` block (`{"gpu": true}`) of `tools/workflows/run_experiment.py`
and FREP with `core_overrides.gpu.FREP = 1`; both together give stream registers in FREP bodies
(section 5.4). Both memory organizations whose ports answer in request order take them: the cache-less shared
LSU (organization A, `DSIDE` 0) and the scratchpad (TCDM + DMA, `DSIDE` 3, every mapping;
sections 5.2 and 5.8).

### 5.1 Context

* An SSR/FREP context is one warp of a partition: `WARP_SLICES` slices of four threads that
  issue together (SL = 4 * `WARP_SLICES` lanes). P8 N64 with `WARP_SLICES` 2: SL = 8, four contexts per
  partition; P8 N128 with `WARP_SLICES` 4: SL = 16, four contexts per partition.
* The CSR state (`ssr`, the stream configuration, the FREP loop) belongs to the context. Configuration
  fields other than `base` are warp-uniform; `base` and the stream position are per lane.
* An instruction executes beat by beat (one slice of four lanes per beat) and leaves the instruction
  buffer after its last beat (the buffer's pop). The SIMT rules below are stated in terms of those
  beats and that pop.

### 5.2 Stream registers (`SSR = 1`)

`SSR_DEPTH` = 8 and `SSR_WDEPTH` = 4. The engine is `GPU-RTL/ssr/GpuSsr.sv`, one per partition.

* **Context and CSRs.** One context per warp. `ssr` is per context. A CSR instruction
  executes beat by beat; each beat writes its lanes' base values, and warp-uniform fields (and `ssr`)
  must agree across the active lanes of the beat and with an earlier beat of the same instruction. The
  stream is armed when the base write retires, with the lanes that executed it (and are live); inactive
  lanes neither generate requests nor consume elements. All six CSR forms apply to every stream CSR (the
  old value of field 0 is the done bit). Field reads return the stored width-limited value (the shape
  keeps bits 8, 4 and 1:0); field 0 reads the done bit (1 for an idle stream).
* **Element order and reuse.** Repeat as specified. `replay1` (shape bit 4) as specified: arming it on
  the write stream, with one dimension or with a window above `SSR_DEPTH`/2 = 4 elements is illegal.
  The engine also replays, transparently, when stride[1] = 0 with at least two dimensions and a window
  that fits (the addresses are the same). Dimension 1 is then not fetched. A register-blocked GEMM (4 x 4
  block per thread) streams A with `repeat` = 3 and B as a 4-column window replayed over the 4 rows: 8
  element fetches per 16 FMAs per thread, 2 B per FMA, the traffic of the explicit-load kernel.
* **Engine.** Per context and stream an address generator (four index counters and four dimension
  offsets; the element offset is their sum) and, for the read streams, a FIFO of `SSR_DEPTH` entries of
  all SL lanes with per-lane valid bits. An element is one command of the memory admission unit (a
  synthesized FLW with rd 0/1, or an SW whose data the engine supplies) that allocates one entry; the
  unit sends it beat by beat. Commands are offered round-robin over (context, stream) and alternate with
  the instruction buffer's memory instructions on the unit's command port. A read command is offered
  only while its FIFO has a free entry and every beat's slice is below its load budget; the unit checks
  the budget again for every beat.
* **Admission.** Element commands are not architectural instructions: they take no issue slot, they do
  not use the integer register-file read port (the engine supplies the address), and they are not held by
  a memory drain hold (a FENCE may be waiting for the write stream). Stream loads count only toward the
  slice's load budget (`LOADS_PER_SLICE`), not as loads of the slice: control instructions and stores do
  not wait for them. The streams share the partition's LSU port: SSR adds no memory bandwidth.
* **Responses.** A FP load response with rd 0/1 belongs to a stream when that slice has a stream load of
  that stream in flight (per-slice counters), and a per-beat pointer names the entry: the engine matches by
  order, not by a tag. This is the one property SSR needs from the memory port: per slice, the responses
  return in the order of the requests, one response per request (beat) with all its lanes. The cache-less
  shared LSU has it (one in-order response stream for the core). On the scratchpad (`DSIDE` 3) the
  partition is one request source of the wide front end (`Common_dsideWideL1` `BACKEND = 1`): an accepted
  request holds a completion slot, the slot collects the lanes from the one-cycle TCDM channel and the
  external channel, and the source exposes only its oldest slot, so a TCDM response waits behind an older
  external one and the order holds per partition. The element commands take the partition's memory
  admission unit and the same address check as instructions (TCDM, DMA register window, external memory);
  elaboration and `run_experiment.py` accept these two organizations and reject the data-cache ones
  (`DSIDE` 2, or the shared LSU with a data cache), which are not qualified for SSR. Responses arriving for
  a disarmed stream are dropped, and arming waits until the previous arming's requests have returned.
* **Consumption per lane.** Each lane has its own cursor (window base, offset in the window, repeat
  count, window iteration); an instruction that names ft0 (ft1) in any source field advances it once, at
  the instruction buffer's pop, for the lanes that executed the instruction legally (the engine collects
  them over the beats). The element's data must be present for each beat's lanes when that beat
  executes, so beat yields and replays never consume twice. An entry, or a window of entries, is released
  when every armed live lane has passed it. Divergent consumption is therefore exact; an armed lane that
  never pops keeps the stream from advancing.
* **Readiness.** "Element present for the beat's lanes" and "write slot free" join the dependency
  checks: an instruction is not collected (and a later beat does not join a wide command, and the raw
  head is not collected beside a replay) until its stream data are there. A collected instruction keeps
  them, because nothing else of its stream pops before it retires. The collector still reads f0/f1 from
  the RF; the operand of the beat is replaced by the stream element at execution.
* **Write stream.** An FP result of rd 2 while `ssr` is set is pushed into the lane's next slot instead of
  the RF (the ft2 scoreboard still serializes ft2 writes of a slice, so at most one push per lane is in
  flight; the slot is checked when the instruction executes). A store command is offered when every armed
  live lane has pushed the head element. Pops beyond a read stream's end and pushes beyond the write
  stream's last element are illegal.
* **Write-stream sources.** Every FP32 result reaches ft2, also those of FDIV/FSQRT (the ft2 scoreboard
  orders them); FP64 results to ft2 are illegal (section 6).
* **Drains.** FENCE, barrier and the block collectives wait until no push is in flight and the write FIFO
  is empty. Halt and illegal instructions wait only until no push is in flight and nothing can be stored
  (an element still waiting for pushes of the halting lanes is stored after they halt, which removes them
  from the active mask); so does an FP instruction that is illegal for some of its lanes only (a dynamic
  rounding mode while their `frm` is reserved). An element command already accepted by the memory
  admission unit keeps its lanes when one of them halts. The final host store waits for every context.
  v1 restriction: the pushes of an element must be convergent before a FENCE, barrier or collective of
  the context. The waiting
  instruction is the head of the context's instruction buffer and its lanes are live, so the buffer
  never flushes it: it yields and is offered again, and the stream's other lane group, whose lanes are
  at other PCs, is fetched only after the buffer empties (a stop instruction pops, or a head that no
  live lane holds is flushed). A barrier or collective is not accepted before the write stream drains,
  so its lanes are not blocked either. The lanes that owe the pushes therefore never run. (This differs
  from the block-wide collective wait that FENCE and FP64 starts no longer have, `GPU-RTL/README.md`:
  there they waited for a generation that waited for them; here the dependency is inside one instruction
  stream. Removing it would need the waiting lanes to give up the stream, so that the scheduler restarts
  it at another lane group.)
* **Intra-warp pipelining.** An instruction that names f0, f1 or f2 in any field keeps the
  one-instruction-per-warp path whether `ssr` is set or not (`GPU-RTL/README.md`, "Intra-warp
  pipelining"): its stream operands are substituted at its replay, its elements consumed at its pop and its
  ft2 result pushed, which needs the instruction to stay the stream's head until it retires. Other FP32
  arithmetic may be pipelined; its replay is not an execution for the engine (it names no stream register, so
  it consumes and pushes nothing), and an `ssr` write cannot change how a pending pipelined instruction reads
  its operands.
* **`ssr` writes.** Setting `ssr` waits for FP writes of ft2 and FP loads of ft0/ft1 of the context in
  flight; clearing it waits for FP writes of ft2 in flight and an empty write FIFO. The streams keep their
  state while `ssr` is clear; the engine issues no element request then, so an explicit FLW of ft0/ft1 is
  never taken for a stream response.
* **Illegal (the beat's lanes halt).** While `ssr` is set: reading ft2, writing ft0/ft1, FP64 or
  collective instructions naming ft0-ft2, FP loads/stores naming ft0-ft2 (every lane faults at the
  address check), popping a stream not armed for the lane or past its end, pushing to a stream not armed
  for the lane or beyond its last element. Configuration writes to an armed stream that is not done,
  arming with shape bit 8 (64-bit elements, v1) or an illegal `replay1`, and non-uniform fields. The check
  is per beat, so one violating lane halts the lanes of its beat.
* **PC-group policy (unsupported: `GROUP_POLICY` 0).** The stream configuration belongs to the warp, so a
  program whose lanes all execute the same stream set-up is legal only if they execute it as one lane group:
  a later lane group's configuration write to the stream an earlier group of its warp armed is a write to an
  armed stream that is not done, which is illegal. The C kernels (`gemm{n}tcs`, `gemm{n}tcsf`, `axpy{n}tcs`,
  `axpy{n}tcsf`) arm their streams after a block that one thread executes alone (the DMA commands), so their
  SSR set-up relies on the warp having reconverged there. Min-PC PC-group scheduling (`GROUP_POLICY` 1, the
  fair point) runs the lane group that is behind first, so the warp arrives at the set-up converged. With
  round-robin leaders (`GROUP_POLICY` 0) the warp's other lanes can run past the single-thread block and arm
  the streams first; the issuing thread's configuration write is then illegal and halts it, and the program
  does not complete. Organization C with `GROUP_POLICY` 0 is therefore not supported.
* **Kernel-window record.** With markers, every GPU run prints `[gpu-kernel]` (simulation only): FMA lane
  operations accepted by the FP backend, instructions, memory and SSR events, and eight exclusive
  execute-slot classes per partition-cycle (FP backend accept, other execute, SSR wait, replay wait,
  yield, nothing presented, collect only, other wait); `run_experiment.py` stores it as
  `gpu_kernel_events`.

### 5.3 FP repetition (`FREP = 1`)

* **Decode.** `Gpu_decoder` (`FREP=1`) accepts opcode 0x2b with funct3 000/001, rd = 0 and instr[24] = 0
  (body length 1..16) and marks it `frep` with an x[rs1] read; rd = 1 is illegal (section 6). The raw-head
  decoder knows it too, so `HEAD_INT_PRIORITY` treats a FREP as a plain integer instruction; a FREP chosen
  first that does not execute (it faults and waits for the drain) is not chosen first again until a FREP
  executes.
* **Execute (`GpuCore.sv`, `g_frep`).** The FREP executes beat by beat on the primary path. Each beat
  checks that x[rs1] is equal over its lanes and equal to the value of the earlier beats of the same
  FREP; otherwise the FREP is illegal for all its lanes: it drains like any illegal instruction and
  halts them, and the lanes of its earlier beats are halted at the FREP as well (they have executed
  nothing since: the FREP ends the stream). When the FREP leaves the instruction buffer (after its last
  beat), its loop becomes active for the lanes that executed it.
* **Loop state per context.** start, end, x[rs1] (`rep`), remaining (`rem`: redirects left for frep.o,
  repetitions left of the current instruction for frep.i), stagger field, iteration mod (smax + 1),
  mode, lane mask. The lane-PC update of a body instruction sends `end` to `start` (frep.o) or keeps the
  PC (frep.i) while `rem` > 0; the instruction's pop (after its last beat) advances the state. The loop
  ends after its last iteration, or when every lane of it has halted.
* **Fetch (`GpuWarpIBuffer.sv`).** FREP ends the stream (no window past it is fetched before it
  executes). Every stream start copies the context's loop state (active, `rem`, iteration) into the
  buffer, which uses the core's constants (bounds, mode, `rep`, stagger); this also resynchronizes it
  after a stale-head flush. A window slot in [start, end] is rewritten before it is buffered: the stagger
  offset is added to the selected fields that are register operands, and a word that is not FP arithmetic
  becomes the illegal word 0, so the body-legality fault is the ordinary illegal-instruction path. frep.o
  redirects the slot at `end` to `start`; frep.i redirects each body slot to itself (one repetition per
  fetch window). The body has no control flow, so this redirect is always right.
* **Replay by re-fetch.** Iterations 1 and later are fetched, decoded, collected and scheduled again
  through the normal instruction path (no sequencer body buffer) and read the latest register values
  through the normal scoreboards; nothing is kept from an earlier collection. This is not architecturally
  visible; a 16-word template buffer per context that avoids the re-fetch is a later option.
* **Lane groups.** While a loop is active, the other lanes of its warp are held (scheduler and
  instruction buffer), so the loop's lanes stay the warp's only lane group. Without this, a lane group
  that reached the FREP later could start another FREP on the same context, or run into the body. Other
  warps interleave freely.
* **`WARP_SLICES`.** A body instruction that keeps its PC (frep.i, or a one-instruction frep.o body) does
  not yield after one of its beats executed (it waits, as `beat_hold` does): the buffer would offer it
  again with the lanes at its PC, the executed ones included.
* **Program order.** Instructions after the body wait for the loop (no integer run-ahead; section 6).
  While a loop is active, no instruction of its warp is pipelined: every body instance keeps the
  one-instruction-per-warp path (collected, replayed, then popped), so the loop state advances at its pop
  as above (intra-warp pipelining, `GPU-RTL/README.md`).
* **FREP-only operand supply.** rd = 0 with staggered rs1/rs2 (ordinary cyclic reuse of the register
  sets): explicit loads before each FREP fill all the sets.
* **Checks (simulation only).** No FREP while the context's loop is active; only rewritten body words
  execute in a body; after a body pop every live lane of the loop is at the instruction's successor.
* **Statistics.** `[gpu-frep]` and `[gpu-frep-kernel]` (whole run, harness kernel window; printed by
  every GPU simulation): FP32 FMA lane accepts of the FP backend, FP32 arithmetic lane and beat accepts,
  instruction admissions, fetch requests, fetched (buffered) words, body words fetched again, fetch-side
  redirects, loops started, body completions, completions of iteration >= 1, faulting FREP beats and
  cycles a beat waited instead of yielding.

### 5.4 SSR and FREP together (`SSR = 1`, `FREP = 1`)

Every iteration of a FREP body is a separate instruction-buffer entry (section 5.3), so the stream rules of
section 5.2 apply to each re-fetched instance as to any instruction:

* **Pops and pushes.** An instance pops ft0/ft1 and pushes ft2 at its own instruction-buffer pop, once per
  instance whatever the number of source fields; frep.o and frep.i bodies therefore consume one element
  per instance, in the program order of the expanded loop.
* **Stream registers** are recognized in the buffered word, after the stagger rewrite, so a staggered field
  that lands on f0-f2 names the stream register in that iteration (the rules of section 5.2 then apply,
  for example writing ft0 is illegal).
* **Readiness.** Stream data for the beat's lanes and a free write slot are part of the collection and
  execution readiness of every instance (section 5.2). A body instruction that keeps its PC (frep.i, or a
  one-instruction frep.o body) never yields after one of its beats executed (section 5.3); while it waits
  for stream data it waits in place: the element it needs is the oldest unconsumed one of its stream,
  which the engine fetches independently of the instruction stream (no later instruction has to run first).
* **Kernels.** `gemm{64,128}ssrfrep`: the SSR GEMM with the first and the last k step and frep.o over the
  16 FMAs of the block for the N-2 middle steps; `axpy{1024,4096,16384}ssrfrep`: one frep.o over the eight
  `fmadd.s ft2 = s*ft0 + ft1` (`tests/assumption1/scaling.c` `SSR_FREP`, the oracles of `gemm{n}pk6` and
  `axpy{n}`).

### 5.5 Added state (v1 parameters)

Registers per resident context (SL = 4 * `WARP_SLICES` lanes, B = `WARP_SLICES`); SSR in `GpuSsr.sv`, FREP
in `GpuCore.sv` (`INSN_ADDR` 16) and `GpuWarpIBuffer.sv`:

| Item | Bits |
|---|---|
| SSR descriptors (3 streams): per-lane base SL*32, repeat 8, bounds 4x16, strides 4x32, shape 4 | 3 x (32*SL + 204) |
| SSR address generators (3): armed, active mask SL, done, 4 index counters x16, 4 dimension offsets x32 | 3 x (SL + 194) |
| SSR read FIFOs (2): 8 x SL x 32 data + 8 x SL valid | 2 x 264*SL |
| SSR read FIFO control (2): head, tail, count, replay, window, response pointer per beat | 2 x (14 + 3*B) |
| SSR per-lane read cursors (2): window base 4, window offset 2, repeat 8, window iteration 16 | 2 x 30*SL |
| SSR write FIFO 4 x SL x 32, head, per-lane push position 3 | 131*SL + 2 |
| SSR write-stream length and elements stored, CSR value before the instruction | 96 |
| SSR ssr bit, executed-lane mask, stream loads in flight per slice (2 x 4) | 1 + SL + 8*B |
| FREP core: start/end 2x16, rep 32, rem 32, stagger 7, iteration 3, lane mask SL, active/mode/FREP-pending/fault 4 | 110 + SL |
| FREP instruction buffer: active 1, rem 32, iteration 3 | 36 |

SSR at P8 N64 `WARP_SLICES` 2 (SL = 8, 8 contexts per core): 7.9 kbit per context, 61.8 kbit per core; at P8
N128 `WARP_SLICES` 4 (SL = 16, 8 contexts per core): 14.5 kbit per context, 113.2 kbit per core (plus 82 bits
per core for the admission unit's current command and the round robin). The read FIFOs are 53-58% of it.
No LSU tag bit is added. FREP: 154 bits per context at SL = 8 (1.2 kbit per core), 162 at SL = 16. Counts are
gross logical storage; no area or timing claim follows from them.

### 5.6 Checks and kernels

* `tools/checks/gpu/run_gpu_ssr_checks.py` (testbench `tests/rtl/gpu_ssr_tb.sv`): directed and random
  programs against a Python reference of the stream element order, word for word, for P8 with two beats,
  one partition with four beats and an FP32-only build with one beat, with random LSU response
  backpressure (`+GPU_RSP_STALL`), a negative control and five source mutants (double consume, inactive
  lane consumes, window off by one, write FIFO not drained, stale element after reconfiguration).
* `tools/checks/gpu/run_gpu_frep_checks.py` (testbench `tests/rtl/gpu_frep_tb.sv`, programs
  `tools/checks/gpu/frep_programs.py`): directed and random programs against their FREP-expanded
  references, exact FP32 oracles, injected stale-head flushes (periodic, and targeted mid-loop restarts of
  one stream: at least one per configuration must land in an advanced loop) and a `FREP=0` negative control.
  Its SSR configurations (SSR=1) also run SSR tests: stream registers in FREP bodies against the expanded
  program on the same model. Mutants: eight FREP mutants and two combined ones (a re-fetched instance that
  does not pop its streams; a body instruction that does not wait for its stream data).
* `tools/checks/gpu/run_gpu_tcdm_checks.py --ssr` (program `tests/assumption1/gpu_tcdm_directed.c` CASE 8 and
  9): the scratchpad models with SSR and FREP run every directed scratchpad case and the stream cases: TCDM
  read and write streams; under FREP a read stream and the write stream alternating TCDM and external words
  (a one-cycle TCDM response of a slice behind its external one); a read stream whose words lie in one bank,
  with repeat, beside a replayed window; on the shared mapping and in a partition's own region; with a
  negative control and the mutants ring_out_of_order (the wide front end exposes a complete younger
  response first) and response_pointer_stuck.
* Kernels (data and oracles of the explicit-load kernels): `gemm{64,128}ssr` and
  `axpy{1024,4096,16384}ssr` (`tests/assumption1/scaling.c` `GEMM_SSR`, `AXPY_SSR`: A with repeat 3 and B
  as a 4-column window over the 4 rows, C through the write stream of the last k step; AXPY with three
  streams and eight `fmadd.s` per loop) against `gemm{n}pk6` and `axpy{n}`; `gemm{n}frep` (`GEMM_FREP`:
  per item and two k, 16 explicit loads into the register sets of k (A f0/f2/f4/f6, B f8/f10/f12/f14)
  and k + 1 (odd registers), then frep.o over the 16 FMAs of the 4 x 4 block, two iterations, stagger
  0x16) and `axpy{n}frep` (`AXPY_FREP`: eight loads, frep.o over one FMA with rd/rs2/rs3 staggered (0x3d),
  four iterations, four stores) against `gemm{n}pk6` and `axpy{n}t`.
* Scratchpad kernels (`DSIDE` 3, `tests/assumption1/tcdm_kernels.c` with `TC_GPU` and `TC_ORG_C`): `gemm{n}tcs`
  and `gemm{n}tcsf`, `axpy{n}tcs` and `axpy{n}tcsf`, the MIMD cluster's organization C inner loops on the
  GPU's tiles, DMA commands and barriers, with the data and oracles of `gemm{n}tc` and `axpy{n}tc`. GEMM: per
  step, A of the thread's block as stream 0 (repeat 3, rows, k) and its B columns as stream 1 (a four-column
  window replayed over the four rows, then k), the 16 accumulators loaded from the C tile (zeroed at the
  block's first k chunk) and stored back with explicit FP loads and stores while `ssr` is clear; `tcs`
  loops over four k steps of 16 `fmadd.s`, `tcsf` repeats the 16 `fmadd.s` with one frep.o over the chunk.
  AXPY: three streams. The FREP-only `*tcf` loops need frep.o with rd = 1 and are MIMD only.
* The FREP check that hung with injected flushes (p8_wb4_fp64 `rand20261302_18`, frep.i over fsqrt.d after
  divergent lanes, then a barrier) waited for the FP64 start rule: a replayed fsqrt.d of one stream did not
  start while the other stream's lanes were collecting at the barrier. FP64 starts and FENCEs no longer wait
  for a collecting generation (`GPU-RTL/README.md`, `run_gpu_divergence_checks.py` CASE 2 and 3).

### 5.7 Measurement (`issue_slots` = 1, cache-less LSU, line 4*P bytes)

At the fair point of this measurement (min-PC PC groups with `MINPC_GUARD` 64, the common instruction cache,
`FP_MOVE_PRIORITY` 1), one build with `SSR = 1` and `FREP = 1` per point. Kernel span: the
harness's measurement window. FMA utilization: the kernel's FMAs divided by P x span. Baseline:
`gemm{n}pk6` and `axpy{n}t`; SSR: `*ssr`; SSR+FREP: `*ssrfrep`; FREP-only: `*frep`; speedups against the
baseline, and for SSR+FREP also against SSR. Every run passes its bit-exact oracle and its negative
control. The baseline kernels take the same number of cycles on the build without the two features (19 of
19 compared). At the preceding fair point (without `FP_MOVE_PRIORITY`) the SSR and FREP-only spans also equalled those of builds with
only `SSR = 1` or only `FREP = 1`; that comparison was not repeated.

| P | N, WARP_SLICES | Kernel | Baseline span | Util. | SSR span | Util. | Speedup | SSR+FREP span | Util. | Speedup | vs SSR | FREP span | Util. | Speedup |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 64, 2 | GEMM64 | 39,938 | 82.0% | 35,067 | 93.4% | 1.139 | 34,165 | 95.9% | 1.169 | 1.026 | 42,273 | 77.5% | 0.945 |
| 8 | 64, 2 | GEMM128 | 293,887 | 89.2% | 273,195 | 96.0% | 1.076 | 265,747 | 98.6% | 1.106 | 1.028 | 317,005 | 82.7% | 0.927 |
| 8 | 64, 2 | AXPY1024 | 1,347 | 9.5% | 675 | 19.0% | 1.996 | 681 | 18.8% | 1.978 | 0.991 | 1,544 | 8.3% | 0.872 |
| 8 | 64, 2 | AXPY4096 | 4,389 | 11.7% | 1,827 | 28.0% | 2.402 | 1,833 | 27.9% | 2.394 | 0.997 | 4,477 | 11.4% | 0.980 |
| 8 | 64, 2 | AXPY16384 | 16,363 | 12.5% | 6,435 | 31.8% | 2.543 | 6,441 | 31.8% | 2.540 | 0.999 | 16,459 | 12.4% | 0.994 |
| 8 | 128, 4 | GEMM64 | 39,770 | 82.4% | 35,700 | 91.8% | 1.114 | 34,915 | 93.9% | 1.139 | 1.022 | 47,177 | 69.5% | 0.843 |
| 8 | 128, 4 | GEMM128 | 294,093 | 89.1% | 273,706 | 95.8% | 1.074 | 266,088 | 98.5% | 1.105 | 1.029 | 315,732 | 83.0% | 0.931 |
| 8 | 128, 4 | AXPY1024 | 1,661 | 7.7% | 1,380 | 9.3% | 1.204 | 981 | 13.0% | 1.693 | 1.407 | 2,125 | 6.0% | 0.782 |
| 8 | 128, 4 | AXPY4096 | 4,599 | 11.1% | 2,532 | 20.2% | 1.816 | 2,133 | 24.0% | 2.156 | 1.187 | 5,132 | 10.0% | 0.896 |
| 8 | 128, 4 | AXPY16384 | 15,711 | 13.0% | 7,140 | 28.7% | 2.200 | 6,741 | 30.4% | 2.331 | 1.059 | 17,212 | 11.9% | 0.913 |
| 4 | 64, 4 | GEMM64 | 77,961 | 84.1% | 69,942 | 93.7% | 1.115 | 68,030 | 96.3% | 1.146 | 1.028 | 88,468 | 74.1% | 0.881 |
| 4 | 64, 4 | GEMM128 | 590,755 | 88.7% | 545,982 | 96.0% | 1.082 | 530,450 | 98.8% | 1.114 | 1.029 | 604,919 | 86.7% | 0.977 |
| 4 | 64, 4 | AXPY1024 | 2,276 | 11.2% | 1,397 | 18.3% | 1.629 | 1,413 | 18.1% | 1.611 | 0.989 | 2,855 | 9.0% | 0.797 |
| 4 | 64, 4 | AXPY4096 | 7,911 | 12.9% | 3,701 | 27.7% | 2.138 | 3,717 | 27.5% | 2.128 | 0.996 | 8,775 | 11.7% | 0.902 |
| 4 | 64, 4 | AXPY16384 | 29,667 | 13.8% | 12,917 | 31.7% | 2.297 | 12,933 | 31.7% | 2.294 | 0.999 | 32,957 | 12.4% | 0.900 |
| 4 | 128, 4 | GEMM64 | 78,694 | 83.3% | 71,538 | 91.6% | 1.100 | 69,542 | 94.2% | 1.132 | 1.029 | 84,082 | 77.9% | 0.936 |
| 4 | 128, 4 | GEMM128 | 588,376 | 89.1% | 547,008 | 95.8% | 1.076 | 531,906 | 98.6% | 1.106 | 1.028 | 646,622 | 81.1% | 0.910 |
| 4 | 128, 4 | AXPY1024 | 2,951 | 8.7% | 2,220 | 11.5% | 1.329 | 1,920 | 13.3% | 1.537 | 1.156 | 3,076 | 8.3% | 0.959 |
| 4 | 128, 4 | AXPY4096 | 8,612 | 11.9% | 4,524 | 22.6% | 1.904 | 4,224 | 24.2% | 2.039 | 1.071 | 9,555 | 10.7% | 0.901 |
| 4 | 128, 4 | AXPY16384 | 30,394 | 13.5% | 13,740 | 29.8% | 2.212 | 13,440 | 30.5% | 2.261 | 1.022 | 31,837 | 12.9% | 0.955 |

* SSR: GEMM 1.07-1.14 and AXPY up to 2.5 over the baseline, at every point.
* SSR+FREP GEMM: 2.2-2.8% fewer cycles than SSR at every point (the N-2 middle k steps come from the
  instruction buffer), 93.9-98.8% FMA utilization (GEMM128: 98.5-98.8%).
* SSR+FREP AXPY: at N64 6-16 cycles more than SSR. At N128 it takes the same number of cycles less than
  SSR for every length (399 at P8, 300 at P4; 1.02-1.41 over SSR); the cause is not analyzed.
* FREP-only is slower than the explicit-load baseline at every point (0.78-0.99). Every iteration is
  fetched and collected again, and at P4 the GEMM64 FREP kernel yields in 4-9% of the partition-cycles
  (the baseline in 2%).
* `FP_MOVE_PRIORITY` 1 (`GPU-RTL/README.md`: the FP-register write of a simple instruction goes before
  the FP backend's result) joined the fair point for P4 N128 (eight warps of 16 threads in
  one partition). With value 0, the preceding fair point, the SSR GEMM was slower than its baseline
  there: the block's `fmv.w.x fa7, zero` yielded behind the FMA results of the other streams while it
  blocked the partition's single fetch output. It was neither the instruction cache (GEMM64 SSR 98,610
  cycles with the ideal instruction port against 99,132) nor the PC-group policy (97,747 with
  round-robin groups). Spans at P4 N128 with value 0 and value 1, yield and collect-only slots of the
  partition in brackets:

  | Kernel | Value 0 | Speedup | Value 1 | Speedup |
  |---|---|---|---|---|
  | GEMM64 baseline | 78,961 | | 78,694 | |
  | GEMM64 SSR | 99,132 (16,027; 12,398) | 0.797 | 71,538 (344; 364) | 1.100 |
  | GEMM64 SSR+FREP | 97,817 (16,522; 12,453) | 0.807 | 69,542 (596; 315) | 1.132 |
  | GEMM128 baseline | 595,784 | | 588,376 | |
  | GEMM128 SSR | 718,586 (38,146; 85,529) | 0.829 | 547,008 (518; 1,149) | 1.076 |
  | GEMM128 SSR+FREP | 747,804 (100,082; 98,723) | 0.797 | 531,906 (1,513; 1,089) | 1.106 |

  With value 1 SSR+FREP is faster than SSR there as well (1.029 and 1.028), where it was 4% slower for
  GEMM128.
* Value 1 against value 0 at the other kernels and points, same RTL (outputs identical in all 196
  compared runs). Without SSR and FREP (21 kernels at P8 and P4 with N32 and N64 and at P4 N128, 11 at
  P8 N128): 76 of 116 spans do not change, the others change by -9.6% to +0.8% (geometric mean per
  point -0.0% to -0.9%); GEMM64 at P8 N64 takes 39,938 cycles instead of 41,245, so its SSR speedup in
  the table is 1.139 where the table at the preceding fair point had 1.176. No AXPY kernel changes. SSR and SSR+FREP GEMM:
  unchanged at P8, within 0.3% at P4 N64. FREP-only GEMM: 4.9-19.0% fewer cycles, except GEMM64 at
  P8 N128 with 2.6% more (47,177 against 45,992; 3,313 more yield slots in the two partitions).
* `FP_MOVE_PRIORITY` later left the GPU fair point: on the thesis GEMM kernels, which use no stream
  registers, removing it slowed no row by 2% or more (`GPU-RTL/README.md`). Organization C keeps value 1
  (`organization_keys` of `tools/lib/fair_point.py`), the value the measurements of this section were
  made with.

SSR, measured before the integration at an earlier fair point (P8, round-robin PC groups, ideal
instruction port). Kernel-window cycles and FMA utilization (FMA-family lane operations accepted by the
FP backend, divided by 8 lanes x cycles). Baseline: `gemm{n}pk6` and the better of `axpy{n}` /
`axpy{n}t`; SSR: `gemm{n}ssr`, `axpy{n}ssr`. Instructions: architectural instructions admitted in the
kernel window. Bytes: the LSU's lane accesses x 4.

| Kernel | N, WARP_SLICES | Baseline cycles | Util. | SSR cycles | Util. | Speedup | Instructions | Bytes |
|---|---|---|---|---|---|---|---|---|
| GEMM64 | 64, 2 | 39852 | 82.2% | 35104 | 93.3% | 1.135 | 54023 -> 34497 | 544280 -> 541892 |
| GEMM128 | 64, 2 | 296844 | 88.3% | 273232 | 95.9% | 1.086 | 417813 -> 271137 | 4263468 -> 4261060 |
| AXPY1024 | 64, 2 | 1273 (t) | 10.1% | 863 | 14.8% | 1.475 | 885 -> 525 | 13600 -> 13888 |
| AXPY16384 | 64, 2 | 16374 (t) | 12.5% | 6623 | 30.9% | 2.472 | 10568 -> 2925 | 198404 -> 198208 |
| GEMM64 | 128, 4 | 40195 | 81.5% | 35701 | 91.8% | 1.126 | 27219 -> 17570 | 548040 -> 542496 |
| GEMM128 | 128, 4 | 297631 | 88.1% | 273707 | 95.8% | 1.087 | 209118 -> 135892 | 4267168 -> 4261728 |
| AXPY1024 | 128, 4 | 1536 (t) | 8.3% | 1236 | 10.4% | 1.243 | 570 -> 422 | 15136 -> 15248 |
| AXPY16384 | 128, 4 | 15783 (t) | 13.0% | 6996 | 29.3% | 2.256 | 5477 -> 1622 | 200200 -> 199568 |

* Stream consumption: two lane pops per FMA in GEMM (A and B), 16 pushes per 4x4 block; AXPY two pops
  and one push per element. The GEMM keeps 2.07 B per FMA in both versions.
* GEMM: SSR removes 35-36% of the instructions (all loads and stores, the address arithmetic and part
  of the loop control). The explicit loads themselves cost little: they enter the memory admission unit
  and never occupy the execute slot. The baseline's loss is the other non-FMA instructions: each integer
  or CSR instruction holds the partition's execute slot for `WARP_SLICES` cycles, 7.6-11.2% of the
  partition-cycles (plus 2-6% yields, empty cycles and replay waits); the FP backend accepts an FMA in
  82-88% of them. With SSR it accepts one in 92-96%; the remaining loss is the loop control and stream
  configuration on the same slot (1689 instructions per core for GEMM64 at N64, 3.3-6.5% of the
  partition-cycles) and 0.3-0.9% yields.
* AXPY: the baseline is limited by memory-level parallelism, not by admission slots: a memory
  instruction parks its warp until its requests leave, an FSW waits for every load of its slice, and
  the FMA waits for both loads. The streams fetch ahead of the FMAs independently of the instruction
  stream, so AXPY16384 reaches 29-31% of FMA peak, 88-93% of the bandwidth bound of 12 B per FMA at
  32 B per cycle (33.3%). The FP pipe then waits on stream data in 29-45% of the partition-cycles.
  AXPY1024 is dominated by the start and end of the kernel.

### 5.8 Measurement on the scratchpad (`DSIDE` 3)

Backing latency 50 cycles (the DMA's and the instruction cache's external memory), double buffering, `issue_slots` = 1,
the fair point (`tools/lib/fair_point.py`, `WARP_SLICES` 2 at every point below), the warm-up convention, one build
with `SSR = 1` and `FREP = 1` per point. Kernel window: the harness's measurement window; FMA utilization: n^3 / (P x
window). `tc`: the cluster's loop without streams (on the same build; it takes the same cycles as on the build without
SSR and FREP at P8 N32 B and Dbc, GEMM64); `tcs`, `tcsf`: section 5.6. Every run passes its bit-exact oracle and its
negative control, counts exactly n^3 FMAs, and its DMA beats equal those of `tc` (same tiles). TCDM accesses, refused
accesses and DMA beats are of `tcsf`. B: shared mapping; Dbc: per-partition regions with DMA broadcast. GEMM64 does not
tile on the shared mapping at 64 threads (one 4 x 4 block per thread needs 128 columns per tile).

| P | N | Org. | Kernel | tc | tcs | tcsf | TCDM accesses | Refused | DMA beats |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 8 | 32 | B | GEMM64 | 45.79% | 56.35% | 57.24% | 88,309 | 7,088 | 1,536 |
| 8 | 32 | B | GEMM128 | 47.89% | 58.20% | 59.55% | 709,820 | 40,572 | 38,912 |
| 8 | 32 | Dbc | GEMM64 | 47.68% | 55.25% | 56.26% | 90,072 | 6,445 | 2,048 |
| 8 | 32 | Dbc | GEMM128 | 52.04% | 60.36% | 61.61% | 679,419 | 12,670 | 12,288 |
| 8 | 64 | B | GEMM128 | 72.20% | 74.58% | 76.23% | 779,164 | 55,207 | 36,864 |
| 8 | 64 | Dbc | GEMM64 | 65.43% | 67.59% | 69.26% | 100,675 | 11,440 | 3,072 |
| 8 | 64 | Dbc | GEMM128 | 71.15% | 72.86% | 74.57% | 780,855 | 21,127 | 22,528 |
| 4 | 32 | B | GEMM64 | 78.44% | 81.05% | 83.14% | 88,309 | 3,632 | 3,072 |
| 4 | 32 | B | GEMM128 | 80.53% | 83.99% | 86.60% | 709,819 | 22,301 | 77,824 |

The MIMD cluster on the same organization with the same kernels (`gemm{n}tcsf`, P8, same code and conditions):
T1 (N8) 84.95% (GEMM64) and 92.41% (GEMM128), T4 (N32) 87.20% and 89.36%.

Where the GPU's window goes (execute-slot classes of `[gpu-kernel]`, % of the P/4 x window partition-cycles, `tcsf`):

| Point | FP accept | Other execute | SSR wait | Yield | Nothing presented | Collect only |
|---|---:|---:|---:|---:|---:|---:|
| P8 N32 B GEMM128 | 59.55 | 3.35 | 0.05 | 1.97 | 9.34 | 25.72 |
| P8 N64 B GEMM128 | 76.23 | 7.05 | 0.69 | 6.15 | 8.42 | 1.32 |
| P8 N64 Dbc GEMM128 | 74.57 | 7.71 | 0.89 | 3.95 | 11.75 | 1.02 |
| P4 N32 B GEMM128 | 86.60 | 4.51 | 0.11 | 3.97 | 3.87 | 0.76 |

* With two warps per partition (P8 N32) the FP pipe waits on operand collection and on nothing presented in 35% of
  the partition-cycles, as on the shared LSU (55-56% at P8 N32 there, section 5.7 and its latency-50
  runs): the streams remove the loads (instructions 429,563 -> 287,522 at GEMM128) but two warps do not hide the
  FMA and collector latency. The stream data are not the limit (SSR wait 0.05-0.89%).
* With four warps per partition (P8 N64, P4 N32) the loss is the step structure of the scratchpad kernel: 64 steps
  at P8 N64 GEMM128 (k chunks of 32), each with two barriers, the issuing thread's DMA commands and DONE polls, the
  reload and store of the 16 accumulators and the stream arming: 42,485 non-FMA instructions in the window (other
  execute 7%), and 14-16% of the partition-cycles with nothing presented or a yield.
* SSR alone adds 1.7-10.6 points over `tc` (most at two warps per partition), SSR + FREP another 0.9-2.6 points.

## 6. Differences between the MIMD and SIMT implementations

Everything in sections 1-3 applies to both cores; this table lists the points where an implementation
takes a freedom of the specification or does not support a case yet. Portable code avoids the cases
marked unsupported on either core.

| Point | MIMD (`MIMD-RTL`) | SIMT (`GPU-RTL`) |
| --- | --- | --- |
| Context | Hardware thread | Warp (`WARP_SLICES` slices); configuration fields warp-uniform, `base` per lane |
| Pop point | Instruction launch in X | Instruction-buffer pop after the last beat, per lane that executed it |
| Element width | Read streams 32 and 64 bits, a source of the other width is illegal; write stream 32 bits | 32 bits only: shape bit 8 is illegal at arming |
| FP64 instructions and streams | FP64 sources may read ft0 (the 64-bit element of stream 0); ft1 is odd, so a double operand ft1 is illegal under the register-pair rule (`MIMD-RTL/README.md`) | FP64 instructions naming ft0-ft2 are illegal |
| Write-stream sources | Fixed-latency FP32 results only: FP32 DIV/SQRT and FP64 results to ft2 are illegal | Every FP32 result, also FDIV/FSQRT; FP64 results to ft2 are illegal |
| Memory path | Core D-side port at the lowest priority, `SSR_TAGS` extra tags; `SSR_PORT = 1` adds a second port | Partition's memory admission unit and memory port, slice load budget; responses matched in order (cache-less LSU or the scratchpad) |
| Replay of dimension 0 | `replay1` | `replay1`, and transparently when stride[1] = 0 with a block that fits |
| Illegal granularity | The thread | The beat (one violating lane halts its beat's lanes) |
| Write-stream pushes | Per thread | One element's pushes must be convergent (v1) |
| FREP sequencer | One per core, 16-entry body buffer, owned by one thread at a time | One loop per context; later iterations re-fetched, no body buffer |
| FREP `x[rs1]` | Per thread | Must be uniform over the FREP's lanes and beats, otherwise illegal for all of them |
| `frep.o` rd = 1 (FREP-only supply with run-ahead refills) | Supported | Illegal: a warp keeps program order, so the refills would run after the replay; rd = 0 with both sets loaded before the FREP is the SIMT FREP-only supply |
| Integer run-ahead during a replay | Integer computation, branches and integer memory instructions | None (permitted, not required); other warps fill the gap |
| SSR together with FREP | Supported | Supported (section 5.4) |
