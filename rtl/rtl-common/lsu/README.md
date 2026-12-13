# Common global LSU

`Common_globalLsu` is the shared global-memory backend for RVV, Carillon, and the
GPU. Architecture-specific logic only builds a lane request and consumes a
tagged lane response; coalescing, fixed latency, byte extraction, stores,
fault masks, and the external memory contract live here.

| Signal group | Contract |
|---|---|
| Request | ready/valid, lane mask, load/store, one common byte/half/word size, signedness, opaque metadata, per-lane address/data; captured only on handshake |
| Response | ready/valid, completed/fault masks, load flag, unchanged metadata, per-lane 32-bit data |
| Physical transaction | One `LINE_BYTES` line at a time (default 16); lanes on the same line coalesce and requests spanning lines are split |
| External memory | Line address, `8*LINE_BYTES` read/write bits, `LINE_BYTES` byte strobes; synchronous read data and no backpressure |
| Simulation memory | Optional internal word array loaded by the existing preload port or `DATA_FILEPATH` |
| Ideal memory (simulation only) | `IDEAL_MEM=1`: every lane of an accepted group accesses the harness's main memory through DPI (`workloads/runtime/ideal_sim.cpp`) in the acceptance cycle. The engine with its DPI imports is `Common_idealLsuEngine` (`CommonIdealLsuEngine.sv`), which no filelist lists: the simulation builds that link the ideal harness add it, and synthesis never reads it |
| Delay model | `GLOBAL_MEM_LATENCY`; debug wait counts exactly `latency - 1` cycles per physical global transaction |
| Waiting capacity | `REQ_QUEUE_DEPTH=4` by default, independent of resident threads/warps; zero selects the legacy unqueued interface |
| Service/completion capacity | One active group; its response remains in that slot until consumed. No next group starts while its response is blocked |
| Drain | `o_idle`: no queued, active or unconsumed response group. Request ready indicates capacity, **not** completion |
| Observability | `o_queue_count` excludes the service slot; `o_transaction_meta` identifies the active transaction's owner |

### Main memory

Each core has one main memory with one address space and one image. Code and
read-only data occupy the code region `[0, code_bytes)` (reset vector 0); the
data region (data, bss, heap, stacks, host words) starts at
`DATA_BASE = max(code_bytes, data_bytes)` and has `data_bytes` bytes, and main
memory is `2 × DATA_BASE` bytes (`memory.code_bytes` / `memory.data_bytes`,
default 64 KiB each; `workloads/runtime/common/layout.py`, `main_memory_map`).
`DATA_BASE` is a multiple of `data_bytes`, so data addresses keep their low bits.
The host words are `tohost = DATA_BASE + 0xfff8`, `fromhost = DATA_BASE + 0xfff0`
and `uart_tx = DATA_BASE + 0xffe0`, inside the MMIO hole
`DATA_BASE + [0xffc0, 0x10000)`; for 64K/64K the data region is at `0x10000`,
main memory is 128 KiB and `tohost` is `0x1fff8`. The scratchpad (`0x10000000`)
and DMA window (`0x11000000`) lie outside main memory. `memory.fetch_reach`
sets the instruction side's reach: `"main"` (default; program counter and
instruction cache cover the whole main memory) or `"code"` (the code region
only). The instruction side does not observe stores: self-modifying code is not
supported. The harnesses hold one array of `MAIN_BYTES` loaded from `+MEM=<main.hex>`
(one objcopy of the whole ELF; `+DUMP_MEM=` dumps it, index = address / 4). The
kernel case `mainmem` (`tests/assumption1/main_memory_probe.c`) loads the code
region and a read-only constant beside the code and stores at the first word of
the data region and the top word of main memory; the fault injections
`+MAIN_MEMORY_MUTANT=1|2` must make it fail.

### Memory capacity and address identity

All three cores expose `INSN_ADDR` / `DATA_ADDR` as byte-address widths and
`INSN_MEM_DEPTH` / `DATA_MEM_DEPTH` as counts of 32-bit words
(`tools/lib/memory_config.py`). The data side covers the whole main memory:
`DATA_ADDR = log2(main_bytes)`, `DATA_MEM_DEPTH = main_bytes / 4`. `INSN_ADDR`
is `log2(main_bytes)` with `fetch_reach = "main"` and `log2(code_bytes)` with
`"code"`. The RTL defaults are 16 address bits and 16,384 words (64 KiB), the
space of the unit benches; the default 128 KiB main memory uses `(17, 32768)`
and 1 MiB uses `(20, 262144)`. Depth must fit the configured port width. The
instruction port (`o_ext_imem_*`) carries word indices and the data port
(`o_ext_dmem_*`) line indices; both are ports of the same main memory, and the
RTL decodes no address as code or data. `i_imem_we` / `i_dmem_we` only load the
in-core bench memories of `EXTERNAL_MEM = 0`.

Architectural LSU requests retain the complete 32-bit address. Even when
`CHECK_ADDRESS_RANGE=0` delegates the backing-memory depth check to the external
model, addresses outside the physical port's representable range fault before
truncation. The host-output address is exactly the parameter `TOHOST_ADDR`, not a low-bit
match (RTL default `0x0000fff8`, the 64 KiB bench space; the experiment flow
always sets it to `DATA_BASE + 0xfff8`); other addresses with the same low bits
are ordinary memory or fault when outside the port's range. Software must reserve the fixed MMIO window rather than place
heap, stack or static data over it. Capacity does not change line width,
queue depth, access latency or FP64's existing two-word transfer convention.

`run_lsu_alignment_checks.py --suite common` includes six directed external-port
checks (64 KiB / 256 KiB / 1 MiB, each at 16 / 32-byte lines), covering high
address identity, the final FP64-sized pair, bounds and host-port alias rejection.

Integration policy:

The cores share `LOAD_POLICY=0` (BLOCKING, default) or `1` (NON_BLOCKING).
Both limit each RVV stream / GPU slice / Carillon thread to one pending load
instruction; only NON_BLOCKING permits younger independent register computation.
Later memory/control work waits for actual RF completion. This switch is in
the core adapters, not the common LSU; queue/service/response capacity is unchanged.

- RVV maps one vector beat to LSU lanes and uses metadata bit 0 to distinguish
  scalar and vector responses. An accepted-request bit prevents a stalled
  instruction/beat from enqueuing twice. A retained descriptor advances only
  after each beat completes, while NON_BLOCKING can admit independent computation.
  Vector operands and address validity are retained/checked before overlap;
  one descriptor covers all VL/LMUL/segment beats, not one descriptor per element.
- Carillon selects at most `EXEC_UNIT_NUM` compatible ready thread heads in round-robin order
  (four in the H1 baseline), independent of THREAD_NUM. Packed addresses/data and per-slot thread IDs
  enter the common queue. Valid loads pop their heads at acceptance in BOTH
  modes, retaining destination/FP-bank/epoch until the existing RF write port
  completes them. Pending bits gate younger same-thread issue by policy; other
  threads remain eligible. Known-invalid loads retain the native attached path.
  Response payload stays in the common slot during partial retirement; local
  control/metadata is not another group-sized data buffer.
  Request selection is not an all-thread address-locality search. Existing
  per-thread operand/address-generation logic remains architecture-specific.
- GPU sends pure global requests to the common LSU. Shared-memory requests keep
  using the GPU's separate four-bank shared-memory datapath. A divergent mixed
  shared/global group is split by the adapter, with both global paths sharing
  the same backing store.

## Summary

P4/H1 alignment covers **4 address ingress lanes, 4 waiting groups, 1 active/response slot group,
16-byte transactions and the same latency model**. The newer P8/P16 configurations follow the
width-scaling contract below and do not replace the historical P4 configuration.
Carillon's thread count no longer sets the coalescer width; responses return through per-slot
thread IDs, which preserves per-thread dependencies and completion order.
GPU global-only accesses no longer stack two request queues. RVV waits for responses beat by beat,
but in non-blocking mode independent computation can proceed in parallel.
All three cores select blocking or non-blocking behaviour through the same `LOAD_POLICY` setting.
Equal capacity does not imply equal utilization or equal adapter area. Whole-core T32, full
execution-unit alignment and the formal synthesis/performance matrix still need later verification.

`Common_lineBram` is the FPGA-wrapper implementation of the external line
interface. It retains the repository's 32-bit-word hex initialization format
and implements byte write enables.

Run the focused tests with:

```sh
python3 tools/checks/common/run_lsu_alignment_checks.py --suite common --out-dir build/runs/my-common-lsu
```

Its common global-LSU cases check same-line coalescing, cross-line splitting, metadata,
store/load readback, and exact 1/20-cycle latency behavior. The historical
`gpu-lsu-check` target (since retired) also checked that
shared-memory conflicts and broadcasts remain separate from global coalescing.

## Optional common measurement bank

`MEASURE_ENABLE=1` exposes the LSU's counter set `lsu` (eight 32-bit counters) through
`o_measure` and its set id through `o_measure_set`; with `DSIDE = 3` they are the scratchpad fabric's
set `tcdm` instead. Names, units and exact meanings: [`rtl-common/measure`](../measure/README.md).
The default is zero (disabled), with a constant-zero output and no counter bank. The core tops pass
the block through and name its set in `o_measure_layout`.

## Width-scaled backend

The original, retained P8/P16 profiles couple arithmetic width and memory service width:

| Physical lanes P | LSU address lanes | `LINE_BYTES` | External data / strobes |
|---|---:|---:|---|
| 4 (unchanged default) | 4 | 16 | 128 bit / 16 |
| 8 | 8 | 32 | 256 bit / 32 |
| 16 | 16 | 64 | 512 bit / 64 |

All three architectures retain **one common backend, four waiting groups and
one active/held-response group** per core/partition cluster. Latency L and total
memory capacity stay fixed within comparisons. Wider queue payloads, owner tags,
coalescing and return selection are real hardware costs. A wider line changes
alignment/coalescing boundaries; it does not create parallel line engines or
guarantee P/4 times sustained throughput. Cores still determine request supply.

RVV and Carillon expose P address lanes. The partitioned GPU merges currently
available compatible four-lane requests into one P-lane group; it does not wait
for absent partitions to fill a group and does not replicate the LSU FIFO per
partition. No cross-queued-group merging is added. `Common_lineBram` supports the
same line widths, retaining 32-bit-word initialization and byte write enables.

The width/boundary/tag/fault/backpressure and bank/strobe tests ran without EDA
licenses; their runner has since been retired.

The main widened study omits intentionally fixed-narrow memory configurations.
This is an experiment-scope choice, not a universal dominance/pruning theorem:
memory reuse, arithmetic intensity and interface costs can change that judgment.

## Independently configurable line width

The root `experiment.json` now explicitly selects `memory.line_bytes=16` for
the comparison baseline. `make sim` and `make synth` resolve the same
`MEM_LINE_BYTES` in all three cores and the simulator memory harness; supported
root settings are 16, 32 and 64 bytes. P8/P16 still supply P address lanes to
one shared backend, with unchanged queues, completion handling and latency.
The GPU partitioned wrapper no longer requires the line width to equal `4*P`.

An aligned contiguous P8/P16 FP32 request takes two/four 16-byte transactions;
coalescing and response assembly already handle this split. This is not a
per-warp replicated LSU or a new crossbar. Bytes transferred per transaction
are not sustained bytes per cycle. Older root configs without `line_bytes`
retain `4*P`; the dated profiles above remain unchanged for reproducibility.

## External bandwidth limit (`EXT_BW_BYTES`)

`memory.bandwidth_bytes_per_cycle` (tools/README.md) sets one sustained bandwidth, in bytes per
cycle, for the data-side external memory of every organization. The Rvv_core, Gpu_partitionedCore
and Mimd_cluster tops pass it as `EXT_BW_BYTES` (0, the default: no limit) to every external-memory
model, separately for read data and write data (independent budgets of the same rate, as separate
read and write data channels). The model is the core's one main memory: its read budget
(`Common_bwShared`, `CommonBwShared.sv`) is shared by the data side's read beats and the instruction
cache's refill beats (ports `iref_req`/`iref_ok` of every model, `i_iref_req`/`o_iref_ok` of
`Common_globalLsu`, beat `IREF_BYTES`; 0 without the instruction cache), and its write budget
(`Common_bwLimiter`, `CommonBwLimiter.sv`) is the data side's alone:

| Model | Where the data cross the external boundary | Beat |
|---|---|---|
| `Common_globalLsu`, pipelined engine (organization A: GPU/RVV `DSIDE` 0 and MIMD `DSIDE` 1 without the data cache) | stage I issues one line transaction (read or write) only with its direction's tokens; a request group of several lines pays every line | `LINE_BYTES` |
| `Common_dcacheBacking` (the data cache: GPU/RVV `DSIDE` 0 with the cache and `DSIDE` 2, MIMD `DSIDE` 1 with the cache and `DSIDE` 2) | each refill beat is addressed only with read tokens; a write-through write is taken from a bank's write buffer only with write tokens | the cache's access width |
| `Common_l2Model` (the scratchpad organization, `DSIDE` 3 of every core: DMA bursts and the cores' direct external accesses) | each read beat is addressed only with read tokens; a write is accepted (`wreq_ready`) only with write tokens, and the fabric's write arbiter grants only then | `BEAT_BYTES` |
| the instruction cache's refill port (`CommonIcacheBacking`, every core with the cache) | each refill beat is addressed only with read tokens of the data side's model above (`ext_rreq`/`ext_rok`) | `ICACHE_REFILL_BYTES` (16 or 32) |

The rule (token bucket in bytes): every cycle adds the rate; a beat of B bytes needs B tokens; the
bucket holds at most one beat, so nothing is saved up for a burst, and the remainder after a
transfer is kept, so a rate that does not divide the beat (12 B/cycle on 32 B) is met exactly over a
long run. A rate of at least the beat width builds no state (the models already move at most one beat
per cycle and direction): the model is cycle-identical to a model without the limit. Latency,
outstanding-request limits and in-flight rules are unchanged; the limit is one more condition.

The shared read budget applies the same rule to two clients with different beats. The bucket holds at
most the larger beat, and a client that requests alone sees at most one of its own beats of it, so it
behaves exactly as `Common_bwLimiter` of its beat. When both wait, a turn pointer names the client the
tokens accumulate for; the other cannot take them, and the turn passes after each transfer, so the two
alternate beat by beat and neither beat size starves the other (a request waits at most
ceil(D/RATE) + ceil(I/RATE) + 1 cycles). The other client may also transfer in the same cycle from the
remainder. Over any n cycles both together move at most max(D, I) + n x RATE bytes. A rate of 0 or of at
least D + I builds no state. Without the instruction cache there is no instruction client and the read
budget is `Common_bwLimiter`'s.

Measurement: with `+define+COMMON_EXT_BYTES_DPI` (set by the experiment workflow for every harness
but the ideal-memory one) each limiter reports its transfers through the DPI import
`common_ext_bytes(bytes, kind)` (kind 0 data read, 1 data write, 2 instruction refill read, reported by
the refill model itself); the harnesses (`tests/assumption1/ext_bytes_counter.hpp`) count them over the
kernel window and write `ext_read_bytes`, `ext_write_bytes` and `ext_bytes_per_cycle` (data only),
`ext_iread_bytes` (instruction refills) and the whole-program totals `ext_read_bytes_program`,
`ext_write_bytes_program` and `ext_iread_bytes_program` into `[measure]`; `result.json` adds the
`external_memory` record (bytes and bytes per cycle per direction, the instruction refill bytes, the
configured limit) and fails a run whose window exceeds the bucket's bound (for reads: data plus
instruction bytes against the larger beat plus the rate).

Out of scope: the serial engine (`PIPELINED = 0`, rejected with a limit), the simulation-only ideal
memory (`IDEAL_MEM`) and the MIMD cluster's ideal ports (`DSIDE` 0); the configuration rejects the key
for them, and the instruction cache's refills there have no budget to share (`iref_ok` is 1). The
limiters and the models are simulation models of memory; without a limit both reduce to constants, so
the synthesized LSU logic is unchanged. Qualification: `tools/checks/common/run_bw_limiter_checks.py`
(`tests/rtl/bw_limiter_tb.sv`: exact long-run rate at 4, 8, 12, 16, 32 B/cycle, window bound under
random demand, both models at the rate, the shared budget with 16- and 32-byte instruction beats (one
client equals `Common_bwLimiter`, alternation and no starvation, window bound, both models with an
instruction client), and three limiter and four shared-budget mutants that must fail).
