# Shared instruction cache (`rtl-common/icache`)

A read-only instruction cache with a fetch arbiter, shared by the fetch units of one core, and a
one-line buffer (L0) in front of every fetch unit. The same module serves the RVV, GPU-SIMT and MIMD
cores; the number of fetch units comes from the core's execution model, not from a parameter.

The baseline of every core remains the ideal instruction port into main memory (one-cycle synchronous read, no
area). The cache is an optional research axis: with it disabled a core keeps its existing memory
port, so results without the cache are unchanged by construction. Phase 1 (this directory) is the
standalone module, its qualification and a trace-driven study. Phase 2 connects it to the cores: the
RVV core, the GPU (`GPU-RTL/GpuPartitionedCore.sv`, `ICACHE`) and the MIMD cluster
(`MIMD-RTL/MimdCluster.sv`, `ICACHE`) are connected (see "Core integration").

| File | Module | Role |
| --- | --- | --- |
| `CommonIcache.sv` | `CommonIcache` | Top: `UNITS` L0 buffers, `UNITS/SHARE` cache instances (arbiter + banks), one refill port |
| `CommonIcacheL0.sv` | `CommonIcacheL0` | One-line buffer of a fetch unit; assembles windows that span two lines |
| `CommonIcacheArbiter.sv` | `CommonIcacheArbiter` | Fetch arbiter of one instance: round robin per bank, same-line merge |
| `CommonIcacheBank.sv` | `CommonIcacheBank` | One bank: 2-way set associative, LRU, MSHRs, fill |
| `CommonIcacheSram.sv` | `CommonIcacheSram` | Data array of a bank, one read/write port (area-model black box) |
| `../sram/CommonCacheTagSram.sv` | `CommonCacheTagSram` | Tag array of a bank: one word per set with both ways' tags, written per way, combinational read (area-model black box) |
| `CommonIcacheBacking.sv` | `CommonIcacheBacking` | Refill port on the core's main memory (its latency; its read budget shared with the data side); a model of memory, not cache hardware |

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `UNITS` | 1 | Fetch units of the core (RVV 1, GPU P/4, MIMD P) |
| `WORDS` | 1 | Words per fetch request: 1 (RVV), `ISSUE_SLOTS` (MIMD), 4 (GPU `FETCH_WIDTH`); at most a line |
| `SHARE` | 1 | Fetch units per cache instance: 1 private, `UNITS` one shared cache; must divide `UNITS` |
| `BANKS` | 1 | Banks per instance (power of two), line interleaved; one lookup per bank per cycle |
| `MERGE` | 1 | `merge_same_line`: requests for one line in one cycle share a lookup and its response |
| `CAPACITY_BYTES` | 1024 | Capacity of one instance; `CAPACITY_BYTES / (LINE_BYTES * 2 * BANKS)` sets per bank, a power of two |
| `LINE_BYTES` | 32 | Fixed design value 32 B (8 instructions); 16 and 64 are qualified but not part of the design space |
| `MSHRS` | 2 | Outstanding misses per bank |
| `REFILL_LATENCY` | 50 | Main memory: cycles from the acceptance of a refill to the first beat's address (the core's data-side external-memory latency) |
| `REFILL_BYTES` | 16 | Refill port: bytes per beat (at most one beat per cycle), 4 to `LINE_BYTES` |
| `MAX_OUTSTANDING` | 8 | Refill port: refills queued at once (all instances) |
| `AW` | 16 | Byte address width of the instruction space (64 KiB) |
| `L0_CONTEXTS` | 1 | Line buffers per fetch unit (a power of two). 1 is the fixed design; above 1 (a GPU-specific option) each request selects its buffer with `f_req_ctx` |

Ways (2) and replacement (LRU) are fixed. The refill latency is not a cache setting: the cores
give it the latency of their main memory (below).

## Fetch-port protocol

One port per fetch unit (`f_*` signals of `CommonIcache`):

- **Request**: `f_req_valid` and `f_req_addr`, the word-aligned byte address of a window of `WORDS`
  consecutive instruction words (the window wraps at the end of the address space). The request is
  accepted in a cycle in which `f_req_valid && f_req_ready`.
- **Response**: exactly one cycle after acceptance, `f_rsp_valid` is high for one cycle and
  `f_rsp_data` holds the window (word k in bits `32k+31:32k`). There is no response back-pressure; the
  unit must take it.
- **Stall**: a cycle with `f_req_valid && !f_req_ready` is a stall of that unit. Requests are not
  sticky: a unit may hold, change (for example after a redirect) or drop a request that was not
  accepted. Only accepted requests produce responses. A refill started on behalf of a dropped request
  still completes and fills the cache.
- **Rules**: `f_req_valid` and `f_req_addr` must not depend combinationally on `f_req_ready`;
  `f_req_ready` depends combinationally on the requests of all units of the instance. A unit can be
  accepted in every cycle, including the cycle in which its previous response arrives; each unit has
  at most one request in flight, so its responses are in order.
- **Context** (`L0_CONTEXTS > 1` only): `f_req_ctx`, the line buffer of the unit that the request uses.
  It is part of the request (it may change while the request is not accepted); with one context the
  port is ignored and has a default of 0.
- **Latency**: a hit in the L0 or in the cache answers one cycle after the request, as the ideal
  memory does (address in cycle t, data in t+1). A window spanning two lines when the L0 holds neither
  takes one extra cycle. A miss is not accepted until the line is filled.
- **Forward progress**: a spanning window whose lines the L0 holds neither of is accepted only if the
  unit requests it again after the prefill, with no other request of the unit in between (that request
  would replace the buffer). A unit that alternates between such windows may never be accepted, so the
  cores request a refused spanning window again (RVV and GPU hold every refused request).

The ideal memory corresponds to `f_req_ready = 1` and data one cycle after the address, so a core that
implements this protocol behaves identically on the ideal memory and on a cache that always hits
without conflicts.

## L0 line buffer (fixed design for all cores)

Each fetch unit has one line of buffer. For a request with first line X and last line Y (Y = X or
X+1):

| Buffer holds | Window | Cache access | Response | Buffer afterwards |
| --- | --- | --- | --- | --- |
| X | inside X | none | from the buffer | X |
| other | inside X | X | from the cache | X |
| X | spans X, X+1 | X+1 | X from the buffer, X+1 from the cache | X+1 |
| X+1 | spans X, X+1 | X | X from the cache, X+1 from the buffer | X+1 |
| neither | spans X, X+1 | X ("prefill"; the unit is not accepted), then X+1 | as row 3 | X+1 |

The buffer keeps the line of the window's last word, where sequential fetch continues. Its tag is
written when the access is accepted and its data when the line arrives one cycle later; every
response reads the data one cycle after acceptance, so tag and data agree. Reset invalidates it.

With `L0_CONTEXTS > 1` a unit has that many such buffers, and the table applies to the buffer named by
the request's context (`f_req_ctx`); the other buffers are unchanged. The GPU uses one context per warp:
the warps of a partition fetch in turn, so a single buffer is overwritten by
every other warp's window.

## Cache organization

- Line `LINE_BYTES` (32 B), 2 ways, LRU (one bit per set: the next victim), read only, no coherence,
  no self-modifying code; only reset invalidates.
- Bank of a line address L: `L mod BANKS`; set `(L / BANKS) mod SETS`; tag the remaining bits.
- Tags, valid and LRU bits are read in the request cycle (combinational reads, so a hit is known in
  that cycle, as in the data cache): valid and LRU bits are flip-flops, the tags the leaf array
  `CommonCacheTagSram`; the data array is a synchronous single-port array per bank, read at the clock
  edge, and the response is selected the next cycle.

## Arbitration (per instance, per bank, per cycle)

1. The unit's L0 decides whether it needs a line (table above).
2. A line request is **eligible** if its line has no outstanding miss in its bank (such a request waits
   for the fill without using the bank) and its bank is not writing a fill this cycle.
3. The bank looks up the line of the first eligible port at or after its round-robin pointer; the
   pointer then moves past that winner (after every lookup, hit or miss).
4. `MERGE=1`: every eligible port requesting the winner's line is granted by the same lookup and
   receives the same response. `MERGE=0`: only the winner is granted.
5. A hit accepts the granted ports. A miss allocates the lowest free MSHR and the ports wait; with no
   free MSHR nothing is allocated and the requests retry.

An eligible request waits at most `SHARE-1` lookups of its bank. Units of other banks, and units
hitting while another unit waits for a miss, proceed (hit under miss across units; each unit itself
is blocking).

## Misses, refill and the main memory

- The lowest MSHR whose refill has not been accepted presents it to the refill port
  (`CommonIcacheBacking`), which accepts one request per cycle, round robin over all banks of all
  instances, while fewer than `MAX_OUTSTANDING` lines are queued.
- A line waits `REFILL_LATENCY` cycles (the acceptance cycle counts as the first); the oldest ready
  line then reads `BEATS = LINE_BYTES / REFILL_BYTES` beats in order, at most one per cycle, from the
  external read port, and each beat reaches its bank one cycle after its address. A beat is addressed
  in a cycle with `ext_rok`, the main memory's read budget (below); without a bandwidth limit that is
  every cycle, and lines stream back to back.
- The cycle of the last beat writes the whole line into the victim way (an invalid way, way 0 first,
  else the LRU way); the bank makes no lookup that cycle. The filled way becomes the most recently
  used. Waiting requests hit from the next cycle.
- In an idle system without a bandwidth limit a miss looked up in cycle m is accepted in cycle
  `m + REFILL_LATENCY + BEATS + 2` (for example 54 cycles later with a 50-cycle latency and 16-byte beats).
- Private instances have their own MSHRs: a line missing in two instances is refilled twice.
- One main memory per core: the refills and the data side use one latency and one read budget. The
  cores set `REFILL_LATENCY` to their data side's external-memory latency (the configuration has no
  separate instruction-side value, `tools/lib/icache_config.py`), and every refill beat draws on the read
  budget of the data side's external-memory model (`rtl-common/lsu/CommonBwShared.sv`, the core's
  `EXT_BW_BYTES`): `ext_rreq` says that a beat waits, `ext_rok` that it may be addressed; while both
  sides wait for tokens they alternate beat by beat (`rtl-common/lsu/README.md`). Each core top shows
  the connection in its "Main memory" block. With the ideal data ports of the MIMD cluster (DSIDE 0)
  there is no data-side model and `ext_rok` is 1. The write budget remains the data side's. External
  port: `ext_ren`, `ext_raddr` (address of a `REFILL_BYTES` beat), `ext_rdata` one cycle later, which is
  the harnesses' synchronous main-memory read with `REFILL_BYTES/4` consecutive words (the harness's
  one main-memory array). The model is memory, not cache hardware,
  and is left out of the cache area. Simulation only, every refill beat is counted by the harness
  through the data side's DPI report (`common_ext_bytes`, kind 2: `ext_iread_bytes`).
- With the cache disabled (the ideal instruction port) a core has no instruction client on the
  budget and its cycles are unchanged; the unified main memory applies with the cache enabled.

## Events and counters

`ev_unit[u]` (one bit each, per cycle): 0 request, 1 accepted, 2 L0 hit, 3 cache access accepted
(including prefills), 4 merged (granted by another port's lookup), 5 wait: conflict (the bank looked up
another line), 6 wait: same line (`MERGE=0`), 7 wait: outstanding miss, 8 wait: fill write, 9 wait:
lookup missed, 10 prefill. Every stall cycle of a unit has exactly one of the reasons 5-10.

`ev_bank[i*BANKS+b]`: 0 lookup, 1 hit, 2 miss with an MSHR allocated, 3 miss with all MSHRs busy,
4 fill, 5 refill accepted by the refill port.

Simulation only: `+ICACHE_STATS` prints whole-run totals as `[icache] {...}` at the end.

## Core integration (phase 2)

- Fetch units and window size come from the core: RVV `UNITS=1, WORDS=1`; GPU `UNITS=P/4,
  WORDS=FETCH_WIDTH` (one unit per partition); MIMD `UNITS=P, WORDS=ISSUE_SLOTS`.
- A core selects the cache at elaboration time; disabled, its current instruction-memory port is
  unchanged.
- Configuration block of an experiment (`tools/lib/icache_config.py`, in the style of the data cache's
  `cache` block): `"icache": {"enabled": false, "share": "private" | "shared", "banks": 1,
  "merge_same_line": true, "capacity_bytes": 1024, "mshrs": 2, "l0_per_stream": false, "backing":
  {"beat_bytes": 16, "max_outstanding": 8}}`, with line size and ways fixed; omitted keys take these
  defaults. `backing` describes only the refill port; its latency is the core's main-memory latency and
  its bandwidth `memory.bandwidth_bytes_per_cycle`, so `refill_latency_cycles` and
  `refill_bytes_per_cycle` there are rejected (they would describe a second memory). An enabled block is accepted only for connected cores and
  becomes the `ICACHE_*` parameters of the core; `l0_per_stream` is the GPU's `L0_CONTEXTS` option and the
  other cores reject it.
- RVV (`RVV-RTL/RvvScalarCore.sv`, generate block `g_icache`, parameter `ICACHE_ENABLE`): the core
  presents `pc_next` every cycle (`f_req_valid` = 1). The fetch valid flag of the next cycle is the
  port's `f_req_ready`, so an address that was not accepted is presented again (`pc_next = pc_q`) unless
  a redirect replaces it. A stalled pipeline presents the fetch it holds again, which always hits the
  L0. Its external instruction port becomes the refill port: `REFILL_BYTES/4` word addresses of one beat,
  `INSN_ADDR-2` bits each, so the harness serves `REFILL_BYTES/4` instruction words per cycle. Simulation
  only, the core also prints `[icache-kernel] {...}`, the cache's events over the kernel window (the data
  cache's `+MARK_START`/`+MARK_END` markers) plus `stall_refetches`, the stalled re-presentations, and
  `[icache-core] {...}` with their whole-run count; `accepted - stall_refetches` are the new fetches. The
  experiment runner adds `+ICACHE_STATS` and records the three records with every result.
- **GPU** (`Gpu_partitionedCore`, `ICACHE=1`): each partition's instruction buffer
  (`Gpu_warpIBuffer`, `FETCH_HANDSHAKE`) presents its A-stage request (`a_valid_q`, the window's byte
  address, the requesting stream) to the cache; an unaccepted request holds the A stage and no other
  request launches; the window reaches the B stage one cycle after acceptance, as with the ideal memory.
  `ICACHE_SHARE` is 1 (a private cache per partition) or `PARTITIONS` (one shared cache);
  `ICACHE_L0_PER_STREAM` gives each partition one line buffer per warp
  (`L0_CONTEXTS = SLICE_COUNT / WARP_SLICES`). The core's external instruction port then carries the
  refills: `ICACHE_REFILL_BYTES/4` consecutive word addresses (`ext_raddr` times the beat's words), the
  data one cycle later, so the harnesses need no change. The front-end option `FETCH_ALIGN` (also
  without the cache) aligns every window to 16 bytes, so that no window spans two lines.
  With `+ICACHE_STATS` the GPU top prints `[icache-gpu]` (whole run) and `[icache-gpu-kernel]` (the
  harness's kernel window) event totals; `tools/workflows/run_experiment.py` records them.
- MIMD (`Mimd_cluster`, `ICACHE=1`): one `CommonIcache` with one fetch unit per core (`UNITS = P`,
  `WORDS = ISSUE_SLOTS`); the threads of a core share its fetch unit and take it in turn, also after a
  refused request, except that a refused window not aligned to its size (two words at an odd word) is
  requested again for the same thread (unless a redirect replaces it). Such a window may span two lines,
  and its prefill would otherwise be replaced by the next thread's request every time, so that the thread
  is never accepted (the MIMD dual-issue fair point hung this way before this rule;
  `tools/checks/mimd/run_mimd_fetch_window_checks.py`).

## Storage (inputs of the SRAM area model)

`tools/checks/icache/icache_storage.py` lists, per configuration, the data and tag arrays (entries x
bits, ports), valid and LRU bits, MSHRs, fill buffers, L0 buffers and arbiter state.

## Qualification

`tools/checks/icache/run_icache_checks.py` (Verilator only): lint (`-Wall`, no warnings) of every
configuration; `tests/rtl/icache_tb.sv`, whose cycle-level reference model runs in lockstep with the
module and compares every unit's ready and response (data also against the memory contents), every
event bit and the external read address, with directed phases and random fetch streams of 1-8 units
including a reset during traffic; and copies of the RTL with deliberate bugs, which must fail.
`tools/checks/icache/run_icache_trace_study.py` replays recorded fetch traces through the module
(`tests/rtl/icache_replay_tb.sv`).

The module checks cover `L0_CONTEXTS` (per-context model, a directed phase, random context switches,
also of stalled requests, three deliberate bugs) and aligned windows (`ALIGN_WINDOWS`). The GPU
integration is covered by the GPU directed checks (`tools/checks/gpu/run_gpu_common_rf_checks.py` with
`--core-param ICACHE=1`) and by experiments with the cache enabled. Not covered: timing or area
of the RTL. There is no prefetcher.
