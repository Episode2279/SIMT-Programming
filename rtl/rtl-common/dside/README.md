# D-side port layer (`rtl-common/dside`)

The D-side of all three cores follows one interface:

```
sources (the core) -> stitching / splitting -> K ports of W bytes -> request network -> B banks
                   -> response network -> completion buffer -> sources
```

The cores differ only in their sources (RVV: one vector source of 4P bytes; GPU: P/4 partition
sources of 16 bytes; MIMD: P core sources of 4 bytes). The banks are the data cache
(`rtl-common/dcache`, `Common_dcache`) with a selectable bank mapping: line interleaved
(`BANK_MAP 0`), XOR (`1`) or access-unit interleaved (`2`). Mapping 2 sends consecutive W-byte
access units to consecutive banks: its granularity is W, and it is 32-bit-word interleaving only
when W=4. With resident data it behaves as an access-interleaved scratchpad. Same-budget rule: the K ports of W bytes give K x W =
4P bytes per cycle; banks, capacity and MSHRs are the same for every organization.

This directory supports word sources (MIMD) and independently progressing wide sources (RVV/GPU).
MIMD uses `DSIDE=2` for the word port layer. RVV and GPU use explicit `DSIDE=2` for the wide
adapter; their default `DSIDE=0` keeps the existing common LSU and its cycle behavior.

| File | Module | Role |
| --- | --- | --- |
| `CommonDsidePorts.sv` | `Common_dsidePorts` | Port layer: stitching onto K ports, response routing, completion buffers, store visibility |
| `CommonDsideWideL1.sv` | `Common_dsideWideL1` | Wide-source splitting/stitching, ordered completion per source, shared cache |
| `CommonDsideL1.sv` | `Common_dsideL1` | Port layer on `Common_dcache` (access width W, K ports, refill W bytes per cycle) |

## Parameters

| Parameter | Meaning |
| --- | --- |
| `SRC` | Word sources (MIMD: P) |
| `K` | Ports; the word layer requires `SRC % K == 0`; the wide layer permits either `SRC % K == 0` or `K % SRC == 0` |
| `W` | Port width in bytes (power of two, at least 4); also the cache's access width |
| `STAGS` | Load tags per source (MIMD: 8); one completion-buffer entry per tag |
| `AW` | Byte address width of the data space |
| cache parameters (`Common_dsideL1`) | As `Common_dcache`: capacity, line (64 B), ways, banks, mapping, MSHRs, write buffer, refill latency |

## Source protocol (the MIMD core's D-side port)

- Request: `s_req_valid`, `s_req_we`, byte address, 32-bit data in its byte lanes, byte strobes,
  load tag. A load reads the aligned word of its address (the core extracts bytes and halves).
  The request is accepted in a cycle with `s_req_valid && s_req_ready`; it is not sticky (a source
  may change or drop a request that was not accepted). `s_req_ready` depends combinationally on the
  requests of the other sources of the same port and on the cache's acceptance.
- Response: `s_rsp_valid`, tag, data; taken in a cycle with `s_rsp_valid && s_rsp_ready`. Loads
  complete in any order. Stores have no response.
- `s_store_pending`: high while the source has a store that is not yet in external memory (see
  below).

## Stitching (per port, per cycle)

Port k serves sources `k*SPP .. k*SPP+SPP-1`, `SPP = SRC/K`. The first requesting source of the
group in round-robin order (pointer `rr[k]`) leads; every other requesting source with the same
direction (load or store) and the same aligned W-byte unit ("chunk") joins. The port offers one
access of that chunk: a load returns the whole chunk; a store carries the joined words with their
strobes (two stores to one byte in one cycle: the higher source index wins). If the cache accepts
the access, all joined sources are accepted in that cycle, and if a requesting source was left out
(other direction or chunk), the first such source in round-robin order leads the port's next
accepted access (`rr[k]` moves there; otherwise it stays). No source waits behind another
direction for more than one accepted access of its port.

A store to the host port (byte address `TOHOST_ADDR`) is never stitched and is offered only when
the cache is drained and no port access is waiting for its response, so external memory is
complete when the cache's backing model raises tohost.

Acceptance is combinational and the layer holds no request: a source's access is accepted in the
cycle in which the cache's bank accepts it. A source's accesses therefore reach the banks in
program order, and an accepted store is ordered at its bank before every later access to its
address from any source.

## Tags and responses

The cache tag of a port access is `{store, port, member mask, member tags, member word offsets}`
(`1 + log2 K + SPP * (1 + log2 STAGS + log2 (W/4))` bits). The cache answers loads and stores in
any order and on any of its K response ports (bank b answers on port b mod K). A load response
writes every member's word into its source's completion buffer, at the member's tag; a store
response decrements the members' store counts.

## Completion buffer

One entry per source and tag (`STAGS x 32` bits per source). Each cycle a source is offered its
lowest-numbered valid entry; the entry is freed when the source takes it. A word is offered from
the cycle after its cache response (no bypass), so a hit returns 3 cycles after acceptance
(2 in the cache, 1 here). The MIMD core accepts responses out of order, so no reordering is needed;
this is an execution-model difference from RVV, whose LSU returns in order.

## Store visibility

`s_store_pending[i]` is high while source i has a store whose cache response has not arrived, or
that it issued since the cache last reported drained (`Common_dcache` `drained`: no MSHR, write
buffer or response in flight). With the write-through cache the second condition means the store
has reached external memory, which instruction fetch reads. The MIMD core's drain condition (FENCE,
FENCE.I, barrier arrival, collectives) waits for it, so a barrier completes only after every older
store of every core is visible to every agent. (For data accesses alone, acceptance at the bank
would already order a store.)

## Events

Per port and cycle: `ev_access` (an access accepted), `ev_refused` (offered, not accepted: the bank
is busy or another port won it), `ev_joined` (sources in the accepted access), `ev_waiting`
(requesting sources of the port left out this cycle). `o_idle`: no access waiting for its response
and every completion buffer empty.

With `MEASURE_ENABLE`, `Common_dsideL1` counts these events in its own counter set `dside_ports`
(`measure`, `measure_set`; names, units and meanings in [`rtl-common/measure`](../measure/README.md)).

## Storage (inputs of the SRAM area model)

| Item | Entries x bits | Notes |
| --- | --- | --- |
| Completion buffer, per source | `STAGS x 32` | MIMD P8: 8 x 256 bit = 2 Kbit; one write per response port, one read per cycle |
| Valid bits, per source | `STAGS` | flip-flops |
| Store counts, per source | `PEND_W` bits | flip-flops |
| Round-robin pointers, per port | `log2 SPP` bits | flip-flops |
| In-flight count | `log2(4 SRC STAGS + 2)` bits | flip-flops |

The cache tag travels through the cache's MSHR waiter entries (`Common_dcache` `TAG_W`); a real
implementation would keep it in a per-port side table of the same size.

## Qualification

`tools/checks/dside/run_dside_port_checks.py` (Verilator only): lint, `tests/rtl/dside_ports_tb.sv`
with a cycle-level reference model in lockstep (port layer alone, random cache model) and an
end-to-end mode on `Common_dsideL1` against a reference memory (line and word interleaving), and
copies of the RTL with deliberate bugs, which must fail.

## Wide sources (RVV and GPU)

RVV presents one P-word request source (its scalar accesses share that source). GPU presents P/4
independent four-word partition sources directly at the partition interface. GPU sources may issue
opposite directions or different sizes in the same cycle; their request acceptance, response order,
and response backpressure are independent. The old partition-wide attribute packing remains only
in `DSIDE=0`.

With K ports of W bytes, K*W = 4P. For K <= SRC, each port serves one fixed contiguous group of
SRC/K sources. A round-robin source leads; pending lanes in that group with the same aligned W-byte
chunk and direction join. Each source retains its own size, signedness, mask and metadata. For
K > SRC, each source owns K/SRC ports. Those ports select distinct chunks of that source in lane
order. This is a static source-to-port topology, followed by the shared cache crossbar; it does not
silently give every source all K ports. Ports carry both loads and stores.

A source has one current request register and an ordered ring of completion slots. The next request
can enter when all lanes of its predecessor have been accepted by banks or faulted, even while
predecessor responses are outstanding. The cache can respond in any order, but each source exposes
only its oldest complete response. Inactive/faulted lanes remain zero; each active lane has its own
byte offset and byte/half/word extraction. Cache tags contain the participating lane masks and source
slot indices. Duplicate stores within a stitched chunk use ascending source/lane assignment order
(the highest source/lane writing a byte wins). No ordering between independent unsynchronized sources
is promised. Host lanes wait while ordinary lanes from current requests are issued, including ordinary
lanes in the same request. Outstanding bank responses and backing writes then drain, and one host
source is selected. Simultaneous host sources are serialized; duplicate host lanes in the selected
source retain the highest-lane winner. This permits mixed host/ordinary requests without deadlock.

RVV retains the outer common-LSU request FIFO and `DCACHE_LSU_SLOTS` completion slots (default 16).
GPU has `ceil(DCACHE_LSU_SLOTS / PARTITIONS)` completion slots per partition (default 16 in total) and
one current issue register per partition; it has no additional waiting-request FIFO in this mode. The
slot count is the experiment key `memory.completion_slots` (top parameter `DCACHE_LSU_SLOTS` of both
cores); slot indices in the cache tags, the occupancy counts and the completion storage follow it.
These resources are fixed across K. Completion data
storage is `SRC * SLOTS * LANES * 32` bits, plus masks, fault bits, two access counts per slot (accesses
issued and returned so far; the slot is complete when they are equal, so a cycle's returns and issues
update separate counters), offsets, attributes and opaque metadata. Request registers additionally
retain lane addresses and store data. The
SystemVerilog slot record has unused fields that synthesis removes; storage accounting must count
live fields, and final SRAM area remains a separate qualification.

With `MEASURE_ENABLE` and `BACKEND = 0`, `Common_dsideWideL1` counts its source and port events in
its own counter set `dside_wide` (accepted source requests and lanes, port reads, writes and
refusals, completion-slot cycles, busy cycles, blocked source responses); with `BACKEND = 1` it
forwards the fabric's set `tcdm`. Names, units and meanings: [`rtl-common/measure`](../measure/README.md).
The GPU with `DSIDE = 2` reports `dside_wide`; RVV with `DSIDE = 2` reports its LSU's set (`lsu`, the outer
request FIFO and the LSU's requests) followed by the layer's (`dside_wide`, which `Common_globalLsu` forwards on
`o_measure_layer`).

Configuration uses `core_overrides.rvv.DSIDE=2` or `core_overrides.gpu.DSIDE=2`,
`cache.enabled=true`, `cache.data.ports=K`, and `memory.line_bytes=4P/K`. For P8 the organizations
are 1x32, 2x16 and 8x4 bytes (4x8 is also expressible). The explicit GPU partition-port point is K=P/4, W=16. Default fair-point
helpers and the default experiment are unchanged. The runner rejects inconsistent bandwidth,
unsupported DSIDE values, a disabled cache, or ideal memory combined with the new mode.
A separate experiment entry can select the GPU partition-port point:

```json
"gpu_p8_partition_ports": {
  "architectures": ["gpu"],
  "physical_lanes": 8,
  "task_counts": [16],
  "workloads": ["axpy1024"],
  "core_overrides": {"gpu": {"DSIDE": 2}},
  "memory": {"line_bytes": 16, "lsu_pipelined": true},
  "cache": {
    "enabled": true,
    "data": {
      "capacity_bytes": 65536, "line_bytes": 64, "banks": 8,
      "ports": 2, "bank_mapping": "line_interleaved"
    },
    "backing": {"refill_bytes_per_cycle": 16}
  }
}
```

The entry inherits other defaults. Register-file, FP-resource and context choices remain separate
axes and must be recorded alongside the port organization.

The separate IREE builders currently reject GPU DSIDE=2. Use GPU DSIDE=0 for IREE until
its reports support the `dside_wide` counters.

**Backing-bandwidth limitation:** the current cache backing model transfers one W-byte read and one
W-byte write per cycle. Thus changing K while fixing K*W changes BOTH refill and write-through drain
bandwidth; mapping 2 also changes its bank-interleave granularity with W. Prewarming removes demand misses when the working set stays resident, but does not remove
write-buffer backpressure (`memory.bandwidth_bytes_per_cycle` can lower both below one beat per cycle:
`rtl-common/dcache/README.md`). Results must report backing read/write width, demand misses and
`blocked_write_buffer_full` (accumulated blocked-bank cycles). Such a sweep is a mechanism experiment, not a comparison at identical
backing bandwidth or identical area. The `dside` record in results states this limitation.

`simulation.warm_dcache` supports scaling, softmax, batch-1, supported desynchronized images and the in-place
cache-side controls (`gemm{n}cb`, `gemm{n}cbpk6`, `axpy{n}cb`) on RVV/GPU/MIMD. Before the start marker of every pass
the image loads its own data set (`tests/assumption1/kernel_warmup.h` `KERNEL_WARM_SET`: every array of `data.h` that
the kernel reads or writes, every word of it, so every line in either bank mapping; in the two-pass image the
measured pass loads the real data set after the warm-up pass) and the 64 B of stack below `main`'s frame where
`kernel()` keeps its frame: one scalar stream on RVV, strided thread streams plus a barrier on GPU/MIMD. Every loaded
value enters one XOR that an instruction reads, so the in-order cores enter the window only after the last fill.
Cache capacity must be sufficient for the claimed resident working set; the runner does not assume that a warm
flag implies zero measured misses, except for the cache-side controls: it accepts them only where the data set and
the warmed stacks fit the data cache, and their window must fetch no line (no load miss, no fill), the cache's
counterpart of the scratchpad's resident window (`tcdm.kernel_mode resident`).
Unsupported image families are rejected instead of silently ignoring the warm request.

## Wide sources on the scratchpad fabric (`BACKEND = 1`)

`Common_dsideWideL1` has a `BACKEND` parameter. `0` (default) is the data cache above, unchanged.
`1` puts the same source layer on the scratchpad fabric (`rtl-common/tcdm`, `Common_tcdmFabric`):
K = SRC * LANES ports of W = 4 bytes, each a 32-bit word requester of the fabric, so each source owns
LANES requesters (RVV P8: one source of 8; GPU P8: two of 4). The source layer keeps its semantics:
lanes of one request that address the same word merge into one access (a load broadcasts its word;
a store merges its bytes, the higher lane winning on overlap); there is no merge across sources. The
lowest lane of each word leads it, and the leaders take the source's ports in lane order; all ports are
formed in parallel from a pairwise lane address comparison (no chain over the ports, for either
backend). Each
source answers in request order from its ring of `SLOTS` completion slots; the next request of a
source enters when every lane of the previous one was granted or faulted. A port's fabric tag is the
member mask and slot of its access; a load is answered on the fabric's one-cycle channel (scratchpad,
DMA register) or on its external channel (at the external latency), and a store completes when it is
granted. A source's requesters form its DMA register port (one staging copy per source; a request
with two lanes at different register words stops the simulation) and, with `PER_SOURCE = 1`, its
private region. Faults: misaligned lanes and lanes outside the scratchpad and DMA apertures and the
2^AW external memory. External ports are the fabric's 4P-byte beat. The external memory takes the
sources' word reads without a request cap: a source has at most `SLOTS * LANES` of them in flight (its
completion slots), and the DMA its own budget of burst reads ([`rtl-common/tcdm`](../tcdm/README.md#external-memory)). `idle` and the host store
(`TOHOST_ADDR`) wait for the DMA; `core_idle` (no current request, no slot in use, no external load of the
sources in flight) does not, so a barrier that waits for it does not wait for a prefetch. The event
outputs are the fabric's (TCDM grants and conflicts, word loads and stores accepted, DMA beats and
lane conflicts, external accesses). With `BACKEND = 0`, `core_idle` equals `idle` and the DMA and
fabric outputs are zero. The RVV core uses this mode as `Common_globalLsu` `DSIDE = 3`.
`tools/checks/tcdm/run_tcdm_wide_checks.py` qualifies this mode; `tools/checks/dside/run_dside_wide_identity.py
--base-root <frozen-tree>` compares every output of `BACKEND = 0` on every cycle against the module of
that tree.

## Wide-source qualification

`tools/checks/dside/run_dside_wide_checks.py` builds the standalone adapter with an independent
byte-addressed memory oracle. Random requests cover distinct and duplicate addresses, mixed source
directions, partial/empty masks, byte and halfword sign extension, faults, unmergeable chunks,
cache credit pressure, source response backpressure (including ready dependent on valid), final
store visibility and host signaling. Sources store to disjoint regions and can read a shared region;
unsynchronized cross-source write races are deliberately outside the oracle's ordering assumptions.
Strobe, tag, sign-extension and mask mutations must fail. Models are retained.

`tools/checks/dside/run_dside_default_identity.py --base-root <frozen-tree>` compares every LSU
interface output and measurement counter on every cycle of the default engine against that tree.
It covers uncached and cached paths and both bank mappings. Full-core kernel validation separately
checks output words, measured/total cycles and corrupted-oracle controls. Neither check is a claim
of complete RVV ISA coverage or physical implementation equivalence.
