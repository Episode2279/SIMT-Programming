# Common banked register fabric

Shared physical RF implementation; architectural semantics remain in each
core's adapter, and the RVV, GPU and Carillon adapters currently use FULL routing.
See the current banking/routing study,
historical implementation contract
and [default resource configuration](../../experiment.json) (`checks.common_rf_unit`).

Compile `filelist.f` from the repository root. `CommonRfSubsystem` combines
the fabric, operand collector and per-ingress writeback queues. `CommonRfFabric`
can also be used directly for word-level tests or future custom adapters.

- 32-bit words, power-of-two banks, configurable independent bank read/write ports.
- Compile-time FULL / GROUPED / LOCAL connectivity, fair per-bank arbitration.
- One-cycle synchronous read-first banks, elastic tagged responses; at most one
  outstanding read per ingress, with simultaneous response/replacement allowed.
- No broadcast, forwarding, architecture hazards, logical mapping or cancellation.
- Collector item `i` uses ingress `i % READ_PORTS`; default complete-group
  selection is round-robin. `ORDERED_COMPLETION=1` preserves command order for
  RVV beats; this is not a global instruction scheduler or ROB.
- Write acceptance into a queue differs from bank-commit acknowledgement.
- Distinct-row writes may commit together; same-row writes are serialized even
  when byte masks do not overlap. Ungranted requests remain pending. There is no
  write merging, replication, double pumping, or extra per-bank write buffer.
- Synchronous active-low reset aborts all in-flight transactions.
- Invalid addresses/topology reachability are simulation assertions, not an
  architectural fault protocol. Only supported physical configurations may run.

Run `python3 tools/checks/common/run_common_rf_checks.py --out-dir build/<fresh-name>` for the
standalone Verilator matrix. No commercial tools or existing cores are invoked.

## Networks

Read requests, read responses and writes each pass through a network of the
common interconnect library ([rtl-common/interconnect](../interconnect/README.md)).
The networks only route; each bank's allocator (`CommonRfArbiter`, or the
same-row-aware multiwrite allocator) still grants its ports, so arbitration
order and timing are unchanged. `TOPOLOGY` selects the crossbar connectivity of
all three networks. Separate read/write networks, multistage networks, bank
mappings and more than one outstanding read per ingress are planned.
Filelists that compile the fabric must list
`rtl-common/interconnect/CommonNetCrossbar.sv` before `CommonRfFabric.sv`.

## Combinational structure

The arbitration policies above are unchanged; these notes describe how the
logic is formed so that no path grows linearly with the number of ingresses.

- Multiwrite allocation: write port `w` of a bank takes the `(w+1)`-th *row
  leader* in rotation order, a leader being a request with no request of the
  same row before it. This equals "first request that is neither granted nor
  in a granted row", but leaders follow from one row comparison per ingress
  pair (shared by all banks) without knowing any grant.
- Read arbitration: `CommonRfArbiter` forms the candidates by rank (k-th
  request in rotation order) from the requests alone, with one prefix network
  that counts the requests before every position; the grant enables only
  select among the candidates.
- A read offer does not decode the response tags: an accepted read holds a
  bank response slot from the next cycle until it is consumed, so
  `outstanding_q[p]` equals `rsp_valid[p]` (checked by a simulation assertion).
- The operand collector selects the next request of an ingress without the
  bank grant of the cycle; the grant only enables the request registers.
- Pointer successors modulo a count that need not be a power of two (collector
  slots and scan positions, write-back queue depth) are constants per pointer
  code, selected by the code; the synthesized collector and queue contain no
  divider.

## Bank/port parameterization

The core parameter `RF_BANK_WRITE_PORTS` reaches adapter/fabric
`BANK_WRITE_PORTS` and bank-local `WRITE_PORTS`; all default to one. Fabric
`WRITE_PORTS` still means the number of client ingresses, not writes per bank.
The 1W branch preserves the existing round-robin order. The multiwrite branch
skips same-row contenders and rotates after the first actual grant to avoid
starvation from a repeating later independent-row grant.

For fixed P8 client demand (24 read ingresses, 8 write ingresses), the selected
FULL/M0 sweep uses:

| Banks | Ports per bank | Physical read/write ports | Read-response slots |
|---:|---|---|---:|
| 4 | 6R2W | 24R8W | 24 |
| 8 | 3R1W | 24R8W | 24 |
| 16 | 2R1W | 32R16W | 32 |
| 32 | 1R1W | 32R32W | 32 |

This fixes client demand, not total physical ports or mapped area. Every bank
read port retains one response slot, but each client ingress still permits
only one accepted, unconsumed read. **Legacy** RVV full-tile streaming requires actual
`ceil(P/B)` distinct-row writes per bank per cycle; FIFO capacity is not counted
as bandwidth. Its exclusive ownership, ready and all-lane ACK checks remain.
This sufficient condition applies to FULL/M0 contiguous tiles, not arbitrary
future permutations. The current single-bank-per-ingress LOCAL topology cannot
cover all B16/B32 banks with only eight write ingresses.

The root experiment schema accepts optional `rf.bank_write_ports` (default 1).
The separate matrix contract (`rf_bank_sweep_p8_n32.json`) and its sweep runner
have since been retired.

It ran 36 P8/N32/L1 application points as 72 on/off positive executions and
36 additional bad-reference controls, using identical images across banks.
Generated model trees were removed only after their group's checks passed;
source snapshots, profiles, logs, observations and hashes were retained. The sweep
did not run synthesis or commercial EDA. Full N8/N16 and P16 qualification
are separate work, not implied by this N32 sweep.

## Decoupled operand collection

The comparison root configuration now selects `rf.collector_mode="decoupled"`
and `rf.collector_depth=4`; omitted fields preserve historical configurations.
The finite collector accepts physical addresses plus a required-word mask and
an opaque tag. Every issued read owns a reserved return slot. Bank conflicts
keep unaccepted requests pending; accepted requests are not duplicated, returned
words remain stored, and a group cannot enter execution until all required words
have returned. Native scoreboard permission, FU readiness and result capacity
are still required. Inactive words do not impose false dependencies.

The same bank-local multi-grant RR policy, synchronous read-first semantics,
one outstanding read per ingress and return protocol apply to all architectures.
Collector request selection and bank arbitration are separate stages. A blocked
group must not globally freeze other independent groups. RVV keeps beat order;
GPU keeps four-thread group delivery; Carillon keeps independent scalar delivery.
Identical physical request traces must get identical fabric service, but different
architectural grouping/arrival times need not produce identical wait cycles.

For P physical lanes and depth D, the ordinary three-source FP32 operand payload
budget is `3*P*D*32` bits: RVV has one P-element group per beat; GPU has P/4
four-element collectors; Carillon has P one-element collectors. This only aligns
the common data budget, not metadata, integer snapshots, architectural RF size,
special-operation storage, result FIFOs or effective instruction concurrency.

RVV decoupled streaming uses the ordered common collector instead of retaining
ordinary operands in the full-LMUL array. A bounded result window reserves a slot
before FP request capture and identifies per-lane physical write ACKs with the
result-slot tag. Writes can make partial progress under bank conflicts; no physical
write bandwidth is inferred from FIFO capacity. Generic/special operations are
accounted separately: the root `rf.rvv_special_buffers` option uses one full VS2
group plus three single-register tiles (VS1 indices/source, old destination,
mask), instead of four full groups. Ordinary mask/tail preservation uses byte
enables; packed-mask bit merges and destructive arithmetic retain old-vd reads.
Gather indices are fetched in destination order while arbitrary indexed VS2
values remain available. This is not a fully streaming gather implementation.
The option requires banked, decoupled collection and defaults off in standalone
RTL profiles. Dependency checks and final physical write ACK remain unchanged.
Read-side depth is
`rf.collector_depth` (1–8, default 4); the independent RVV result-window depth is
`rf.rvv_stream_result_slots` (1–8, default 8). The latter covers up to eight
in-flight beats of the owning instruction, not eight independent instructions.
Reducing read-side depth does not automatically shrink the result window.
Neither this path nor
its finite operand slots enables cross-instruction out-of-order execution.

The borrowed Ara principle is queue-based separation of operand fetch from
execution, with finite capacity reserved before an unstalled return, and final
write acknowledgement only after physical VRF commitment. This is not a port of
Ara's lane microarchitecture, instruction chaining or priority arbitration:
our existing common bank-local round-robin policy and native scoreboards remain.
See Ara's [operand queue](https://pulp-platform.github.io/ara/modules/lane/operand_queue.html)
and [operand requester](https://pulp-platform.github.io/ara/modules/lane/operand_requester.html)
documentation.

The root JSON exposes FULL routing only. Standalone fabric tests also exercise
legal GROUPED/LOCAL traces, but arbitrary mappings are not automatically reachable
on these networks. Invalid dimensions/reachability must fail, not wait forever.
The current bank model has independent R/W ports; a future 1RW SRAM adapter will
also need explicit shared read/write port arbitration and latency qualification.

Reproducible checks (each output directory must be fresh):

```sh
python3 tools/checks/common/run_operand_collector_conflict_checks.py --out-dir build/checks/collector-contract
python3 tools/checks/rvv/run_rvv_decoupled_collector_checks.py --out-dir build/checks/rvv-decoupled
python3 tools/checks/common/run_threeway_collector_checks.py --plan
python3 tools/checks/common/run_threeway_collector_checks.py --out-dir build/sim/collector-native
```

The native matrix contains 21 workloads: a legacy RVV control, all three
decoupled cores at B8/3R1W/D4, and all three at B4/1R1W/D1, P8/N32 throughout.
Each checks GEMM32, REDUCE1024 and SOFTMAX1024 with independent host oracles and
bad-reference controls. These commands run neither synthesis nor commercial EDA;
finite qualification is not an exhaustive proof over every legal configuration.
