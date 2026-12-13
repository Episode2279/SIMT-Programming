# Measurement counters (`rtl-common/measure`)

The `o_measure` counters of every core top follow one contract, so that a harness can only print the
names of the counters the simulated RTL actually drives.

## Contract

- **A counter set belongs to the unit that produces its events.** The unit counts them in its own
  counter block (parameter `MEASURE_ENABLE`), never in another unit's layout, and outputs the block
  (`measure` / `o_measure`) together with its set id (`measure_set` / `o_measure_set`, the
  localparam `MEASURE_SET` of the block; 0 when `MEASURE_ENABLE = 0`). The block's word `k` is
  indexed by the localparam `M_<NAME> = k`, where `<NAME>` is the counter's name in upper case.
- **A core top concatenates the blocks of its units** in `o_measure`, block 0 from word 0, and drives
  the constant output `o_measure_layout`: byte `i` is the set id of block `i`, 0 ends the list. The top
  forwards its units' set outputs; it never states a set id itself.
- **One table of names.** [`counter_sets.hpp`](counter_sets.hpp) lists every set (id, name, unit
  file) and every counter (name, unit, exact meaning). It is the only place that holds counter names;
  a counter name has one meaning wherever it appears.
- **The harness decodes at run time.** `counter_sets::Layout` reads `o_measure_layout` and the width
  of `o_measure` and prints the `[measure]` fields from the table. An unknown set, a word count that
  differs from the port, or a name that two blocks of one top both use stops the simulation. No build
  flag selects names. The harnesses are `workloads/runtime/external_sim.cpp` (with
  `workloads/runtime/official/external_sim.cpp`), `workloads/runtime/ideal_sim.cpp` and
  `tests/rtl/mimd/mimd_cluster_sim.cpp`.

## Sets

| Id | Set | Unit (counts it) | Used by |
| --- | --- | --- | --- |
| 1 | `lsu` | `Common_globalLsu` (`rtl-common/lsu`), every engine except the scratchpad | RVV DSIDE 0 and 2, GPU DSIDE 0, MIMD DSIDE 1, Carillon |
| 2 | `dside_ports` | `Common_dsideL1` (`rtl-common/dside`), word sources on the data cache | MIMD DSIDE 2 |
| 3 | `dside_wide` | `Common_dsideWideL1`, wide sources on the data cache (`BACKEND = 0`) or the scratchpad fabric (`BACKEND = 1`) | GPU DSIDE 2 and 3, RVV DSIDE 2 (after `lsu`) and 3 (after `tcdm` and `dma_overlap`) |
| 4 | `tcdm` | `Common_tcdmFabric` (`rtl-common/tcdm`), TCDM, DMA and external-memory model | every core with DSIDE 3 |
| 5 | `dma_overlap` | `Common_dmaOverlapCounters` (`rtl-common/tcdm/CommonTcdmDma.sv`), fed by the core | every core with DSIDE 3, after `tcdm` |

Without counters (`MEASURE_ENABLE = 0`, the MIMD cluster with `DSIDE = 0`, the GPU with `IDEAL_MEM`,
whose per-partition ideal LSUs count nothing) `o_measure_layout` is 0 and `[measure]` holds no counter
fields. RVV with `DSIDE = 2` reports two blocks: its LSU's (`lsu`) and that of the port layer inside the LSU
(`dside_wide`), which `Common_globalLsu` forwards unchanged on its second block output `o_measure_layer` (with
`o_measure_layer_set`; 0 and set 0 with any `DSIDE` other than 2 and 3). On the scratchpad (`DSIDE = 3`) the
wide layer of RVV and GPU sits on the fabric: the layer outputs its own block (`dside_wide`) on `measure` and
forwards the fabric's (`tcdm`) on `measure_fabric`, and the core top reports `tcdm`, `dma_overlap` and `dside_wide`
in that order, so the completion-slot occupancy has one counter on both organizations. The MIMD harness with ideal ports is itself the memory and reports its own counts
(`ideal_port_loads`, `ideal_port_stores`; see the harness).

## Peak levels

A level counter adds a level every cycle (an occupancy: `queue_entry_cycles`, `dside_completion_slot_cycles`; the
list `LEVEL_COUNTERS` in `counter_sets.hpp`). Its increment over one cycle is that cycle's level. The harnesses
sample `o_measure` in every cycle of the kernel window and report, after the counter fields, the largest one-cycle
increment of every level counter of the layout as `peak_<name>` (`counter_sets::Peaks`): the largest occupancy in
one cycle of the window. The MIMD cluster's harness adds, from the cores' `o_loads_outstanding`,
`loads_outstanding_cycles` (the cluster's load words in flight, summed over the cores and the window's cycles) and
`peak_loads_outstanding_cycles` (its largest value in one cycle), besides the largest single-core value
`max_loads_outstanding`.

## Adding or changing a counter

1. Change the unit's counter block (an `M_<NAME>` index per word) and its entry in `counter_sets.hpp`
   (name, unit, meaning) together; a new set takes a new id, a new unit file and a row above.
2. A counter that keeps its name keeps its meaning; a changed meaning takes a new name.
3. `python3 -m unittest tests.assumption1.test_counter_sets` checks the table against the RTL (ids,
   names, order and number of words, `M_*` indices, the unit outputs and the tops' layout port) and that
   no C++ harness holds a counter name or reads `o_measure` without the decoder.

The counters are measurement only: no datapath reads them, and the synthesis profiles set
`MEASURE_ENABLE = 0`, which removes every counter block (the set and layout outputs are then constant 0).
