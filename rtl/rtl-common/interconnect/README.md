# Common interconnect library

Networks between client ports and banks, shared by the register-file fabric
(`rtl-common/rf/CommonRfFabric.sv`) and, later, the data cache.

A network only routes. Each source offers at most one item per cycle (valid,
destination, payload); each destination sees candidate links and grants them,
and the grants return to the sources as `src_ready`. Port allocation and
arbitration stay with the destination (for the RF, each bank's
`CommonRfArbiter`), so a network can be replaced without touching the banks.

| Module | Networks | Status |
|---|---|---|
| `CommonNetCrossbar.sv` | crossbar (full), grouped, local (`CONNECTIVITY` 0/1/2), request and response directions | in use by `CommonRfFabric` |

Planned (first batch): butterfly and omega multistage networks with optional
pipelining. Beneš is not in the first batch: it needs per-cycle batch routing.

The fabric split onto this library is cycle-identical to the
previous fabric: standalone fabric/collector checks, per-core RF directed checks
and the three kernels at P8/N32 on all three cores match the earlier results.
