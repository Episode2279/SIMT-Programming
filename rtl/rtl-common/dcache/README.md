# Data cache (`rtl-common/dcache`)

`Common_dcache` (request network, banks with tags, data, MSHRs and write buffers, response network)
and its backing-memory model `Common_dcacheBacking`, a model of memory in front of the harness's
one-access-wide external port (the file headers describe both; the port layers that use the cache
are in `rtl-common/dside/README.md`, the LSU engine in `rtl-common/lsu/README.md`).

## External bandwidth limit

`Common_dcacheBacking` takes `EXT_BW_BYTES` (0: no limit; `memory.bandwidth_bytes_per_cycle`,
passed by `Common_dcache`), the sustained bandwidth of its read data and, separately, its write data
in bytes per cycle, applied by the shared limiter `Common_bwLimiter` (rule and measurement:
`rtl-common/lsu/README.md`). Each refill beat (one access of `ACCESS_BYTES`) is addressed only in a
cycle the read limiter allows, so the beats of one line are paced; a write-through write is taken
from a bank's write buffer (`wb_ready`) only in a cycle the write limiter allows. The refill latency,
`MAX_OUTSTANDING` and the in-order service are unchanged. Without a limit the model is
cycle-identical to the model before the parameter existed.
