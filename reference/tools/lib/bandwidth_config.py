"""Sustained bandwidth of the data-side external memory (memory.bandwidth_bytes_per_cycle).

One limit for every memory organization: the value is the top parameter EXT_BW_BYTES of Rvv_core,
Gpu_partitionedCore and Mimd_cluster, passed to every data-side external-memory model, each of which
applies it with the one shared limiter (rtl-common/lsu/CommonBwLimiter.sv, a token bucket in bytes):
  - the cache-less shared LSU (Common_globalLsu, pipelined engine: one line transaction of
    memory.line_bytes per beat; GPU/RVV DSIDE 0 without the data cache, MIMD DSIDE 1 without it);
  - the data cache's backing model (Common_dcacheBacking: refill beats and write-through writes of the
    cache's access width; GPU/RVV DSIDE 0 with the cache and DSIDE 2, MIMD DSIDE 1 with it and DSIDE 2);
  - the scratchpad organization's external-memory model (Common_l2Model: DMA and direct core beats;
    DSIDE 3 of every core).
Read data and write data have independent budgets of the same rate (separate read and write data
channels, as an AXI bus). Every cycle adds the rate in bytes; a beat needs its width in tokens; the bucket
holds at most one beat. A rate at least the beat width is transparent (the models already move at most one
beat per cycle and direction), so the limit is cycle-identical to no limit there. The latency and the
outstanding-request rules of the models are unchanged.

The read budget is the core's main memory's: the instruction cache's refill beats draw on the same
budget as the data side's reads (rtl-common/lsu/CommonBwShared.sv; tools/lib/icache_config.py).

Out of scope: the simulation-only ideal memories (IDEAL_MEM, and the MIMD cluster's ideal ports, DSIDE 0); the key is
rejected there. The serial LSU engine (memory.lsu_pipelined false) has no limiter; the key needs the
pipelined one.

Legal values: a positive integer (bytes per cycle; it need not divide the beat). Omitting the key means no
limit and adds no parameter, so experiments without it resolve to the same parameter set as before.
"""

KEY = "bandwidth_bytes_per_cycle"
PARAMETER = "EXT_BW_BYTES"
ARCHITECTURES = ("rvv", "gpu", "mimd")


def check_bandwidth(value):
    if type(value) is not int or value < 1:
        raise ValueError("memory.bandwidth_bytes_per_cycle must be a positive integer (bytes per cycle)")
    return value


def bandwidth_limit(config, mimd_dside=None):
    """The configured limit in bytes per cycle, or None (no limit). Validates where the key applies; mimd_dside
    is the MIMD cluster's DSIDE when mimd is configured."""
    memory = config.get("memory", {})
    if KEY not in memory:
        return None
    value = check_bandwidth(memory[KEY])
    unknown = set(config["architectures"]) - set(ARCHITECTURES)
    if unknown:
        raise ValueError("memory.bandwidth_bytes_per_cycle applies only to rvv, gpu and mimd; unsupported: "
                         + ", ".join(sorted(unknown)))
    overrides = config.get("core_overrides", {})
    ideal = sorted(core for core, params in overrides.items() if params.get("IDEAL_MEM", 0))
    if ideal:
        raise ValueError("memory.bandwidth_bytes_per_cycle does not apply to the simulation-only ideal memory "
                         f"(IDEAL_MEM on {', '.join(ideal)})")
    if "mimd" in config["architectures"] and not mimd_dside:
        raise ValueError("memory.bandwidth_bytes_per_cycle does not apply to the MIMD cluster's ideal ports "
                         "(DSIDE 0); use DSIDE 1, 2 or 3")
    if "gpu" in config["architectures"] and memory.get("lsu_pipelined") is not True:
        raise ValueError("memory.bandwidth_bytes_per_cycle needs memory.lsu_pipelined=true (the serial LSU engine "
                         "has no limiter)")
    return value


def bandwidth_parameters(config, core, mimd_dside=None):
    """The top parameter of a selected core, only when the key is given."""
    value = bandwidth_limit(config, mimd_dside)
    if value is None or core not in config["architectures"]:
        return {}
    return {PARAMETER: value}


def window_record(measurement, limit, beat_bytes, ibeat_bytes=0):
    """External bytes of the kernel window per cycle ([measure] ext_read_bytes, ext_write_bytes, the
    instruction refill bytes ext_iread_bytes when the harness reports them, and kernel_span_cycles) and the
    configured limit (None: no limit). With a limit, each direction must stay within its token bucket's
    bound over the window: at most one beat (the full bucket; the larger of the data beat and the
    instruction refill beat ibeat_bytes for the read budget, which both share) plus the rate for every cycle
    of the window (one cycle of slack for the window edges)."""
    span = measurement["kernel_span_cycles"]
    read, write = measurement["ext_read_bytes"], measurement["ext_write_bytes"]
    iread = measurement.get("ext_iread_bytes", 0)
    if limit is not None:
        bound = beat_bytes + limit * (span + 1)
        read_bound = max(beat_bytes, ibeat_bytes) + limit * (span + 1)
        for name, value, top in (("read", read + iread, read_bound), ("write", write, bound)):
            if value > top:
                raise ValueError(f"external {name} bytes {value} exceed the bandwidth limit: {limit} B/cycle over "
                                 f"{span} cycles allows at most {top}")
    per = (lambda b: b / span) if span else (lambda b: None)
    return {"limit_bytes_per_cycle": limit, "read_bytes": read, "write_bytes": write, "iread_bytes": iread,
            "read_bytes_per_cycle": per(read), "write_bytes_per_cycle": per(write),
            "bytes_per_cycle": per(read + write)}
