"""Optional instruction-cache block of experiment.json (rtl-common/icache/README.md).

icache_config(c) validates the top-level "icache" block and fills omitted keys with the defaults of
the cache's README (private, 1 bank, same-line merge, 1 KiB per instance, 2 MSHRs per bank; the
refill port: 16-byte beats, 8 lines outstanding). A config without the block is the ideal
instruction memory: one-cycle reads, no area, unchanged cycles. icache_params() encodes an enabled
block as the ICACHE_* parameters of a core top (RTL parameters are integers). Line size (32 B) and
associativity (2 ways, LRU) are fixed design values.

The cache refills from the core's one main memory, which the data side also uses: its latency is the
latency of the data side's external memory (main_memory_latency(), from the core's resolved data-side
parameters) and its read bandwidth is memory.bandwidth_bytes_per_cycle, shared with the data side's
reads (rtl-common/lsu/CommonBwShared.sv). icache.backing therefore holds only what belongs to the
cache's refill port (beat_bytes, max_outstanding); a block that sets its own latency or bandwidth
(keys refill_latency_cycles or refill_bytes_per_cycle) would describe a second memory and is
rejected, as is a core override of ICACHE_REFILL_LATENCY.
The number of fetch units comes from the core:
- MIMD cluster: one fetch unit per core, icache_params();
- RVV core: one fetch unit with one-word windows, rvv_icache_params() ("share" has no effect there);
- GPU (GPU-RTL/GpuPartitionedCore.sv): one fetch unit per partition, gpu_icache_params(). The GPU-specific
  option l0_per_stream gives each partition one line buffer per warp instead of one per
  fetch unit (CommonIcache L0_CONTEXTS); the other cores reject it. The GPU's 16-byte-aligned fetch
  windows are the front-end key frontend.gpu_fetch_align (they also work on the ideal memory).
"""
import copy

DEFAULTS = {"enabled": False, "share": "private", "banks": 1, "merge_same_line": True,
            "capacity_bytes": 1024, "mshrs": 2, "l0_per_stream": False,
            "backing": {"beat_bytes": 16, "max_outstanding": 8}}
# Keys of a separate instruction memory, rejected: the instruction side refills from the main memory.
RETIRED_BACKING = {
    "refill_latency_cycles": "the instruction cache refills from the core's main memory, whose latency is the "
                             "data side's external-memory latency (memory.latency_cycles, cache.backing or "
                             "tcdm.backing of the organization); remove the key",
    "refill_bytes_per_cycle": "the refill bandwidth is the main memory's memory.bandwidth_bytes_per_cycle, shared "
                              "with the data side; the refill port's beat is icache.backing.beat_bytes",
}
LINE_BYTES = 32
WAYS = 2
SHARES = ("private", "shared")


def _power_of_two(value):
    return type(value) is int and value > 0 and value & (value - 1) == 0


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def icache_config(c):
    """Validated icache block with defaults (disabled when the block is absent)."""
    block = c.get("icache", {"enabled": False})
    if not isinstance(block, dict) or "enabled" not in block or not set(block) <= set(DEFAULTS):
        raise ValueError("icache accepts enabled (required), " + ", ".join(k for k in DEFAULTS if k != "enabled"))
    backing = block.get("backing", {})
    for key, reason in RETIRED_BACKING.items():
        if isinstance(backing, dict) and key in backing:
            raise ValueError(f"icache.backing.{key} would describe a second memory: {reason}")
    if not isinstance(backing, dict) or not set(backing) <= set(DEFAULTS["backing"]):
        raise ValueError("icache.backing accepts only " + ", ".join(DEFAULTS["backing"]))
    out = copy.deepcopy(DEFAULTS)
    out.update({k: v for k, v in block.items() if k != "backing"})
    out["backing"].update(backing)
    if type(out["enabled"]) is not bool or type(out["merge_same_line"]) is not bool:
        raise ValueError("icache.enabled and icache.merge_same_line must be boolean")
    if type(out["l0_per_stream"]) is not bool:
        raise ValueError("icache.l0_per_stream must be boolean")
    if out["share"] not in SHARES:
        raise ValueError("icache.share must be private (one cache per fetch unit) or shared (one per core)")
    for key in ("banks", "capacity_bytes"):
        if not _power_of_two(out[key]):
            raise ValueError(f"icache.{key} must be a power of two")
    _positive(out["mshrs"], "icache.mshrs")
    if out["capacity_bytes"] < LINE_BYTES * WAYS * out["banks"]:
        raise ValueError("icache.capacity_bytes must hold at least one set of two 32-byte lines per bank")
    for key, value in out["backing"].items():
        _positive(value, f"icache.backing.{key}")
    beat = out["backing"]["beat_bytes"]
    if not _power_of_two(beat) or not 4 <= beat <= LINE_BYTES:
        raise ValueError("icache.backing.beat_bytes must be a power of two from 4 to 32")
    return out


def main_memory_latency(params, memory_latency):
    """Latency of a core's main memory from its resolved top parameters: the data side's external memory
    (the scratchpad's L2 model, DSIDE 3, and the data cache's backing model: DCACHE_REFILL_LATENCY; the
    cache-less LSU: GLOBAL_MEM_LATENCY). memory_latency (memory.latency_cycles) is used where the data side
    has no external-memory model (the MIMD cluster's ideal ports)."""
    if params.get("DSIDE", 0) == 3 or params.get("DCACHE_ENABLE", 0):
        return params["DCACHE_REFILL_LATENCY"]
    return params.get("GLOBAL_MEM_LATENCY", memory_latency)


def bind_main_memory(params, memory_latency):
    """Give an enabled instruction cache (ICACHE or ICACHE_ENABLE) the core's main-memory latency; call it
    with the core's final parameters. A parameter set that already names a refill latency describes a second
    memory and is rejected."""
    if not params.get("ICACHE", params.get("ICACHE_ENABLE", 0)):
        return params
    if "ICACHE_REFILL_LATENCY" in params:
        raise ValueError("ICACHE_REFILL_LATENCY would describe a second memory: the instruction cache refills "
                         "from the core's main memory, whose latency is the data side's")
    params["ICACHE_REFILL_LATENCY"] = main_memory_latency(params, memory_latency)
    return params


def icache_params(block, units, fetch_bytes, per_stream=False):
    """ICACHE_* top parameters of an enabled block for a core with `units` fetch units.

    per_stream: the core implements icache.l0_per_stream (the GPU); other cores reject it."""
    if not block["enabled"]:
        return {}
    if not _power_of_two(fetch_bytes):
        raise ValueError("The instruction cache needs a power-of-two instruction-side reach")
    if block["l0_per_stream"] and not per_stream:
        raise ValueError("icache.l0_per_stream is a GPU option (one line buffer per warp)")
    b = block["backing"]
    return {"ICACHE": 1, "ICACHE_SHARE": 1 if block["share"] == "private" else units,
            "ICACHE_BANKS": block["banks"], "ICACHE_MERGE": int(block["merge_same_line"]),
            "ICACHE_CAPACITY": block["capacity_bytes"], "ICACHE_MSHRS": block["mshrs"],
            "ICACHE_REFILL_BYTES": b["beat_bytes"],
            "ICACHE_MAX_OUTSTANDING": b["max_outstanding"], "ICACHE_AW": fetch_bytes.bit_length() - 1}


def rvv_icache_params(block):
    """ICACHE_* parameters of the RVV core top (Rvv_core) for an enabled block, {} when disabled.

    The RVV core has one fetch unit, so the share setting has no effect; its instruction address width
    comes from the core's own INSN_ADDR parameter.
    """
    if not block["enabled"]:
        return {}
    if block["l0_per_stream"]:
        raise ValueError("icache.l0_per_stream is a GPU option (one line buffer per warp)")
    b = block["backing"]
    return {"ICACHE_ENABLE": 1, "ICACHE_CAPACITY_BYTES": block["capacity_bytes"], "ICACHE_BANKS": block["banks"],
            "ICACHE_MERGE": int(block["merge_same_line"]), "ICACHE_MSHRS": block["mshrs"],
            "ICACHE_REFILL_BYTES": b["beat_bytes"], "ICACHE_MAX_OUTSTANDING": b["max_outstanding"]}


def gpu_icache_params(block, gpu_params):
    """ICACHE_* parameters of the GPU top (empty when disabled), from its resolved design parameters.

    One fetch unit per partition; the instruction address width is the GPU's INSN_ADDR (no ICACHE_AW);
    the external instruction port (PARTITIONS * FETCH_IBUF_WIDTH words) must hold one refill beat."""
    if not block["enabled"]:
        return {}
    params = icache_params(block, gpu_params["PARTITIONS"], 1 << gpu_params["INSN_ADDR"], per_stream=True)
    del params["ICACHE_AW"]
    words = gpu_params["PARTITIONS"] * gpu_params.get("FETCH_IBUF_WIDTH", 4)
    if params["ICACHE_REFILL_BYTES"] // 4 > words:
        raise ValueError(f"icache.backing.beat_bytes {params['ICACHE_REFILL_BYTES']} exceeds the GPU "
                         f"instruction port ({4 * words} bytes at this P)")
    if not gpu_params.get("EXTERNAL_MEM", 0):
        raise ValueError("The GPU instruction cache needs the external instruction port (EXTERNAL_MEM=1)")
    params["ICACHE_L0_PER_STREAM"] = int(block["l0_per_stream"])
    return params
