"""Optional data-cache block of experiment.json.

cache_config(c) validates the top-level "cache" block and fills omitted keys with the defaults, which are
the memory system of Lee et al., ISCA 2011 (64 KB, 4 banks, 8 ways, 64-byte lines, 8 MSHRs x 4 secondary
misses, 50-cycle refill). A config without the block is a disabled cache: the ideal memory path, unchanged.
dcache_params() encodes the data cache, including the backing-memory model (an RTL model on the external
memory port, rtl-common/dcache/CommonDcacheBacking.sv), as integer DCACHE_* RTL parameters (RTL parameters
must be integers, and the synthesis flow rewrites parameters by name, hence the unique prefix).

The request and response interconnects and the address-to-bank mapping are named implementations, so a
new network (e.g. a permutation network) is one more entry here plus its module; nothing else changes.
Bank mappings: line_interleaved (bank = line mod banks), xor (the next line bits XORed in) and
word_interleaved (bank = access mod banks: consecutive accesses of memory.line_bytes, words when the
access is one word, go to consecutive banks; same banks and arrays, see rtl-common/dcache/CommonDcache.sv).
"""
import copy

from tools.lib.interconnect_config import NETWORKS
DATA_DEFAULTS = {"capacity_bytes": 65536, "line_bytes": 64, "ways": 8, "banks": 4,
                 "bank_mapping": "line_interleaved", "ports": 1, "mshrs": 8, "secondary_per_mshr": 4,
                 "write_policy": "write_through", "write_buffer_depth": 8, "hit_latency_cycles": 1,
                 "interconnect": {"request": "crossbar", "response": "crossbar"}}
BACKING_DEFAULTS = {"refill_latency_cycles": 50, "refill_bytes_per_cycle": 16, "max_outstanding": 8}
# Implemented choices and their RTL encodings; networks come from the shared registry, restricted to those
# the cache RTL implements.
INTERCONNECTS = {name: NETWORKS[name] for name in ("crossbar",)}
BANK_MAPPINGS = {"line_interleaved": 0, "xor": 1, "word_interleaved": 2}
WRITE_POLICIES = {"write_through": 0}
# Hit latencies (cycles) the RTL implements: CommonDcache answers a hit in one cycle and rejects any other value.
HIT_LATENCIES = (1,)
POWERS_OF_TWO = ("capacity_bytes", "line_bytes", "ways", "banks", "ports")


def _power_of_two(value):
    return value & (value - 1) == 0


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _choice(value, choices, name):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)} (implemented); got {value!r}")


def cache_config(c, access_bytes):
    """Validated cache block with defaults; access_bytes is the LSU line transaction width."""
    block = c.get("cache", {"enabled": False})
    if not isinstance(block, dict) or "enabled" not in block or not set(block) <= {"enabled", "data", "backing"}:
        raise ValueError("cache accepts enabled (required), data and backing")
    if type(block["enabled"]) is not bool:
        raise ValueError("cache.enabled must be boolean")
    data, backing = block.get("data", {}), block.get("backing", {})
    if not isinstance(data, dict) or not set(data) <= set(DATA_DEFAULTS):
        raise ValueError("cache.data accepts only " + ", ".join(DATA_DEFAULTS))
    if not isinstance(backing, dict) or not set(backing) <= set(BACKING_DEFAULTS):
        raise ValueError("cache.backing accepts only " + ", ".join(BACKING_DEFAULTS))
    net = data.get("interconnect", {})
    if not isinstance(net, dict) or not set(net) <= {"request", "response"}:
        raise ValueError("cache.data.interconnect accepts only request and response")
    out = {"enabled": block["enabled"],
           "data": {**copy.deepcopy(DATA_DEFAULTS), **{k: v for k, v in data.items() if k != "interconnect"}},
           "backing": {**BACKING_DEFAULTS, **backing}}
    out["data"]["interconnect"] = {**DATA_DEFAULTS["interconnect"], **net}
    d, b = out["data"], out["backing"]
    for key, value in d.items():
        if key not in ("bank_mapping", "write_policy", "interconnect"):
            _positive(value, f"cache.data.{key}")
            if key in POWERS_OF_TWO and not _power_of_two(value):
                raise ValueError(f"cache.data.{key} must be a power of two")
    for key, value in b.items():
        _positive(value, f"cache.backing.{key}")
    _choice(d["bank_mapping"], BANK_MAPPINGS, "cache.data.bank_mapping")
    _choice(d["write_policy"], WRITE_POLICIES, "cache.data.write_policy")
    if d["hit_latency_cycles"] not in HIT_LATENCIES:
        raise ValueError(f"cache.data.hit_latency_cycles must be one of {HIT_LATENCIES} (implemented); "
                         f"got {d['hit_latency_cycles']!r}")
    for side in ("request", "response"):
        _choice(d["interconnect"][side], INTERCONNECTS, f"cache.data.interconnect.{side}")
    if d["line_bytes"] < access_bytes:
        raise ValueError(f"cache.data.line_bytes must be at least memory.line_bytes ({access_bytes})")
    if d["capacity_bytes"] < d["banks"] * d["ways"] * d["line_bytes"]:
        raise ValueError("cache.data.capacity_bytes must hold at least one set of ways per bank")
    if d["ports"] > d["banks"]:
        raise ValueError("cache.data.ports must not exceed cache.data.banks")
    rate = b["refill_bytes_per_cycle"]
    if not _power_of_two(rate) or not 4 <= rate <= d["line_bytes"]:
        raise ValueError("cache.backing.refill_bytes_per_cycle must be a power of two in [4, cache.data.line_bytes]")
    # What the RTL implements; checked only for an enabled cache, so a disabled block with the paper defaults
    # stays valid at every memory.line_bytes. The backing model streams a refill over the external memory
    # port, one access per cycle, and needs a line of at least two accesses.
    if out["enabled"]:
        if rate != access_bytes:
            raise ValueError(f"cache.backing.refill_bytes_per_cycle must equal memory.line_bytes ({access_bytes}; implemented)")
        if d["line_bytes"] < 2 * access_bytes:
            raise ValueError(f"cache.data.line_bytes must be at least two memory.line_bytes accesses ({2 * access_bytes})")
    return out


def dcache_params(cfg):
    """Integer RTL parameters of a validated cache block (empty when disabled: the RTL is untouched)."""
    if not cfg["enabled"]:
        return {}
    d = cfg["data"]
    return {"DCACHE_ENABLE": 1, "DCACHE_CAPACITY_BYTES": d["capacity_bytes"], "DCACHE_LINE_BYTES": d["line_bytes"],
            "DCACHE_WAYS": d["ways"], "DCACHE_BANKS": d["banks"], "DCACHE_BANK_MAP": BANK_MAPPINGS[d["bank_mapping"]],
            "DCACHE_PORTS": d["ports"], "DCACHE_MSHRS": d["mshrs"], "DCACHE_SECONDARY": d["secondary_per_mshr"],
            "DCACHE_WRITE_POLICY": WRITE_POLICIES[d["write_policy"]], "DCACHE_WB_DEPTH": d["write_buffer_depth"],
            "DCACHE_HIT_LATENCY": d["hit_latency_cycles"],
            "DCACHE_REQ_NET": INTERCONNECTS[d["interconnect"]["request"]],
            "DCACHE_RSP_NET": INTERCONNECTS[d["interconnect"]["response"]],
            "DCACHE_REFILL_LATENCY": cfg["backing"]["refill_latency_cycles"],
            "DCACHE_REFILL_BYTES": cfg["backing"]["refill_bytes_per_cycle"],
            "DCACHE_MAX_OUTSTANDING": cfg["backing"]["max_outstanding"]}
