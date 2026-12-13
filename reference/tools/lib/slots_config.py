"""D-side completion slots of the three current execution models (memory.completion_slots).

A completion slot holds a request group from its acceptance until its response is taken; the slots bound
the request groups a core has in flight on the D-side. The value is the per-core total, the top
parameter DCACHE_LSU_SLOTS of Rvv_core, Gpu_partitionedCore and Mimd_cluster (RTL default 16):
  - RVV: the one source of Common_globalLsu (the cached engine with DSIDE 0 and the data cache, the wide
    layer's source with DSIDE 2 and 3);
  - GPU: DSIDE 2 and 3, ceil(total / PARTITIONS) slots per partition source of the wide layer (the
    built total is that times PARTITIONS); DSIDE 0 with the data cache, the shared LSU's cached engine;
  - MIMD: DSIDE 1, the shared LSU (its cached engine, and the store-pending count width of the adapter).
    The port layer (DSIDE 2) and the scratchpad (DSIDE 3) have no shared slots: a core's loads in flight
    are bounded by its LOAD_TAGS port tags, so the parameter has no effect there.
The paths without slots (the pipelined LSU without the data cache, the ideal ports) ignore the value.

Legal values: an integer of at least 1 (every slot ring needs one entry; the GPU's rounding up gives
every partition at least one). The RTL has no upper bound. Omitting the key keeps the RTL default and
adds no parameter, so archived experiments resolve to the same parameter set.
"""

KEY = "completion_slots"
PARAMETER = "DCACHE_LSU_SLOTS"
DEFAULT = 16
ARCHITECTURES = ("rvv", "gpu", "mimd")


def check_completion_slots(value):
    if type(value) is not int or value < 1:
        raise ValueError("memory.completion_slots must be a positive integer")
    return value


def completion_slots(config):
    """Resolve the key; omitted, the RTL default of 16."""
    memory = config.get("memory", {})
    value = check_completion_slots(memory.get(KEY, DEFAULT))
    if KEY in memory:
        unknown = set(config["architectures"]) - set(ARCHITECTURES)
        if unknown:
            raise ValueError("memory.completion_slots applies only to rvv, gpu and mimd; unsupported: "
                             + ", ".join(sorted(unknown)))
    return value


def slot_parameters(config, core):
    """The top parameter of a selected core, only when the key is given."""
    value = completion_slots(config)
    if KEY not in config.get("memory", {}) or core not in config["architectures"]:
        return {}
    return {PARAMETER: value}


def slots_per_source(core, total, partitions=1):
    """Slots of one request source as the RTL builds them (GPU: per partition, rounded up)."""
    check_completion_slots(total)
    if core == "gpu":
        return -(-total // partitions)
    if core in ("rvv", "mimd"):
        return total
    raise ValueError(f"no completion slots on {core}")


def slots_record(config, gpu_partitions):
    """The configured total and, with the GPU selected, its slots per partition source (DSIDE 2 and 3)."""
    total = completion_slots(config)
    record = {"completion_slots": total}
    if "gpu" in config["architectures"]:
        record["completion_slots_per_gpu_partition"] = slots_per_source("gpu", total, gpu_partitions)
    return record
