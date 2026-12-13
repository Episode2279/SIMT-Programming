"""One capacity authority for the main memory of every core: RTL widths, images and benchmark runtime.

Each core has one main memory with one address space (workloads/runtime/common/layout.py,
main_memory_map): the program's code and read-only data from address 0 (memory.code_bytes) and its
data, stacks and host words from DATA_BASE (memory.data_bytes). Transaction width and capacity are
independent. memory.fetch_reach selects the instruction-side address width: "main" (the program
counter and the instruction cache cover the whole main memory) or "code" (the code region only).
"""
from workloads.runtime.common.layout import main_memory_map, resolve_layout

FETCH_REACH = ("main", "code")
_OLD_KEYS = ("imem_bytes", "dmem_bytes")


def memory_capacities(config):
    """(code_bytes, data_bytes) of the configuration's main memory."""
    memory = config["memory"]
    old = [key for key in _OLD_KEYS if key in memory]
    if old:
        raise ValueError(f"memory.{old[0]} would describe a second memory: each core has one main memory; "
                         "give its code region as memory.code_bytes and its data region as memory.data_bytes")
    sizes = tuple(memory.get(key, 65536) for key in ("code_bytes", "data_bytes"))
    for key, size in zip(("code_bytes", "data_bytes"), sizes):
        if type(size) is not int or not 65536 <= size <= 1048576 or size & (size - 1):
            raise ValueError(f"memory.{key} must be a power of two from 65536 to 1048576 bytes")
    return sizes


def fetch_reach(config):
    reach = config["memory"].get("fetch_reach", "main")
    if reach not in FETCH_REACH:
        raise ValueError('memory.fetch_reach must be "main" (the whole main memory) or "code" (the code region)')
    return reach


def memory_map(config):
    """The main memory map of the configuration (main_memory_map) plus its fetch reach."""
    code, data = memory_capacities(config)
    return {**main_memory_map(code, data), "fetch_reach": fetch_reach(config)}


def fetch_address_bits(config):
    """Byte-address width of the instruction side: the main memory or the code region."""
    m = memory_map(config)
    return (m["main_bytes"] if m["fetch_reach"] == "main" else m["code_bytes"]).bit_length() - 1


def runtime_layout(config, core, tasks):
    code, data = memory_capacities(config)
    runtime = config.get("runtime", {})
    if not isinstance(runtime, dict) or set(runtime) - {"stack_bytes", "heap_bytes", "guard_bytes"}:
        raise ValueError("runtime accepts only stack_bytes, heap_bytes and guard_bytes")
    return resolve_layout(code_bytes=code, data_bytes=data,
                          threads=1 if core == "rvv" else tasks, **runtime)


def capacity_parameters(config):
    """Core-top parameters of the main memory: the data side covers the whole main memory, the instruction
    side the main memory or the code region (memory.fetch_reach); TOHOST_ADDR is the host word."""
    m = memory_map(config)
    insn = fetch_address_bits(config)
    return {"INSN_ADDR": insn, "DATA_ADDR": m["main_bytes"].bit_length() - 1,
            "INSN_MEM_DEPTH": (1 << insn) // 4, "DATA_MEM_DEPTH": m["main_bytes"] // 4,
            "TOHOST_ADDR": m["tohost"]}
