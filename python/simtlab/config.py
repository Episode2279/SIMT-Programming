"""Hardware configuration of the SIMT device.

One JSON file in config/ describes one hardware point.  Everything else (Verilator
parameters, memory map, software constants) is derived from it here, so that the
RTL, the simulator harness, the linker script and the runtime can never disagree.

Memory map (one address space, one main memory, as in the upstream core):

    0x0000_0000 ........ code region            (program text + read-only data)
    DATA_BASE .......... system data            (.data/.bss of an OpenCL program image)
    DATA_BASE + 0xFFC0 . MMIO words             (mark, cycle counter, uart, tohost)
    DATA_BASE + 0x10000  heap                   (OpenCL buffers / bare-metal .data, .bss)
    ..... STACK_TOP      per-thread stacks      (thread t: STACK_TOP - t*STACK_BYTES, grows down)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("SIMT_HOME", Path(__file__).resolve().parents[2])).resolve()
LANES_PER_PARTITION = 4      # fixed by the RTL: a partition is four physical lanes

# Offsets of the memory-mapped words inside the data region.
MMIO_START = 0xFFC0
MMIO_MARK = 0xFFC0           # write 1: open the region of interest, 2: close it
MMIO_CYCLE = 0xFFC8          # read: cycle counter of the simulator (low 32 bits)
MMIO_UART = 0xFFE0           # write: one character to the host console
MMIO_TOHOST = 0xFFF8         # write: end of program (detected by the RTL)
MMIO_END = 0x10000


def config_name(name: str | None = None) -> str:
    return name or os.environ.get("SIMT_CONFIG", "p4n16")


def load(name: str | None = None) -> dict:
    """The resolved configuration: the JSON file plus every derived value."""
    name = config_name(name)
    path = Path(name) if name.endswith(".json") else ROOT / "config" / f"{name}.json"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in (ROOT / "config").glob("*.json")))
        raise SystemExit(f"simt: unknown configuration '{name}' (have: {known})")
    raw = json.loads(path.read_text())
    c = {"name": path.stem, "path": str(path.resolve())}
    c["partitions"] = int(raw.get("partitions", 1))
    c["slices_per_partition"] = int(raw.get("slices_per_partition", 4))
    c["warp_slices"] = int(raw.get("warp_slices", 2))
    c["mem_latency"] = int(raw.get("mem_latency", 1))
    c["data_bytes"] = int(raw.get("data_bytes", 1 << 20))
    c["stack_bytes"] = int(raw.get("stack_bytes", 1024))
    c["description"] = raw.get("description", "")
    extra = dict(raw.get("params", {}))
    # RTL files replaced in this configuration: {file in rtl/filelist.f: replacement}, e.g. your
    # own operator in place of rtl/ops/OpUser3.sv without touching the original.
    c["rtl_overrides"] = dict(raw.get("rtl_overrides", {}))

    p, s, b = c["partitions"], c["slices_per_partition"], c["warp_slices"]
    if p not in (1, 2, 4):
        raise SystemExit("simt: partitions must be 1, 2 or 4")
    if b not in (1, 2, 4) or s % b:
        raise SystemExit("simt: warp_slices must be 1, 2 or 4 and divide slices_per_partition")
    if c["data_bytes"] & (c["data_bytes"] - 1) or not 1 << 17 <= c["data_bytes"] <= 1 << 20:
        raise SystemExit("simt: data_bytes must be a power of two from 128 KiB to 1 MiB")
    if c["stack_bytes"] & (c["stack_bytes"] - 1) or c["stack_bytes"] < 256:
        raise SystemExit("simt: stack_bytes must be a power of two >= 256")

    lanes = LANES_PER_PARTITION * p
    threads = lanes * s
    c["lanes"] = lanes
    c["threads"] = threads
    c["warps"] = p * s // b
    c["threads_per_warp"] = LANES_PER_PARTITION * b
    c["line_bytes"] = 4 * lanes

    data_base = c["data_bytes"]            # the code region is as large as the data region
    main_bytes = 2 * data_base
    c["data_base"] = data_base
    c["main_bytes"] = main_bytes
    c["code_bytes"] = data_base
    c["mmio_mark"] = data_base + MMIO_MARK
    c["mmio_cycle"] = data_base + MMIO_CYCLE
    c["mmio_uart"] = data_base + MMIO_UART
    c["tohost"] = data_base + MMIO_TOHOST
    c["sys_data_start"] = data_base
    c["sys_data_end"] = data_base + MMIO_START
    c["stack_top"] = data_base + c["data_bytes"]
    c["stack_shift"] = c["stack_bytes"].bit_length() - 1
    c["stack_bottom"] = c["stack_top"] - threads * c["stack_bytes"]
    c["heap_start"] = data_base + MMIO_END
    c["heap_end"] = c["stack_bottom"]

    addr_bits = main_bytes.bit_length() - 1
    params = {
        # --- shape of the machine -------------------------------------------------
        "PARTITIONS": p, "LANES": LANES_PER_PARTITION, "SLICE_COUNT": s, "WARP_SLICES": b,
        "XLEN": 32, "REG_ADDR": 5, "ISSUE_SLOTS": 1,
        # --- the upstream "fair point" switches of the SIMT core (GPU-RTL/README.md) ---
        "RF_COLLECT_OVERLAP": 1, "HEAD_INT_PRIORITY": 1, "LOADS_PER_SLICE": 4, "LOAD_POLICY": 1,
        "GROUP_POLICY": 1, "MINPC_GUARD": 64,
        # --- FP register file: one 3-read/2-write bank per lane ---------------------
        "RF_BANKS": lanes, "RF_BANK_READ_PORTS": 3, "RF_BANK_WRITE_PORTS": 2, "RF_BANK_MAPPING": 1,
        "RF_READ_NETWORK": 1, "RF_WRITE_NETWORK": 1, "RF_NETWORK_GROUPS": lanes,
        "RF_COLLECTOR_SLOTS": 4, "RF_LANE_WB_DEPTH": 2,
        # --- front end -------------------------------------------------------------
        "FETCH_IBUF_DEPTH": 8, "FETCH_IBUF_WIDTH": 4,
        # --- main memory: the shared LSU without a data cache (organization "Direct") --
        "DSIDE": 0, "EXTERNAL_MEM": 1, "LSU_PIPELINED": 1, "MEM_QUEUE_DEPTH": 4,
        "MEM_LINE_BYTES": c["line_bytes"], "GLOBAL_MEM_LATENCY": c["mem_latency"],
        "DATA_ADDR": addr_bits, "INSN_ADDR": addr_bits,
        "DATA_MEM_DEPTH": main_bytes // 4, "INSN_MEM_DEPTH": main_bytes // 4,
        "TOHOST_ADDR": c["tohost"],
        "MEASURE_ENABLE": 1,
    }
    params.update(extra)
    c["verilator_params"] = params
    c["fetch_words"] = p * params["FETCH_IBUF_WIDTH"]
    c["insn_addr_bits"] = params["INSN_ADDR"]
    c["build_dir"] = str(ROOT / "build" / c["name"])
    return c


def describe(c: dict) -> str:
    return (f"{c['name']}: {c['lanes']} lanes ({c['partitions']} partition(s)), {c['threads']} threads = "
            f"{c['warps']} warp(s) x {c['threads_per_warp']}, memory latency {c['mem_latency']}, "
            f"code [0x0, 0x{c['code_bytes']:x}), data [0x{c['data_base']:x}, 0x{c['stack_top']:x}), "
            f"heap {(c['heap_end'] - c['heap_start']) // 1024} KiB")
