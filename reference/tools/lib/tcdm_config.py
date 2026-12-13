"""Optional scratchpad block of experiment.json for the TCDM + DMA organization (rtl-common/tcdm) of
the MIMD cluster (core_overrides.mimd.DSIDE = 3), the RVV core (core_overrides.rvv.DSIDE = 3) and the GPU
core (core_overrides.gpu.DSIDE = 3).

tcdm_config(c, p) validates the top-level "tcdm" block and fills omitted keys with the defaults: a
64 KiB word-interleaved scratchpad in 2P single-cycle 32-bit banks (PULP's banking factor 2) at
0x10000000, the DMA registers at 0x11000000, a queue of 8 commands with up to 4 of one direction
in flight, external read bursts of up to 8
beats with an 8-beat inbound buffer (the external data stream stalls while it is full) and up to 8 burst reads
in flight (dma_outstanding_bursts, the DMA's budget at the external memory), and the external memory with the
data cache's backing-model latency and beat (50-cycle latency, 4P bytes per cycle = one external beat). The
external memory has no request cap: the cores' direct word reads are bounded by their own hardware (load tags,
completion slots), the latency and the bandwidth (rtl-common/tcdm/README.md, "External memory"). The retired key
tcdm.backing.max_outstanding (the memory's cap, shared by the DMA and the cores) raises an error naming
dma_outstanding_bursts.
mapping "per_source" splits the same capacity into one private region per request source (S regions of
capacity / S bytes in banks / S banks each, S = tcdm_sources: the MIMD cluster's P cores, the GPU's P/4
partitions; a source reaches only its own region, the DMA all of them); "per_core" is the MIMD name of
the same mapping. A single source (the RVV core, the GPU at P4) has nothing to split: its one region is
the shared mapping, so the private mapping is rejected there. dma_broadcast (with the private mapping)
lets one inbound DMA command write the same data into several regions. dma_concurrency
(default 4; 1 drains between commands) is the number of DMA commands of one direction the engine
keeps in flight. The default 4-in-flight, 8-entry queue serves both the shared and the per-core
mapping: two in flight already give the GEMM benefit, four and the deeper queue let the 16
per-core commands of a D AXPY step proceed without stalling on push. A
config without the block gives these defaults when DSIDE = 3 is selected; the block has no effect
on any other organization. tcdm_params() encodes it as top-level parameters; Mimd_cluster, Rvv_core and
Gpu_partitionedCore use the same names.
Request sources (tcdm_sources): the MIMD cluster has P sources (its cores, one 32-bit port each), the
RVV core one source of P lanes (Common_globalLsu DSIDE = 3), the GPU P/4 sources of four lanes (its
partitions). Every source has one DMA register port (one staging copy of the DMA registers), and the
private mapping gives every source a region: organization D of the MIMD cluster (P regions) and of the
GPU at P >= 8 (P/4 regions, Gpu_partitionedCore TCDM_MAPPING); the RVV core and the GPU at P4 have a
single source.
kernel_mode (software only, the hardware parameters are the same in every mode): "double" (default) computes on
tiles while the DMA moves the next ones, "serial" moves and computes in turn with the same two-buffer layout,
"single" in turn with one buffer, and "resident" measures the window with the data already in the TCDM: the
issuing threads move the whole data set in before the start marker and the outputs out after the end marker, so
the window has no DMA at all. "resident" exists where the data set fits (kernel_images.tcdm_resident_layout).
"""
import copy

DEFAULTS = {"capacity_bytes": 65536, "banks": None, "base": 0x10000000, "dma_base": 0x11000000,
            "dma_queue": 8, "dma_burst_beats": 8, "dma_fifo_beats": 8, "kernel_mode": "double",
            "mapping": "word_interleaved", "dma_broadcast": False, "dma_concurrency": 4, "dma_outstanding_bursts": 8,
            "backing": {"refill_latency_cycles": 50, "refill_bytes_per_cycle": None}}


def _power_of_two(value):
    return type(value) is int and value > 0 and value & (value - 1) == 0


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


CORES = ("mimd", "rvv", "gpu")
# Software schedules of the *tc kernels (tcdm.kernel_mode).
KERNEL_MODES = ("double", "serial", "single", "resident")
# The private mapping (one region per request source) and its MIMD name.
PRIVATE_MAPPINGS = ("per_source", "per_core")


def tcdm_sources(core, p):
    """Request sources of a core on the scratchpad (DMA register ports, private regions of per_source)."""
    if core not in CORES:
        raise ValueError(f"the scratchpad organization exists for {', '.join(CORES)}, not {core}")
    return {"mimd": p, "rvv": 1, "gpu": p // 4}[core]


def tcdm_source_lanes(core, p):
    """Word lanes of one request source: a MIMD core's port, the RVV core's P lanes, a GPU partition's four."""
    if core not in CORES:
        raise ValueError(f"the scratchpad organization exists for {', '.join(CORES)}, not {core}")
    return {"mimd": 1, "rvv": p, "gpu": 4}[core]


def private_mapping(cfg):
    """Whether a validated tcdm block (or the image parameters of one) has one private region per source."""
    return cfg["mapping"] in PRIVATE_MAPPINGS


def tcdm_config(c, p, core="mimd"):
    """Validated tcdm block with defaults (banks and refill bytes resolved from P) for core's sources."""
    sources = tcdm_sources(core, p)
    block = c.get("tcdm", {})
    if isinstance(block, dict) and isinstance(block.get("backing"), dict) and "max_outstanding" in block["backing"]:
        raise ValueError("tcdm.backing.max_outstanding is retired: use tcdm.dma_outstanding_bursts (the DMA's burst "
                         "reads in flight; the external memory has no request cap, the cores' word reads are bounded by "
                         "their own load tags or completion slots)")
    if not isinstance(block, dict) or not set(block) <= set(DEFAULTS):
        raise ValueError("tcdm accepts only " + ", ".join(DEFAULTS))
    backing = block.get("backing", {})
    if not isinstance(backing, dict) or not set(backing) <= set(DEFAULTS["backing"]):
        raise ValueError("tcdm.backing accepts only " + ", ".join(DEFAULTS["backing"]))
    out = copy.deepcopy(DEFAULTS)
    out.update({k: v for k, v in block.items() if k != "backing"})
    out["backing"].update(backing)
    if out["kernel_mode"] not in KERNEL_MODES:
        raise ValueError("tcdm.kernel_mode must be double, serial, single or resident")
    if out["mapping"] not in ("word_interleaved", *PRIVATE_MAPPINGS):
        raise ValueError("tcdm.mapping must be word_interleaved or per_source (per_core: the MIMD name of per_source)")
    if out["banks"] is None:
        out["banks"] = 2 * p
    if out["backing"]["refill_bytes_per_cycle"] is None:
        out["backing"]["refill_bytes_per_cycle"] = 4 * p
    for key in ("capacity_bytes", "banks"):
        if not _power_of_two(out[key]):
            raise ValueError(f"tcdm.{key} must be a power of two")
    if out["capacity_bytes"] < max(8, 4 * out["banks"]):
        raise ValueError("tcdm.capacity_bytes must hold at least two words and one word per bank")
    private = private_mapping(out)
    if type(out["dma_broadcast"]) is not bool or (out["dma_broadcast"] and not private):
        raise ValueError("tcdm.dma_broadcast must be a boolean and needs the private mapping (tcdm.mapping per_source, "
                         "per_core on the MIMD cluster)")
    if private and sources == 1:
        raise ValueError(f"tcdm.mapping {out['mapping']}: {core} at P{p} has a single request source (its one region "
                         "is the shared mapping)" + ("; the GPU's per-partition regions (organization D) need P >= 8 "
                                                     "(two or more partitions)" if core == "gpu" else ""))
    if out["mapping"] == "per_core" and core != "mimd":
        raise ValueError(f"tcdm.mapping per_core is the MIMD cluster's name of per_source (one region per core); "
                         f"{core}: use per_source")
    if private and (not _power_of_two(sources) or out["banks"] % sources):
        raise ValueError(f"tcdm.mapping {out['mapping']} needs a power-of-two number of request sources ({core} at "
                         f"P{p}: {sources}) dividing tcdm.banks")
    for key in ("base", "dma_base"):
        if type(out[key]) is not int or out[key] < 0 or out[key] >= 1 << 32:
            raise ValueError(f"tcdm.{key} must be a 32-bit byte address")
    if out["base"] % out["capacity_bytes"]:
        raise ValueError("tcdm.base must be aligned to tcdm.capacity_bytes")
    if out["dma_base"] % 256 or not (out["dma_base"] + 256 <= out["base"] or
                                     out["base"] + out["capacity_bytes"] <= out["dma_base"]):
        raise ValueError("the 256-byte aligned DMA aperture must not overlap the scratchpad")
    for key in ("dma_queue", "dma_burst_beats", "dma_fifo_beats", "dma_concurrency", "dma_outstanding_bursts"):
        _positive(out[key], f"tcdm.{key}")
    if out["dma_fifo_beats"] < 2:
        raise ValueError("tcdm.dma_fifo_beats must be at least 2")
    for key, value in out["backing"].items():
        _positive(value, f"tcdm.backing.{key}")
    beat = out["backing"]["refill_bytes_per_cycle"]
    if not _power_of_two(beat) or not 4 <= beat <= 64:
        raise ValueError("tcdm.backing.refill_bytes_per_cycle must be a power of two from 4 to 64 bytes")
    return out


def tcdm_params(cfg):
    """Top-level parameters (Mimd_cluster, Rvv_core, Gpu_partitionedCore) of a validated tcdm block (the external
    beat is MEM_LINE_BYTES; DCACHE_MAX_OUTSTANDING, the D-side's bulk reads in flight, is the DMA's budget)."""
    b = cfg["backing"]
    return {"TCDM_BASE": cfg["base"], "TCDM_BYTES": cfg["capacity_bytes"], "TCDM_BANKS": cfg["banks"],
            "DMA_BASE": cfg["dma_base"], "DMA_QUEUE": cfg["dma_queue"], "DMA_BURST": cfg["dma_burst_beats"],
            "DMA_FIFO": cfg["dma_fifo_beats"], "MEM_LINE_BYTES": b["refill_bytes_per_cycle"],
            "DCACHE_REFILL_LATENCY": b["refill_latency_cycles"], "DCACHE_REFILL_BYTES": b["refill_bytes_per_cycle"],
            "DCACHE_MAX_OUTSTANDING": cfg["dma_outstanding_bursts"],
            **({"TCDM_MAPPING": 1} if private_mapping(cfg) else {}),
            **({"TCDM_BROADCAST": 1} if cfg["dma_broadcast"] else {}),
            **({"DMA_CONC": cfg["dma_concurrency"]} if cfg["dma_concurrency"] != 1 else {})}


def tcdm_image_params(cfg, threads_per_core=1, vector_elements=None):
    """The apertures as tools/lib/kernel_images.compile_case expects them (tcdm=...); for the RVV kernels
    also vector_elements = VLEN / 32 (their column tiles are one LMUL-4 register group wide)."""
    return {**{key: cfg[key] for key in ("base", "capacity_bytes", "dma_base", "kernel_mode", "mapping",
                                         "dma_broadcast")},
            "threads_per_core": threads_per_core,
            **({"vector_elements": vector_elements} if vector_elements is not None else {})}


def validate_tcdm_measurement(case, metrics, mode, p, *, issue_slots=1, core="mimd", vector_elements=None,
                              warp_slices=None, threads=None):
    """Check exact algorithmic FMA counts and temporal overlap, not inferred saved cycles, of the gemm{n}tc and
    axpy{n}tc kernels (check_tcdm_window with n^3 or n FMAs; the RVV GEMM n^3 - n^2: its tile kernels start
    every output element with a multiply, tests/assumption1/gen_rvv_gemm_asm.py tile_header).

    The kernels of every core keep the external memory out of the window: the AXPY reads alpha before the start
    marker, and the window end (tests/assumption1/kernel_warmup.h KERNEL_WINDOW_END) keeps the done flags out of
    it, so its only external accesses are the marker stores of the threads, one word each: exactly 2 * threads - 1
    of them (the first start marker opens the window, the last end marker closes it; threads: the thread count N,
    RVV one thread). The resident window has no DMA at all (check_tcdm_window).
    """
    import re
    from tools.lib.issue_config import check_issue_slots
    check_issue_slots(issue_slots)
    match = re.fullmatch(r"(gemm|axpy)(\d+)tc(?:s|f|sf|pk6|sgb|sgc|sg|x\d{3,4})?", case)
    if not match:
        return
    n = int(match[2])
    fmas = (n ** 3 - (n ** 2 if core == "rvv" else 0)) if match[1] == "gemm" else n
    check_tcdm_window(case, metrics, mode, p, fmas, issue_slots=issue_slots,
                      core=core, vector_elements=vector_elements, warp_slices=warp_slices, threads=threads,
                      kernel_external=0)


def check_tcdm_window(case, metrics, mode, p, fmas, *, issue_slots=1, core="mimd", vector_elements=None,
                      warp_slices=None, threads=None, kernel_external=0):
    """The checks of a scratchpad kernel's measured window ([measure] of the DSIDE=3 harnesses): exactly fmas
    FP32 FMA issues, consistent FMA/DMA overlap and instruction counts, and exactly the threads' marker stores plus
    kernel_external accesses of external memory.

    Serial kernels drain the DMA before every compute phase, so their overlap must be zero.
    Double buffering may overlap; no positive overlap is required for every workload/latency.
    Resident kernels move their data before the start marker and after the end marker: the window has no DMA
    beat and no DMA busy cycle.
    A second instruction slot changes only the frontend instruction-count bound;
    the physical FP32 FMA capacity remains one operation per lane per cycle (P per cycle).
    Instruction counts: the MIMD cluster issues from P cores, one FMA per instruction; the RVV core
    from one instruction stream, up to a full register group of elements (8 * vector_elements at
    LMUL 8, vector_elements = VLEN / 32) per instruction; the GPU from P/4 partitions, one FMA per
    lane of a warp (4 * warp_slices lanes, WARP_SLICES) per instruction: lane operations are compared,
    not instructions. Marker stores: one word per marker of each thread; the first start marker opens
    the window, so it holds 2 * threads - 1 of them (RVV: one thread, the end marker).
    """
    from tools.lib.issue_config import check_issue_slots
    check_issue_slots(issue_slots)
    ops, cycles = metrics["fp32_fma_issues"], metrics["fp32_fma_cycles"]
    overlap_ops, overlap_cycles = metrics["dma_fma_issues"], metrics["dma_fma_cycles"]
    if ops != fmas:
        raise ValueError(f"{case}: expected {fmas} FP32 FMA issues, got {ops}")
    if not (0 < cycles <= ops <= p * cycles):
        raise ValueError("invalid FP32 FMA issue/cycle counts")
    if not (0 <= overlap_cycles <= min(cycles, metrics["dma_busy_cycles"]) and
            overlap_cycles <= overlap_ops <= min(ops, p * overlap_cycles) and
            cycles - overlap_cycles <= ops - overlap_ops <= p * (cycles - overlap_cycles)):
        raise ValueError("invalid DMA/FMA overlap counts")
    if not (0 <= metrics["dma_busy_cycles"] <= metrics["kernel_span_cycles"] and
            cycles + metrics["dma_busy_cycles"] - overlap_cycles <= metrics["kernel_span_cycles"]):
        raise ValueError("DMA/FMA cycle union exceeds the measured window")
    if type(kernel_external) is not int or kernel_external < 0:
        raise ValueError("kernel_external must be a non-negative integer")
    if core == "mimd":
        if type(threads) is not int or threads < p:
            raise ValueError("the MIMD marker count needs the thread count (at least P)")
        streams, ops_per_instruction, markers = p, 1, threads
    elif core == "rvv":
        if type(vector_elements) is not int or vector_elements < p:
            raise ValueError("the RVV check needs vector_elements = VLEN / 32 (at least P)")
        streams, ops_per_instruction, markers = 1, 8 * vector_elements, 1
    elif core == "gpu":
        if type(warp_slices) is not int or warp_slices < 1 or type(threads) is not int or threads < p:
            raise ValueError("the GPU check needs warp_slices (WARP_SLICES) and the thread count (at least P)")
        streams, ops_per_instruction, markers = p // 4, 4 * warp_slices, threads
    else:
        raise ValueError(f"no scratchpad measurement rule for {core}")
    if metrics["l2_core_accesses"] != 2 * markers - 1 + kernel_external:
        allowed = (f"only the {2 * markers - 1} marker stores of {markers} thread(s) are allowed" if not kernel_external
                   else f"expected the {2 * markers - 1} marker stores of {markers} thread(s) and {kernel_external} "
                        "of the kernel")
        raise ValueError(f"{case}: {metrics['l2_core_accesses']} external accesses in the window ({allowed})")
    if not (cycles <= metrics["kernel_span_cycles"] and
            ops <= ops_per_instruction * metrics["issued_instructions"] and
            metrics["issued_instructions"] <= streams * issue_slots * metrics["kernel_span_cycles"]):
        raise ValueError("invalid kernel instruction counts")
    if mode in ("serial", "single", "resident") and (overlap_ops or overlap_cycles):
        raise ValueError(f"{mode} kernel must have no DMA/FMA overlap")
    if mode == "resident" and (metrics["dma_beats"] or metrics["dma_busy_cycles"]):
        raise ValueError(f"{case}: the resident window must have no DMA activity, got {metrics['dma_beats']} DMA "
                         f"beats and {metrics['dma_busy_cycles']} DMA busy cycles")
