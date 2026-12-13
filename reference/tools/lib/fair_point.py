"""Decoupled baseline settings of the RVV, GPU and MIMD cores at (P, N), and the comparison resolver.

The fair point of a core is the configuration that every cross-core comparison uses. It is not
the RTL default: the RTL parameters keep their old defaults (off) so that archived configurations,
random differential references and ablations still reproduce. This module is the one place that
lists them, and the one place that resolves a comparison: resolve(core, p, n, organization,
deviations) gives every hardware and memory key of one run row (the fair point, the issue width of
the comparison, the research-default main memory, the organization's keys and the values derived
from them), and rows(view) turns a comparison experiment of experiment.json (an entry with an
"organization") into its run rows, one resolved single-core configuration each. A comparison
experiment states only its choices (CHOICES, check_choices); everything else comes from here, and
a different value is a named deviation (DEVIATIONS). The synthesis points (tools/lib/synth_points.py)
are resolved the same way.

Common to the three cores:
  - issue_slots=1 is the baseline; issue_slots=2 is an independent design-space axis;
  - the decoupled memory backend with either admission width (the only backend of the three
    cores since 2026-11-11);
  - memory.line_bytes = 4*P (4 B per FMA: 16 B per cycle at P4, 32 B at P8);
  - FP64 hardware: P/4 FP64 FMA units (one per GPU partition) and one FP64 DIV/SQRT unit per core
    (fp_resources, pool_scope core_shared);
  - the common instruction cache (icache block, 2026-11-12) instead of the ideal instruction memory:
    one 8 KiB cache per core shared by its fetch units (MIMD: the P cores; GPU: the P/4 partitions;
    RVV: its one fetch unit), 4 banks, same-line merge, 2 MSHRs per bank, the fixed 32-byte lines,
    2 ways and one L0 line buffer per fetch unit (no GPU per-stream buffers or fetch alignment). It
    refills from the core's main memory (the data side's latency and bandwidth) in beats of 4*P bytes
    (at most 32, the cache line). Four banks, not one, because the T threads of a MIMD
    core share its one L0 line buffer and miss it in turn: at P8 T4 one bank lost up to 31% against
    the ideal memory (TCDM GEMM64), two banks up to 11%, four banks at most 0.7%, and no core was
    slower than with one bank. At P8 T4 the shared-LSU GEMV64 loses 25% at every bank count (a phase
    effect with almost no fetch stall).

RVV (step 5 ablation switches, all kept, plus step 6a, and the request window):
  RVV_STREAM_PREFETCH=2, RF_SPLIT_WRITES=1 with rf.bank_write_ports=2, RVV_DCP_STORE=1,
  rf.rvv_stream_result_slots=16, RVV_TILE_LANDING=4, and the request window of every organization:
  memory.rvv_load_lookahead 16 and SCALAR_LOAD_QUEUE 12 (RVV_LOAD_LOOKAHEAD, RVV_SCALAR_LOAD_QUEUE
  below). None of this depends on N.

GPU (step 5 ablation switches, all kept, plus the 2026-11-09 GPU-specific choices):
  RF_COLLECT_OVERLAP=1, rf.bank_write_ports=2 (for the split FP load write channel the GPU always
  has), HEAD_INT_PRIORITY=1, LOADS_PER_SLICE=4; WARP_SLICES chosen by N:
  4 when N >= 16*P (at least four 16-thread warps per partition), otherwise 2.
  Since 2026-11-12 the PC-group leader policy is min-PC (GROUP_POLICY=1) with the forward-progress
  guard MINPC_GUARD=64: the smallest guard of the sweep 4/16/64 that costs no kernel more than 0.5%
  against 64 (4 and 16 fire in diverged loops and cost up to +53% and +125%); it bounds a spin-wait
  inside a warp. The RTL default stays round-robin (GROUP_POLICY=0) for reproduction.
  FP_MOVE_PRIORITY is not part of the fair point: the fair point has the RTL default 0. Value 1 (the
  FP-register write of a simple instruction, FMV.W.X, sign injection or min/max, goes before the FP
  backend's result on the FP result channel, and the result waits a cycle in its completion queue) was
  in the fair point until it failed the inclusion rule (removing it must slow GEMM by 2% or more at P4
  or P8): in the rerun of every thesis row, the rows with value 0 (the retired deviation
  gpu_fp_move_priority_off) were at most 1.6% slower than the fair point. Window ratios to the fair
  point: Local P4 N16 1.0011 and 1.0024 (GEMM128, GEMM64), P4 N32 1.0081, P8 N32 1.0003, P8 N64 1.0126;
  D-cache P4 N16 1.008, P4 N32 1.016, P8 N32 1.000, P8 N64 1.015. The reason it had been kept, more
  than 2% on the data cache at P4 N32 (1.029), was measured before the D-cache GEMM's k-chunk rule and
  no longer holds. Organization C (organization_keys) keeps value 1: the switch was adopted there for
  the SSR GEMM at P4 N128, whose block-start FMV.W.X otherwise yields behind the FMA results and makes
  the SSR kernel slower than its baseline (docs/ssr_frep.md, section 5.7), and its results were measured
  with it. Value 2 (FMV.W.X also before a pending replay) is not used.

MIMD: no RTL overrides (the decoupled backend is its only backend), with T=N/P in 1, 2, 4 or 8.
Its private register files
do not use the common banked operand collector. Arithmetic and data-memory
resources are unchanged when the instruction-admission width changes.

Common banked register file (rf_point; the operand-delivery study): the fair point sets the banks, their
ports, the networks, the bank mapping and the operand-collector depth of the RVV core's VRF and of the GPU's FP
register file, per core and relative to P. Each was the smallest operand path of the study at the reference GEMM
cycle count (Local GEMM128; SpMV within about 1%):
  - RVV: one bank per lane (banks = P), 2 read and 2 write ports per bank, every lane wired to its own bank
    (read and write network "local"), 3 collector slots. A beat's two GEMM sources (vs2 and the accumulator)
    always share a bank (LMUL-aligned groups, tile-interleaved banks), so a bank needs as many read ports as a
    beat has sources; the third read port is only used by three-source beats (vfmadd.vv: SpMV +0.9..1.0%).
  - GPU: one bank per lane (banks = P) with 3 read and 2 write ports, the lane-major bank numbering M1 and one
    network group per lane (network_groups = P: each lane reaches only its bank), 4 collector slots. Three read
    ports per bank serve any three-source instruction whatever its register allocation; single-read-port banks
    were smaller but need a bank-aware allocation (the compiled D-cache GEMM lost 12-22% without one).
The previous register file of both cores (8 banks of 3 read and 2 write ports behind crossbars, 4 slots: the
experiment defaults' rf) is the named deviation rf_crossbar_3r2w. Experiments without an organization keep their
own rf block.

Only the keys returned by fair_point() are fair-point choices. Workloads, data-memory capacity and
simulation limits remain the experiment's own.

The comparison (resolve):
  - issue width ISSUE_SLOTS: one slot per RVV front end and per GPU partition, two per MIMD core (the
    width each execution model needs for its FMA peak);
  - main memory MAIN_MEMORY: latency 50 cycles and 8 bytes per cycle of sustained external bandwidth,
    read and write data each, one unified main memory per core (README, "Design-space axes");
  - organization ORGANIZATIONS: a (Direct: the shared LSU without a data cache), a2 (D-cache: the data
    cache of the defaults' cache block), b
    (Local: the scratchpad with DMA of tools/lib/tcdm_config.py, double buffering), c (b with stream
    registers and FP repetition, MIMD and GPU; the GPU also with FP_MOVE_PRIORITY 1), d (b as one
    private region per request source, MIMD and GPU at P >= 8) and dbc (d with DMA broadcast). The
    thesis names the first three Direct, D-cache and Local;
  - derived, never stated: the data cache's and the scratchpad's backing latency is the main memory's
    latency, the data cache's backing moves one external beat (memory.line_bytes) per cycle, and the
    instruction cache refills from the same memory (icache_config.bind_main_memory).
"""
from __future__ import annotations

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

import copy
import json

from tools.lib.issue_config import check_issue_slots

CORES = ("rvv", "gpu", "mimd")
PHYSICAL_LANES = (4, 8, 16)

# The RVV core's request window, the same on every organization: the vector requests in flight
# (memory.rvv_load_lookahead, the top parameter VEC_LOAD_LOOKAHEAD, which also bounds the requests in flight)
# and the scalar loads in flight (core_overrides.rvv.SCALAR_LOAD_QUEUE). Sized for the organization without an
# on-chip data store at the research-default latency, where every load is a line of external memory in flight
# for the whole latency: 4 and 4 kept about 3.6 lines in flight, 16 and 12 about twelve, and larger values add
# less than one point of GEMM FMA utilization (tools/README.md).
RVV_LOAD_LOOKAHEAD = 16
RVV_SCALAR_LOAD_QUEUE = 12
# Step 5 ablation switches (2026-11-08): each one is needed (removing it slows GEMM or AXPY by 2% or
# more at P4 or P8), so the fair point sets all of them; the scalar load queue has the request window's depth.
RVV_ABLATION_SWITCHES = {"RVV_STREAM_PREFETCH": 2, "SCALAR_LOAD_QUEUE": RVV_SCALAR_LOAD_QUEUE, "RF_SPLIT_WRITES": 1,
                         "RVV_DCP_STORE": 1}
GPU_ABLATION_SWITCHES = {"RF_COLLECT_OVERLAP": 1, "WARP_SLICES": 2, "HEAD_INT_PRIORITY": 1, "LOADS_PER_SLICE": 4}
# PC-group scheduling of the GPU fair point (2026-11-12): min-PC with its forward-progress guard.
GPU_GROUP_SCHEDULING = {"GROUP_POLICY": 1, "MINPC_GUARD": 64}
# FP result channel of the GPU on organization C only (organization_keys; not part of the fair point, which keeps the
# RTL default 0): a simple FP-register write goes before the FP backend's result (GPU-RTL/README.md, FP_MOVE_PRIORITY).
GPU_ORGANIZATION_C_FP_RESULT_CHANNEL = {"FP_MOVE_PRIORITY": 1}
# Step 6a (2026-11-09): tile-granular load landing of the RVV core.
RVV_TILE_LANDING = 4
# Common instruction cache of the three cores (tools/lib/icache_config.py; measured 2026-11-12 against
# the ideal instruction memory at P8). It refills from the core's main memory, the data side's latency and
# bandwidth (tools/lib/icache_config.py); only the refill port's beat is set here (common_icache).
COMMON_ICACHE = {"enabled": True, "share": "shared", "banks": 4, "merge_same_line": True,
                 "capacity_bytes": 8192, "mshrs": 2, "l0_per_stream": False}
# Common banked register file of the fair point (rf_point): banks per lane, read and write ports per bank, the read
# and write network ("local": each ingress reaches its lane's one bank; "grouped": one group of banks per lane), its
# groups per lane (0: no groups key), the bank mapping and the operand-collector depth.
RF_POINT = {"rvv": {"banks_per_lane": 1, "read_ports": 2, "write_ports": 2, "network": "local", "groups_per_lane": 0,
                    "mapping": "M0", "collector_depth": 3},
            "gpu": {"banks_per_lane": 1, "read_ports": 3, "write_ports": 2, "network": "grouped", "groups_per_lane": 1,
                    "mapping": "M1", "collector_depth": 4}}
# The previous register file of both cores (deviation rf_crossbar_3r2w): the experiment defaults' rf (8 banks, 3 read
# ports, crossbars, M0, 4 collector slots) with the 2 write ports per bank the fair point had.
_RF_CROSSBAR_3R2W = {"rf": {"banks": None, "bank_read_ports": None, "bank_write_ports": 2, "read_network": None,
                            "write_network": None, "mapping": None, "collector_depth": None}}
# WARP_SLICES 4 needs at least four warps of 4*WARP_SLICES threads per partition:
# N / (P/4 partitions) / 16 threads >= 4, i.e. N >= 16*P.
GPU_WIDE_BEATS_MIN_N_PER_P = 16


def fp_resources(p):
    """FP64 hardware of the fair point: P/4 FP64 FMA units and one DIV/SQRT unit per core."""
    _check_p(p)
    return {"schema_version": 1, "enabled": True,
            "gpu": {"pool_scope": "core_shared", "fp32_fma_units_per_partition": 4,
                    "fp64_fma_units_per_partition": 1, "fp64_divsqrt_units_per_core": 1},
            "matched_core_totals": {"fp32_fma_units": p, "fp64_fma_units": p // 4, "fp64_divsqrt_units": 1}}


def gpu_warp_slices(p, n):
    """WARP_SLICES of the GPU fair point: 4 when N >= 16*P, otherwise 2.

    WARP_SLICES is the number of 4-thread slices that form one warp. Each instruction
    executes in WARP_SLICES beats on the four lanes; issue_slots independently sets admission width.
    Raises ValueError when N admits no legal WARP_SLICES 2 point (N must be a multiple of 2*P).
    """
    _check_p(p)
    if type(n) is not int or n < 2 * p or n % (2 * p):
        raise ValueError(f"GPU fair point needs N a multiple of 2*P (WARP_SLICES 2); got P={p}, N={n}")
    beats = 4 if n >= GPU_WIDE_BEATS_MIN_N_PER_P * p else 2
    if n % (beats * p):
        raise ValueError(f"GPU WARP_SLICES={beats} needs N a multiple of {beats * p}; got N={n}")
    return beats


def core_overrides(core, p, n):
    """Top-level RTL parameters (experiment key core_overrides.<core>) of the fair point."""
    _check_core(core)
    _check_p(p)
    if core == "rvv":
        return {**RVV_ABLATION_SWITCHES, "RVV_TILE_LANDING": RVV_TILE_LANDING}
    if core == "mimd":
        if type(n) is not int or n % p or n // p not in (1, 2, 4, 8):
            raise ValueError("MIMD fair point needs N=P*T with T in 1, 2, 4 or 8")
        return {}
    return {**GPU_ABLATION_SWITCHES, "WARP_SLICES": gpu_warp_slices(p, n), **GPU_GROUP_SCHEDULING}


def common_icache(p):
    """The icache block of the fair point at P: COMMON_ICACHE with a refill port of 4*P-byte beats, the
    data side's line, capped at the 32-byte instruction-cache line. The refills take the core's
    main-memory latency and share its bandwidth with the data side (icache_config.bind_main_memory)."""
    _check_p(p)
    return {**copy.deepcopy(COMMON_ICACHE), "backing": {"beat_bytes": min(4 * p, 32), "max_outstanding": 8}}


def rf_point(core, p):
    """The common banked register file of the RVV core or the GPU at P (rf keys; see the module docstring)."""
    _check_p(p)
    if core not in RF_POINT:
        raise ValueError(f"the common banked register file is the RVV core's and the GPU's; got {core!r}")
    point = RF_POINT[core]
    rf = {"banks": point["banks_per_lane"] * p, "bank_read_ports": point["read_ports"],
          "bank_write_ports": point["write_ports"], "read_network": point["network"],
          "write_network": point["network"]}
    if point["groups_per_lane"]:
        rf["network_groups"] = point["groups_per_lane"] * p
    if point["mapping"] != "M0":
        rf["mapping"] = point["mapping"]
    rf["collector_depth"] = point["collector_depth"]
    return rf


def fair_point(core, p, n, *, issue_slots=1):
    """Experiment keys of the fair point of one core at P physical lanes and N element contexts.

    Returns a dict to be deep-merged into an experiment (tools.lib.experiment_config.merge):
    core_overrides, rf (rf_point), memory.line_bytes (RVV: and memory.rvv_load_lookahead), fp_resources and
    icache (common_icache). For the GPU, N is the total thread count;
    for the RVV core the settings do not depend on N.
    """
    _check_core(core)
    _check_p(p)
    if type(n) is not int or n < p:
        raise ValueError(f"N must be an integer >= P; got P={p}, N={n}")
    issue_width = check_issue_slots(issue_slots)
    if core == "mimd":
        core_overrides(core, p, n)                  # validates T = N/P; the MIMD fair point has no overrides
        return {"issue_slots": issue_width, "memory": {"line_bytes": 4 * p}, "fp_resources": fp_resources(p),
                "icache": common_icache(p)}
    rf, memory = rf_point(core, p), {"line_bytes": 4 * p}
    if core == "rvv":
        rf["rvv_stream_result_slots"] = 16
        memory["rvv_load_lookahead"] = RVV_LOAD_LOOKAHEAD
    return {"issue_slots": issue_width, "core_overrides": {core: core_overrides(core, p, n)}, "rf": rf,
            "memory": memory, "fp_resources": fp_resources(p),
            "icache": common_icache(p)}


def apply(experiment, core, p, n, *, issue_slots=None):
    """Apply baseline resources while preserving an explicitly selected issue axis.

    The instruction cache's refill latency is not part of the point: it is the core's main-memory latency,
    bound when the experiment's parameters are resolved."""
    from tools.lib.experiment_config import merge
    slots = experiment.get("issue_slots", 1) if issue_slots is None else issue_slots
    return merge(copy.deepcopy(experiment), fair_point(core, p, n, issue_slots=slots))


# ----------------------------------------------------------------------------------------------------------------
# The comparison resolver.

# Data-memory organizations (.claude/AGENTS.md; the thesis names a, a2 and b Direct, D-cache and Local).
ORGANIZATIONS = ("a", "a2", "b", "c", "d", "dbc")
# Instruction admission width of the comparison (issue_slots) per RVV front end, GPU partition and MIMD core.
ISSUE_SLOTS = {"rvv": 1, "gpu": 1, "mimd": 2}
# The research-default main memory of every core and organization (memory.latency_cycles and
# memory.bandwidth_bytes_per_cycle).
MAIN_MEMORY = {"latency_cycles": 50, "bandwidth_bytes_per_cycle": 8}
# Named deviations from the comparison: name -> {core: experiment keys merged after the organization's keys (a
# None value removes a key)}. A comparison experiment lists variants in "deviations", each a list of names applied
# together (their union, in any order: deviation_keys); every name of a variant must define every core of the
# experiment, and no two may set the same key or a key inside another's.
_SCHEDULES = {"serial_schedule": "serial", "single_buffer": "single", "resident_data": "resident"}
DEVIATIONS = {
    # Ablations of the GPU fair point: one switch back to its RTL default each.
    "gpu_head_int_priority_off": {"gpu": {"core_overrides": {"gpu": {"HEAD_INT_PRIORITY": 0}}}},
    "gpu_one_load_per_slice": {"gpu": {"core_overrides": {"gpu": {"LOADS_PER_SLICE": 1}}}},
    "gpu_one_rf_write_port": {"gpu": {"rf": {"bank_write_ports": 1}}},
    # The RVV core's common VRF with one write port per bank (operand-delivery study; the fair point has two).
    "rvv_one_rf_write_port": {"rvv": {"rf": {"bank_write_ports": 1}}},
    # The RVV core's earlier request window: 4 vector requests and 4 scalar loads in flight (the fair point has
    # RVV_LOAD_LOOKAHEAD and RVV_SCALAR_LOAD_QUEUE); the memory-demand study of the request window.
    "rvv_shallow_request_window": {"rvv": {"memory": {"rvv_load_lookahead": 4},
                                           "core_overrides": {"rvv": {"SCALAR_LOAD_QUEUE": 4}}}},
    "gpu_one_warp_slice": {"gpu": {"core_overrides": {"gpu": {"WARP_SLICES": 1}}}},
    "gpu_collect_overlap_off": {"gpu": {"core_overrides": {"gpu": {"RF_COLLECT_OVERLAP": 0}}}},
    "gpu_round_robin_groups": {"gpu": {"core_overrides": {"gpu": {"GROUP_POLICY": 0, "MINPC_GUARD": None}}}},
    # The MIMD cores with one instruction slot (the memory-organization studies before the comparison widths).
    "mimd_single_issue": {"mimd": {"issue_slots": 1}},
    # The previous common banked register file (see _RF_CROSSBAR_3R2W): an ablation of the register-file point.
    "rf_crossbar_3r2w": {"rvv": _RF_CROSSBAR_3R2W,
                         "gpu": {"rf": {**_RF_CROSSBAR_3R2W["rf"], "network_groups": None}}},
    # Register-file storage as SRAM macros (rf.storage "sram"; the comparison: flip-flops). A design-space axis of the
    # area-time comparison, which takes the better storage per design point, not a fairness exception.
    "rf_sram": {core: {"rf": {"storage": "sram"}} for core in CORES},
    # The other software schedules of the scratchpad kernels (tcdm.kernel_mode; the comparison: double buffering).
    **{name: {core: {"tcdm": {"kernel_mode": mode}} for core in CORES} for name, mode in _SCHEDULES.items()},
}
# Retired deviation names and what replaced them (deviation_keys raises with the reason).
RETIRED_DEVIATIONS = {
    "rvv_deep_request_window": "the RVV fair point has that request window (RVV_LOAD_LOOKAHEAD, RVV_SCALAR_LOAD_QUEUE) "
                               "on every organization",
    "gpu_fp_move_priority_off": "the GPU fair point has FP_MOVE_PRIORITY at its RTL default 0, so the variant would be "
                                "the fair point itself (the switch left the fair point: removing it slowed no thesis "
                                "GEMM by 2% or more; organization C keeps value 1)",
}
# What a comparison experiment states (its entry in experiment.json): top-level keys, None for any value, or the
# sub-keys it may set. Every other key is the resolver's (check_choices).
CHOICES = {"organization": None, "deviations": None, "architectures": None, "physical_lanes": None,
           "task_counts": None, "workloads": None, "simulation": None, "synthesis": None,
           "memory": ("data_bytes",)}
# Keys of a comparison view that rows() resolves away (they are not keys of a run configuration).
COMPARISON_KEYS = ("organization", "deviations")


def organization_keys(core, p, organization):
    """Experiment keys of a data-memory organization on one core, without the derived backing (resolve)."""
    _check_core(core)
    _check_p(p)
    if organization not in ORGANIZATIONS:
        raise ValueError(f"organization must be one of {', '.join(ORGANIZATIONS)}; got {organization!r}")
    if organization == "a":
        return {"core_overrides": {"mimd": {"DSIDE": 1}}} if core == "mimd" else {}
    if organization == "a2":
        return {"core_overrides": {core: {"DSIDE": 2}}, "cache": {"enabled": True}}
    if core == "rvv" and organization != "b":
        raise ValueError(f"organization {organization}: the RVV core has one request source and no stream "
                         "registers; its scratchpad organization is b")
    overrides = {"DSIDE": 3}
    if (core, organization) == ("gpu", "c"):
        # The FP result channel of the SSR GEMM (GPU_ORGANIZATION_C_FP_RESULT_CHANNEL), first: the resolved rows keep
        # the key order they had when the fair point set it (a row's profile.json and experiment.json are written in
        # that order).
        overrides = {**GPU_ORGANIZATION_C_FP_RESULT_CHANNEL, **overrides}
    keys = {"core_overrides": {core: overrides}, "tcdm": {"kernel_mode": "double"}}
    if organization in ("d", "dbc"):
        keys["tcdm"]["mapping"] = "per_core" if core == "mimd" else "per_source"
        if organization == "dbc":
            keys["tcdm"]["dma_broadcast"] = True
    if organization == "c":
        overrides.update({"SSR": 1, "FREP": 1} if core == "mimd" else {"FREP": 1})
        if core == "gpu":
            keys["ssr"] = {"gpu": True}
    return keys


def _union(keys, more):
    """Deep union of the keys of two deviations whose leaves are disjoint. A None leaf is kept as a value: it is a
    removal that resolve() applies to the row's keys, not to the other deviations' keys."""
    out = copy.deepcopy(keys)
    for key, value in more.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _union(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def deviation_keys(core, deviations):
    """The keys of a list of named deviations on one core: their union, independent of the order of the names.

    No two deviations may set the same key or a key inside another's (a removal of a whole block beside a key in
    it): each leaf has one owner, so the union is the same in every order, and every removal (None) reaches the
    row's keys in resolve()."""
    if (not isinstance(deviations, (list, tuple)) or not all(isinstance(name, str) for name in deviations)
            or len(set(deviations)) != len(deviations)):
        raise ValueError(f"a deviation variant is a list of distinct names from {sorted(DEVIATIONS)}")
    keys, owners = {}, {}
    for name in deviations:
        if name in RETIRED_DEVIATIONS:
            raise ValueError(f"deviation {name} is retired: {RETIRED_DEVIATIONS[name]}")
        if name not in DEVIATIONS:
            raise ValueError(f"unknown deviation {name!r}; named deviations: {', '.join(sorted(DEVIATIONS))}")
        if core not in DEVIATIONS[name]:
            raise ValueError(f"deviation {name} is defined for {', '.join(DEVIATIONS[name])}, not {core}")
        for path in leaf_paths(DEVIATIONS[name][core]):
            for owned, owner in owners.items():
                if path == owned or path.startswith(owned + ".") or owned.startswith(path + "."):
                    raise ValueError(f"deviations {owner} and {name} both set {owned if path == owned else path}"
                                     + ("" if path == owned else f" (and {owned})"))
        for path in leaf_paths(DEVIATIONS[name][core]):
            owners[path] = name
        keys = _union(keys, DEVIATIONS[name][core])
    return keys


def resolve(core, p, n, organization, deviations=()):
    """Every hardware and memory key of one run row, to be merged on the defaults of experiment.json.

    The fair point at the comparison's issue width, the research-default main memory, the organization's keys,
    the named deviations, and the derived values: the backing latency of the data cache and of the scratchpad
    is the main memory's latency, and the data cache's backing moves one external beat (memory.line_bytes) per
    cycle. A None value of a deviation removes a key that the resolver sets (for example a fair-point
    parameter)."""
    from tools.lib.experiment_config import merge
    _check_core(core)
    keys = merge(fair_point(core, p, n, issue_slots=ISSUE_SLOTS[core]), {"memory": dict(MAIN_MEMORY)})
    keys = merge(keys, organization_keys(core, p, organization))
    keys = merge(keys, deviation_keys(core, deviations))
    memory = keys["memory"]
    if "cache" in keys:
        keys["cache"]["backing"] = {"refill_latency_cycles": memory["latency_cycles"],
                                    "refill_bytes_per_cycle": memory["line_bytes"]}
    if "tcdm" in keys:
        keys["tcdm"]["backing"] = {"refill_latency_cycles": memory["latency_cycles"]}
    return keys


def leaf_paths(value, prefix=""):
    """Dotted paths of the non-dict leaves of a nested dict."""
    if not isinstance(value, dict) or not value:
        return [prefix] if prefix else []
    return [path for key, item in value.items() for path in leaf_paths(item, f"{prefix}.{key}" if prefix else key)]


def check_choices(name, entry):
    """A comparison experiment (an entry with an organization) states only its choices (CHOICES). Every other key
    is the resolver's: a copied value would be a second definition, a different one an unnamed deviation."""
    for key, value in entry.items():
        if key == "description":
            continue
        allowed = CHOICES.get(key, ())
        if key in CHOICES and allowed is None:
            continue
        paths = [path for path in leaf_paths({key: value})
                 if key not in CHOICES or path.count(".") != 1 or path.split(".")[1] not in allowed]
        if paths:
            raise ValueError(f"experiment {name}: {', '.join(paths)} is not a choice of a comparison experiment "
                             "(tools/lib/fair_point.py CHOICES); the resolver sets every hardware and memory key of "
                             "its rows, and a different value is a named deviation (fair_point.DEVIATIONS)")


def _per_core(view, key, core):
    value = view[key]
    return value[core] if isinstance(value, dict) else value


def rows(view):
    """The run rows of a comparison view (experiment_config.experiment of an entry with an organization): one per
    core of architectures, task count of task_counts (a list, or an object keyed by the cores) and variant of
    deviations (lists of names; omitted: the comparison itself). Each row holds its resolved single-core
    configuration ("config": the view without the comparison keys, the resolver's keys and the row's core, task
    count and workloads, a list or an object keyed by the cores), which run_experiment validates and profiles."""
    from tools.lib.experiment_config import merge, restrict_attached
    organization = view.get("organization")
    if organization not in ORGANIZATIONS:
        raise ValueError(f"organization must be one of {', '.join(ORGANIZATIONS)}; got {organization!r}")
    cores, p = view.get("architectures"), view.get("physical_lanes")
    if (not isinstance(cores, list) or not cores or not all(isinstance(core, str) and core in CORES for core in cores)
            or len(set(cores)) != len(cores)):
        raise ValueError(f"a comparison experiment's architectures are distinct cores of {', '.join(CORES)}")
    for key in ("task_counts", "workloads"):
        value = view.get(key)
        if (not isinstance(value, (list, dict)) or isinstance(value, dict) and set(value) != set(cores)
                or not all(isinstance(_per_core(view, key, core), list) for core in cores)):
            raise ValueError(f"{key}: a list, or an object keyed by exactly the experiment's architectures")
        for core in cores:
            values = _per_core(view, key, core)
            # Each selected core runs: an empty list would drop it from the comparison, a repeated value would give
            # two rows of one name.
            if not values or len({json_key(value) for value in values}) != len(values):
                raise ValueError(f"{key} of {core}: a nonempty list of distinct values; got {values!r}")
    variants = view.get("deviations", [[]])
    if (not isinstance(variants, list) or not variants
            or len({json_key(variant) for variant in variants}) != len(variants)):
        raise ValueError("deviations: a nonempty list of distinct variants, each a list of deviation names")
    base = {key: value for key, value in view.items() if key not in COMPARISON_KEYS}
    out = []
    for core in cores:
        for n in _per_core(view, "task_counts", core):
            for variant in variants:
                config = merge(base, resolve(core, p, n, organization, variant))
                config.update(architectures=[core], task_counts=[n],
                              workloads=list(_per_core(view, "workloads", core)))
                out.append({"core": core, "tasks": n, "organization": organization, "deviations": list(variant),
                            "config": restrict_attached(config)})
    return out


def json_key(value):
    """Canonical JSON text of a value (comparison of variants)."""
    return json.dumps(value, sort_keys=True)


def _check_core(core):
    if core not in CORES:
        raise ValueError(f"fair point defined for {', '.join(CORES)}; got {core!r}")


def _check_p(p):
    if type(p) is not int or p not in PHYSICAL_LANES:
        raise ValueError(f"P must be one of {PHYSICAL_LANES}; got {p!r}")
