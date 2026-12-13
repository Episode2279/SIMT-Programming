"""Shared, explicit hardware profile loader (no EDA invocation)."""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

import json
import re
from dataclasses import replace
from pathlib import Path
from tools.lib.load_policy import load_policy_params

# Rvv_core parameters removed by the 11-08 pruning (fixed design or deleted paths). Verilator rejects
# them as unknown -G names, but the Yosys source rewrite would silently ignore them: fail here.
RVV_REMOVED_PARAMS = frozenset((
    "ADAPTIVE_VRF", "PHYSICAL_VEC_TILES", "COMMON_RF_ENABLE", "RF_BEAT_PIPELINE", "RF_GROUP_BURST",
    "RF_STREAM_READ", "RF_DECOUPLED_COLLECTOR", "RF_SPECIAL_BUFFERS", "RF_STREAM_OVERLAP", "RF_MEM_OVERLAP",
    "LOAD_FAST_PREFLIGHT", "RVV_DECOUPLED", "COMPACT_EXEC_PAYLOAD", "SHARE_FP_REDUCTION", "SHARE_SCALAR_FMA",
    "SHARE_SCALAR_CONVERT", "COMMON_VECTOR_ALU", "SHARE_SCALAR_ALU", "SHARE_SCALAR_HELPER", "COMPUTE_CREDITS",
    "SYNC_IMEM_READ", "SYNTH_BRAM_DMEM", "VECTOR_PIPE_WB_BYPASS", "ENABLE_FDIV_HELPER", "DECOUPLE_VEC_BACKEND",
    "LSU_PIPELINED", "INSN_FILEPATH", "DATA_FILEPATH"))
# The MIMD cluster is not one of the three designs of the shared base profile: an experiment that runs
# it adds the profile section "mimd" (top, filelist by D-side organization, top-level parameters).
MIMD_TOP = "Mimd_cluster"
MIMD_FILELISTS = frozenset(("MIMD-RTL/filelist.f", "MIMD-RTL/filelist_dside.f", "MIMD-RTL/filelist_tcdm.f"))


def load_profile(source):
    """Validated hardware profile from a JSON file or an already-loaded value."""
    profile = json.loads(json.dumps(source)) if isinstance(source, dict) else json.loads(Path(source).read_text())
    fp_package_params(profile)  # Reject unavailable backends before any EDA invocation.
    load_policy_params(profile)  # One policy selection, never three independent defaults.
    if set(profile["designs"]) != {"rvv", "simd", "gpu"}:
        raise ValueError("Profile must specify rvv, simd and gpu")
    for name, item in profile["designs"].items():
        if "core_top" in item:
            allowed = {"rvv": {"Rvv_core"}, "simd": {"Carillon_core"},
                       "gpu": {"Gpu_partitionedCore"}}
            if item["core_top"] not in allowed[name]:
                raise ValueError(f"Unsupported {name} top {item['core_top']!r}")
        if "filelist" in item:
            allowed_lists = {"rvv": {"RVV-RTL/filelist.f", "RVV-RTL/filelist_full.f"},
                             "simd": {"SIMD-RTL/filelist.f"},
                             "gpu": {"GPU-RTL/filelist_pwidth.f"}}
            if item["filelist"] not in allowed_lists[name]:
                raise ValueError(f"Unsupported {name} filelist {item['filelist']!r}")
        # The standalone Gpu_core and its GPU-RTL/filelist.f were removed 11-07: a GPU profile names
        # the partitioned top and its filelist explicitly.
        if name == "gpu" and (item.get("core_top") != "Gpu_partitionedCore" or
                              item.get("filelist") != "GPU-RTL/filelist_pwidth.f"):
            raise ValueError("GPU partitioned top and width-specific filelist must be selected together")
        for group in ("core_params", "package_params"):
            for param_name, value in item[group].items():
                if param_name.startswith("COMMON_FP_"):
                    raise ValueError("Set common arithmetic via the shared arithmetic section, not per-core parameters")
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", param_name) or type(value) is not int:
                    raise ValueError(f"Invalid integer parameter {param_name}={value!r}")
        if item["core_params"].get("EXTERNAL_MEM") != 1:
            raise ValueError("ASIC profile requires external memory")
        if name == "rvv" and (stale := sorted(RVV_REMOVED_PARAMS & set(item["core_params"]))):
            raise ValueError(f"RVV parameters removed by the 11-08 pruning (fixed design): {stale}")
    if "mimd" in profile:
        mimd_section(profile)
    return profile


def mimd_section(profile):
    """Validated "mimd" section of a profile: the cluster top, its filelist and top-level parameters."""
    item = profile.get("mimd")
    if not isinstance(item, dict) or set(item) != {"core_top", "filelist", "core_params"}:
        raise ValueError("Profile has no mimd section with core_top, filelist and core_params")
    if item["core_top"] != MIMD_TOP or item["filelist"] not in MIMD_FILELISTS:
        raise ValueError(f"Unsupported mimd top or filelist: {item['core_top']!r}, {item['filelist']!r}")
    for param_name, value in item["core_params"].items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", param_name) or type(value) is not int:
            raise ValueError(f"Invalid integer parameter {param_name}={value!r}")
    return item


def configured_design(design, profile):
    root = Path(__file__).resolve().parents[2]
    if design.name == "mimd":
        # Top-level parameters only (passed as overrides, never rewritten into the sources); the
        # cluster has no load-policy parameter. The arithmetic selection is the shared package's.
        item = mimd_section(profile)
        return replace(design, core_top=item["core_top"], filelist=root / item["filelist"],
                       core_params=dict(item["core_params"]), package_params=fp_package_params(profile))
    item = profile["designs"][design.name]
    # Replace, do not merge with mutable legacy synthesis defaults.
    return replace(design, core_top=item.get("core_top", design.core_top),
                   filelist=root / item["filelist"] if "filelist" in item else design.filelist,
                   core_params={**item["core_params"], **load_policy_params(profile)},
                   package_params={**item["package_params"], **fp_package_params(profile)})


def fp_package_params(profile):
    arithmetic = profile.get("arithmetic", {})
    if set(arithmetic) - {"backend", "fma_semantics"}:
        raise ValueError("Unknown arithmetic profile field")
    if arithmetic.get("backend", "PORTABLE_RTL") != "PORTABLE_RTL":
        raise ValueError("DESIGNWARE backend is not implemented/validated; no portable fallback")
    semantics = arithmetic.get("fma_semantics", "COMMON_RM_FLAGS")
    modes = {"NATIVE_COMPAT": 0, "ALIGNED_RNE_NOFLAGS": 1, "COMMON_RM_FLAGS": 2}
    if semantics not in modes:
        raise ValueError(f"Unknown FMA semantics: {semantics}")
    # COMMON_FP_STRICT_IEEE is not a profile field: every staged build uses the repository's
    # IEEE binary32 FMA (2026-11-09); the RTL keeps the portable FMA for semantics 0 and 1.
    return {"COMMON_FP_BACKEND": 0, "COMMON_FP_SEMANTICS": modes[semantics], "COMMON_FP_STRICT_IEEE": 1}
