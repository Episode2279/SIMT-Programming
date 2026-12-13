#!/usr/bin/env python3
"""Root configuration workflow: Verilator simulation or Yosys/ABC/OpenSTA.

No commercial tool, container, or license interaction. Profiles share functional
parameters; measurement instrumentation alone is disabled for synthesis.
"""
from __future__ import annotations

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))


import argparse
import csv
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace
from datetime import datetime, timezone

from tools.lib.asic_profile import load_profile
from tools.lib.base_profile import fetch_words
from tools.lib import bench_log
from tools.lib.dcache_config import cache_config, dcache_params
from tools.lib.icache_config import (bind_main_memory, icache_config, icache_params, rvv_icache_params,
                                    gpu_icache_params)
from tools.lib.kernel_images import (BATCH1_CASES, DESYNC_CASES, DESYNC_CORES, LARGE_CASES, LARGE_LLVM_CASES, MAIN_MEMORY_PROBE,
                                     WARMUP_ALIGN, WARMUP_MODES, WarmupDoesNotFit, CACHE_BLOCKED_CASES,
                                     CACHE_BLOCKED_CORES, CACHE_PACKED_CASES, CACHE_SG_CASES, KERNEL_WARM_STACK_BYTES)
from tools.lib.tcdm_config import (private_mapping, tcdm_config, tcdm_params, tcdm_image_params,
                                   validate_tcdm_measurement)
from tools.lib import irregular_kernels
from tools.lib.interconnect_config import RF_KEYS as RF_NETWORK_KEYS, rf_network_config, rf_network_params
from tools.lib import experiment_config
from tools.lib import fair_point
from tools.lib import model_identity
from tools.lib.load_policy import with_load_policy
from tools.lib.memory_config import (memory_capacities, memory_map, fetch_address_bits, runtime_layout,
                                     capacity_parameters)
from tools.lib.issue_config import issue_slots, issue_parameters, issue_record, banked_rf_clients, validate_mimd_events
from tools.lib.slots_config import completion_slots, slot_parameters, slots_record
from tools.lib.bandwidth_config import bandwidth_limit, bandwidth_parameters, window_record
from tools.lib.build_layout import new_run_directory, publish_success
from tools.lib.fp_resources import (
    resolve_fp_resources, assert_fp_resources_executable,
    rf_fma_supply_limit, rvv_fp64_lmul, rvv_fp64_lmul_or_none, gpu_divsqrt_shared,
)
from workloads.registry import load_manifest
from workloads.compiler.fp64_build import CASES as FP64_KERNEL_CASES
from workloads.compiler.hpc_build import CASES as HPC_CASES
FP64_CASES = (*FP64_KERNEL_CASES, *HPC_CASES)

ROOT = Path(__file__).resolve().parents[2]
# *_llvm: compiler version of the three FP32 kernels (tools/lib/kernel_images.compile_llvm).
# Large cases: the same kernels above the 64 KB data cache; they need memory.data_bytes > 64 KiB.
# axpy4096/axpy16384 (t/a): the 11-07 unlimited-bandwidth AXPY; 16384 needs memory.data_bytes = 512 KiB.
# Batch-1 kernels (kernel_images.BATCH1_CASES, tests/assumption1/batch1_kernels.c): the large ones and
# layernorm32x256 need memory.data_bytes = 512 KiB (layernorm256x256: 1 MiB), kmeans1024 with 64 GPU threads
# 512 KiB; compile_batch1 rejects an image whose data reach the thread stacks.
# Desynchronized SPMD kernels (kernel_images.DESYNC_CASES, tests/assumption1/desync_kernels.c): blocked
# imbalanced AXPY and gather, irregular CSR SpMV, pointer chasing; SPMD cores only (no RVV version); the
# large ones (dsaxpy16384, dsgather16384, dsspmv4096, dschase16384) need memory.data_bytes = 512 KiB.
LLVM_CASES = {"gemm32_llvm", "reduce1024_llvm", "softmax1024_llvm", "gather1024_llvm", *LARGE_LLVM_CASES}
# The double-buffered scratchpad kernels of the MIMD cluster, the RVV core and the GPU core
# (core_overrides.<core>.DSIDE=3; RVV: gemm{n}tc and axpy{n}tc, tests/assumption1/tcdm_kernels_rvv.c; GPU:
# gemm{n}tc, axpy{n}tc of tests/assumption1/tcdm_kernels.c and gemm{n}tcpk6, the same GEMM with the pk6 C
# loop of the GPU fair point in place of the pipelined assembly loop).
TCDM_CASES = {"gemm32tc", "gemm64tc", "gemm128tc", "axpy1024tc", "axpy4096tc", "axpy16384tc",
              # Organization C (SSR / FREP / both; MIMD: needs core_overrides.mimd SSR = 1 and FREP = 1;
              # GPU: s needs ssr.gpu, sf also core_overrides.gpu.FREP = 1, f is MIMD only; every
              # tcdm.mapping, with or without dma_broadcast).
              *[f"gemm{n}tc{v}" for n in (32, 64, 128) for v in ("s", "f", "sf")],
              *[f"axpy{n}tc{v}" for n in (1024, 4096, 16384) for v in ("s", "sf")],
              *[f"gemm{n}tcpk6" for n in (32, 64, 128)],
              *[f"gemm{n}tcx{l}{u}{t}" for n in (32, 64, 128) for l in "012" for u in "124" for t in "01"],
              *[f"gemm{n}tcx{l}{u}{t}2" for n in (32, 64, 128) for l in "12" for u in "124" for t in "01"],
              *[f"gemm{n}tcsg" for n in (32, 64, 128)],
              # gemm{n}tcsg with the bank-aware register map (gen_gpu_gemm_asm REGMAPS "bank4").
              *[f"gemm{n}tcsgb" for n in (32, 64, 128)],
              # The balanced bank-aware map (REGMAPS "bank4b").
              *[f"gemm{n}tcsgc" for n in (32, 64, 128)]}
# The SSR kernels of the GPU (the ssr block; tests/assumption1/scaling.c GEMM_SSR, AXPY_SSR): the data and
# oracles of gemm{n}pk6 and axpy{n}.
SSR_CASES = {"gemm64ssr", "gemm128ssr", "axpy1024ssr", "axpy4096ssr", "axpy16384ssr"}
# SSR + FREP (ssr.gpu and core_overrides.gpu.FREP=1): the SSR kernels with frep.o in place of the inner loop.
SSR_FREP_CASES = {f"{c}frep" for c in SSR_CASES}
# FREP-only kernels of the GPU (core_overrides.gpu.FREP=1, docs/ssr_frep.md section 5): the data and oracles of
# gemm{n}pk6 and axpy{n}t, with explicit loads into staggered register sets and frep.o.
FREP_CASES = {"gemm32frep", "gemm64frep", "gemm128frep", "axpy1024frep", "axpy4096frep", "axpy16384frep"}
# The irregular kernels (tools/lib/irregular_kernels.py): gather{n}tc and spmv{n}tc on the scratchpad (MIMD, RVV, GPU;
# with the *tc rules of TCDM_CASES; RVV also spmv{n}tcre), and on the organizations without one
# gather{1024,4096,16384} (scaling.c), dsspmv{n} (SPMD cores) and spmv{n}, spmv{n}re (RVV); the large ones need
# memory.data_bytes = 512 KiB, their two-pass images 1 MiB.
TCDM_CASES |= set(irregular_kernels.TC_CASES)
# gemm{n}pk7 (RVV): the pk5 block kernels with the A values loaded two k steps ahead (scaling.c GEMM_PEAK 7), for the
# organization without an on-chip data store at a long memory latency.
RVV_AHEAD_CASES = ("gemm32pk7", "gemm64pk7", "gemm128pk7")
CASES = ({"gemm32", "gemm32b2", "gemm32b4", "reduce1024", "reduce8192", "softmax1024", "gather1024", "axpy1024",
          "gemm32pk1", "gemm32pk2", "gemm32pk3", "gemm32pk4", "gemm32pk5", "gemm64pk1", "gemm64pk2", "gemm64pk3", "gemm64pk4", "gemm64pk5", "gemm128pk4", "gemm128pk5", *RVV_AHEAD_CASES, "gemm32pk6", "gemm64pk1", "gemm64pk6", "gemm128pk1", "gemm128pk6", "axpy1024t", "axpy1024a", "axpy4096", "axpy4096t", "axpy4096a", "axpy16384", "axpy16384t", "axpy16384a", "axpy1024b1", "axpy1024b2", "axpy1024b4", "axpy16384b1", "axpy16384b2", "axpy16384b4", "probe32r1", "probe32r4", "probe32r8", "probe64r8", *LARGE_CASES, *TCDM_CASES, *SSR_CASES, *SSR_FREP_CASES} |
         LLVM_CASES | set(FP64_CASES) | set(BATCH1_CASES) | set(DESYNC_CASES) | FREP_CASES |
         set(CACHE_BLOCKED_CASES) | set(CACHE_PACKED_CASES) | set(CACHE_SG_CASES) | set(irregular_kernels.CACHE_CASES) |
         {MAIN_MEMORY_PROBE})
# The cache-side controls of the scratchpad kernels (validate_cache_blocked): the cache-blocked kernels and the packed
# GEMM controls with the GPU's in-place pk6 control (kernel_images.CACHE_BLOCKED_CASES, CACHE_PACKED_CASES), and the GPU's
# in-place control with the SIMT loop (CACHE_SG_CASES).
CACHE_CONTROL_CASES = (*CACHE_BLOCKED_CASES, *CACHE_PACKED_CASES, *CACHE_SG_CASES)
KEY = {"rvv": "rvv", "gpu": "gpu", "carillon": "simd"}
# Top modules whose parameter lists bound core_overrides.
TOP_RTL = {"rvv": "RVV-RTL/RvvScalarCore.sv", "gpu": "GPU-RTL/GpuPartitionedCore.sv",
           "carillon": "SIMD-RTL/CarillonCore.sv", "mimd": "MIMD-RTL/MimdCluster.sv"}
# MIMD cluster (P independent five-stage cores with T hardware threads each, so N = P*T, T = N/P a
# power of two): its fixed parameters are derived from P and N here and kept in the profile's own
# "mimd" section, so the rvv/simd/gpu base profile is unchanged. It runs the FP32 kernel images
# (compile_case / compile_softmax, TEST_THREADS = N) and the FP64 kernels of the common runtime
# (workloads/compiler/fp64_build.py) through its own harness (HPC and compiler workloads are not
# connected yet); the optional top-level "icache" block replaces its ideal
# instruction memory by the shared instruction cache (tools/lib/icache_config.py). THREADS and the
# ICACHE_* parameters appear only when T > 1 or the cache is enabled, so N = P runs keep their design
# and models.
# D-side (Mimd_cluster DSIDE, set with core_overrides.mimd.DSIDE): 0 (default) one ideal 32-bit
# port per core; 1 the shared common LSU of the other cores, with the same memory.* settings and
# optional cache block (the parameters of MIMD_LSU_OWNED below are then owned by those sections);
# 2 the D-side port layer (rtl-common/dside) on the data cache: cache.data.ports ports of
# 4P/ports bytes (the same-budget rule), the cache block required (mimd alone in the experiment).
# 3 the scratchpad organization (rtl-common/tcdm): a cluster-shared word-interleaved TCDM, a cluster DMA
# engine and the external-memory model (the cache's backing parameters), configured by the optional
# top-level "tcdm" block (tools/lib/tcdm_config.py; mimd alone in the experiment, no cache block); the
# *tc kernels (gemm{n}tc, axpy{n}tc: tests/assumption1/tcdm_kernels.c, double-buffered tiles) run on it.
# Their control on the cache organization (DSIDE 1 or 2 with the cache block; the RVV and GPU cores with their data
# cache) are the cache-blocked kernels gemm{n}cb, axpy{n}cb (kernel_images.CACHE_BLOCKED_CASES; validate_cache_blocked)
# and the packed GEMM controls gemm{n}cbk with the GPU's in-place pk6 control gemm{n}cbpk6 (CACHE_PACKED_CASES).
# Every DSIDE works at every T (the T threads of a core share its lane) and with the icache block.
# simulation.warm_dcache (the RVV, GPU and MIMD cores with their data cache) builds the images that load their data set
# into the data cache before every start marker (kernel_images.warm_set_lines, tests/assumption1/kernel_warmup.h): the
# measured window starts with the real data set resident in L1. The cache-side controls (gemm{n}cb, gemm{n}cbpk6,
# axpy{n}cb) accept it where their data set and warmed stack fit the data cache, and then their window must have no
# miss and no fill (validate_cache_blocked, check_resident_cache_window).
# simulation.warmup: the measurement convention of the kernel windows (tools/lib/kernel_images.py WARMUP_MODES).
# "dummy" (the default): the image runs the kernel twice from one call site, first on a separate dummy data set
# between scratch markers, then on the real data set between the measurement markers, so the measured window
# starts with the kernel's code in the instruction cache and with no word of the real data touched. "none": the
# one-pass image, whose window starts with a cold instruction cache (the convention of every result before
# 2026-11-16). The two-pass image exists for the kernel sources listed in warmup_convention() on WARMUP_CORES;
# every other program is one-pass under either setting. Each result records the convention of its built image
# ("warmup", read from the image: image_conventions) next to the one requested for it ("warmup_requested"); they
# differ only when the dummy data set does not fit (WarmupDoesNotFit), and a comparison experiment measures every
# result under one convention.
WARMUP_DEFAULT = "dummy"
WARMUP_CORES = ("rvv", "gpu", "mimd")
MIMD_HARNESS = ROOT / "tests/rtl/mimd/mimd_cluster_sim.cpp"
# Default synthesis.macro_mode of the synth action.
SYNTH_MACRO_MODE = "sram"
MIMD_FILELIST = "MIMD-RTL/filelist.f"
MIMD_DSIDE_FILELIST = "MIMD-RTL/filelist_dside.f"
MIMD_TCDM_FILELIST = "MIMD-RTL/filelist_tcdm.f"
MIMD_FIXED = {"LOAD_TAGS": 8, "WB_DEPTH": 4}
# Hardware threads per core (powers of two) and the SPMD runtime's thread limit (32 stacks of 512 B).
MIMD_THREADS = (1, 2, 4, 8)
MIMD_MAX_HARTS = 32
MIMD_DSIDE_LSU = 1
MIMD_DSIDE_PORTS = 2
MIMD_DSIDE_TCDM = 3
MIMD_LSU_OWNED = ("MEM_LINE_BYTES", "MEM_QUEUE_DEPTH", "GLOBAL_MEM_LATENCY", "DATA_ADDR", "DATA_MEM_DEPTH",
                  "MEASURE_ENABLE")
# The RVV core on the scratchpad organization (core_overrides.rvv.DSIDE=3, Common_globalLsu DSIDE = 3): one
# source of P lanes on the TCDM fabric, configured by the top-level "tcdm" block like the MIMD cluster's
# (rvv alone in the experiment, no cache block, memory.line_bytes = the external beat 4P); the *tc kernels
# without a suffix run on it.
RVV_DSIDE_TCDM = 3
# The GPU core on the scratchpad organization (core_overrides.gpu.DSIDE=3, Gpu_partitionedCore DSIDE = 3): its
# P/4 partitions are the sources of the wide front end on the TCDM fabric (organization B: the shared mapping;
# organization D at P >= 8: tcdm.mapping per_source, one private region per partition, with or without
# tcdm.dma_broadcast), configured by the top-level "tcdm" block (gpu alone, no cache block, no SSR,
# memory.line_bytes = the external beat 4P); the *tc kernels without a suffix and gemm{n}tcpk6 run on it.
GPU_DSIDE_TCDM = 3
# KEY maps the three cores of the shared base profile (rvv/simd/gpu designs); mimd is separate.
ARCHITECTURES = (*KEY, "mimd")
# The cores of the current comparison and the archived ones. defaults.architectures of experiment.json must be
# exactly CURRENT_CORES and the README states the same set (tests/assumption1/test_default_comparison.py); an
# archived core runs only in a named experiment that lists it explicitly. Every current core has the two-pass
# image (WARMUP_CORES), so the default experiment has one measurement convention.
CURRENT_CORES = ("rvv", "gpu", "mimd")
ARCHIVED_CORES = ("carillon",)
# GPU instruction-buffer front end (frontend.gpu_ibuffer, required for the GPU); other keys override these.
GPU_IBUFFER_DEFAULTS = {"gpu_ibuffer_depth": 8, "gpu_fetch_width": 4}
# Front-end switches fixed true since the 11-07 GPU pruning; still accepted (true only) in archived configs.
GPU_FIXED_FRONTEND = ("gpu_predict", "gpu_bypass")
# Optional GPU front-end switches (11-09; off when omitted): gpu_fetch_align, fetch windows aligned to
# 4*gpu_fetch_width bytes (Gpu_warpIBuffer FETCH_ALIGN).
GPU_FRONTEND_OPTIONS = ("gpu_fetch_align",)
# RVV switches fixed since the 11-08 pruning: the
# banked common VRF with the decoupled collector and role-sized special buffers, compact execute payloads,
# stream/memory overlap, decoupled access/execute, single-pass load preflight and the pipelined LSU. An
# omitted key used to select the removed path, so each must be given with its fixed value.
RVV_FIXED_KEYS = {("rf", "mode"): "banked", ("rf", "collector_mode"): "decoupled",
                  ("rf", "rvv_compact_exec"): True, ("rf", "rvv_special_buffers"): True,
                  ("rf", "rvv_stream_overlap"): True, ("rf", "rvv_mem_overlap"): True,
                  ("rf", "rvv_decoupled"): True, ("memory", "lsu_pipelined"): True,
                  ("memory", "rvv_load_fast_preflight"): True}


def exact_keys(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"{name}: expected exactly these keys: {keys}")


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


# Parameters of the retired legacy backends (2026-11-11): every core that had the parameter now always
# has the decoupled backend. The GPU behaves as BACKEND_DECOUPLE=1, RF_MEM_DUAL=0, RF_SPLIT_WRITES=1.
RETIRED_PARAMETERS = {
    "gpu": ({"BACKEND_DECOUPLE", "RF_MEM_DUAL", "RF_SPLIT_WRITES"},
            "the GPU always has the memory admission unit and the split FP load write channel "
            "(the legacy backend reproduces from commit ce79c6c)"),
    "rvv": ({"BACKEND_DECOUPLE"},
            "the RVV core always has the decoupled backend (the legacy backend reproduces from commit 445f6cb)"),
    "mimd": ({"BACKEND_DECOUPLE"},
             "the MIMD core always has the decoupled memory backend (the legacy backend reproduces from "
             "commit 445f6cb)"),
}


def top_parameters(core):
    """Parameter names of a core's top-module header."""
    text = (ROOT / TOP_RTL[core]).read_text()
    header = re.search(r"^module\s+\w+\s*#\((.*?)^\)\s*\(", text, re.S | re.M)
    if not header:
        raise ValueError(f"No parameter header in {TOP_RTL[core]}")
    return set(re.findall(r"\bparameter\b[^=;,]*?\b([A-Za-z_]\w*)\s*=", header[1]))


def core_overrides(c):
    """Optional per-core top-level RTL parameters on top of the base profile (design-space points).

    Experiment sections (memory, rf, frontend, cache, ...) still own the parameters they set;
    profile_for rejects an override that a section changes."""
    overrides = c.get("core_overrides", {})
    if not isinstance(overrides, dict) or not set(overrides) <= set(c["architectures"]):
        raise ValueError("core_overrides: an object keyed by configured architectures")
    for core, params in overrides.items():
        if not isinstance(params, dict) or not params:
            raise ValueError(f"core_overrides.{core} must be a nonempty object")
        if "ISSUE_SLOTS" in params:
            raise ValueError(f"core_overrides.{core}.ISSUE_SLOTS is owned by issue_slots; set issue_slots instead")
        if "DCACHE_LSU_SLOTS" in params:
            raise ValueError(f"core_overrides.{core}.DCACHE_LSU_SLOTS is owned by memory.completion_slots; "
                             "set memory.completion_slots instead")
        if "EXT_BW_BYTES" in params:
            raise ValueError(f"core_overrides.{core}.EXT_BW_BYTES is owned by memory.bandwidth_bytes_per_cycle; "
                             "set memory.bandwidth_bytes_per_cycle instead")
        names, reason = RETIRED_PARAMETERS.get(core, (set(), ""))
        retired = sorted(set(params) & names)
        if retired:
            raise ValueError(f"core_overrides.{core}.{', '.join(retired)}: retired; {reason}")
        if core == "rvv" and "HW_ELEMENTS" in params:
            raise ValueError("core_overrides.rvv.HW_ELEMENTS is owned by rvv_hardware_n; "
                             "set rvv_hardware_n instead")
        if core == "rvv" and "INT_DIV_UNITS" in params:
            raise ValueError("core_overrides.rvv.INT_DIV_UNITS is owned by rvv_int_div_units; "
                             "set rvv_int_div_units instead")
        unknown = sorted(set(params) - top_parameters(core))
        if unknown:
            raise ValueError(f"core_overrides.{core}: not parameters of {TOP_RTL[core]}: {unknown}")
        for name, value in params.items():
            if type(value) is not int or value < 0:
                raise ValueError(f"core_overrides.{core}.{name} must be a nonnegative integer")
    return overrides


def ssr_enabled(c):
    """The ssr block selects SSR hardware on the GPU (omitted: off, the core is unchanged)."""
    return bool(c.get("ssr", {}).get("gpu", False))


def memory_line_bytes(c):
    """Explicit shared transaction width; omitted keys retain old scaled profiles."""
    return c["memory"].get("line_bytes", 4 * c["physical_lanes"])


def collector_config(c):
    """Resolve collection independently of RF banking and execution beat depth.

    rf.collector_depth is the one operand-collector depth of every core with the common banked RF (RVV,
    GPU, Carillon: RF_COLLECTOR_SLOTS). Omitted mode preserves archived configurations.
    """
    rf = c["rf"]
    mode = rf.get("collector_mode", "legacy")
    if mode not in ("legacy", "decoupled"):
        raise ValueError("rf.collector_mode must be legacy or decoupled")
    depth = rf.get("collector_depth")
    if type(depth) is not int or not 1 <= depth <= 8:
        raise ValueError("rf.collector_depth must be an integer in [1,8]")
    if mode == "decoupled" and rf.get("mode") != "banked":
        raise ValueError("rf.collector_mode=decoupled requires rf.mode=banked")
    return mode, depth


def rvv_stream_result_slots(c):
    """Write-result reservations are not operand collector storage credits."""
    slots = c["rf"].get("rvv_stream_result_slots", 8)
    if type(slots) is not int or not 1 <= slots <= 16:
        raise ValueError("rf.rvv_stream_result_slots must be an integer in [1,16]")
    return slots


# Register-file storage of a row (rf.storage; omitted: "ff").
RF_STORAGES = ("ff", "sram")


def rf_storage(c):
    """The register-file storage of configuration c, rf.storage: "ff" (flip-flops; also every configuration without
    the key) or "sram". With "sram" every register-file array (the leaf CommonRfSram: the common banked RF of RVV and
    GPU, the GPU integer and the MIMD register files) is an SRAM macro in synthesis (macro mode "sram-rf"), and the
    GPU and MIMD tops get RF_SRAM = 1, which builds their integer (GPU) and all (MIMD) register files from
    synchronous-read CommonRfSram arrays. The RVV and GPU common banked RF reads synchronously in both cases. The RVV
    scalar register files stay flip-flops."""
    value = c["rf"].get("storage", "ff")
    if value not in RF_STORAGES:
        raise ValueError(f"rf.storage must be one of {', '.join(RF_STORAGES)}; got {value!r}")
    return value


# The cores with the common banked register file (rf block; the MIMD cores have private register files).
COMMON_RF_CORES = ("rvv", "gpu", "carillon")


def rf_topology(c):
    """The common banked register file's fabric as the RTL gets it: the read and write networks, their groups and the
    bank mapping (rf_network_config). None when no selected core has the common banked register file (the MIMD cores'
    register files are private). The storage of every core's register files is rf_storage."""
    if not set(c["architectures"]) & set(COMMON_RF_CORES):
        return None
    return rf_network_config(c)


def rvv_hardware_n(c):
    """Hardware element contexts N of the RVV core: VLEN = 32*N bits (Rvv_core HW_ELEMENTS).

    Not the task count. A task count is the software vector length that one step of a kernel processes;
    the RVV kernels realise it with LMUL = task_count / rvv_hardware_n. The default N = P is the original
    design, VLEN = DLEN = 32*P bits, where LMUL = task_count / P (so "N32" at P8 meant LMUL 4 on 256-bit
    registers). A larger N keeps the datapath, ports and DLEN = 32*P and makes each vector register
    N/P tiles deep (the chime); the VRF holds 32*N words.
    """
    p = c["physical_lanes"]
    n = c.get("rvv_hardware_n", p)
    if type(n) is not int or n < p or n % p or (n // p) & (n // p - 1) or n // p > 16:
        raise ValueError("rvv_hardware_n must be physical_lanes times 1, 2, 4, 8 or 16 (VLEN = 32*N bits)")
    return n


def rvv_int_div_units(c):
    """Sequential integer dividers of the RVV core behind vdiv/vdivu/vrem/vremu (Rvv_core INT_DIV_UNITS).

    The elements of a divide beat are served this many at a time, so the count trades divider area for
    divide throughput and nothing else. Omitted: one unit per four lanes, at least one (the RTL default,
    the rule of the FP64 DIV/SQRT units). An explicit count is 1 to physical_lanes.
    """
    p = c["physical_lanes"]
    units = c.get("rvv_int_div_units", max(1, p // 4))
    if type(units) is not int or not 1 <= units <= p:
        raise ValueError(f"rvv_int_div_units must be an integer in [1, physical_lanes={p}]")
    return units


def rvv_e64_lmul_or_none(task_count, hw_n, max_lmul=8):
    """Minimum integer LMUL of an e64 VL of task_count on VLEN = 32*hw_n bits, or None above max_lmul."""
    lmul = 1
    while task_count * 64 > 32 * hw_n * lmul:
        lmul *= 2
    return lmul if lmul <= max_lmul else None


def rvv_software_lmul(c, task_count):
    """LMUL of the RVV FP32 kernels for one task count: task_count / rvv_hardware_n (1, 2, 4 or 8)."""
    hw = rvv_hardware_n(c)
    if task_count % hw or task_count // hw not in (1, 2, 4, 8):
        raise ValueError(f"task count {task_count} needs LMUL task_count/rvv_hardware_n in 1, 2, 4, 8 "
                         f"(rvv_hardware_n={hw})")
    return task_count // hw


def comparison(c):
    """Whether a view is a comparison experiment's (it names an organization): its run rows are resolved by
    tools/lib/fair_point.py, each with a configuration of its own."""
    return isinstance(c, dict) and "organization" in c


def run_rows(c):
    """The run rows of a view before profiling, each with the configuration it runs: the resolved and validated
    rows of a comparison experiment (fair_point.rows), or every architecture and task count of an archived
    experiment with the experiment's own configuration (MIMD: N = P*T only)."""
    if comparison(c):
        rows = []
        for row in fair_point.rows(c):
            try:
                rows.append({**row, "config": validate(row["config"])})
            except ValueError as error:
                raise ValueError(f"row {row_name({**row, 'physical_lanes': c['physical_lanes']})}: {error}") from error
        return rows
    return [{"core": core, "tasks": n, "config": c} for core in c["architectures"] for n in c["task_counts"]
            if core != "mimd" or mimd_threads(c, n)]


def row_name(row):
    """The identity of a plan row: core, P and N, and the named deviations of a comparison row. It names the row's run
    directory, is recorded as "row" in each of its results, and is the variant of its run-log rows and its synthesis
    manifest entry."""
    return f"{row['core']}-p{row['physical_lanes']}-n{row['tasks']}" + "".join(
        f"+{name}" for name in row.get("deviations", []))


# The identity of a result within a run: its plan row (row_name) and its case. cycles.csv starts with these columns.
RESULT_IDENTITY = ("row", "case")
CYCLES_COLUMNS = (*RESULT_IDENTITY, "core", "physical_lanes", "tasks", "cycles", "kernel_span_cycles", "status",
                  "warmup", "warmup_requested")


def expected_results(rows, action):
    """The result identities a run of these plan rows must publish: (row, case) of every workload of every
    simulation row; the row of every (deduplicated) synthesis row."""
    if action == "sim":
        return [(row_name(row), case) for row in rows for case in row["config"]["workloads"]]
    return [row_name(row) for row in rows]


def check_results_complete(rows, results, action):
    """A run is PASS only with exactly the planned results: none missing, none extra, none twice."""
    expected = expected_results(rows, action)
    got = [(r["row"], r["case"]) if action == "sim" else r["row"] for r in results]
    if len(set(expected)) != len(expected):
        raise ValueError(f"the plan names a result twice: {sorted(x for x in set(expected) if expected.count(x) > 1)}")
    if sorted(got) != sorted(expected):
        raise ValueError(f"{action} results differ from the plan: missing {sorted(set(expected) - set(got))}, "
                         f"unplanned {sorted(set(got) - set(expected))}, repeated "
                         f"{sorted(x for x in set(got) if got.count(x) > 1)}")


def write_cycles(path, results):
    """cycles.csv of a simulation run: one line per result, identified by RESULT_IDENTITY."""
    keys = [tuple(result[key] for key in RESULT_IDENTITY) for result in results]
    if len(set(keys)) != len(keys):
        raise ValueError(f"results with the same {', '.join(RESULT_IDENTITY)}: "
                         f"{sorted({key for key in keys if keys.count(key) > 1})}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CYCLES_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def one_convention(conventions):
    """A comparison experiment measures every result under one convention (WARMUP_MODES): conventions maps a row and
    case (the requested convention of a planned image, or the realized one of a result) to its convention;
    ValueError when they differ."""
    if len(set(conventions.values())) > 1:
        groups = {mode: sorted(key for key, value in conventions.items() if value == mode)
                  for mode in sorted(set(conventions.values()))}
        raise ValueError("a comparison experiment measures under one convention (simulation.warmup); got "
                         + "; ".join(f"{mode}: {', '.join(keys)}" for mode, keys in groups.items()))


def validate(c):
    """A validated view: an archived experiment's configuration, or a comparison experiment whose every row
    configuration validates (run_rows)."""
    if comparison(c):
        one_convention({f"{row_name({**row, 'physical_lanes': c['physical_lanes']})} {case}":
                        warmup_convention(row["config"], row["core"], case)
                        for row in run_rows(c) for case in row["config"]["workloads"]})
        return c
    if isinstance(c, dict) and "software_stack" in c:
        raise ValueError("software_stack is retired from experiment views: the compiler of the LLVM variants "
                         "is tools.clang")
    config_keys = "schema_version architectures physical_lanes task_counts load_policy memory rf workloads timing tools simulation synthesis"
    if isinstance(c, dict) and "issue_slots" in c:
        config_keys += " issue_slots"
    if isinstance(c, dict) and "rvv_hardware_n" in c:
        config_keys += " rvv_hardware_n"
    if isinstance(c, dict) and "rvv_int_div_units" in c:
        config_keys += " rvv_int_div_units"
    if isinstance(c, dict) and "fp_resources" in c:
        config_keys += " fp_resources"
    if isinstance(c, dict) and "runtime" in c:
        config_keys += " runtime"
    if isinstance(c, dict) and "frontend" in c:
        config_keys += " frontend"
    if isinstance(c, dict) and "cache" in c:
        config_keys += " cache"
    if isinstance(c, dict) and "icache" in c:
        config_keys += " icache"
    if isinstance(c, dict) and "core_overrides" in c:
        config_keys += " core_overrides"
    if isinstance(c, dict) and "icache" in c:
        config_keys += " icache"
    if isinstance(c, dict) and "tcdm" in c:
        config_keys += " tcdm"
    if isinstance(c, dict) and "ssr" in c:
        config_keys += " ssr"
    # Attached by experiment_config.experiment for the selected workloads (a frozen copy carries them).
    for key in experiment_config.ATTACHED:
        if isinstance(c, dict) and key in c:
            config_keys += " " + key
    exact_keys(c, config_keys, "config")
    if "frontend" in c:
        frontend = c["frontend"]
        if not isinstance(frontend, dict) or not set(frontend) <= {"gpu_ibuffer", *GPU_IBUFFER_DEFAULTS,
                                                                   *GPU_FIXED_FRONTEND, *GPU_FRONTEND_OPTIONS}:
            raise ValueError("frontend accepts only gpu_ibuffer, " + ", ".join(GPU_IBUFFER_DEFAULTS)
                             + ", " + ", ".join(GPU_FRONTEND_OPTIONS)
                             + " and the fixed-true " + ", ".join(GPU_FIXED_FRONTEND))
        for key in ("gpu_ibuffer", *GPU_FIXED_FRONTEND, *GPU_FRONTEND_OPTIONS):
            if key in frontend and type(frontend[key]) is not bool:
                raise ValueError(f"frontend.{key} must be boolean")
        if not all(frontend.get(key, True) for key in GPU_FIXED_FRONTEND):
            raise ValueError("frontend.gpu_predict and frontend.gpu_bypass are fixed true "
                             "(the GPU instruction buffer always predicts and bypasses since 11-07)")
        width = frontend.get("gpu_fetch_width", GPU_IBUFFER_DEFAULTS["gpu_fetch_width"])
        depth = frontend.get("gpu_ibuffer_depth", GPU_IBUFFER_DEFAULTS["gpu_ibuffer_depth"])
        if type(width) is not int or width < 1 or type(depth) is not int or depth < max(2, width):
            raise ValueError("frontend needs gpu_fetch_width >= 1 and gpu_ibuffer_depth >= max(2, width)")
    if type(c["schema_version"]) is not int or c["schema_version"] != 1:
        raise ValueError("Only schema_version=1 is supported")
    definitions = c.get("workload_definitions", {})
    if not isinstance(definitions, dict) or set(definitions) & CASES:
        raise ValueError("workload_definitions: registered workloads keyed by names that are not built-in cases")
    for name, allowed in (("architectures", set(ARCHITECTURES)), ("workloads", CASES | set(definitions))):
        values = c[name]
        if (not isinstance(values, list) or not values or
                any(type(x) is not str or x not in allowed for x in values) or
                len(set(values)) != len(values)):
            raise ValueError(f"{name}: select unique values from {sorted(allowed)}")
    if set(definitions) != set(c["workloads"]) - CASES:
        raise ValueError("workload_definitions must hold exactly the definitions of the selected registered workloads")
    for case in definitions:
        load_manifest(case, definitions)
    issue_slots(c)
    if issue_slots(c) == 2 and "gpu" in c["architectures"]:
        width = c.get("frontend", {}).get("gpu_fetch_width", GPU_IBUFFER_DEFAULTS["gpu_fetch_width"])
        if width < 2:
            raise ValueError("issue_slots=2 requires frontend.gpu_fetch_width >= 2 for sustained instruction supply")
    p = c["physical_lanes"]
    if type(p) is not int or p not in (4, 8, 16):
        raise ValueError("This workflow supports physical_lanes=8 or 16 (the design space), or 4 for re-measuring "
                         "the archived P4 configurations")
    resources = resolve_fp_resources(c.get("fp_resources"), p)
    if any(case in FP64_CASES for case in c["workloads"]) and not resources["configuration"]["enabled"]:
        raise ValueError("FP64 workloads require enabled FP64 hardware; no software/FP32 fallback")
    if resources["configuration"]["enabled"] and (
            resources["core_totals"]["fp64_divsqrt_units"] < 1 if gpu_divsqrt_shared(resources)
            else resources["configuration"]["gpu"]["fp64_divsqrt_units_per_partition"] < 1):
        raise ValueError("Integrated full-D profiles require at least one FP64 DIV/SQRT per partition "
                         "(pool_scope partition_local) or per core (pool_scope core_shared)")
    # GPU fixed design (11-07 pruning): the
    # instruction-buffer front end and the common banked FP RF.
    if "gpu" in c["architectures"] and c.get("frontend", {}).get("gpu_ibuffer") is not True:
        raise ValueError("The GPU needs frontend.gpu_ibuffer=true (its single-entry fetch was removed 11-07)")
    ns = c["task_counts"]
    task_choices = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048) if set(c["architectures"]) == {"rvv"} else (4, 8, 16, 32, 64, 128)
    if (not isinstance(ns, list) or not ns or
            any(type(n) is not int or n not in task_choices or n < p for n in ns) or
            len(ns) != len(set(ns))):
        raise ValueError(f"task_counts must be unique values in {task_choices}, with tasks >= P")
    # Threaded task counts 64/128 remain GPU-only. RVV can use a longer software
    # vector without allocating additional scalar stacks.
    if any(n >= 64 for n in ns) and not set(c["architectures"]) <= {"gpu", "rvv"}:
        raise ValueError("task_counts above 32 support RVV; threaded counts 64/128 remain GPU only")
    # The RVV hardware N (VLEN = 32*N) is a separate knob; every task count needs an integer LMUL on it.
    if "rvv_hardware_n" in c or "rvv" in c["architectures"]:
        if "rvv" not in c["architectures"]:
            raise ValueError("rvv_hardware_n configures the RVV core only")
        for n in ns:
            rvv_software_lmul(c, n)
    # The RVV integer dividers exist only where the RVV core has vector integer divide (full V).
    if "rvv_int_div_units" in c:
        if "rvv" not in c["architectures"]:
            raise ValueError("rvv_int_div_units configures the RVV core only")
        rvv_int_div_units(c)
    if c["load_policy"] not in ("BLOCKING", "NON_BLOCKING"):
        raise ValueError("load_policy must be BLOCKING or NON_BLOCKING")
    memory_keys = "latency_cycles queue_depth"
    if "line_bytes" in c["memory"]:
        memory_keys += " line_bytes"
    for key in ("imem_bytes", "dmem_bytes", "code_bytes", "data_bytes", "fetch_reach", "lsu_pipelined", "carillon_line_aware", "rvv_load_lookahead",
                "rvv_load_fast_preflight", "completion_slots", "bandwidth_bytes_per_cycle"):
        if key in c["memory"]:
            memory_keys += " " + key
    exact_keys(c["memory"], memory_keys, "memory")
    for key in ("lsu_pipelined", "carillon_line_aware", "rvv_load_fast_preflight"):
        if key in c["memory"] and type(c["memory"][key]) is not bool:
            raise ValueError(f"memory.{key} must be boolean")
    memory_map(c)
    # D-side completion slots per core (tools/lib/slots_config.py); omitted, the RTL default.
    completion_slots(c)
    # Sustained external bandwidth of the data side (tools/lib/bandwidth_config.py); omitted, no limit.
    bandwidth_limit(c, mimd_dside(c) if "mimd" in c["architectures"] else None)
    # The kernels give each thread a 512 B stack below the top of the data region: 128 threads (64 KiB)
    # need the large layout, whose data starts 64 KiB above the start of the data region.
    if 128 in ns and any(core != "rvv" for core in c["architectures"]) and memory_capacities(c)[1] <= 65536:
        raise ValueError("task_counts 128 needs memory.data_bytes above 65536 (128 thread stacks of 512 B)")
    # Only FP64/HPC programs use the common runtime (11-08: FP32 kernels on FP64 hardware keep their
    # own images, so N above the runtime's 32 harts stays legal for them).
    if any(case in FP64_CASES for case in c["workloads"]) or "runtime" in c:
        for core in c["architectures"]:
            for n in ns:
                runtime_layout(c, core, n)
    line_bytes = memory_line_bytes(c)
    if type(line_bytes) is not int or line_bytes not in (4, 8, 16, 32, 64):
        raise ValueError("memory.line_bytes must be 4, 8, 16, 32 or 64 (bytes per memory transaction)")
    if line_bytes < 16 and not all(core_overrides(c).get(core, {}).get("DSIDE") == 2
                                   for core in c["architectures"]):
        raise ValueError("memory.line_bytes below 16 requires an explicit DSIDE=2 port organization")
    # Optional data cache (rtl-common/dcache), built into the pipelined common LSU. The MIMD
    # port layer's cache (core_overrides.mimd.DSIDE=2) has accesses of the port width instead.
    access_bytes = cache_access_bytes(c)
    if cache_config(c, access_bytes)["enabled"] and c["memory"].get("lsu_pipelined") is not True:
        raise ValueError("cache.enabled requires memory.lsu_pipelined (the cache sits behind the pipelined LSU)")
    if not isinstance(c["rf"], dict):
        raise ValueError("rf must be an object")
    if "gpu_carillon_collector_slots" in c["rf"]:
        raise ValueError("rf.gpu_carillon_collector_slots is retired: rf.collector_depth is the one "
                         "operand-collector depth of every core")
    rf_keys = "mode banks bank_read_ports lane_writeback_depth carillon_result_slots"
    for key in ("bank_write_ports", "collector_mode", "collector_depth", "rvv_stream_result_slots",
                "rvv_compact_exec", "rvv_special_buffers"):
        if key in c["rf"]:
            rf_keys += " " + key
    if "rvv_compact_exec" in c["rf"] and type(c["rf"]["rvv_compact_exec"]) is not bool:
        raise ValueError("rf.rvv_compact_exec must be boolean")
    if "rvv_special_buffers" in c["rf"] and type(c["rf"]["rvv_special_buffers"]) is not bool:
        raise ValueError("rf.rvv_special_buffers must be boolean")
    if "rvv_beat_pipeline" in c["rf"]:
        rf_keys += " rvv_beat_pipeline"
        if type(c["rf"]["rvv_beat_pipeline"]) is not bool:
            raise ValueError("rf.rvv_beat_pipeline must be boolean")
    for key in ("rvv_stream_overlap", "rvv_mem_overlap", "rvv_decoupled"):
        if key in c["rf"]:
            rf_keys += " " + key
            if type(c["rf"][key]) is not bool:
                raise ValueError(f"rf.{key} must be boolean")
    if "rvv_landing_slots" in c["rf"]:
        rf_keys += " rvv_landing_slots"
        if type(c["rf"]["rvv_landing_slots"]) is not int or not 1 <= c["rf"]["rvv_landing_slots"] <= 8:
            raise ValueError("rf.rvv_landing_slots must be an integer in [1,8]")
    for key in RF_NETWORK_KEYS:
        if key in c["rf"]:
            rf_keys += " " + key
    if "storage" in c["rf"]:
        rf_keys += " storage"
        rf_storage(c)
    exact_keys(c["rf"], rf_keys, "rf")
    if c["rf"]["mode"] not in ("legacy", "banked"):
        raise ValueError("rf.mode must be legacy or banked")
    if "gpu" in c["architectures"] and c["rf"]["mode"] != "banked":
        raise ValueError("The GPU needs the common banked RF, rf.mode=banked (its private FP RF was removed 11-07)")
    if c["rf"]["mode"] != "banked" and any(key in c["rf"] for key in RF_NETWORK_KEYS):
        raise ValueError("rf network and mapping keys require the banked RF")
    if resources["configuration"]["enabled"] and c["rf"]["mode"] != "banked":
        raise ValueError("Three-way FP64 currently requires the common banked RF")
    for name in ("memory", "rf"):
        for key, value in c[name].items():
            if key not in ("mode", "collector_mode", "rvv_beat_pipeline", "rvv_compact_exec", "rvv_special_buffers",
                           "rvv_stream_overlap", "rvv_mem_overlap", "rvv_decoupled", "lsu_pipelined",
                           "carillon_line_aware", "rvv_load_fast_preflight", "read_network", "write_network",
                           "mapping", "fetch_reach", "storage"):
                positive(value, f"{name}.{key}")
    collector_config(c)
    if c["rf"].get("rvv_special_buffers", False) and (
            c["rf"]["mode"] != "banked" or collector_config(c)[0] != "decoupled"):
        raise ValueError("rf.rvv_special_buffers requires banked, decoupled RF collection")
    rvv_stream_result_slots(c)
    if (c["rf"].get("rvv_stream_overlap", False) or c["rf"].get("rvv_mem_overlap", False)) and (
            c["rf"]["mode"] != "banked" or collector_config(c)[0] != "decoupled"):
        raise ValueError("rf.rvv_stream_overlap/rvv_mem_overlap require banked, decoupled RF collection")
    # Decoupled access/execute tracks chained work through both overlap record sets and the load lookahead.
    if c["rf"].get("rvv_decoupled", False) and not (
            c["rf"].get("rvv_stream_overlap", False) and c["rf"].get("rvv_mem_overlap", False)
            and c["memory"].get("rvv_load_lookahead", 1) > 1):
        raise ValueError("rf.rvv_decoupled requires rf.rvv_stream_overlap, rf.rvv_mem_overlap and "
                         "memory.rvv_load_lookahead > 1")
    if "rvv" in c["architectures"]:
        wrong = [f"{section}.{key}" for (section, key), value in RVV_FIXED_KEYS.items()
                 if c[section].get(key) != value]
        # Omitted rvv_beat_pipeline always meant true; the blocking load policy was removed too.
        if c["rf"].get("rvv_beat_pipeline", True) is not True:
            wrong.append("rf.rvv_beat_pipeline")
        if c["load_policy"] != "NON_BLOCKING":
            wrong.append("load_policy")
        if wrong:
            raise ValueError("The RVV design is fixed since the 11-08 pruning; set " + ", ".join(wrong) + " to "
                             + ", ".join(f"{s}.{k}={v!r}" for (s, k), v in RVV_FIXED_KEYS.items())
                             + ", rf.rvv_beat_pipeline=True (or omitted) and load_policy='NON_BLOCKING'")
    banks = c["rf"]["banks"]
    if banks & (banks - 1) or any((32 * n) % banks for n in [p, *ns]):
        raise ValueError("RF banks must be a power of two dividing each architectural RF word count")
    # Networks and bank mapping (rtl-common/interconnect/README.md): names, groups, static reachability.
    rf_network_config(c)
    exact_keys(c["timing"], "clock_period_ns clock_uncertainty_ns clock_transition_ps input_delay_ns input_transition_ps output_delay_ns output_load_ff", "timing")
    for key, value in c["timing"].items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"timing.{key} must be finite and nonnegative")
    t = c["timing"]
    if t["clock_uncertainty_ns"] + max(t["input_delay_ns"], t["output_delay_ns"]) >= t["clock_period_ns"]:
        raise ValueError("Clock period must exceed uncertainty plus the largest I/O delay")
    exact_keys(c["tools"], "verilator riscv_prefix yosys opensta liberty spike riscv_tests clang", "tools")
    for key, value in c["tools"].items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"tools.{key} must be a nonempty path or executable name")
    simulation_keys = "build_jobs timeout_seconds max_cycles keep_model"
    if "warmup" in c["simulation"]:
        simulation_keys += " warmup"
        if c["simulation"]["warmup"] not in WARMUP_MODES:
            raise ValueError(f"simulation.warmup must be one of {WARMUP_MODES}")
    if "warm_dcache" in c["simulation"]:
        simulation_keys += " warm_dcache"
        if type(c["simulation"]["warm_dcache"]) is not bool:
            raise ValueError("simulation.warm_dcache must be boolean")
        if c["simulation"]["warm_dcache"]:
            # The workloads are not listed here: every image builder takes warm_dcache and rejects it where its
            # image cannot load its data set (build_image).
            if not set(c["architectures"]) <= {"rvv", "gpu", "mimd"} or not cache_config(c, access_bytes)["enabled"]:
                raise ValueError("simulation.warm_dcache requires RVV/GPU/MIMD with an enabled data cache")
    # Passive simulation-only sources (bind probes); never staged for synthesis.
    if "extra_sources" in c["simulation"]:
        simulation_keys += " extra_sources"
        extra = c["simulation"]["extra_sources"]
        if not isinstance(extra, list) or not all(isinstance(x, str) and (ROOT / x).is_file() for x in extra):
            raise ValueError("simulation.extra_sources must list existing repository files")
    exact_keys(c["simulation"], simulation_keys, "simulation")
    synth_keys = "flow timeout_seconds"
    for key in ("techmap_strategy", "macro_mode", "macro_area_table"):
        if isinstance(c["synthesis"], dict) and key in c["synthesis"]:
            synth_keys += " " + key
    exact_keys(c["synthesis"], synth_keys, "synthesis")
    for key in ("build_jobs", "timeout_seconds", "max_cycles"):
        positive(c["simulation"][key], f"simulation.{key}")
    if type(c["simulation"]["keep_model"]) is not bool:
        raise ValueError("simulation.keep_model must be boolean")
    positive(c["synthesis"]["timeout_seconds"], "synthesis.timeout_seconds")
    if c["synthesis"]["flow"] not in ("asic", "asic-fast", "asic-buffered"):
        raise ValueError("Select a timing-constrained open-source ASIC synthesis flow")
    if c["synthesis"].get("techmap_strategy", "eager") not in ("eager", "incremental"):
        raise ValueError("synthesis.techmap_strategy must be eager or incremental")
    # SRAM macros and memory models (tools/lib/synth_blackbox.py). Omitted: "sram", the main flow (cache
    # data arrays and TCDM banks are black-box macros with table areas, the memory models are excluded;
    # a design without them is synthesized as before). "off" maps every array to standard cells;
    # "all-arrays" is a comparison that also black-boxes the cache tags.
    if c["synthesis"].get("macro_mode", SYNTH_MACRO_MODE) not in ("off", "sram", "all-arrays"):
        raise ValueError("synthesis.macro_mode must be off, sram or all-arrays")
    if rf_storage(c) == "sram" and c["synthesis"].get("macro_mode", SYNTH_MACRO_MODE) == "off":
        raise ValueError("rf.storage sram makes the register-file arrays SRAM macros: it needs synthesis.macro_mode "
                         "sram or all-arrays")
    # The MIMD core's synchronous register-file arrays (RF_SRAM = 1) do not serve the organization-C units: SSR and FREP
    # read operands outside RF_SRAM's read-ahead (MIMD-RTL/MimdCore.sv stops at elaboration).
    stream_units = sorted(name for name in ("SSR", "FREP") if core_overrides(c).get("mimd", {}).get(name, 0))
    if rf_storage(c) == "sram" and "mimd" in c["architectures"] and stream_units:
        raise ValueError(f"rf.storage sram is not implemented on the MIMD core with {' and '.join(stream_units)} "
                         "(organization C): its register files stay flip-flops there")
    table = c["synthesis"].get("macro_area_table")
    if table is not None and (not isinstance(table, str) or not table.strip()
                              or c["synthesis"].get("macro_mode", SYNTH_MACRO_MODE) == "off"):
        raise ValueError("synthesis.macro_area_table: a path to a measured-macro JSON file, with a macro mode")
    core_overrides(c)
    desync = [case for case in c["workloads"] if case in DESYNC_CASES]
    if desync and not set(c["architectures"]) <= set(DESYNC_CORES):
        raise ValueError(f"{desync} are SPMD kernels written for {', '.join(DESYNC_CORES)} only")
    if icache_config(c)["enabled"] and not set(c["architectures"]) <= {"rvv", "gpu", "mimd"}:
        raise ValueError("icache: the instruction cache is connected to the rvv, gpu and mimd cores only "
                         "(Carillon keeps the ideal instruction memory)")
    # Stream semantic registers (2026-11-11): the ssr block {"gpu": true} builds the GPU with SSR=1
    # (GpuCore.sv). The engine needs in-order responses per partition: the cache-less LSU (DSIDE 0 without a
    # data cache) or, since 2026-11-21, the scratchpad organization (DSIDE 3, organization C on TCDM + DMA).
    # The *ssr kernels and the GPU's *tc{s,sf} kernels need it.
    if "ssr" in c and (not isinstance(c["ssr"], dict) or set(c["ssr"]) != {"gpu"} or type(c["ssr"]["gpu"]) is not bool):
        raise ValueError("ssr: expected {\"gpu\": true|false}")
    if ssr_enabled(c) and ("gpu" not in c["architectures"] or cache_config(c, memory_line_bytes(c))["enabled"] or
                           core_overrides(c).get("gpu", {}).get("DSIDE", 0) not in (0, GPU_DSIDE_TCDM)):
        raise ValueError("ssr.gpu needs the GPU with in-order responses per partition: the cache-less LSU "
                         "(no data cache, DSIDE 0) or the scratchpad (DSIDE 3)")
    ssr_kernels = sorted(set(c["workloads"]) & (SSR_CASES | SSR_FREP_CASES))
    if ssr_kernels and (c["architectures"] != ["gpu"] or not ssr_enabled(c)):
        raise ValueError(f"{ssr_kernels} are GPU SSR kernels: they need architectures [gpu] and ssr.gpu true")
    combined = sorted(set(c["workloads"]) & SSR_FREP_CASES)
    if combined and core_overrides(c).get("gpu", {}).get("FREP", 0) != 1:
        raise ValueError(f"{combined} are GPU SSR + FREP kernels: they need core_overrides.gpu.FREP=1")
    frep_cases = sorted(case for case in c["workloads"] if case in FREP_CASES)
    if frep_cases and (c["architectures"] != ["gpu"] or core_overrides(c).get("gpu", {}).get("FREP", 0) != 1):
        raise ValueError(f"{frep_cases} are FREP kernels: they need gpu alone with core_overrides.gpu.FREP=1")
    if ("tcdm" in c or any(case in TCDM_CASES for case in c["workloads"])) and not (
            (c["architectures"] == ["mimd"] and mimd_dside(c) == MIMD_DSIDE_TCDM) or
            (c["architectures"] == ["rvv"] and rvv_dside(c) == RVV_DSIDE_TCDM) or
            (c["architectures"] == ["gpu"] and gpu_dside(c) == GPU_DSIDE_TCDM)):
        raise ValueError("the tcdm block and *tc kernels require mimd alone with core_overrides.mimd.DSIDE=3, "
                         "rvv alone with core_overrides.rvv.DSIDE=3 or gpu alone with core_overrides.gpu.DSIDE=3")
    pk6 = sorted(case for case in c["workloads"] if case in TCDM_CASES and re.search(r"tc(pk6|sgb|sgc|sg|x\d{3,4})$", case))
    if pk6 and c["architectures"] != ["gpu"]:
        raise ValueError(f"{pk6} are GPU scratchpad kernels (the pk6 inner loop of the GPU fair point)")
    pk7 = sorted(case for case in c["workloads"] if case in RVV_AHEAD_CASES)
    if pk7 and c["architectures"] != ["rvv"]:
        raise ValueError(f"{pk7} are RVV kernels (the pk5 schedule with the A values two steps ahead): rvv alone")
    for core in ("rvv", "gpu"):
        if core not in c["architectures"]:
            continue
        dside = core_overrides(c).get(core, {}).get("DSIDE", 0)
        tcdm_dside = RVV_DSIDE_TCDM if core == "rvv" else GPU_DSIDE_TCDM
        if dside not in (0, 2, tcdm_dside):
            raise ValueError(f"{core}: DSIDE must be 0 (legacy LSU), 2 (wide source port layer) or 3 (TCDM + DMA)")
        if dside == tcdm_dside:
            tc = tcdm_config(c, p, core)
            if c["architectures"] != [core]:
                raise ValueError(f"{core} with DSIDE=3 (TCDM + DMA) runs alone")
            if cache_config(c, access_bytes)["enabled"]:
                raise ValueError(f"{core} with DSIDE=3: the scratchpad organization has no data cache")
            if memory_line_bytes(c) != 4 * p or tc["backing"]["refill_bytes_per_cycle"] != 4 * p:
                raise ValueError(f"{core} with DSIDE=3: memory.line_bytes and tcdm.backing.refill_bytes_per_cycle "
                                 "must be the 4P-byte external beat (one word per lane)")
            owned = sorted(set(core_overrides(c)[core]) & {*MIMD_LSU_OWNED, "IDEAL_MEM", *tcdm_params(tc)})
            if owned:
                raise ValueError(f"core_overrides.{core}: {owned} are set by the memory and tcdm sections "
                                 "(DSIDE=3 has no ideal memory)")
            org_c = sorted(case for case in c["workloads"] if case in TCDM_CASES and re.search(r"tc(s|f|sf)$", case))
            if core == "rvv" and org_c:
                raise ValueError(f"{org_c} are organization C kernels of the MIMD cluster and the GPU (the RVV core "
                                 "has no stream registers)")
            if core == "gpu":
                if not c["memory"].get("lsu_pipelined"):
                    raise ValueError("gpu with DSIDE=3 requires memory.lsu_pipelined=true (as DSIDE=2)")
                # Organization C on the scratchpad (2026-11-21): *tcs needs ssr.gpu, *tcsf also FREP=1. The
                # FREP-only *tcf loops use the frep.o operand supply (rd = 1), which the SIMT FREP does not have
                # (docs/ssr_frep.md section 6).
                frep_only = [case for case in org_c if case.endswith("tcf")]
                if frep_only:
                    raise ValueError(f"{frep_only}: the FREP-only organization C loop uses frep.o with rd = 1 "
                                     "(run-ahead operand supply), which the GPU's FREP does not support")
                if org_c and not ssr_enabled(c):
                    raise ValueError(f"{org_c} are organization C kernels: the GPU needs ssr.gpu true")
                with_frep = [case for case in org_c if case.endswith("tcsf")]
                if with_frep and core_overrides(c)["gpu"].get("FREP", 0) != 1:
                    raise ValueError(f"{with_frep} are SSR + FREP kernels: they need core_overrides.gpu.FREP=1")
        if dside == 2:
            k = mimd_port_count(c)
            if p % k or memory_line_bytes(c) * k != 4 * p:
                raise ValueError(f"{core} DSIDE=2 requires ports dividing P and memory.line_bytes * ports = 4P")
            if not cache_config(c, access_bytes)["enabled"] or not c["memory"].get("lsu_pipelined"):
                raise ValueError(f"{core} DSIDE=2 requires a pipelined LSU and enabled data cache")
            if core_overrides(c).get(core, {}).get("IDEAL_MEM", 0):
                raise ValueError(f"{core} DSIDE=2 cannot use IDEAL_MEM")
    if "mimd" in c["architectures"]:
        # The MIMD cluster runs the FP32 kernel images and the FP64 kernels of workloads/compiler/fp64_build.py
        # (the common FP64 runtime; GCC, FP64 in even/odd f-register pairs), not the HPC programs.
        unsupported = [case for case in c["workloads"]
                       if case in HPC_CASES or case in registered(c) or case in LLVM_CASES]
        if unsupported:
            raise ValueError(f"mimd runs the FP32 kernel images and the FP64 kernels only; not supported yet: {unsupported}")
        dside = mimd_dside(c)
        if dside not in (0, MIMD_DSIDE_LSU, MIMD_DSIDE_PORTS, MIMD_DSIDE_TCDM):
            raise ValueError("core_overrides.mimd.DSIDE must be 0 (ideal ports), 1 (shared LSU), 2 (port layer) "
                             "or 3 (TCDM + DMA)")
        if dside in (0, MIMD_DSIDE_TCDM) and cache_config(c, memory_line_bytes(c))["enabled"]:
            raise ValueError("mimd: the data cache needs core_overrides.mimd.DSIDE=1 (shared LSU) or 2 (port layer)")
        if dside == MIMD_DSIDE_TCDM:
            if c["architectures"] != ["mimd"]:
                raise ValueError("mimd with DSIDE=3 (TCDM + DMA) runs alone")
            tcdm_config(c, c["physical_lanes"])
            owned = sorted(set(core_overrides(c).get("mimd", {})) & {*MIMD_LSU_OWNED, *tcdm_params(
                tcdm_config(c, c["physical_lanes"]))})
            if owned:
                raise ValueError(f"core_overrides.mimd: {owned} are set by the memory and tcdm sections")
        if any(case in TCDM_CASES for case in c["workloads"]) and dside != MIMD_DSIDE_TCDM:
            raise ValueError("the *tc kernels run on the scratchpad organization (core_overrides.mimd.DSIDE=3)")
        org_c = sorted(case for case in c["workloads"] if case in TCDM_CASES and re.search(r"tc(s|f|sf)$", case))
        if org_c and any(core_overrides(c).get("mimd", {}).get(key, 0) != 1 for key in ("SSR", "FREP")):
            raise ValueError(f"{org_c} are organization C kernels: they need core_overrides.mimd SSR=1 and FREP=1")
        if dside == MIMD_DSIDE_PORTS:
            if c["architectures"] != ["mimd"]:
                raise ValueError("mimd with DSIDE=2 runs alone (its cache block has accesses of the port width)")
            ports = mimd_port_count(c)
            if c["physical_lanes"] % ports or (4 * c["physical_lanes"] // ports) & (4 * c["physical_lanes"] // ports - 1):
                raise ValueError("mimd with DSIDE=2: cache.data.ports must divide P (ports x width = 4P bytes)")
            if not cache_config(c, mimd_port_bytes(c))["enabled"]:
                raise ValueError("mimd with DSIDE=2: the port layer's banks are the data cache; set cache.enabled")
            owned = sorted(set(core_overrides(c).get("mimd", {})) & {*MIMD_LSU_OWNED, *dcache_params(
                {**cache_config(c, mimd_port_bytes(c)), "enabled": True})})
            if owned:
                raise ValueError(f"core_overrides.mimd: {owned} are set by the memory and cache sections")
        if c["simulation"].get("warm_dcache") and (c["architectures"] != ["mimd"] or dside == 0
                                                   or not cache_config(c, access_bytes)["enabled"]):
            raise ValueError("simulation.warm_dcache: mimd alone, with a data cache (DSIDE 1 or 2)")
        if dside == MIMD_DSIDE_LSU:
            if c["memory"].get("lsu_pipelined") is not True:
                raise ValueError("mimd with DSIDE=1 uses the pipelined common LSU: set memory.lsu_pipelined=true")
            owned = sorted(set(core_overrides(c).get("mimd", {})) & {*MIMD_LSU_OWNED, *dcache_params(
                {**cache_config(c, memory_line_bytes(c)), "enabled": True})})
            if owned:
                raise ValueError(f"core_overrides.mimd: {owned} are set by the memory and cache sections")
        if not any(mimd_threads(c, n) for n in c["task_counts"]):
            raise ValueError(f"mimd runs N = P*T with T in {MIMD_THREADS} hardware threads per core and "
                             f"N <= {MIMD_MAX_HARTS}: add such an N to task_counts")
        reserved = sorted(k for k in core_overrides(c).get("mimd", {}) if k == "THREADS" or k.startswith("ICACHE"))
        if reserved:
            raise ValueError(f"core_overrides.mimd: {reserved} follow from task_counts and the icache block")
        if icache_config(c)["enabled"]:
            icache_params(icache_config(c), c["physical_lanes"], 1 << fetch_address_bits(c))
    validate_cache_blocked(c)
    validate_irregular(c)
    validate_resident(c)
    return c


def validate_resident(c):
    """tcdm.kernel_mode resident (the window with the data already in the TCDM) exists for the gemm{n}tc and axpy{n}tc
    kernels (and their inner-loop variants) whose data set fits: the inputs and outputs in the tile layout and the
    stacks of the threads, for a private mapping in the region of every request source
    (kernel_images.tcdm_resident_layout). A case that does not fit is rejected with its sizes; the experiment lists
    only the cases that fit."""
    from tools.lib.kernel_images import ResidentDoesNotFit, tcdm_resident_layout
    from tools.lib.tcdm_config import tcdm_sources
    core = c["architectures"][0]
    if core not in ("mimd", "rvv", "gpu") or {"mimd": mimd_dside, "rvv": rvv_dside, "gpu": gpu_dside}[core](c) != 3:
        return
    p = c["physical_lanes"]
    tc = tcdm_config(c, p, core)
    if tc["kernel_mode"] != "resident":
        return
    cases = [case for case in c["workloads"] if case in TCDM_CASES and case not in irregular_kernels.TC_CASES]
    rejected = []
    for n in c["task_counts"]:
        if core == "mimd" and not mimd_threads(c, n):
            continue
        for case in cases:
            kind, size = re.fullmatch(r"(gemm|axpy)(\d+)tc\w*", case).groups()
            try:
                tcdm_resident_layout(core, 1 if kind == "gemm" else 5, int(size), 1 if core == "rvv" else n,
                                     tc["capacity_bytes"], tcdm_sources(core, p) if private_mapping(tc) else None,
                                     rvv_hardware_n(c) if core == "rvv" else None)
            except ResidentDoesNotFit as error:
                rejected.append(f"{case} at N{n}: {error}")
    if rejected:
        raise ValueError("tcdm.kernel_mode resident: the data set does not fit for " + "; ".join(rejected))


def irregular_scratchpad(c, core, n, p):
    """The scratchpad of the irregular scratchpad kernels as their image builder takes it (the tcdm block's apertures,
    mapping and broadcast; MIMD: the threads per core, GPU: the threads per partition, RVV: VLEN / 32)."""
    if core == "rvv":
        return tcdm_image_params(tcdm_config(c, p, "rvv"), vector_elements=rvv_hardware_n(c))
    if core == "gpu":
        return tcdm_image_params(tcdm_config(c, p, "gpu"), n // (p // 4))
    return tcdm_image_params(tcdm_config(c, p), n // p)


def validate_irregular(c):
    """The irregular kernels (tools/lib/irregular_kernels.py): spmv{n}, spmv{n}re and spmv{n}tcre are RVV CSR SpMV
    mappings (irregular_kernels.RVV_ONLY_CASES; the SPMD cores run dsspmv{n} and spmv{n}tc, the same data and oracle,
    one row per thread); the scratchpad kernels gather{n}tc and spmv{n}tc (DSIDE=3, by the *tc
    rules of validate) exist for the cores of irregular_kernels.TC_CORES with double buffering: on the shared
    mapping and, for the cores with two or more request sources (the MIMD cluster, the GPU at P >= 8), on the
    private mapping with or without tcdm.dma_broadcast (tcdm_config rejects it for a single source). A case whose
    chunks do not fit the scratchpad (a private mapping: one region) for a task count is rejected with its sizes."""
    spmv = sorted(set(c["workloads"]) & set(irregular_kernels.RVV_ONLY_CASES))
    if spmv and c["architectures"] != ["rvv"]:
        raise ValueError(f"{spmv} are RVV CSR SpMV mappings: rvv alone (the SPMD cores run dsspmv{{n}} and spmv{{n}}tc)")
    scratchpad = sorted(set(c["workloads"]) & set(irregular_kernels.TC_CASES))
    if not scratchpad:
        return
    core, p = c["architectures"][0], c["physical_lanes"]
    if c["architectures"] != [core] or core not in irregular_kernels.TC_CORES:
        raise ValueError(f"{scratchpad} are scratchpad kernels of {', '.join(irregular_kernels.TC_CORES)} (alone)")
    if tcdm_config(c, p, core)["kernel_mode"] != "double":
        raise ValueError(f"{scratchpad} use tcdm.kernel_mode double")
    rejected = []
    for n in c["task_counts"]:
        if core == "mimd" and not mimd_threads(c, n):
            continue
        for case in scratchpad:
            try:
                irregular_kernels.scratchpad_tiles(core, case, 1 if core == "rvv" else n,
                                                   irregular_scratchpad(c, core, n, p))
            except ValueError as error:
                rejected.append(f"{case} at N{n}: {error}")
    if rejected:
        raise ValueError("the irregular scratchpad kernels do not fit: " + "; ".join(rejected))


def validate_cache_blocked(c):
    """The cache-blocked kernels and the packed controls (CACHE_CONTROL_CASES) run on the cache organization only:
    the data cache enabled, the MIMD cluster through its shared LSU or port layer (DSIDE 1 or 2), the RVV and GPU
    cores without the scratchpad; gemm{n}cbpk6 runs on the GPU alone. By default the window starts with no line of the
    real data set in the cache. With simulation.warm_dcache the in-place controls (gemm{n}cb, gemm{n}cbpk6, axpy{n}cb)
    start it with the data set in the cache, the counterpart of the scratchpad's resident mode: where the data set and
    the warmed stack of every thread fit the data cache (warm_dcache_bytes), otherwise the case is rejected with the
    sizes. The packed controls copy their tiles into buffers inside the window and stay measured from a cold cache."""
    blocked = sorted(case for case in c["workloads"] if case in CACHE_CONTROL_CASES)
    if not blocked:
        return
    cores = sorted(set(c["architectures"]) - set(CACHE_BLOCKED_CORES))
    if cores:
        raise ValueError(f"{blocked} are cache-blocked kernels of {', '.join(CACHE_BLOCKED_CORES)}, not of {cores}")
    pk6 = [case for case in blocked if re.search(r"cb(pk6|x\d\d)$", case)]
    if pk6 and c["architectures"] != ["gpu"]:
        raise ValueError(f"{pk6} are GPU kernels (the pk6 loop of gemm{{n}}tcpk6 in place): gpu alone")
    if not cache_config(c, cache_access_bytes(c))["enabled"]:
        raise ValueError(f"{blocked} run on the cache organization: set cache.enabled (the *tc kernels are the "
                         "scratchpad versions)")
    if "mimd" in c["architectures"] and mimd_dside(c) not in (MIMD_DSIDE_LSU, MIMD_DSIDE_PORTS):
        raise ValueError(f"{blocked} on mimd need its data cache: core_overrides.mimd.DSIDE=1 or 2")
    if c["simulation"].get("warm_dcache"):
        packed = [case for case in blocked if case in CACHE_PACKED_CASES and not re.search(r"cb(pk6|x\d\d)$", case)]
        if packed:
            raise ValueError(f"{packed} are measured from a cold data cache: simulation.warm_dcache is not allowed "
                             "(the packed controls fill their buffers inside the window)")
        capacity = cache_config(c, cache_access_bytes(c))["data"]["capacity_bytes"]
        rejected = [f"{case} at N{n}: {need} B" for n in c["task_counts"] for case in blocked
                    if (need := warm_dcache_bytes(case, 1 if c["architectures"] == ["rvv"] else n)) > capacity]
        if rejected:
            raise ValueError(f"simulation.warm_dcache: the data set and the warmed stacks do not fit the {capacity}-byte "
                             "data cache for " + ", ".join(rejected))


def warm_dcache_bytes(case, threads):
    """Bytes that simulation.warm_dcache loads for a cache-side control: its data set (a, b and the output, AXPY also
    alpha: the arrays of kernel_images.compile_case that the kernel reads or writes) and KERNEL_WARM_STACK_BYTES of the
    stack of each of its threads (the RVV core: one)."""
    kind, n = re.fullmatch(r"(gemm|axpy)(\d+)cb\w*", case).groups()
    words = 3 * int(n) ** 2 if kind == "gemm" else 3 * int(n) + 1
    return 4 * words + KERNEL_WARM_STACK_BYTES * threads


def check_resident_cache_window(case, kernel_events):
    """The window of a cache-side control with the data set in the data cache (simulation.warm_dcache): the rules of
    the scratchpad's resident window on the cache, no line of external memory fetched (no load miss, primary or
    secondary, and no fill; the write-through stores, the marker stores among them, are the organization's own)."""
    if not kernel_events:
        raise ValueError(f"{case}: no [dcache-kernel] record of the window")
    misses = {key: kernel_events[key] for key in ("primary_misses", "secondary_misses", "fills")}
    if any(misses.values()):
        raise ValueError(f"{case}: the window with the data set in the data cache fetched lines: {misses}")


def cache_blocked_scratchpad(c, core, n, p):
    """The scratchpad whose tiles a cache-blocked image of core with N = n takes (kernel_images
    compile_case tcdm=): the default scratchpad of the *tc kernels (tcdm_config without a tcdm block, which
    validate allows on DSIDE=3 only; its defaults are the same for every core); RVV with VLEN / 32. The SPMD
    tile rule (MIMD, GPU) depends on the thread count only, not on the threads per core."""
    if core == "rvv":
        return tcdm_image_params(tcdm_config({}, p, "rvv"), vector_elements=rvv_hardware_n(c))
    return tcdm_image_params(tcdm_config({}, p), n // p)


def validate_cache_blocked_measurement(case, metrics, gpu_kernel=None):
    """The work of a cache-blocked kernel in the measured window: exactly the FMAs of the *tc kernel (n^3 for
    gemm{n}cb, n for axpy{n}cb), where the run counts them (MIMD: backend_fp32_fma_ops of the [measure]
    record; GPU: fma_lane_ops of its [gpu-kernel] window record). Returns the count, or None when the core
    counts no FMAs on the cache organization (RVV)."""
    kind, n = re.fullmatch(r"(gemm|axpy)(\d+)cb(?:k|pk6|x\d\d)?", case).groups()
    if "backend_fp32_fma_ops" in metrics:
        counted = metrics["backend_fp32_fma_ops"]
    elif gpu_kernel and "fma_lane_ops" in gpu_kernel:
        counted = gpu_kernel["fma_lane_ops"]
    else:
        return None
    expected = int(n) ** 3 if kind == "gemm" else int(n)
    if counted != expected:
        raise ValueError(f"{case}: expected {expected} FP32 FMAs in the window, got {counted}")
    return expected


def warmup_convention(c, core, case):
    """The measurement convention the image of one case is built with on one core (WARMUP_MODES).

    simulation.warmup "dummy" gives the two-pass image to the kernels of tests/assumption1/scaling.c,
    daily_softmax.c, batch1_kernels.c and desync_kernels.c, the scratchpad and the cache-blocked kernels and
    the FP64 kernels on rvv, gpu and mimd. One-pass under either setting: Carillon (archived; no hardware
    barrier to bring its threads back together between the passes), the compiler versions (*_llvm), the
    registered workloads, the HPC programs (whole programs with their own runtime phases) and the main-memory
    probe (its loads and stores are the check, not a kernel window). Every image builder takes this convention and
    rejects one it cannot build; the result records the convention of the built image (image_conventions)."""
    if c["simulation"].get("warmup", WARMUP_DEFAULT) == "none" or core not in WARMUP_CORES:
        return "none"
    if case in HPC_CASES or case in registered(c) or case in LLVM_CASES or case == MAIN_MEMORY_PROBE:
        return "none"
    return "dummy"


def registered(c):
    """The registered workloads of a configuration: the definitions it carries (experiment_config.experiment
    attaches those of the selected workloads), never another file's."""
    return set(c.get("workload_definitions", {}))


def warmup_block_bytes(c):
    """Block size of the warm-up objects of a two-pass image: the span of one data-cache line in every bank
    (BANKS consecutive lines; word-interleaved banks: a bank's line is a slice of BANKS consecutive lines), at
    least WARMUP_ALIGN. The dummy data set then shares no cache line and no bank's line with the real data
    (tests/assumption1/kernel_warmup.h; the pass boundary itself, the RVV FENCE or the SPMD barrier, needs no
    block size)."""
    cache = cache_config(c, cache_access_bytes(c))
    if not cache["enabled"]:
        return WARMUP_ALIGN
    data = cache["data"]
    return max(WARMUP_ALIGN, data["line_bytes"] * data["banks"])


def mimd_threads(c, n):
    """Hardware threads per MIMD core for N = n (None when n is not P*T with a supported T)."""
    p = c["physical_lanes"]
    if n % p or n > MIMD_MAX_HARTS or n // p not in MIMD_THREADS:
        return None
    return n // p


def notices(c):
    """Legal but easily misread combinations, printed by every action."""
    fp64 = resolve_fp_resources(c.get("fp_resources"), c["physical_lanes"])["configuration"]["enabled"]
    fp32 = [case for case in c["workloads"] if case not in FP64_CASES]
    out = []
    if fp64 and fp32:
        out.append(f"WARNING: FP32 workloads {', '.join(fp32)} run on FP64-enabled hardware; their cycles "
                   "belong to the FP64 netlist (area includes FP64 units), not to FP32-only hardware.")
    if "rvv" in c["architectures"] and rvv_dside(c) == RVV_DSIDE_TCDM:
        tc = tcdm_config(c, c["physical_lanes"], "rvv")
        conc = "" if tc["dma_concurrency"] == 1 else f" with {tc['dma_concurrency']} commands in flight"
        out.append(f"NOTE: rvv DSIDE=3 runs on the scratchpad organization (TCDM of {tc['capacity_bytes']} B in "
                   f"{tc['banks']} word banks, one source of {c['physical_lanes']} word lanes with one DMA register "
                   f"port, DMA{conc}, external memory {tc['backing']['refill_latency_cycles']} cycles and "
                   f"{tc['backing']['refill_bytes_per_cycle']} B per cycle); memory.latency_cycles and queue "
                   "settings other than the request FIFO do not apply.")
    if "gpu" in c["architectures"] and gpu_dside(c) == GPU_DSIDE_TCDM:
        tc = tcdm_config(c, c["physical_lanes"], "gpu")
        conc = "" if tc["dma_concurrency"] == 1 else f" with {tc['dma_concurrency']} commands in flight"
        sources = c["physical_lanes"] // 4
        layout = (f"as {sources} private per-partition regions of {tc['capacity_bytes'] // sources} B in "
                  f"{tc['banks'] // sources} banks each" + (" with DMA broadcast" if tc["dma_broadcast"] else "") +
                  f", {sources} partition sources" if private_mapping(tc) else
                  f"shared by {sources} partition source{'s' if sources > 1 else ''}")
        out.append(f"NOTE: gpu DSIDE=3 runs on the scratchpad organization {'D' if private_mapping(tc) else 'B'} (TCDM "
                   f"of {tc['capacity_bytes']} B in {tc['banks']} word banks {layout} of four "
                   f"word lanes, one DMA register port each, DMA{conc}, external memory "
                   f"{tc['backing']['refill_latency_cycles']} cycles and {tc['backing']['refill_bytes_per_cycle']} B "
                   "per cycle); memory.latency_cycles and queue settings do not apply to the data side.")
    for core in ("rvv", "gpu"):
        if core in c["architectures"] and core_overrides(c).get(core, {}).get("DSIDE") == 2:
            out.append(f"NOTE: {core} DSIDE=2 uses {mimd_port_count(c)} x {memory_line_bytes(c)} B shared "
                       "load/store ports. Backing reads AND write-through drain are one port wide per cycle; "
                       "changing port width also changes backing bandwidth, even with a warm cache.")
    if "mimd" in c["architectures"]:
        icache = icache_config(c)
        if mimd_dside(c) == MIMD_DSIDE_TCDM:
            tc = tcdm_config(c, c["physical_lanes"])
            conc = "" if tc["dma_concurrency"] == 1 else f" with {tc['dma_concurrency']} commands in flight"
            private = (f", private per-core regions of {tc['capacity_bytes'] // c['physical_lanes']} B"
                       + (" with DMA broadcast" if tc["dma_broadcast"] else "")
                       if private_mapping(tc) else "")
            memory = (f"the scratchpad organization (TCDM of {tc['capacity_bytes']} B in {tc['banks']} word banks{private}, "
                      f"cluster DMA{conc}, external memory {tc['backing']['refill_latency_cycles']} cycles and "
                      f"{tc['backing']['refill_bytes_per_cycle']} B per cycle)")
        elif mimd_dside(c) == MIMD_DSIDE_PORTS:
            k = mimd_port_count(c)
            memory = (f"the D-side port layer ({k} x {mimd_port_bytes(c)} B ports stitching the cores' accesses, "
                      f"{cache_config(c, mimd_port_bytes(c))['data']['bank_mapping']} data cache)")
        elif mimd_dside(c) == MIMD_DSIDE_LSU:
            memory = (f"the shared common LSU ({memory_line_bytes(c)}-byte lines, stitching the cores' same-cycle "
                      "requests" + (", data cache" if cache_config(c, memory_line_bytes(c))["enabled"] else "") + ")")
        else:
            memory = "an ideal data memory with one 32-bit port per core"
        out.append(f"NOTE: mimd runs N = P*T (P = {c['physical_lanes']}, T = N/P hardware threads per core) on "
                   f"{memory} and "
                   + (f"a {icache['share']} instruction cache ({icache['capacity_bytes']} B per instance, "
                      f"{icache['banks']} bank(s), merge {icache['merge_same_line']})" if icache["enabled"]
                      else "the ideal instruction memory")
                   + "; it always has its FP64 units ("
                   + ("{FP64_FMA_UNITS} FMA, {FP64_DIVSQRT_UNITS} DIV/SQRT, fp_resources".format(**units)
                      if (units := mimd_fp64_units(c)) else "the RTL defaults: fp_resources is disabled")
                   + "). Synthesis passes its top-level parameters as overrides (Mimd_cluster, the "
                   "organization's filelist).")
    if c["simulation"].get("warm_dcache"):
        out.append(f"NOTE: simulation.warm_dcache: an image that can loads its data set and {KERNEL_WARM_STACK_BYTES} B "
                   "of stack per thread into the data cache before its start marker (the measured pass: the real data "
                   "set), so its window starts with the data resident in L1; the cache events of the window show "
                   "whether it stayed resident (the cache-side controls must fetch no line). An image builder that "
                   "cannot load its data set stops the run, so no result records a warm-up its image did not do.")
    for core, dside in (("mimd", mimd_dside), ("rvv", rvv_dside), ("gpu", gpu_dside)):
        if core in c["architectures"] and dside(c) == 3 and \
                tcdm_config(c, c["physical_lanes"], core)["kernel_mode"] == "resident":
            out.append(f"NOTE: tcdm.kernel_mode resident: the {core} *tc windows start with the whole data set in the "
                       "TCDM (moved in before the start marker; the outputs move out after the end markers), so they "
                       "have no DMA: they measure the computation on the resident data, not the transfers of the "
                       "double-buffered kernels.")
    if c["simulation"].get("warmup", WARMUP_DEFAULT) == "dummy":
        cold = [f"{core}:{case}" for core in c["architectures"] for case in c["workloads"]
                if warmup_convention(c, core, case) == "none"]
        if cold:
            out.append("NOTE: simulation.warmup dummy has no two-pass image for " + ", ".join(cold) + "; these "
                       "are measured from a cold start (warmup none in their results).")
    return out


def mimd_dside(c):
    """The MIMD cluster's D-side organization (Mimd_cluster DSIDE): 0 ideal ports, 1 shared LSU, 2 port layer."""
    return core_overrides(c).get("mimd", {}).get("DSIDE", 0)


def rvv_dside(c):
    """The RVV core's D-side organization (Rvv_core DSIDE): 0 common LSU, 2 wide port layer, 3 scratchpad."""
    return core_overrides(c).get("rvv", {}).get("DSIDE", 0)


def gpu_dside(c):
    """The GPU core's D-side organization (Gpu_partitionedCore DSIDE): 0 common LSU, 2 wide port layer,
    3 scratchpad."""
    return core_overrides(c).get("gpu", {}).get("DSIDE", 0)


def cache_access_bytes(c):
    """Access width of the data cache: the LSU line, or the port width of the MIMD port layer (DSIDE=2,
    mimd alone in the experiment)."""
    if c["architectures"] == ["mimd"] and mimd_dside(c) == MIMD_DSIDE_PORTS:
        return mimd_port_bytes(c)
    return memory_line_bytes(c)


def mimd_port_count(c):
    """Ports of the MIMD port layer (DSIDE=2): cache.data.ports (read before the cache block is validated
    with the port width as its access width)."""
    from tools.lib.dcache_config import DATA_DEFAULTS
    ports = c.get("cache", {}).get("data", {}).get("ports", DATA_DEFAULTS["ports"])
    if type(ports) is not int or ports < 1:
        raise ValueError("cache.data.ports must be a positive integer")
    return ports


def mimd_port_bytes(c):
    """Port width of the MIMD port layer (DSIDE=2): 4P bytes per cycle over its ports (same-budget rule)."""
    return 4 * c["physical_lanes"] // mimd_port_count(c)


def mimd_design(c, n, measure=True):
    """The MIMD cluster's resolved top parameters (P from the experiment, T = N/P, fixed values, the
    instruction cache on the cluster's main memory, overrides); with DSIDE 1 or 2 also the memory and cache
    parameters the other cores get. N = P without the caches and with DSIDE = 0 gives the parameters of the
    first version."""
    design = _mimd_design(c, n, measure)
    bind_main_memory(design["core_params"], c["memory"]["latency_cycles"])
    return design


def _mimd_capacity(c):
    """The main-memory parameters of the MIMD cluster's data side (its cores' program counters are 32 bits; the
    instruction side's width is the instruction cache's ICACHE_AW)."""
    return {k: v for k, v in capacity_parameters(c).items() if k.startswith("DATA_") or k == "TOHOST_ADDR"}


def mimd_fp64_units(c):
    """FP64_FMA_UNITS and FP64_DIVSQRT_UNITS of the MIMD cluster: the core totals of the experiment's enabled
    fp_resources (tools/lib/fp_resources.py), as for the other cores; every comparison experiment has them
    (fair_point.fp_resources). The cluster always has its FP64 units (D is part of its ISA): without enabled
    FP64 resources (archived conditions) it keeps the RTL defaults, the units of those runs, and no
    parameter is added."""
    p = c["physical_lanes"]
    resources = resolve_fp_resources(c.get("fp_resources"), p)
    if not resources["configuration"]["enabled"]:
        return {}
    totals = resources["core_totals"]
    if p % totals["fp64_fma_units"]:
        raise ValueError(f"MIMD: {totals['fp64_fma_units']} FP64 FMA units do not divide the P={p} cores")
    return {"FP64_FMA_UNITS": totals["fp64_fma_units"], "FP64_DIVSQRT_UNITS": totals["fp64_divsqrt_units"]}


def _mimd_design(c, n, measure):
    p = c["physical_lanes"]
    threads = mimd_threads(c, n) or 1
    params = {"P": p, **MIMD_FIXED, **({"THREADS": threads} if threads > 1 else {}), **mimd_fp64_units(c),
              **icache_params(icache_config(c), p, 1 << fetch_address_bits(c)), **core_overrides(c).get("mimd", {})}
    params.update(issue_parameters(c, "mimd"))
    params.update(slot_parameters(c, "mimd"))
    params.update(bandwidth_parameters(c, "mimd", mimd_dside(c)))
    if rf_storage(c) == "sram":
        params["RF_SRAM"] = 1        # synchronous-read register files (rf_storage)
    if mimd_dside(c) == MIMD_DSIDE_PORTS:
        width = mimd_port_bytes(c)
        params.update(MEM_LINE_BYTES=width, **_mimd_capacity(c),
                      MEASURE_ENABLE=int(measure), **dcache_params(cache_config(c, width)))
        return {"core_top": "Mimd_cluster", "filelist": MIMD_DSIDE_FILELIST, "core_params": params}
    if mimd_dside(c) == MIMD_DSIDE_TCDM:
        params.update(**_mimd_capacity(c), MEASURE_ENABLE=int(measure),
                      **tcdm_params(tcdm_config(c, p)))
        return {"core_top": "Mimd_cluster", "filelist": MIMD_TCDM_FILELIST, "core_params": params}
    if mimd_dside(c) != MIMD_DSIDE_LSU:
        return {"core_top": "Mimd_cluster", "filelist": MIMD_FILELIST, "core_params": params}
    line_bytes = memory_line_bytes(c)
    params.update(MEM_LINE_BYTES=line_bytes, MEM_QUEUE_DEPTH=c["memory"]["queue_depth"],
                  GLOBAL_MEM_LATENCY=c["memory"]["latency_cycles"], **_mimd_capacity(c), MEASURE_ENABLE=int(measure),
                  **dcache_params(cache_config(c, line_bytes)))
    return {"core_top": "Mimd_cluster", "filelist": MIMD_DSIDE_FILELIST, "core_params": params}


def stage_mimd_sources(run_dir, design, profile_path):
    """Plain copy of the MIMD filelist sources (CommonFpConfig.sv gets the profile's arithmetic
    selection, as for the other cores, and records it) plus a manifest in the format simulate() reads."""
    from tools.lib.asic_profile import fp_package_params
    arithmetic = fp_package_params(load_profile(profile_path))
    run_dir.mkdir(parents=True)
    names, records = [], []
    for line in (ROOT / design["filelist"]).read_text().splitlines():
        rel = line.strip()
        if not rel:
            continue
        data = (ROOT / rel).read_bytes()
        staged = data
        transformations = []
        if rel == "rtl-common/fp/CommonFpConfig.sv":
            text = data.decode()
            for name in ("COMMON_FP_BACKEND", "COMMON_FP_SEMANTICS", "COMMON_FP_STRICT_IEEE"):
                text, count = re.subn(r"(localparam\s+int\s+unsigned\s+" + name + r"\s*=\s*)\d+",
                                      lambda m, v=arithmetic[name]: m[1] + str(v), text)
                if count != 1:
                    raise ValueError(f"Expected one arithmetic parameter {name}")
                transformations.append({"kind": "common_fp_parameter", "name": name, "value": arithmetic[name]})
            staged = text.encode()
        dst = run_dir / "sources" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(staged)
        names.append(f"sources/{rel}")
        records.append({"repository_path": rel, "original_sha256": hashlib.sha256(data).hexdigest(),
                        "staged_sha256": hashlib.sha256(staged).hexdigest(),
                        **({"transformations": transformations} if transformations else {})})
    (run_dir / "sources.f").write_text("\n".join(names) + "\n")
    manifest = {"design": {"top": design["core_top"], "core_parameters": design["core_params"],
                           "filelist": design["filelist"]}, "sources": records}
    save(run_dir / "source_manifest.json", manifest)
    return {"manifest": run_dir / "source_manifest.json", "filelist": run_dir / "sources.f"}


def base_profile(c):
    """Core-parameter profile of the configured P (experiment.json profiles)."""
    return experiment_config.base_profile(c["physical_lanes"])


def gpu_legality(params, n, p, load_policy):
    """Plan-time copies of the GPU's simulation-only parameter assertions (GpuCore.sv)."""
    beats = params.get("WARP_SLICES", 1)
    if beats not in (0, 1, 2, 4):
        raise ValueError(f"GPU WARP_SLICES={beats}: 1, 2 or 4 slices per warp")
    # B slices per warp: the slices per partition (N/P) must be a multiple of B, i.e. N a
    # multiple of B*P (B 2: N >= 2P; B 4: N a multiple of 4P).
    if beats > 1 and params["SLICE_COUNT"] % beats:
        raise ValueError(f"GPU WARP_SLICES={beats} needs SLICE_COUNT=N/P (N={n}, P={p}) divisible by {beats}: "
                         f"N must be a multiple of {beats * p}")
    if beats > 1 and not params.get("RF_COLLECT_OVERLAP", 0):
        raise ValueError(f"GPU WARP_SLICES={beats} needs RF_COLLECT_OVERLAP=1")
    if params.get("HEAD_INT_PRIORITY", 0) and not params.get("RF_COLLECT_OVERLAP", 0):
        raise ValueError("GPU HEAD_INT_PRIORITY needs RF_COLLECT_OVERLAP")
    loads = params.get("LOADS_PER_SLICE", 1)
    if loads == 0 or (loads > 1 and load_policy != "NON_BLOCKING"):
        raise ValueError("GPU LOADS_PER_SLICE must be at least 1, and above 1 needs load_policy NON_BLOCKING")
    move = params.get("FP_MOVE_PRIORITY", 0)
    if move not in (0, 1, 2) or (move == 2 and not params.get("HEAD_INT_PRIORITY", 0)):
        raise ValueError(f"GPU FP_MOVE_PRIORITY={move}: 0, 1 or 2, and 2 needs HEAD_INT_PRIORITY=1")
    if params.get("GROUP_POLICY", 0) not in (0, 1):
        raise ValueError(f"GPU GROUP_POLICY={params['GROUP_POLICY']}: 0 (round-robin) or 1 (min-PC)")
    if params.get("FREP", 0) not in (0, 1):
        raise ValueError("GPU FREP must be 0 or 1")


def profile_for(c, n, measure):
    if comparison(c):
        raise ValueError("a comparison experiment has one configuration per run row (fair_point.rows): "
                         "profile its rows' configurations (plan)")
    resources = assert_fp_resources_executable(resolve_fp_resources(c.get("fp_resources"), c["physical_lanes"]))
    fp64 = resources["configuration"]["enabled"]
    p, rf = c["physical_lanes"], c["rf"]
    collector_mode, collector_depth = collector_config(c)
    line_bytes = memory_line_bytes(c)
    v = with_load_policy(load_profile(base_profile(c)), c["load_policy"])
    v["name"] = f"experiment-p{p}-n{n}-{rf['mode']}"
    v["description"] = "Resolved root experiment configuration; not a timing-closure claim."
    v["timing"] = dict(c["timing"])
    v["memory"].update(global_line_bytes=line_bytes,
                         global_mem_latency_parameter=c["memory"]["latency_cycles"],
                         request_queue_depth=c["memory"]["queue_depth"],
                         note=f"One active/response slot, {c['memory']['queue_depth']} waiting groups; "
                              f"{p} address lanes and {line_bytes}-byte lines. External RAM reads take one cycle.")
    v["width_scaling"]["task_positions"] = n
    hw_n = rvv_hardware_n(c)
    # The common banked register file's record (None without a core that has it: MIMD alone).
    common_rf = rf_topology(c) is not None
    shared = lambda value: value if common_rf else None
    v["root_configuration"] = {"rf_topology": rf_topology(c), "rf_storage": rf_storage(c),
                               "software_rvv_lmul": n // hw_n,
                               "rvv_max_lmul": 8, "gpu_total_slices": n // 4,
                               "rf_banks": shared(rf["banks"]),
                               "rf_bank_read_ports": shared(rf["bank_read_ports"]),
                               "rf_bank_write_ports": shared(rf.get("bank_write_ports", 1)),
                               "rf_read_ingresses": shared(3 * p), "rf_write_ingresses": shared(p),
                               "rf_physical_read_ports": shared(rf["banks"] * rf["bank_read_ports"]),
                               "rf_physical_write_ports": shared(rf["banks"] * rf.get("bank_write_ports", 1)),
                               "rf_physical_read_response_slots": shared(rf["banks"] * rf["bank_read_ports"])}
    if "line_bytes" in c["memory"]:
        v["root_configuration"]["memory_line_bytes"] = line_bytes
    m = memory_map(c)
    v["memory"].update(code_bytes=m["code_bytes"], data_bytes=m["data_bytes"], fetch_reach=m["fetch_reach"])
    v["root_configuration"].update(code_bytes=m["code_bytes"], data_bytes=m["data_bytes"],
                                   data_base=m["data_base"], main_bytes=m["main_bytes"], fetch_reach=m["fetch_reach"])
    if "rvv_compact_exec" in rf:
        v["root_configuration"]["rvv_compact_exec_requested"] = rf["rvv_compact_exec"]
    if "rvv_special_buffers" in rf:
        v["root_configuration"]["rvv_special_buffers_requested"] = rf["rvv_special_buffers"]
    v["root_configuration"].update(
        rf_collector_mode=shared(collector_mode), rf_collector_depth=shared(collector_depth),
        rf_rvv_stream_result_slots=rvv_stream_result_slots(c),
        rf_collect_group_lanes={"rvv": p, "gpu": 4, "carillon": 1},
        rf_common_operand_data_budget_bits=(3 * p * collector_depth * 32
                                           if collector_mode == "decoupled" and common_rf else None),
        rf_collector_budget_scope="Ordinary FP operands only; metadata, special-access buffers, "
                                  "architectural RF and native execution/writeback state are separate.")
    if "mimd" in c["architectures"]:
        v["mimd"] = mimd_design(c, n, measure)
    arch = {key: name for name, key in KEY.items()}
    for core, item in v["designs"].items():
        params = item["core_params"]
        overrides = core_overrides(c).get(arch[core], {})
        params.update(overrides)
        params.update(issue_parameters(c, arch[core]))
        params.update(slot_parameters(c, arch[core]))
        params.update(bandwidth_parameters(c, arch[core], mimd_dside(c) if "mimd" in c["architectures"] else None))
        # The GPU, RVV and MIMD cores have no BACKEND_DECOUPLE parameter (their backend is always
        # decoupled); MIMD is not in v["designs"].
        # The main memory (one address space for code and data) of every core top.
        params.update(capacity_parameters(c))
        # LSU service options; omitted keys keep the RTL defaults (serial, round-robin packing).
        # The RVV LSU is always pipelined (validate requires memory.lsu_pipelined=true for it).
        if "lsu_pipelined" in c["memory"] and core != "rvv":
            params["LSU_PIPELINED"] = int(c["memory"]["lsu_pipelined"])
        if core == "simd" and "carillon_line_aware" in c["memory"]:
            params["LSU_LINE_AWARE"] = int(c["memory"]["carillon_line_aware"])
        # Outstanding RVV requests (vector-load beats and decoupled tiles); validate requires > 1.
        # The single-pass vector-load range check is fixed (memory.rvv_load_fast_preflight=true).
        if core == "rvv" and "rvv_load_lookahead" in c["memory"]:
            params["VEC_LOAD_LOOKAHEAD"] = c["memory"]["rvv_load_lookahead"]
        # Hardware N of the RVV core (VLEN = 32*N); omitted, the RTL default N = P applies.
        if core == "rvv" and "rvv_hardware_n" in c:
            params["HW_ELEMENTS"] = hw_n
        if core == "gpu" and ssr_enabled(c):
            params["SSR"] = 1
        if core == "gpu" and "gpu" in c["architectures"] and rf_storage(c) == "sram":
            params["RF_SRAM"] = 1    # synchronous-read integer register file (rf_storage)
        if core == "gpu":
            # The instruction buffer is the GPU front end (validate); its sizes are explicit, and the
            # harness fetch width follows FETCH_IBUF_WIDTH.
            frontend = {**GPU_IBUFFER_DEFAULTS, **c.get("frontend", {})}
            params.update(FETCH_IBUF_DEPTH=frontend["gpu_ibuffer_depth"],
                          FETCH_IBUF_WIDTH=frontend["gpu_fetch_width"])
            # Optional switches add a parameter only when on, so configs without them are unchanged.
            if frontend.get("gpu_fetch_align", False):
                params["FETCH_ALIGN"] = 1
            if "gpu" in c["architectures"]:
                # Only an experiment that runs the GPU gives it the instruction cache.
                params.update(gpu_icache_params(icache_config(c), params))
        # The cache's access width: the LSU line (the MIMD port width when mimd runs alone with DSIDE=2,
        # and these designs are not run).
        params.update(dcache_params(cache_config(c, cache_access_bytes(c))))
        if core == "rvv" and "rvv" in c["architectures"]:
            # Only an experiment that runs the RVV core gives it the instruction cache.
            params.update(rvv_icache_params(icache_config(c)))
        params.update(rf_network_params(c))
        params.update(MEM_LINE_BYTES=line_bytes,
                      GLOBAL_MEM_LATENCY=c["memory"]["latency_cycles"],
                      MEM_QUEUE_DEPTH=c["memory"]["queue_depth"], MEASURE_ENABLE=int(measure),
                      RF_BANKS=rf["banks"],
                      RF_BANK_READ_PORTS=rf["bank_read_ports"],
                      RF_BANK_WRITE_PORTS=rf.get("bank_write_ports", 1),
                      RF_LANE_WB_DEPTH=rf["lane_writeback_depth"])
        # The RVV or GPU core on the scratchpad: the tcdm block's apertures, DMA and external-memory model.
        if core in ("rvv", "gpu") and overrides.get("DSIDE", 0) == (RVV_DSIDE_TCDM if core == "rvv" else GPU_DSIDE_TCDM):
            params.update(tcdm_params(tcdm_config(c, p, core)))
        # The GPU's and the RVV's common banked RFs are fixed (validate requires rf.mode=banked for them).
        if core == "simd":
            params["COMMON_RF_ENABLE"] = int(rf["mode"] == "banked")
        if core != "rvv":
            params["RF_COLLECTOR_SLOTS"] = collector_depth
        else:
            # The decoupled collector, special buffers, compact payloads, beat pipeline, stream/memory
            # overlap and decoupled access/execute are fixed (validate); only their sizes remain.
            params["RF_LANDING_SLOTS"] = rf.get("rvv_landing_slots", 2)
            params["RF_COLLECTOR_SLOTS"] = collector_depth
            params["RF_STREAM_RESULT_SLOTS"] = rvv_stream_result_slots(c)
        if core == "simd":
            params.update(THREAD_NUM=n, REGISTERED_RF_ISSUE=1,
                          RF_RESULT_SLOTS=rf["carillon_result_slots"])
        elif core == "gpu":
            params["SLICE_COUNT"] = n // p
        if fp64:
            totals = resources["core_totals"]
            units = resources["configuration"]["gpu"]
            shared_div = gpu_divsqrt_shared(resources)
            params.update(FP64_FMA_UNITS=(units["fp64_fma_units_per_partition"] if core == "gpu" else totals["fp64_fma_units"]),
                          FP64_DIVSQRT_UNITS=(units["fp64_divsqrt_units_per_partition"]
                                              if core == "gpu" and not shared_div else totals["fp64_divsqrt_units"]))
            # pool_scope core_shared: the GPU's FP64_DIVSQRT_UNITS are one pool for all partitions.
            if core == "gpu" and shared_div:
                params["FP64_DIVSQRT_SHARED"] = 1
            if core == "rvv":
                # Full V (Zve64d), the fair RVV ISA since 11-08 (advisor: keep the complete V 1.0
                # semantics): permute and integer divide are part of V; Zvfh/Zvfbf* stay off.
                item["filelist"] = "RVV-RTL/filelist_full.f"
                params.update(ENABLE_V10_SEMANTICS=1, ENABLE_SCALAR_D=1, ENABLE_ELEN64=1,
                              ENABLE_VECTOR_FP64=1, ENABLE_COMMON_FP64=1,
                              ENABLE_VECTOR_PERMUTE=1, ENABLE_VECTOR_INT_DIV=1)
            else:
                params["ENABLE_FP64"] = 1
        if core == "rvv":
            # The sequential integer dividers belong to vector integer divide: resolved (default one
            # per four lanes) wherever the core has it, and not configurable where it has not.
            if params.get("ENABLE_VECTOR_INT_DIV", 0):
                params["INT_DIV_UNITS"] = rvv_int_div_units(c)
                if "rvv" in c["architectures"]:
                    v["root_configuration"]["rvv_int_div_units"] = params["INT_DIV_UNITS"]
            elif "rvv_int_div_units" in c:
                raise ValueError("rvv_int_div_units needs the RVV core with vector integer divide "
                                 "(full V: fp_resources.enabled)")
        # The instruction cache refills from the core's main memory: the data side's external-memory latency.
        bind_main_memory(params, c["memory"]["latency_cycles"])
        owned = sorted(name for name, value in overrides.items() if params[name] != value)
        if owned:
            raise ValueError(f"core_overrides.{arch[core]}: {owned} are set by an experiment section; set them there")
        # The GPU's P lanes are split into partitions; the common LSU serves P address lanes.
        if core == "gpu" and params["PARTITIONS"] * params["LANES"] != p:
            raise ValueError(f"GPU PARTITIONS x LANES must equal physical_lanes={p}")
        if core == "gpu":
            gpu_legality(params, n, p, c["load_policy"])
    if overrides_used := core_overrides(c):
        v["root_configuration"]["core_overrides"] = overrides_used
    if "ssr" in c:
        v["root_configuration"]["ssr"] = dict(c["ssr"])
    if "issue_slots" in c:
        v["root_configuration"].update(issue_record(c))
    if "completion_slots" in c["memory"]:
        v["root_configuration"].update(slots_record(c, v["designs"]["gpu"]["core_params"]["PARTITIONS"]))
    if "bandwidth_bytes_per_cycle" in c["memory"]:
        v["root_configuration"]["external_bandwidth_bytes_per_cycle"] = bandwidth_limit(
            c, mimd_dside(c) if "mimd" in c["architectures"] else None)
    if icache_config(c)["enabled"]:
        v["root_configuration"]["icache"] = icache_config(c)
    if "rvv_hardware_n" in c:
        v["root_configuration"].update(rvv_hardware_n=hw_n, rvv_vlen_bits=32 * hw_n,
                                       rvv_chime=hw_n // p)
    if fp64:
        v["name"] += "-fp64"
        v["fp_resources"] = resources
        # The e64 LMUL applies only to RVV FP64 programs (11-08 fix): FP32 workloads on FP64 hardware
        # keep LMUL N/P, and a run without RVV must not fail on an e64 VL that RVV cannot hold.
        e64_lmul = rvv_fp64_lmul_or_none(n, p) if hw_n == p else rvv_e64_lmul_or_none(n, hw_n)
        fp64_work = any(case in FP64_CASES for case in c["workloads"])
        if fp64_work and "rvv" in c["architectures"] and e64_lmul is None:
            if hw_n != p:
                raise ValueError(f"RVV e64 VL {n} exceeds MAX_LMUL 8 at VLEN {32 * hw_n}")
            rvv_fp64_lmul(n, p)  # raises the explicit capacity error
        v["root_configuration"].update(software_rvv_lmul=e64_lmul if fp64_work and e64_lmul else n // hw_n,
                                       software_rvv_e64_lmul=e64_lmul, precision="binary64",
                                       fp64_resource_scope=("GPU FMA partition-local, FP64 DIV/SQRT one core-shared pool"
                                                            if gpu_divsqrt_shared(resources) else "GPU partition-local")
                                                           + "; RVV/Carillon matched aggregate",
                                       rf_read_ingresses={"rvv":3*p, "gpu":6*p, "carillon":3*(p+1)},
                                       rf_write_ingresses={"rvv":p, "gpu":2*p, "carillon":p+1},
                                       rf_ingress_scope="32-bit logical fabric clients, not physical bank ports; "
                                           "Carillon has one additional D collector, RVV scalar FPR is separate.")
        v["root_configuration"]["fp64_issue_scope"] = {
            "gpu":"One D PC group holds partition issue until commit; other partitions remain independent.",
            "carillon":"One D instruction per thread until commit; other threads remain independently eligible.",
            "rvv":"Ordered P/2-element tiles; next tile starts after previous tile completion.",
            "load_policy_scope":"Configured policy describes native paths; D adapters are conservatively blocking. "
                                "Not an equal nonblocking-D or peak-throughput qualification."}
        if collector_mode == "decoupled":
            v["root_configuration"]["rf_common_operand_data_budget_bits"] = None
            v["root_configuration"]["rf_collector_budget_scope"] = (
                "FP64 adapters require paired32 data and architecture-owned progress state; "
                "not the old FP32-only collector-state equality claim.")
    if "issue_slots" in c:
        # The legacy ingress summary predates temporal warps. Explicit issue-axis points
        # record every implemented client and
        # keep that number separate from the unchanged physical bank-port budget.
        v["root_configuration"]["issue_rf_fabrics"] = {
            core: banked_rf_clients(core, v["designs"][core]["core_params"], fp64)
            for core in c["architectures"] if core in ("rvv", "gpu")}
        v["root_configuration"]["backend_decouple"] = {
            core: (v["mimd"] if core == "mimd" else v["designs"][core])["core_params"].get("BACKEND_DECOUPLE", 1)
            for core in c["architectures"]}
        v["root_configuration"]["issue_rf_accounting_note"] = (
            "Use issue_rf_fabrics for exact selected-core logical clients; legacy rf_*_ingresses "
            "summaries do not include all store and temporal-beat clients. "
            "MIMD uses private RFs and requires separate queue/port accounting.")
        if fp64:
            standard_scope = {
                "rvv": "Full-group unmasked unit-stride e64 DCP with independent memory-leading FP64 work; "
                       "other forms and FP64-leading single admission retain conservative interlocks",
                "gpu": "Memory-side context progresses independently while the partition D engine performs arithmetic",
                "mimd": "Memory queue progresses independently of the compute holding slot and shared FP64 units"}
            v["root_configuration"]["fp64_issue_scope"] = {
                "configured_architectures": list(c["architectures"]),
                "admission": ("One LOAD/STORE plus one FP32/FP64 instruction may be admitted together"
                              if issue_slots(c) == 2 else "At most one new instruction per configured frontend scope"),
                "backend": {core: standard_scope[core] for core in v["root_configuration"]["backend_decouple"]},
                "execution": "Architecture-specific dependencies, legal pairing shapes and existing "
                             "shared execution resources still constrain overlap",
                "qualification": "Configuration only; consult the matching RTL validation results"}
    return v


def plan(c, synthesis=False):
    """The simulation rows of a view (synthesis: one per distinct design of a core), each with its profile and the
    configuration it runs ("config"; a comparison row also names its organization and deviations)."""
    rows, seen = [], set()
    for entry in run_rows(c):
        config, core, n = entry["config"], entry["core"], entry["tasks"]
        profile = profile_for(config, n, not synthesis)
        design = profile["mimd"] if core == "mimd" else profile["designs"][KEY[core]]
        # A synthesis run takes the design and its macro options (rf.storage "sram" changes only the latter on RVV).
        signature = json.dumps([design, synth_macro_options(config)], sort_keys=True)
        if synthesis and (core, signature) in seen:
            continue
        seen.add((core, signature))
        rows.append({"core": core, "tasks": n, "physical_lanes": config["physical_lanes"],
                     "rvv_lmul": profile["root_configuration"]["software_rvv_lmul"] if core == "rvv" else None,
                     **({"issue_slots": issue_slots(config)} if "issue_slots" in config else {}),
                     **({key: entry[key] for key in ("organization", "deviations")} if comparison(c) else {}),
                     "profile": profile, "config": config})
    return rows


def tool_path(value):
    """A configured tool value as the command to run (experiment_config.resolve_tool: the one rule)."""
    return experiment_config.resolve_tool(value)


def preflight(c, mode):
    assert_fp_resources_executable(resolve_fp_resources(c.get("fp_resources"), c["physical_lanes"]))
    if mode == "sim" and registered(c):
        from workloads.compiler.build import preflight as workload_preflight
        workload_preflight([load_manifest(case, c["workload_definitions"]) for case in sorted(registered(c))],
                           tool_path(c["tools"]["clang"]))
    names = ("verilator",) if mode == "sim" else ("yosys", "opensta")
    for name in names:
        if not shutil.which(tool_path(c["tools"][name])):
            raise ValueError(f"Missing executable tools.{name}: {c['tools'][name]}")
    if mode == "sim":
        # FP64 programs of RVV and Carillon go through tools.clang; the GPU and MIMD ones through the riscv_prefix
        # GCC (workloads/compiler/fp64_build.py COMPILER), checked below; the LLVM variants through tools.clang.
        from workloads.compiler.fp64_build import COMPILER as FP64_COMPILER
        if ((any(case in FP64_CASES for case in c["workloads"]) and
                any(FP64_COMPILER.get(core) == "clang" for core in c["architectures"]) or
                any(case in LLVM_CASES for case in c["workloads"])) and
                not shutil.which(tool_path(c["tools"]["clang"]))):
            raise ValueError(f"Missing executable tools.clang: {c['tools']['clang']}")
        for suffix in ("gcc", "objdump", "objcopy", "nm"):
            if not shutil.which(tool_path(c["tools"]["riscv_prefix"] + suffix)):
                raise ValueError(f"Missing compiler tool: {c['tools']['riscv_prefix'] + suffix}")
    elif not (ROOT / c["tools"]["liberty"]).is_file():
        raise ValueError("Missing tools.liberty file")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def execute(command, log, timeout, expected=0):
    """Terminate the complete owned tool process group on timeout/interruption."""
    command = [str(x) for x in command]
    with log.open("w") as stream:
        stream.write("Command: " + repr(command) + "\n")
        stream.flush()
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # The group can outlive its leader (make/ABC descendants).
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    if (code == 0) if expected == "nonzero" else (code != expected):
        raise RuntimeError(f"Exit {code}, expected {expected}; see {log}")


# The DPI harness of the simulation-only IDEAL_MEM override and the RTL source of the ideal-memory
# engine with its DPI imports (Common_idealLsuEngine). No core filelist lists that source, so synthesis
# never reads it; the builds that link the harness add it.
IDEAL_MEM_HARNESS = ROOT / "workloads/runtime/ideal_sim.cpp"
IDEAL_MEM_SOURCES = (ROOT / "rtl-common/lsu/CommonIdealLsuEngine.sv",)


def simulation_harness(c):
    """The external-memory harness of the core tops (one main-memory array, workloads/runtime/external_sim.cpp);
    a core built with the simulation-only IDEAL_MEM override needs its DPI variant (ideal_sim.cpp)."""
    if any(params.get("IDEAL_MEM") for params in c.get("core_overrides", {}).values()):
        return IDEAL_MEM_HARNESS
    return ROOT / "workloads/runtime/external_sim.cpp"


def build_image(c, core, n, p, case, params, directory, prefix, width, dmem_bytes, rvv_tcdm, warmup):
    """The image of one case (its builder by case family) with the given measurement convention: (image,
    outputs, stack bound). Every builder takes the convention and simulation.warm_dcache and rejects a value it
    cannot build, so no image ignores either."""
    code_bytes = memory_capacities(c)[0]
    warm_dcache = bool(c["simulation"].get("warm_dcache"))
    if case == MAIN_MEMORY_PROBE:
        from tools.lib.kernel_images import compile_main_memory_probe
        return compile_main_memory_probe(directory, core, width, prefix, dmem_bytes=dmem_bytes, code_bytes=code_bytes,
                                         warmup=warmup, warm_dcache=warm_dcache)
    from tools.lib.kernel_images import compile_case
    from tools.lib.kernel_images import compile_softmax as compile_image
    mimd = core == "mimd"
    if case in HPC_CASES:
        from workloads.compiler.hpc_build import build_workload as build_hpc
        image, count, stack = build_hpc(directory, core, n, p, case, prefix, clang=tool_path(c["tools"]["clang"]),
                                      layout=runtime_layout(c, core, n), hardware_elements=rvv_hardware_n(c) if core == "rvv" else None,
                                      warmup=warmup, warm_dcache=warm_dcache)
    elif case in FP64_CASES:
        from workloads.compiler.fp64_build import build_workload as build_fp64
        image, count, stack = build_fp64(directory, core, n, p, case, prefix, clang=tool_path(c["tools"]["clang"]),
                                        layout=runtime_layout(c, core, n), hardware_elements=rvv_hardware_n(c) if core == "rvv" else None,
                                        warmup=warmup,
                                        warmup_align=warmup_block_bytes(c), warm_dcache=warm_dcache)
    elif case in registered(c):
        from workloads.compiler.build import build_workload
        image, count, stack = build_workload(directory, core, n, p, load_manifest(case, c["workload_definitions"]),
                                             prefix, clang=tool_path(c["tools"]["clang"]),
                                             hardware_elements=rvv_hardware_n(c) if core == "rvv" else None,
                                             dmem_bytes=dmem_bytes, code_bytes=code_bytes, warmup=warmup,
                                             warm_dcache=warm_dcache)
    elif case in LLVM_CASES:
        from tools.lib.kernel_images import compile_llvm
        clang = tool_path(c["tools"]["clang"])
        image, count, stack = compile_llvm(directory, core, n, p, case, prefix, clang, dmem_bytes=dmem_bytes, code_bytes=code_bytes, hardware_elements=rvv_hardware_n(c) if core == "rvv" else None,
                                           warmup=warmup, warm_dcache=warm_dcache)
    elif case in BATCH1_CASES:
        from tools.lib.kernel_images import compile_batch1
        image, count, stack = compile_batch1(directory, core, width, case, prefix,
            standard_v=core == "rvv" and bool(params.get("ENABLE_V10_SEMANTICS", 0)), dmem_bytes=dmem_bytes, code_bytes=code_bytes,
            warmup=warmup, warmup_align=warmup_block_bytes(c), warm_dcache=warm_dcache)
    elif case in DESYNC_CASES:
        from tools.lib.kernel_images import compile_desync
        image, count, stack = compile_desync(directory, core, width, case, prefix, dmem_bytes=dmem_bytes, code_bytes=code_bytes,
            warmup=warmup, warmup_align=warmup_block_bytes(c), warm_dcache=warm_dcache)
    elif case.startswith("softmax"):
        count = int(case.removeprefix("softmax"))
        image, stack = compile_image(directory, core, width, count, prefix,
            standard_v=core == "rvv" and bool(params.get("ENABLE_V10_SEMANTICS", 0)), dmem_bytes=dmem_bytes, code_bytes=code_bytes,
            warmup=warmup, warmup_align=warmup_block_bytes(c), warm_dcache=warm_dcache)
    elif case in CACHE_CONTROL_CASES:
        image, count, stack = compile_case(directory, core, width, case, SimpleNamespace(prefix=prefix),
                                           dmem_bytes=dmem_bytes, code_bytes=code_bytes, warmup=warmup, warmup_align=warmup_block_bytes(c),
                                           tcdm=cache_blocked_scratchpad(c, core, n, p),
                                           warm_dcache=warm_dcache)
    elif case in irregular_kernels.BUILT_CASES:
        # The irregular scratchpad kernels (on the experiment's scratchpad) and the RVV spmv{n} on the arrays in
        # place.
        tcdm = irregular_scratchpad(c, core, n, p) if case in irregular_kernels.TC_CASES else None
        image, count, stack = irregular_kernels.compile_irregular(directory, core, width, case, prefix,
                                                                  dmem_bytes=dmem_bytes, code_bytes=code_bytes, tcdm=tcdm, warmup=warmup,
                                                                  warmup_align=warmup_block_bytes(c), warm_dcache=warm_dcache)
    else:
        image, count, stack = compile_case(directory, core, width, case, SimpleNamespace(prefix=prefix),
                                           dmem_bytes=dmem_bytes, code_bytes=code_bytes,
                                           warmup=warmup,
                                           warmup_align=warmup_block_bytes(c),
                                           warm_dcache=warm_dcache,
                                           **({"tcdm": tcdm_image_params(tcdm_config(c, p), n // p)}
                                              if mimd and params.get("DSIDE", 0) == MIMD_DSIDE_TCDM else
                                              {"tcdm": tcdm_image_params(tcdm_config(c, p, "rvv"),
                                                                         vector_elements=rvv_hardware_n(c))}
                                              if rvv_tcdm else
                                              # GPU: threads per request source (partition).
                                              {"tcdm": tcdm_image_params(tcdm_config(c, p, "gpu"), n // (p // 4))}
                                              if core == "gpu" and params.get("DSIDE", 0) == GPU_DSIDE_TCDM else {}))
    return image, count, stack


def image_conventions(image):
    """The measurement conventions an image was built with, read from the image itself: warmup "dummy" when the
    image carries the record of its warm-up pass (warmup.json: kernel_images.check_warmup_image,
    fp64_build.check_twin_layout), else "none"; warm_dcache when it carries the record of its data-cache warm-up
    (warm_dcache.json: kernel_images.check_warm_stack)."""
    return {"warmup": "dummy" if (image / "warmup.json").is_file() else "none",
            "warm_dcache": (image / "warm_dcache.json").is_file()}


def image_tohost(image):
    """The host word of an image: the address of its tohost symbol (symbols.txt, any symbol type)."""
    match = re.search(r"^([0-9a-f]+) \w tohost$", (image / "symbols.txt").read_text(), re.M)
    if not match:
        raise ValueError(f"Missing tohost symbol: {image}")
    return int(match[1], 16)


class NativeModel(SimpleNamespace):
    """The build of one native model (native_model). Its build identity is formed on first use, when the model
    is recorded after its build or compared for a reuse, because forming it runs the build tools (--version)."""

    @functools.cached_property
    def identity(self):
        return model_identity.build_identity(self.command, self.directory, ROOT, inputs=self.identity_inputs)


def native_model(c, row, directory, pp, *, extra_cflags=""):
    """Stage the sources of one plan row into directory and form the Verilator build of its native model.

    Returns the build command, its build identity (tools/lib/model_identity.py: every input of the build, formed
    on first use) and what the simulation needs from the staged design. Nothing is built or run here."""
    from tools.synthesis.stage_sources import stage_sources
    from tools.lib.harness_inputs import freeze_harness
    core, n, p = row["core"], row["tasks"], c["physical_lanes"]
    mimd = core == "mimd"
    if mimd:
        paths = stage_mimd_sources(directory / "rtl", row["profile"]["mimd"], pp)
    else:
        paths = stage_sources(core, directory / "rtl", pp)
    staged = json.loads(paths["manifest"].read_text())
    top = staged["design"]["top"]
    params = staged["design"]["core_parameters"]
    line_bytes = memory_line_bytes(c)
    code_bytes, dmem_bytes = memory_capacities(c)
    main_bytes = memory_map(c)["main_bytes"]
    # The MIMD cluster with ideal ports has one 32-bit port per core and no LSU line or in-core memory
    # parameters; with the shared LSU it has the LSU line and the data capacity (no instruction memory).
    lsu = not mimd or params.get("DSIDE", 0) in (MIMD_DSIDE_LSU, MIMD_DSIDE_PORTS, MIMD_DSIDE_TCDM)
    if mimd and params.get("DSIDE", 0) == MIMD_DSIDE_PORTS:
        line_bytes = mimd_port_bytes(c)          # the port layer's external port is a port wide
    if mimd and params.get("DSIDE", 0) == MIMD_DSIDE_TCDM:
        line_bytes = params["MEM_LINE_BYTES"]    # the external beat of the scratchpad organization
    if lsu and params["MEM_LINE_BYTES"] != line_bytes:
        raise ValueError("Staged LSU line width differs from root configuration")
    if lsu and any(params.get(key) != value for key, value in capacity_parameters(c).items()
                   if not mimd or key.startswith("DATA_") or key == "TOHOST_ADDR"):
        raise ValueError("Staged memory capacities differ from root configuration")
    files = [directory / "rtl" / name for name in paths["filelist"].read_text().splitlines()]
    macro = {"rvv": "RVV", "gpu": "GPU_PARTITIONED", "carillon": "CARILLON", "mimd": "MIMD"}[core]
    fetch = params.get("ISSUE_SLOTS", 1) if mimd else fetch_words(KEY[core], params)
    obj = directory / "obj"
    binary = obj / ("V" + top)
    timeout = c["simulation"]["timeout_seconds"]
    harness = MIMD_HARNESS if mimd else simulation_harness(c)
    # The harness and its local includes are frozen into the run directory, so the model's build identity
    # names exactly what was compiled.
    harness_input, harness_dependencies = freeze_harness(harness, directory / "harness", ROOT)
    harness_sha256 = digest(harness_input)
    insn_addr_bits = fetch_address_bits(c) if mimd else params['INSN_ADDR']
    mimd_icache = mimd and icache_config(c)["enabled"]
    # The harnesses name the counters by the sets the model reports (o_measure_layout,
    # rtl-common/measure/counter_sets.hpp): no build flag selects a name table.
    rvv_tcdm = core == "rvv" and params.get("DSIDE", 0) == RVV_DSIDE_TCDM
    gpu_tcdm = core == "gpu" and params.get("DSIDE", 0) == GPU_DSIDE_TCDM
    if mimd:
        extra_cflags = f"{extra_cflags} -DMIMD_P={p}".strip()
        if params.get("ISSUE_SLOTS", 1) != 1:
            extra_cflags += f" -DMIMD_ISSUE_SLOTS={params['ISSUE_SLOTS']}"
        if params.get("THREADS", 1) > 1:
            extra_cflags += f" -DMIMD_T={params['THREADS']}"
        if mimd_icache:
            extra_cflags += f" -DMIMD_ICACHE=1 -DICACHE_REFILL_BYTES={params['ICACHE_REFILL_BYTES']}"
        if params.get("DSIDE", 0) in (MIMD_DSIDE_LSU, MIMD_DSIDE_PORTS):
            extra_cflags += " -DMIMD_DSIDE=1"         # the harness's external-memory mode
        elif params.get("DSIDE", 0) == MIMD_DSIDE_TCDM:
            extra_cflags += " -DMIMD_DSIDE=3"         # external memory of the L2 model
        # The harness sizes its per-core tag and counter fields from these (defaults: MIMD_FIXED).
        for name in ("LOAD_TAGS", "WB_DEPTH"):
            if params.get(name, MIMD_FIXED[name]) != MIMD_FIXED[name]:
                extra_cflags += f" -DMIMD_{name}={params[name]}"
    extra_sources = [ROOT / x for x in c["simulation"].get("extra_sources", [])]
    if harness == IDEAL_MEM_HARNESS:
        extra_sources += IDEAL_MEM_SOURCES
    # GPU: Verilator also splits large generated functions. The P8 GPU model with the SSR and FREP sources
    # otherwise has one sequential function whose g++ -O2 compile needs more than 16 GB. The split changes
    # only the C++ function boundaries, not the simulated behaviour.
    split_cfuncs = ["--output-split-cfuncs", "4000"] if core == "gpu" else []
    # External bytes of the window and of the whole program, counted at the bandwidth limiters
    # (rtl-common/lsu/CommonBwLimiter.sv, CommonBwShared.sv) and at the instruction cache's refill model through
    # their DPI report; every harness but the ideal-memory one implements it (ext_bytes_counter.hpp).
    ext_bytes = harness != IDEAL_MEM_HARNESS
    ext_define = ["+define+COMMON_EXT_BYTES_DPI"] if ext_bytes else []
    ext_cflag = " -DCOMMON_EXT_BYTES_DPI" if ext_bytes else ""
    build_command = [tool_path(c["tools"]["verilator"]), "-Wno-fatal", "-Werror-UNOPTFLAT", "-Werror-LATCH",
             "--assert", "--unroll-count", "1024", "--output-groups", "0", "--output-split", "20000", *split_cfuncs,
             "--top-module", top, *ext_define, *files, *extra_sources,
             *[f"-G{k}={v}" for k, v in params.items()], "--cc", "--exe",
             harness_input, "--build", "-j", c["simulation"]["build_jobs"],
             "--Mdir", obj, "-CFLAGS", f"-O2 -DCORE_{macro} -DMEM_LINE_BYTES={line_bytes} -DFETCH_WORDS={fetch} "
             f"-DMAIN_BYTES={main_bytes} -DINSN_ADDR_BITS={insn_addr_bits}{ext_cflag} {extra_cflags}"]
    source_key = [(s["repository_path"], s["original_sha256"], s["staged_sha256"]) for s in staged["sources"]]
    return NativeModel(command=build_command, directory=directory,
                       identity_inputs={"design": staged["design"], "staged_sources": source_key},
                       staged=staged, paths=paths, top=top,
                           params=params, obj=obj, binary=binary, timeout=timeout, harness=harness,
                           harness_sha256=harness_sha256, harness_dependencies=harness_dependencies,
                           extra_cflags=extra_cflags, extra_sources=extra_sources, line_bytes=line_bytes,
                           code_bytes=code_bytes, dmem_bytes=dmem_bytes, main_bytes=main_bytes,
                           mimd_icache=mimd_icache, rvv_tcdm=rvv_tcdm, gpu_tcdm=gpu_tcdm)


def reuse_native_model(model, model_from):
    """The binary of a recorded model (model_from) that has exactly the build identity of model."""
    return model_identity.require_reusable(model_from, model.identity, model.binary.relative_to(model.obj.parent))


def record_native_model(model, directory, pp, binary, model_from=None):
    """model.json: the build identity, which a reuse compares in full, and the binary's digest; the other
    fields describe the build for readers of the record."""
    save(directory / "model.json", {"build_identity": model.identity, "binary_sha256": digest(binary),
         "source_manifest_sha256": digest(model.paths["manifest"]), "profile_sha256": digest(pp),
         "harness_sha256": model.harness_sha256, "harness_path": str(model.harness.relative_to(ROOT)),
         "harness_dependencies": model.harness_dependencies, "extra_cflags": model.extra_cflags,
         "extra_sources": {str(x.relative_to(ROOT) if x.is_relative_to(ROOT) else x): digest(x)
                           for x in model.extra_sources},
         "model_from": str(model_from) if model_from is not None else None})


def simulate(c, row, directory, pp, *, extra_cflags="", model_from=None):
    from tools.lib.sim_results import address, output_bits, parse_log, same_kernel_measurement, validate_output
    core, n, p = row["core"], row["tasks"], c["physical_lanes"]
    mimd = core == "mimd"
    model = native_model(c, row, directory, pp, extra_cflags=extra_cflags)
    params, obj, binary, timeout = model.params, model.obj, model.binary, model.timeout
    line_bytes, code_bytes, dmem_bytes, main_bytes = model.line_bytes, model.code_bytes, model.dmem_bytes, model.main_bytes
    mimd_icache, rvv_tcdm, gpu_tcdm = model.mimd_icache, model.rvv_tcdm, model.gpu_tcdm
    if model_from is None:
        execute(model.command, directory / "build.log", timeout)
    else:
        model_from = Path(model_from)
        binary = reuse_native_model(model, model_from)
    record_native_model(model, directory, pp, binary, model_from)
    results = []
    width = rvv_software_lmul(c, n) if core == "rvv" else n // 4
    prefix = tool_path(c["tools"]["riscv_prefix"])
    # The host word has one address: TOHOST_ADDR of the main memory (memory_config.capacity_parameters), which the
    # RVV and GPU tops detect in the RTL (native_model checks their parameter) and the MIMD harness watches. Every
    # image's tohost symbol must be it, whatever its builder.
    tohost = capacity_parameters(c)["TOHOST_ADDR"]
    warm_dcache = bool(c["simulation"].get("warm_dcache"))
    for case in c["workloads"]:
        print(f"[experiment] {core} P{p} N{n} {case}", flush=True)
        requested = warmup = warmup_convention(c, core, case)
        try:
            with model_identity.recording_tools() as image_tools:
                image, count, stack = build_image(c, core, n, p, case, params, directory, prefix, width, dmem_bytes,
                                                  rvv_tcdm, warmup)
            warmup_note = None
        except WarmupDoesNotFit as error:
            # The full-shape dummy data set needs the size of the largest array: this case is measured from a
            # cold start, and its result says so.
            print(f"NOTE: {core} {case}: {error}; one-pass image (warmup none)", flush=True)
            for stale in (directory / "images").glob(f"*-{case}"):
                shutil.rmtree(stale)
            warmup, warmup_note = "none", "the dummy data set of the warm-up pass does not fit the data memory"
            with model_identity.recording_tools() as image_tools:
                image, count, stack = build_image(c, core, n, p, case, params, directory, prefix, width, dmem_bytes,
                                                  rvv_tcdm, warmup)
        built = image_conventions(image)
        if built != {"warmup": warmup, "warm_dcache": warm_dcache}:
            raise ValueError(f"{core} {case}: the image has warmup {built['warmup']} and warm_dcache "
                             f"{built['warm_dcache']}, its builder was asked for {warmup} and {warm_dcache}: {image}")
        if image_tohost(image) != tohost:
            raise ValueError(f"{core} {case}: the image's tohost is 0x{image_tohost(image):x}, the main memory's host "
                             f"word TOHOST_ADDR 0x{tohost:x}: {image}")
        d = directory / case
        d.mkdir()
        cmd = [binary,
               f"+MARK_START={address(image, 'measurement_start'):x}",
               f"+MARK_END={address(image, 'measurement_end'):x}",
               f"+MARK_THREADS={1 if core == 'rvv' else n}",
               f"+MAX_CYCLES={c['simulation']['max_cycles']}"]
        if core in ("rvv", "gpu") and icache_config(c)["enabled"]:
            cmd.append("+ICACHE_STATS")
        if mimd:
            # The other cores detect tohost in the RTL; the MIMD harness watches the store to it.
            cmd.append(f"+TOHOST={tohost:x}")
            if mimd_icache:
                cmd.append("+ICACHE_STATS")
        dump, bad_dump = d / "output.hex", d / "negative-output.hex"
        if case in registered(c):
            from workloads.compiler.build import verify_image
            compiler_digest = verify_image(image)
        execute([*cmd, f"+MEM={image / 'main.hex'}", f"+DUMP_MEM={dump}"], d / "positive.log", timeout)
        good = parse_log(d / "positive.log")
        if mimd and "issue_slots" in c:
            validate_mimd_events(case, good["measurement"], p, issue_slots(c))
        if core == "mimd" and c.get("core_overrides", {}).get("mimd", {}).get("DSIDE", 0) == 3:
            validate_tcdm_measurement(case, good["measurement"], tcdm_config(c, p)["kernel_mode"], p,
                                      issue_slots=issue_slots(c), threads=n)
        if rvv_tcdm:
            validate_tcdm_measurement(case, good["measurement"], tcdm_config(c, p, "rvv")["kernel_mode"], p,
                                      issue_slots=issue_slots(c), core="rvv", vector_elements=rvv_hardware_n(c))
        if gpu_tcdm:
            validate_tcdm_measurement(case, good["measurement"], tcdm_config(c, p, "gpu")["kernel_mode"], p,
                                      issue_slots=issue_slots(c), core="gpu", warp_slices=params.get("WARP_SLICES", 1),
                                      threads=n)
        if good["status"] != "PASS" or good["tohost"] != 1:
            raise ValueError(f"Target check failed: {d}")
        actual = output_bits(dump, image, count)
        if case in HPC_CASES:
            from workloads.compiler.hpc_build import validate_result as validate_hpc_result
            from workloads.compiler.fp64_build import validate_runtime_dump
            oracle = validate_hpc_result(image, dump)
            runtime_checks = validate_runtime_dump(image, dump)
        elif case in FP64_CASES:
            from workloads.compiler.fp64_build import validate_result as validate_fp64_result, validate_runtime_dump
            oracle = validate_fp64_result(image, actual)
            runtime_checks = validate_runtime_dump(image, dump)
        elif case in registered(c):
            from workloads.compiler.build import validate_result
            oracle = validate_result(image, actual)
        else:
            oracle = validate_output(case, actual)
        if case in CACHE_CONTROL_CASES:
            blocked_fmas = validate_cache_blocked_measurement(case, good["measurement"], good.get("gpu_kernel"))
            if c["simulation"].get("warm_dcache"):
                check_resident_cache_window(case, good.get("dcache_kernel"))
        if case in irregular_kernels.TC_CASES or case in irregular_kernels.CACHE_CASES:
            # The irregular kernels: the exact FP32 FMAs where the core counts them; on the scratchpad also the DMA
            # beats of the kernel's transfers and the external accesses of the window.
            irregular = {"checked_fp32_fmas": irregular_kernels.validate_fmas(case, good["measurement"],
                                                                             good.get("gpu_kernel"))}
            if case in irregular_kernels.TC_CASES:
                tc = tcdm_config(c, p, core)
                irregular.update(irregular_kernels.validate_tcdm_window(
                    case, good["measurement"], image, core=core, p=p, threads=1 if core == "rvv" else n,
                    beat_bytes=tc["backing"]["refill_bytes_per_cycle"], issue_slots=issue_slots(c),
                    vector_elements=rvv_hardware_n(c) if core == "rvv" else None,
                    warp_slices=params.get("WARP_SLICES", 1) if core == "gpu" else None))
        execute([*cmd, f"+MEM={image / 'main_bad.hex'}", f"+DUMP_MEM={bad_dump}"],
                d / "negative.log", timeout, expected=1)
        bad = parse_log(d / "negative.log")
        negative_status = 0x40000001 if case in HPC_CASES else (0x40000000 | count)
        if (bad["status"] != "FAIL" or bad["tohost"] != negative_status or
                not same_kernel_measurement(good["measurement"], bad["measurement"]) or
                output_bits(bad_dump, image, count) != actual):
            raise ValueError(f"Negative control failed: {d}")
        if case in registered(c):
            verify_image(image, compiler_digest)
        if case == MAIN_MEMORY_PROBE:
            # The probe must fail on a harness whose data port reads its own array without the code region (1)
            # or drops the top bit of its address (2).
            short = [x if not str(x).startswith("+MAX_CYCLES=") else f"+MAX_CYCLES={max(10 * good['cycles'], 100000)}"
                     for x in cmd]
            for mutant in (1, 2):
                log = d / f"mutant{mutant}.log"
                execute([*short, f"+MEM={image / 'main.hex'}", f"+MAIN_MEMORY_MUTANT={mutant}",
                         f"+DUMP_MEM={d / f'mutant{mutant}-output.hex'}"], log, timeout, expected="nonzero")
                if re.search(r"tohost=0x0*1 PASS", log.read_text()):
                    raise ValueError(f"Main-memory mutant {mutant} survived: {d}")
        if case in FP64_CASES:
            validate_runtime_dump(image, bad_dump, expected_status=negative_status)
        if case in HPC_CASES:
            from workloads.compiler.hpc_build import verify_image as verify_hpc_image
            verify_hpc_image(image)
        result = {"row": row_name({"physical_lanes": p, **row}), "core": core, "physical_lanes": p, "tasks": n,
                  "case": case,
                  "memory_line_bytes": line_bytes,
                  "code_bytes": code_bytes, "data_bytes": dmem_bytes, "main_bytes": main_bytes,
                  "fetch_reach": memory_map(c)["fetch_reach"],
                  # The common banked register file of the row's core (None on MIMD: private register files).
                  **{key: (value if core in COMMON_RF_CORES else None) for key, value in (
                      ("rf_banks", c["rf"]["banks"]), ("rf_bank_read_ports", c["rf"]["bank_read_ports"]),
                      ("rf_bank_write_ports", c["rf"].get("bank_write_ports", 1)),
                      ("rf_collector_mode", collector_config(c)[0]),
                      ("rf_collector_depth", collector_config(c)[1]))},
                  "rf_topology": rf_topology({**c, "architectures": [core]}), "rf_storage": rf_storage(c),
                  "rf_rvv_stream_result_slots": rvv_stream_result_slots(c),
                  "rvv_compact_exec_requested": bool(params.get("COMPACT_EXEC_PAYLOAD", 0)) if core == "rvv" else None,
                  "rvv_special_buffers_requested": bool(params.get("RF_SPECIAL_BUFFERS", 0)) if core == "rvv" else None,
                  "status": "PASS", "warmup": built["warmup"], "warmup_requested": requested,
                  **({"warmup_note": warmup_note} if warmup_note else {}),
                  "cycles": good["cycles"], **good["measurement"],
                  "oracle": oracle, "negative_control": "PASS", "stack_bound_bytes": stack,
                  **({"gpu_kernel_events": good["gpu_kernel"]} if "gpu_kernel" in good else {}),
                  "elf_sha256": digest(image / "program.elf"), "output_sha256": digest(dump),
                  # Every tool the image build ran (model_identity.recording_tools): version and executable digest.
                  "image_tools": model_identity.tools(image_tools)}
        if "organization" in row:
            # A comparison row: the organization and the named deviations its configuration was resolved with.
            result.update(organization=row["organization"], deviations=row["deviations"])
        if "ext_read_bytes" in good["measurement"]:
            # The window's external data-side bytes per cycle and the configured limit (None: no limit).
            result["external_memory"] = window_record(
                good["measurement"], bandwidth_limit(c, mimd_dside(c) if mimd else None), line_bytes,
                params.get("ICACHE_REFILL_BYTES", 0) if params.get("ICACHE", params.get("ICACHE_ENABLE", 0)) else 0)
        if rvv_tcdm:
            result.update(rvv_dside=RVV_DSIDE_TCDM, tcdm=tcdm_config(c, p, "rvv"), tcdm_sources=1)
        if gpu_tcdm:
            result.update(gpu_dside=GPU_DSIDE_TCDM, tcdm=tcdm_config(c, p, "gpu"), tcdm_sources=p // 4)
        if params.get("DSIDE", 0) == 2:
            sources = 1 if core == "rvv" else (p // 4 if core == "gpu" else p)
            result["dside"] = {"mode": 2, "sources": sources, "source_bytes": 4*p//sources,
                "ports": mimd_port_count(c), "port_bytes": line_bytes,
                "core_port_bytes_per_cycle": 4*p, "backing_read_bytes_per_cycle": line_bytes,
                "backing_write_bytes_per_cycle": line_bytes,
                "warm_dcache": built["warm_dcache"],
                "performance_scope": "Port organization and backing width both vary; no equal-area claim."}
        if cache_config(c, line_bytes)["enabled"]:
            result.update(cache=cache_config(c, line_bytes), cache_events=good.get("dcache"),
                          cache_kernel_events=good.get("dcache_kernel"))
        if core in ("rvv", "gpu") and icache_config(c)["enabled"]:
            result.update(icache=icache_config(c), icache_events=good.get("icache"),
                          icache_kernel_events=good.get("icache_kernel"))
            if core == "rvv":
                result["icache_core_events"] = good.get("icache_core")
        if mimd:
            result["threads_per_core"] = params.get("THREADS", 1)
            if mimd_icache:
                stats = re.search(r"^\[icache\] (\{.*\})$", (d / "positive.log").read_text(), re.M)
                result.update(icache=icache_config(c), icache_events=json.loads(stats[1]) if stats else None,
                              icache_kernel_events=good.get("icache_kernel"))
            if params.get("DSIDE", 0):
                result.update(mimd_dside=params["DSIDE"], warm_dcache=built["warm_dcache"])
            if params.get("DSIDE", 0) == MIMD_DSIDE_TCDM:
                result["tcdm"] = tcdm_config(c, p)
        if case in CACHE_CONTROL_CASES:
            # The blocking taken from the scratchpad kernel, and the FMA count checked in the window.
            result["cache_blocked"] = {**json.loads((image / "blocking.json").read_text()),
                                       "checked_fp32_fmas": blocked_fmas}
        if case in irregular_kernels.TC_CASES or case in irregular_kernels.CACHE_CASES:
            # The checked counts; on the scratchpad also the tile rule's record (tiles.json).
            result["irregular"] = {**(json.loads((image / "tiles.json").read_text())
                                      if (image / "tiles.json").exists() else {}), **irregular}
        if case in FP64_CASES:
            result.update(precision="binary64", fp64_resources=row["profile"]["fp_resources"],
                          runtime_checks=runtime_checks,
                          fp64_issue_scope=row["profile"]["root_configuration"]["fp64_issue_scope"],
                          compiler_manifest=str(image / "compiler_manifest.json"),
                          compiler_manifest_sha256=digest(image / "compiler_manifest.json"))
        elif case in registered(c):
            compiler_manifest = image / "compiler_manifest.json"
            ir = json.loads((image / "canonical_ir.json").read_text())
            result.update(compiler_manifest=str(compiler_manifest),
                          compiler_manifest_sha256=digest(compiler_manifest),
                          workload_definition_sha256=experiment_config.digest(
                              load_manifest(case, c["workload_definitions"])),
                          canonical_ir_sha256=digest(image / "canonical_ir.json"),
                          arithmetic=ir.get("arithmetic", {}))
        if core == "rvv" and rvv_hardware_n(c) != p:
            result.update(rvv_hardware_n=rvv_hardware_n(c), rvv_vlen_bits=32 * rvv_hardware_n(c),
                          rvv_dlen_bits=32 * p, rvv_chime=rvv_hardware_n(c) // p)
        if "issue_events" in good:
            result["issue_events"] = good["issue_events"]
        for key in ("frep_events", "frep_kernel_events"):
            if key in good:
                result[key] = good[key]
        if "issue_slots" in c:
            result.update(issue_slots=issue_slots(c), issue_scope=issue_record(c)["issue_scope"][core],
                          issue_pairing="load_or_store_plus_fp", backend_decouple=params.get("BACKEND_DECOUPLE", 1))
        save(d / "result.json", result)
        results.append(result)
    # Only remove the model created by this invocation, after all checks passed.
    if not c["simulation"]["keep_model"] and model_from is None:
        shutil.rmtree(obj)
    return results


def synth_command(c, core, pp, directory):
    command = [sys.executable, str(ROOT / "tools/synthesis/run_yosys_synth.py"), "--design", core,
            "--profile", str(pp), "--top-mode", "core", "--flow", c["synthesis"]["flow"],
            "--yosys", tool_path(c["tools"]["yosys"]), "--opensta", tool_path(c["tools"]["opensta"]),
            "--liberty", str((ROOT / c["tools"]["liberty"]).resolve()),
            "--timeout-sec", str(c["synthesis"]["timeout_seconds"]), "--out-dir", str(directory / "synthesis")]
    if "techmap_strategy" in c["synthesis"]:
        command += ["--techmap-strategy", c["synthesis"]["techmap_strategy"]]
    return command + synth_macro_options(c)


def synth_macro_mode(c):
    """The macro mode of every synthesis of configuration c, and of every tool that lists or stages its macros
    (tools/synthesis/list_sram_macros.py, stage_sources.py): synthesis.macro_mode (default SYNTH_MACRO_MODE), with
    "sram" becoming "sram-rf" when rf.storage is "sram" (the register-file arrays are macros too)."""
    mode = c["synthesis"].get("macro_mode", SYNTH_MACRO_MODE)
    return "sram-rf" if mode == "sram" and rf_storage(c) == "sram" else mode


def synth_macro_options(c, root=ROOT):
    """The macro options of every synthesis run of configuration c: its macro mode (synth_macro_mode) and the
    configured measured-macro table (synthesis.macro_area_table, a path in the repository or snapshot at root)."""
    options = ["--macro-mode", synth_macro_mode(c)]
    if c["synthesis"].get("macro_area_table") is not None:
        options += ["--macro-area-table", str((Path(root) / c["synthesis"]["macro_area_table"]).resolve())]
    return options


def fp64_report(c):
    """The FP64 lines of the check/plan report of one configuration (nothing without FP64 hardware)."""
    resources = resolve_fp_resources(c.get("fp_resources"), c["physical_lanes"])
    if not resources["configuration"]["enabled"]:
        return
    print("FP64 DEVELOPMENT: actual mixed-precision RTL; directed qualification, not full ISA or timing closure.")
    print("GPU FMA resources are partition-local; FP64 DIV/SQRT is one core-shared pool."
          if gpu_divsqrt_shared(resources) else
          "GPU compute resources are partition-local; no cross-partition arithmetic sharing.")
    if "issue_slots" in c:
        print("FP64 backend overlap follows the decoupled backend and architecture eligibility; "
              "load_policy is not a general nonblocking-D guarantee.")
    else:
        print("D adapters are conservatively blocking; load_policy is not a cross-core nonblocking-D guarantee.")
    print("These are physical instance counts, not measured application throughput or timing.")
    print(json.dumps({"fp_resources": resources,
                      "rvv_e64_capacity": [
                          {"vl": n, "vlen_bits": rvv_hardware_n(c) * 32,
                           "minimum_integer_lmul": rvv_fp64_lmul_or_none(n, c["physical_lanes"], hardware_elements=rvv_hardware_n(c))}
                          for n in c["task_counts"]],
                      "bank_bandwidth_reference": (
                          rf_fma_supply_limit(c["rf"]["banks"], c["rf"]["bank_read_ports"],
                                              c["rf"].get("bank_write_ports", 1))
                          if c["rf"]["mode"] == "banked" else None),
                      "simulation_available": True,
                      "synthesis_available": True}, indent=2))


def hardware_summary(c, sims):
    """The hardware lines of the check/plan report of one configuration and its simulation rows."""
    resources = resolve_fp_resources(c.get("fp_resources"), c["physical_lanes"])
    print(f"P={c['physical_lanes']}, N={c['task_counts']}, LSU line={memory_line_bytes(c)} B; RF={c['rf']['mode']}, load={c['load_policy']}")
    m = memory_map(c)
    print(f"Main memory: {m['main_bytes']} B (code region {m['code_bytes']} B at 0, data region "
          f"{m['data_bytes']} B at 0x{m['data_base']:x}; fetch reach {m['fetch_reach']}; not the LSU "
          "transaction width).")
    print("Arithmetic=PORTABLE_RTL/COMMON_RM_FLAGS, FP32 FMA=IEEE binary32 (tininess after rounding), "
          "K=0, MAX_LMUL=8; RF 32-bit words, "
          f"{c['rf']['bank_read_ports']}R/{c['rf'].get('bank_write_ports', 1)}W per bank")
    p = c['physical_lanes']
    for row in sims:
        if row["core"] == "rvv" and "rvv_int_div_units" in row["profile"]["root_configuration"]:
            units = row["profile"]["root_configuration"]["rvv_int_div_units"]
            print(f"RVV integer divide: {units} sequential divider unit(s) for {p} lanes "
                  "(rvv_int_div_units; default one per four lanes); a divide beat takes "
                  f"{-(-p // units)} round(s) of SEW + 4 cycles.")
            break
    ingress = (f"RVV {3*p}R/{p}W, GPU {6*p}R/{2*p}W, Carillon {3*(p+1)}R/{p+1}W"
               if resources["configuration"]["enabled"] else f"{3*p}R/{p}W")
    if "issue_slots" in c:
        print(f"Instruction admission: {issue_slots(c)} slot(s); one LOAD/STORE plus one FP32/FP64 "
              "operation is the dual pairing class; dependencies and backend resources still apply.")
        for row in sims:
            fabrics = row["profile"]["root_configuration"]["issue_rf_fabrics"]
            if row["core"] in fabrics:
                print(f"RF clients {row['core']} N={row['tasks']}: "
                      + json.dumps(fabrics[row["core"]], sort_keys=True))
        if "mimd" in c["architectures"]:
            print("MIMD uses private register files; common banked-RF client counts do not apply.")
    else:
        print(f"RF logical ingresses={ingress}; "
              f"physical bank ports={c['rf']['banks']*c['rf']['bank_read_ports']}R/"
              f"{c['rf']['banks']*c['rf'].get('bank_write_ports', 1)}W (aggregate capability, not conflict-free bandwidth).")
    collector_mode, collector_depth = collector_config(c)
    print(f"Operand collection={collector_mode}, depth={collector_depth}; "
          f"native delivery groups: RVV {c['physical_lanes']}, GPU 4, Carillon 1 lanes.")
    if collector_mode == "decoupled":
        if resources["configuration"]["enabled"]:
            print("FP64 pairs two physical32-bit words per value; adapter progress/storage are separately counted, "
                  "not the old FP32-only collector equality claim.")
        else:
            print(f"Ordinary FP operand budget={3*c['physical_lanes']*collector_depth*32} bits/core; "
                  "special-access buffers, metadata and native execution/writeback state are separate.")
        print(f"RVV streaming result reservations={rvv_stream_result_slots(c)} slots, "
              "independent of operand depth; released on physical write ACK.")
    else:
        print("Legacy RVV collection is architecture-owned; RF temporary storage is NOT equalized.")
    if "rvv_compact_exec" in c["rf"]:
        print(f"RVV compact execution payload requested={c['rf']['rvv_compact_exec']}; "
              "same registered boundary; special-access snapshots remain separately counted.")
    if "rvv_special_buffers" in c["rf"]:
        print(f"RVV role-sized special buffers={c['rf']['rvv_special_buffers']}; "
              "byte-enabled preservation, local index/merge tiles, full VS2 cross-element source buffer.")
    net = rf_topology(c)
    print(f"Register-file storage: {rf_storage(c)} (synthesis macro mode {synth_macro_mode(c)}).")
    if net is None:
        print("Register files: the MIMD cores' private files (no common banked RF, no RF network).")
        return
    print(f"RF networks: read={net['read_network']}, write={net['write_network']}, mapping={net['mapping']}"
          f"{', groups=' + str(net['network_groups']) if net['network_groups'] != 1 else ''}. "
          "Legal lower bank bandwidth stalls requests; "
          "it does not change the arithmetic group or promise peak throughput.")


def configuration_groups(rows):
    """The distinct configurations of plan rows, in plan order, each with its rows (an archived experiment: one)."""
    groups = []
    for row in rows:
        for config, members in groups:
            if config is row["config"] or config == row["config"]:
                members.append(row)
                break
        else:
            groups.append((row["config"], [row]))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "plan", "sim", "synth"))
    experiment_config.add_selection(parser)
    parser.add_argument("--reuse-model-root", type=Path,
                        help="For sim only: reuse a model of this run only when the build identity recorded in its "
                             "model.json (every input of its build, tools/lib/model_identity.py) is the same")
    args = parser.parse_args()
    try:
        if args.reuse_model_root is not None and args.action != "sim":
            raise ValueError("--reuse-model-root is supported only for sim")
        c = validate(experiment_config.view(args.config, args.experiment))
        sims, synths = plan(c), plan(c, True)
        if not sims or not synths:
            raise ValueError("the plan has no rows: nothing would run")
        groups = configuration_groups(sims)
        printed = []
        for config, _ in groups:
            for notice in notices(config):
                if notice not in printed:
                    printed.append(notice)
                    print(notice, file=sys.stderr)
        if args.action in ("check", "plan"):
            if not comparison(c):
                fp64_report(c)
            print(f"Configuration valid: {args.config.resolve()}")
            if comparison(c):
                print(f"Comparison experiment on organization {c['organization']}: {len(sims)} rows, each resolved "
                      "by tools/lib/fair_point.py (the configuration of a row: \"config\" in the plan)")
            print(f"Simulation: {len(sims)} models, {sum(len(row['config']['workloads']) for row in sims)} workloads "
                  "(+ negative controls)")
            print(f"Synthesis: {len(synths)} distinct hardware points; RVV software LMUL points deduplicated")
            for config, rows in groups:
                if comparison(c):
                    print(f"Row {', '.join(row_name(row) for row in rows)}:")
                    fp64_report(config)
                hardware_summary(config, rows)
            if args.action == "plan":
                shown = lambda rows: [row if comparison(c) else {k: v for k, v in row.items() if k != "config"}
                                      for row in rows]
                print(json.dumps({"simulation": shown(sims), "synthesis": shown(synths)}, indent=2))
            return 0
        for config, _ in groups:
            preflight(config, args.action)
        out = new_run_directory(ROOT, args.action)
        print(f"[experiment] output: {out}", flush=True)
        recording = experiment_config.recording(args.config)
        if args.action == "sim":
            bench_log.start(out, recording)
        # Run records name the experiment (a frozen single-experiment copy: its file name).
        name = args.experiment or json.loads(args.config.read_text()).get("experiment") or args.config.stem
        save(out / "experiment.json", c)
        shutil.copy2(args.config, out / "experiment_source.json")
        m = {"status": "RUNNING", "action": args.action, "commercial_eda_used": False,
             "config_source": str(args.config.resolve()), "experiment": args.experiment,
             "config_sha256": digest(out / "experiment.json"),
             "config_source_sha256": digest(out / "experiment_source.json"),
             "base_profile_sha256": experiment_config.digest(base_profile(c)),
             "runner_sha256": digest(Path(__file__)), "results": []}
        save(out / "manifest.json", m)
        try:
            for row in sims if args.action == "sim" else synths:
                config = row["config"]
                d = out / row_name(row)
                d.mkdir()
                pp = d / "profile.json"
                save(pp, row["profile"])
                if comparison(c):
                    # The row's resolved configuration: a frozen single-row copy that reruns the row by itself.
                    save(d / "experiment.json", config)
                load_profile(pp)
                print(f"[experiment] {args.action}: {d.name} (logs: {d})", flush=True)
                if args.action == "sim":
                    reuse = args.reuse_model_root / d.name if args.reuse_model_root else None
                    if reuse is not None and not (reuse / "model.json").exists():
                        reuse = None
                    for result in simulate(config, row, d, pp, model_from=reuse):
                        m["results"].append(result)
                        bench_log.record(d / result["case"], recording, result["core"], name, result["case"],
                                         result["row"], result["cycles"],
                                         raw_summary=f"total_cycles={result['cycles']} kernel_span_cycles="
                                                     f"{result.get('kernel_span_cycles', '')} PASS")
                    if comparison(c):
                        # The realized conventions: a fallback to the one-pass image (WarmupDoesNotFit) ends the run.
                        one_convention({f"{result['row']} {result['case']}": result["warmup"]
                                        for result in m["results"]})
                else:
                    # One timeout for each Yosys and STA step, plus wrapper margin.
                    execute(synth_command(config, row["core"], pp, d), d / "synthesis.log",
                            2*config["synthesis"]["timeout_seconds"] + 120)
                    summary = d / "synthesis/reports/summary.csv"
                    with summary.open() as stream:
                        metrics = list(csv.DictReader(stream))
                    area = d / f"synthesis/reports/{KEY.get(row['core'], row['core'])}_area.json"
                    m["results"].append({"row": row_name(row), "core": row["core"], "tasks": row["tasks"],
                        "status": "PASS", "summary": str(summary), "metrics": metrics,
                        **({"area": json.loads(area.read_text())} if area.is_file() else {}),
                        "note": "PASS means flow completion, not timing closure; inspect WNS/timing_met."})
                save(out / "manifest.json", m)
            check_results_complete(sims if args.action == "sim" else synths, m["results"], args.action)
            m["status"] = "PASS"
            if args.action == "sim":
                write_cycles(out / "cycles.csv", m["results"])
        except BaseException as error:
            m.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAIL", error=str(error))
            raise
        finally:
            m["finished_utc"] = datetime.now(timezone.utc).isoformat()
            save(out / "manifest.json", m)
        publish_success(ROOT, out, args.action)
        print(f"[experiment] PASS: {out / 'manifest.json'}", flush=True)
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[experiment] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
