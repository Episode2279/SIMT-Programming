"""Base core-parameter profile of a physical lane count P (P4, P8 or P16).

These are fixed RTL parameters, not experiment settings. Every P-dependent value
is derived from P here; run_experiment.profile_for then applies the selected
experiment's memory, RF, timing, task-count and FP64 settings on top.
"""

# P4 re-measures the archived P4 configurations on the current RTL; P8/P16 are the design space.
LANES = (4, 8, 16)


def base_profile(p):
    if p not in LANES:
        raise ValueError(f"No base profile for physical_lanes={p}")
    line = 4 * p  # Scaled default; experiments set memory.line_bytes explicitly.
    return {
        "name": f"threeway-p{p}-scaled-memory-20260924",
        "description": f"P{p} implementation profile: RVV 1x{p}, GPU {p // 4}x4 independent partitions, "
                       f"Carillon {p} independent issue slots; {p} LSU address lanes and {line}-byte lines. "
                       "Not a declaration of qualification or timing closure.",
        "timing": {
            "clock_period_ns": 2,
            "clock_uncertainty_ns": 0.05,
            "clock_transition_ps": 20,
            "input_delay_ns": 0.1,
            "input_transition_ps": 20,
            "output_delay_ns": 0.1,
            "output_load_ff": 1,
        },
        "memory": {
            "global_line_bytes": line,
            "external_read_cycles": 1,
            "global_mem_latency_parameter": 1,
            "include_global_and_instruction_arrays_in_core_area": False,
            "gpu_shared_memory_bytes_included_as_logic": 0,
            "note": "Scaled-width common service: one active group, four waiting groups, line bytes=4P. "
                    "Wider lines change coalescing granularity; not P/4 parallel memory engines and not "
                    "guaranteed linear sustained throughput. Same total memory capacity and external read latency.",
            "request_lanes": p,
            "request_queue_depth": 4,
            "active_request_groups": 1,
            "response_slots": 1,
        },
        "designs": {
            "rvv": {
                "core_params": {
                    "INSN_ADDR": 16,
                    "DATA_ADDR": 16,
                    "INSN_MEM_DEPTH": 16384,
                    "DATA_MEM_DEPTH": 16384,
                    "VECTOR_LANES": p,
                    "MAX_LMUL": 8,
                    "EXTERNAL_MEM": 1,
                    "ENABLE_VECTOR_INT_DIV": 0,
                    "ENABLE_VECTOR_PERMUTE": 0,
                    "ENABLE_ZVFHMIN": 0,
                    "ENABLE_ZVFBFMIN": 0,
                    "ENABLE_ZVFBFWMA": 0,
                    "AGNOSTIC_WRITE_ONES": 0,
                    "TRACE_ENABLE": 0,
                    "DEBUG_ENABLE": 0,
                    "GLOBAL_MEM_LATENCY": 1,
                    "VECTOR_EXP_PIPE_STAGES": 6,
                    "MEM_QUEUE_DEPTH": 4,
                    "MEASURE_ENABLE": 0,
                    "MEM_LINE_BYTES": line,
                },
                "package_params": {
                    "RVV_MAX_HW_LANES": p,
                    "RVV_MAX_LMUL": 8,
                },
            },
            "simd": {
                "core_params": {
                    "THREAD_NUM": p,
                    "COMPUTE_CREDITS": 0,
                    "ISSUE_LANES": p,
                    "FETCH_WIDTH": p,
                    "QUEUE_DEPTH": p,
                    "EXEC_UNIT_NUM": p,
                    "EXEC_LATENCY": 4,
                    "INSN_ADDR": 16,
                    "DATA_ADDR": 16,
                    "REG_ADDR": 5,
                    "XLEN": 32,
                    "INSN_MEM_DEPTH": 16384,
                    "DATA_MEM_DEPTH": 16384,
                    "DMEM_BANKS": 4,
                    "SYNC_IMEM_READ": 1,
                    "FETCH_RESP_DEPTH": 2,
                    "SYNTH_BRAM_DMEM": 1,
                    "SCHED_MEM_AWARE": 0,
                    "TRACE_ENABLE": 0,
                    "DEBUG_ENABLE": 0,
                    "RF_WRITE_THROUGH": 0,
                    "FIXED_RF_READS": 1,
                    "AREA_OPT_FORWARDING": 1,
                    "TIMING_OPT_DISPATCH": 0,
                    "TIMING_OPT_BRANCH_PREDICT": 0,
                    "TIMING_OPT_FP_LAUNCH": 1,
                    "ENABLE_FDIV_PIPE": 1,
                    "TIMING_OPT_EXP_STAGE_SPLIT": 1,
                    "TIMING_OPT_STORE_PENDING": 1,
                    "TIMING_OPT_LOAD_RETURN": 1,
                    "GLOBAL_MEM_LATENCY": 1,
                    "EXTERNAL_MEM": 1,
                    "MEM_QUEUE_DEPTH": 4,
                    "MEASURE_ENABLE": 0,
                    "MEM_LINE_BYTES": line,
                },
                "package_params": {},
            },
            "gpu": {
                "core_params": {
                    "LANES": 4,
                    "SLICE_COUNT": 1,
                    "INSN_ADDR": 16,
                    "DATA_ADDR": 16,
                    "REG_ADDR": 5,
                    "XLEN": 32,
                    "INSN_MEM_DEPTH": 16384,
                    "DATA_MEM_DEPTH": 16384,
                    "MEM_QUEUE_DEPTH": 4,
                    "GLOBAL_MEM_LATENCY": 1,
                    "EXTERNAL_MEM": 1,
                    "MEASURE_ENABLE": 0,
                    "PARTITIONS": p // 4,
                    "MEM_LINE_BYTES": line,
                },
                "package_params": {},
                "core_top": "Gpu_partitionedCore",
                "filelist": "GPU-RTL/filelist_pwidth.f",
            },
        },
        "arithmetic": {
            "backend": "PORTABLE_RTL",
            "fma_semantics": "COMMON_RM_FLAGS",
        },
        "compute_alignment": {
            "contract": "common numerical/primitive timing contract of 2026-09-14 (rtl-common/fp, rtl-common/int)",
            "qualification": "PWIDTH_IMPLEMENTATION_CANDIDATE",
            "scope": "Reuse common numerical/primitive timing contract; physical lane, reduction-node and "
                     "memory-width counts overridden explicitly below. No commercial tools required.",
            "remaining": [
                "qualification results are recorded outside the profile",
                "mapped P4 equivalence and P8/P16 QoR not implied by profiles",
            ],
        },
        "completion": {
            "mode": "NATIVE",
            "compute_credits": 0,
            "equal_capacity": False,
            "note": "Native finite completion; per-partition GPU buffering and architecture-owned state "
                    "are counted, not forced equal.",
        },
        "load_policy": "BLOCKING",
        "width_scaling": {
            "physical_lanes": p,
            "shared_control_lanes": {
                "rvv": p,
                "gpu": 4,
                "carillon": 1,
            },
            "gpu_partitions": p // 4,
            "task_positions": p,
            "main_fma": p,
            "exp": p,
            "convert": p,
            "helper": p,
            "integer_alu": p,
            "integer_multiplier": p,
            "iterative_controllers": p,
            "reduction_add_nodes": p - 1,
            "register_budget": "Native architectural state; not equal RF bits or area.",
            "gpu_collective": "Global tagged collective across partitions; launch group remains four lanes.",
            "commercial_eda_authorized": False,
        },
    }


def fetch_words(core, params):
    """Instruction words the external-memory harness serves per cycle (all fetch ports)."""
    if core == "rvv":
        # With the instruction cache the port reads one refill beat (rtl-common/icache).
        return (params.get("ICACHE_REFILL_BYTES", 16) // 4 if params.get("ICACHE_ENABLE")
                else params.get("ISSUE_SLOTS", 1))
    if core in ("simd", "carillon"):
        return params["FETCH_WIDTH"]
    # GPU: one instruction-buffer fetch port per partition; 4 is the RTL default FETCH_IBUF_WIDTH.
    return params["PARTITIONS"] * params.get("FETCH_IBUF_WIDTH", 4)
