"""Architectural instruction admission width of the three current execution models.

One slot is the decoupled baseline. Two slots admit one memory operation and
one FP operation, including FP32 and FP64. Execution beats and collector
replays are not new instruction admissions. Omitting the axis preserves the
resolved parameters of archived experiments.
"""

ARCHITECTURES = ("rvv", "gpu", "mimd")
SCOPES = {"rvv": "scalar frontend", "gpu": "partition", "mimd": "physical core"}


def check_issue_slots(value):
    if type(value) is not int or value not in (1, 2):
        raise ValueError("issue_slots must be the integer 1 or 2")
    return value


def issue_slots(config):
    """Resolve the axis; legacy experiments implicitly have one slot."""
    value = check_issue_slots(config.get("issue_slots", 1))
    if "issue_slots" in config:
        unknown = set(config["architectures"]) - set(ARCHITECTURES)
        if unknown:
            raise ValueError("issue_slots applies only to rvv, gpu and mimd; unsupported: "
                             + ", ".join(sorted(unknown)))
    return value


def issue_parameters(config, core):
    """Emit explicit axis values only for selected architectures."""
    slots = issue_slots(config)
    if "issue_slots" not in config or core not in config["architectures"]:
        return {}
    return {"ISSUE_SLOTS": slots}


def issue_record(config):
    """Describe the configured admission budget, not a qualification result."""
    return {"issue_slots": issue_slots(config),
            "issue_scope": {core: SCOPES[core] for core in config["architectures"]},
            "issue_pairing": "load_or_store_plus_fp",
            "issue_counting": "new architectural instructions; excludes replay and execution beats"}


def validate_mimd_events(case, metrics, p, slots):
    """Validate same-window admissions and actual fused launches independently.

    Frontend cycles are summed over physical cores, unlike kernel wall cycles.
    Exact work counts apply only to the named classic FP32 kernels below.
    """
    import re
    slots = check_issue_slots(slots)
    single, dual = metrics["frontend_single_cycles"], metrics["frontend_dual_cycles"]
    instructions = metrics["frontend_instructions"]
    capacity = p * metrics["kernel_span_cycles"]
    if (min(single, dual, instructions) < 0 or instructions != single + 2 * dual or
            single + dual > capacity or (slots == 1 and dual)):
        raise ValueError("invalid MIMD architectural admission counts")
    pairs = [metrics[name] for name in ("dual_load_fp32", "dual_store_fp32",
                                      "dual_load_fp64", "dual_store_fp64")]
    if min(pairs) < 0 or sum(pairs) != dual:
        raise ValueError("MIMD pair classes do not match dual admission count")
    fused, fp32, fp64 = (metrics[name] for name in
                         ("backend_fp32_fma_ops", "backend_fp32_ops", "backend_fp64_ops"))
    if not (0 <= fused <= fp32 and 0 <= fp64 and fp32 + fp64 <= capacity):
        raise ValueError("MIMD backend launches exceed the shared per-core compute admission capacity")
    expected = None
    if match := re.fullmatch(r"gemm(\d+)(?:pk\d+|tc(?:s|f|sf)?)?", case):
        expected = int(match[1]) ** 3
    elif match := re.fullmatch(r"axpy(\d+)(?:t|tc(?:s|sf)?)?", case):
        expected = int(match[1])
    if expected is not None and fused != expected:
        raise ValueError(f"{case}: expected {expected} actual FP32 FMA launches, got {fused}")
    return {"admission_count_identity": "PASS", "pair_class_identity": "PASS",
            "fp32_fma_expected": expected, "scope": "kernel marker window"}


def banked_rf_clients(core, params, fp64):
    """Actual 32-bit fabric clients, distinct from physical SRAM bank ports.

    GPU temporal beats widen the collector. FP64 adds no fabric client on the GPU: its f registers are 32-bit
    words and a double is an even/odd register pair, whose odd word uses free collector items and the lane's
    existing ingresses, so FP32 and FP64 builds have the same one fabric. MIMD private register files are
    outside this accounting.
    """
    # The GPU always has the split FP load write channel and the memory admission unit.
    split = core == "gpu" or bool(params.get("RF_SPLIT_WRITES", 0))
    bank_ports = {"banks": params["RF_BANKS"],
                  "read_ports_per_bank": params["RF_BANK_READ_PORTS"],
                  "write_ports_per_bank": params["RF_BANK_WRITE_PORTS"]}
    if core == "rvv":
        p = params["VECTOR_LANES"]
        fabrics = {"vector": {"read_clients": (3 + bool(params.get("RVV_DCP_STORE", 0))) * p,
                               "write_clients": (2 if split else 1) * p}}
    elif core == "gpu":
        p = params["PARTITIONS"] * params["LANES"]
        beats = max(1, params.get("WARP_SLICES", 1))
        memory_backend = True
        channels = 2 if split else 1
        fabrics = {"low": {"read_clients": (3 * beats + memory_backend) * p,
                             "write_clients": channels * p}}
    else:
        raise ValueError("Banked RF client accounting supports rvv and gpu only")
    return {"fabrics": fabrics, "physical_ports_per_fabric": bank_ports,
            "read_clients": sum(x["read_clients"] for x in fabrics.values()),
            "write_clients": sum(x["write_clients"] for x in fabrics.values()),
            "scope": "32-bit logical fabric clients; excludes private scalar register files"}
