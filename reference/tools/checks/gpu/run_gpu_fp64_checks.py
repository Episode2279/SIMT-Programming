#!/usr/bin/env python3
"""RV32D GPU full-core black-box correctness and FP64 resource checks.

Every case builds tests/rtl/gpu_fp64_core_tb.sv (Gpu_partitionedCore with ENABLE_FP64) and runs the
built-in numeric program with its fault/reset/negative controls and the illegal odd-specifier variants
(ODD_*: an odd register in a double position of every D instruction class must halt-drain without a
memory side effect), plus the assembled programs tests/rtl/gpu_fp64_mix.S (D instructions beside FP32
arithmetic, loads and integer work, so that the fair front-end modes act beside D instructions),
tests/rtl/gpu_fp64_pair.S (the register-pair rules: FLD/FSD, FP32 access to either word of a pair, every
conversion, and the hazards of the odd word), tests/rtl/gpu_fp64_issue.S and tests/rtl/gpu_fp64_start.S (the
unit start priority: in the last stream of each partition FCVT.D.W/FCVT.D.WU, without an FP source, a FENCE,
the host-port store and a halt, beside streams that keep the FP32 FMA pipeline busy; each must start within
the testbench's START_BOUND cycles of its first offer; the images of START_WAITERS run one class alone each),
each with its own negative control. FP64 uses register pairs: a double is in {f[r+1], f[r]} of an even register r. The cases are the three original resource cases, the fair modes
off/dual/dualk4/wb/wbfull at P4 and P8 (11-08), wbfull with four slices per warp
(wbfull4, WARP_SLICES 4, 11-09), and the core-shared FP64 DIV/SQRT pool (fp_resources pool_scope
core_shared). The physical unit audit counts the FP64 FMA pipes and the
DIV/SQRT workers in the elaborated tree: FMA per partition; DIV/SQRT per partition, or one pool per
core with DIV_SHARED.
"""
from __future__ import annotations
# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import threading
from tools.lib import experiment_config

ROOT = Path(__file__).resolve().parents[3]
# Since the 11-07 pruning the GPU has only the banked FP RF and the instruction-buffer front end:
# these are the former *_ibuf cases; the private-RF and single-entry-fetch cases were archived.
CASES = {
    "standard": dict(SLICES=1, BANKS=8, READ_PORTS=3, WRITE_PORTS=1, FMA_UNITS=1, DIV_UNITS=1),
    "conflicts": dict(SLICES=2, BANKS=4, READ_PORTS=1, WRITE_PORTS=1, FMA_UNITS=2, DIV_UNITS=1),
    "wide": dict(SLICES=4, BANKS=32, READ_PORTS=1, WRITE_PORTS=1, FMA_UNITS=4, DIV_UNITS=1),
}
# GPU front-end modes on the fair RF (8 banks x 3R) and the pipelined LSU; wbfull also has 2 bank
# write ports. Every mode has the memory admission unit and the split FP load write channel (the GPU
# legacy backend was retired 11-11; the former RF_MEM_DUAL modes are the overlap modes).
MODES = {
    "off": {},
    "overlap": dict(RF_COLLECT_OVERLAP=1),
    "overlapk4": dict(RF_COLLECT_OVERLAP=1, LOADS_PER_SLICE=4),
    "wb": dict(RF_COLLECT_OVERLAP=1, WARP_SLICES=2),
    "wbfull": dict(RF_COLLECT_OVERLAP=1, WARP_SLICES=2, HEAD_INT_PRIORITY=1, LOADS_PER_SLICE=4, WRITE_PORTS=2),
    # 11-09: the fair point with four slices per warp (needs a slice count divisible by 4).
    "wbfull4": dict(RF_COLLECT_OVERLAP=1, WARP_SLICES=4, HEAD_INT_PRIORITY=1, LOADS_PER_SLICE=4, WRITE_PORTS=2),
}


def fair(p, mode, warps, **extra):
    return {**dict(SLICES=warps, BANKS=8, READ_PORTS=3, WRITE_PORTS=1, FMA_UNITS=2, DIV_UNITS=1,
                   PARTITIONS=p // 4, LSU_PIPELINED=1), **MODES[mode], **extra}


for _p in (4, 8):
    for _mode in MODES:
        for _w in (2, 4):
            if _w % MODES[_mode].get("WARP_SLICES", 1) == 0:
                CASES[f"p{_p}_{_mode}_w{_w}"] = fair(_p, _mode, _w)
# One FP64 DIV/SQRT unit per core shared by the partitions (FMA stays 2, or 1, per partition).
CASES.update({
    "p8_off_w2_shared": fair(8, "off", 2, DIV_SHARED=1),
    "p8_overlap_w4_shared": fair(8, "overlap", 4, DIV_SHARED=1),
    "p8_wbfull_w4_shared": fair(8, "wbfull", 4, DIV_SHARED=1),
    "p8_wbfull_w4_shared_fma1": fair(8, "wbfull", 4, DIV_SHARED=1, FMA_UNITS=1),
    "p4_wbfull_w2_shared": fair(4, "wbfull", 2, DIV_SHARED=1),
    # WARP_SLICES 4: two streams per partition, and the shared pool.
    "p4_wbfull4_w8": fair(4, "wbfull4", 8),
    "p4_wbfull4_w8_shared": fair(4, "wbfull4", 8, DIV_SHARED=1),
    "p8_wbfull4_w4_shared_fma1": fair(8, "wbfull4", 4, DIV_SHARED=1, FMA_UNITS=1),
})
CASES.update({
    # The 11-10 qualification points of the memory admission unit (one FP64 FMA per partition).
    "p4_backend1_wb2": fair(4,"wbfull",4,ISSUE_SLOTS=1,FMA_UNITS=1),
    "p4_backend1_wb4": fair(4,"wbfull4",8,ISSUE_SLOTS=1,FMA_UNITS=1),
    "p8_backend1_wb2_shared": fair(8,"wbfull",4,ISSUE_SLOTS=1,FMA_UNITS=1,DIV_SHARED=1),
    "p4_issue2_wb2": fair(4,"wbfull",4,ISSUE_SLOTS=2,FMA_UNITS=1),
    "p4_issue2_wb4": fair(4,"wbfull4",8,ISSUE_SLOTS=2,FMA_UNITS=1),
    "p8_issue2_wb2_shared": fair(8,"wbfull",4,ISSUE_SLOTS=2,FMA_UNITS=1,DIV_SHARED=1),
})
PROGRAMS = ("mix", "pair", "issue", "start")
# Images of gpu_fp64_start.S with one waiter class alone (its WAITER value).
START_WAITERS = {"start_fence": 1, "start_halt": 3, "start_illegal": 4}
# Mixed-program counters that must be nonzero in at least one case enabling the feature: the mode acts,
# and (overlap, raw priority) acts beside D instructions.
COVERAGE = {
    "overlap": lambda c: c.get("RF_COLLECT_OVERLAP"),
    "overlap_beside_d": lambda c: c.get("RF_COLLECT_OVERLAP"),
    "raw_first": lambda c: c.get("HEAD_INT_PRIORITY"),
    "raw_first_d_busy": lambda c: c.get("HEAD_INT_PRIORITY"),
    # The FP load write channel (always present).
    "lw": lambda c: True,
    "wide": lambda c: c.get("WARP_SLICES", 1) > 1,
    "d_start_odd": lambda c: c.get("WARP_SLICES", 1) > 1,
    # WARP_SLICES 4: a wide FP32 command takes three or more beats.
    "wide4": lambda c: c.get("WARP_SLICES", 1) > 2,
    "pool_wait": lambda c: c.get("DIV_SHARED") and c.get("PARTITIONS", 2) > 1,
    # Register pairs: RF commands with pair sources and pair writes (D results, FLD).
    "pair_read": lambda c: True,
    "pair_write": lambda c: True,
}


def coverage(rows):
    """Per counter: the largest mixed-program value over the cases that enable its feature."""
    table = {}
    for counter, enabled in COVERAGE.items():
        values = [next(t["counters"].get(counter, 0) for t in r["tests"] if t["name"] == "mix")
                  for r in rows if enabled(r["config"])]
        if values:
            table[counter] = dict(cases=len(values), max=max(values), nonzero=sum(v > 0 for v in values))
    return table


def issue_coverage(rows):
    table = {}
    for counter in ("f32_load", "f32_store", "f64_load", "f64_store", "memory_darith",
                    "memory_fp32", "older_store_ack_same_warp", "nonfma32_pairs", "nonfma64_pairs"):
        values = [t.get("issue_counters",{}).get(counter,0) for r in rows
                  if r["config"].get("ISSUE_SLOTS",1)==2 for t in r["tests"]
                  if not t.get("expected_rejection")]
        if values: table[counter] = dict(max=max(values), nonzero=sum(v>0 for v in values))
    return table


NUMERIC_CHECKS = ("numeric", "MISALIGNED_LW", "MISALIGNED_FLW", "PARTIAL_LW_FAULT", "MULTILOAD_FAULT", "MISALIGNED_LOAD", "MISALIGNED_STORE", "OUT_OF_RANGE", "ILLEGAL_RM", "ILLEGAL_FP",
                  # Register pairs: an odd specifier in a double position is illegal.
                  "ODD_RD", "ODD_RS1", "ODD_RS2", "ODD_RS3", "ODD_FLD", "ODD_FSD", "ODD_CVT_DW", "ODD_CVT_SD",
                  "ODD_CVT_DS", "ODD_CMP", "ODD_CLASS", "ODD_CVT_WD",
                  "RESET_BUSY", "CORRUPT_REFERENCE")


def core_tohost():
    """The host word of the testbench's core: the bench sets no memory parameter, so it is the TOHOST_ADDR default
    of Gpu_partitionedCore (its one definition), which the programs receive as the symbol TOHOST_ADDR."""
    text = (ROOT / "GPU-RTL/GpuPartitionedCore.sv").read_text()
    match = re.search(r"parameter\s+logic\s*\[31:0\]\s*TOHOST_ADDR\s*=\s*32'h([0-9a-fA-F_]+)", text)
    if not match:
        raise RuntimeError("GPU-RTL/GpuPartitionedCore.sv: no TOHOST_ADDR default")
    return int(match.group(1).replace("_", ""), 16)


def assemble(prefix, source, out, extra=()):
    """RV32IFD + Zmmul image (the ISA the GPU core implements; the assembler rejects an integer division)
    of an assembled TB program as $readmemh words; TOHOST_ADDR is the core's host word (core_tohost)."""
    obj, binary = out.with_suffix(".o"), out.with_suffix(".bin")
    subprocess.run([prefix + "as", "-march=rv32ifd_zicsr_zmmul", "-mabi=ilp32d",
                    "--defsym", f"TOHOST_ADDR=0x{core_tohost():x}", *extra, str(source), "-o", str(obj)],
                   check=True, timeout=60)
    subprocess.run([prefix + "objcopy", "-O", "binary", "-j", ".text", str(obj), str(binary)],
                   check=True, timeout=60)
    data = binary.read_bytes()
    if len(data) % 4 or len(data) // 4 > 256:
        raise RuntimeError(f"{source}: image must be whole words and fit the TB's 256-word IMEM")
    out.write_text("".join(f"{int.from_bytes(data[i:i + 4], 'little'):08x}\n" for i in range(0, len(data), 4)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    p.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--jobs", type=int, default=1, help="cases built and run at once (2 Verilator jobs each)")
    p.add_argument("--keep-build", action="store_true", help="Retain compiled models and elaborated resource trees")
    p.add_argument("--group-policy", type=int, choices=(0, 1), default=0,
                   help="PC-group leader policy of the scheduler (0 round-robin, 1 min-PC)")
    p.add_argument("--fp-move-priority", type=int, choices=(0, 1, 2), default=0,
                   help="FP result channel (FP_MOVE_PRIORITY): 0 the RTL default and the fair point, "
                        "1 organization C's value, 2 also before a replay")
    p.add_argument("--require-issue-coverage", action="store_true",
                   help="require all four FP32/FP64 load/store pair classes and real backend overlap")
    p.add_argument("--require-coverage", action="store_true",
                   help="fail unless every COVERAGE counter is nonzero in some case (implied by the full matrix)")
    args = p.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = [ROOT / "tests/rtl" / f"gpu_fp64_{name}.S" for name in PROGRAMS]
    files = [ROOT / "GPU-RTL/filelist_pwidth.f", ROOT / "tests/rtl/gpu_fp64_core_tb.sv", Path(__file__), *sources]
    files += [ROOT / x.strip() for x in files[0].read_text().splitlines() if x.strip() and not x.startswith("#")]
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    report = dict(status="RUNNING", commercial_eda_used=False, source_sha256=hashes,
                  scope="Directed full-core RV32D qualification, not complete ISA conformance or benchmark PPA.",
                  cases=[])
    lock = threading.Lock()

    def save():
        with lock:
            (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    save()
    images = {}
    (out / "programs").mkdir()
    for name, source in zip(PROGRAMS, sources):
        images[name] = out / "programs" / f"{name}.hex"
        assemble(args.riscv_prefix, source, images[name])
    images["issue_helpers"] = out / "programs/issue_helpers.hex"
    assemble(args.riscv_prefix, ROOT/"tests/rtl/gpu_fp64_issue.S", images["issue_helpers"],
             ("--defsym", "TEST_HELPER_PRESSURE=1"))
    for name, waiter in START_WAITERS.items():
        images[name] = out / "programs" / f"{name}.hex"
        assemble(args.riscv_prefix, ROOT / "tests/rtl/gpu_fp64_start.S", images[name], ("--defsym", f"WAITER={waiter}"))

    def run_case(name):
        config = dict(CASES[name], **({"GROUP_POLICY": args.group_policy} if args.group_policy else {}),
                      **({"FP_MOVE_PRIORITY": args.fp_move_priority} if args.fp_move_priority else {}))
        case = out / name
        case.mkdir()
        base = [args.verilator, "-Wno-fatal", "-Wno-WIDTH", "-Wno-PINMISSING",
                "-Werror-UNOPTFLAT", "-Werror-LATCH", "--top-module", "Gpu_fp64_core_tb",
                "-IGPU-RTL", "-f", "GPU-RTL/filelist_pwidth.f", "tests/rtl/gpu_fp64_core_tb.sv",
                *[f"-G{k}={v}" for k, v in config.items()]]
        command = [*base, "--binary", "--timing", "--assert", "--build", "-j", "2",
                   "--Mdir", str(case / "obj")]
        with (case / "build.log").open("w") as f:
            f.write(repr(command) + "\n"); f.flush()
            subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=3600)
        binary = case / "obj/VGpu_fp64_core_tb"
        tests = []
        runs = [(check, [] if check == "numeric" else ["+" + check]) for check in NUMERIC_CHECKS]
        for program in PROGRAMS:
            plus = [f"+PROGRAM={program}", f"+IMEM={images[program]}"]
            runs += [(program, plus), (f"{program}_CORRUPT_REFERENCE", [*plus, "+CORRUPT_REFERENCE"])]
        runs.append(("issue_helpers",["+PROGRAM=issue",f"+IMEM={images['issue_helpers']}"]))
        runs += [(name, ["+PROGRAM=start", f"+IMEM={images[name]}", f"+WAITER={waiter}"])
                 for name, waiter in START_WAITERS.items()]
        for check, plus in runs:
            r = subprocess.run([str(binary), *plus], cwd=ROOT, text=True, capture_output=True, timeout=900)
            output = r.stdout + r.stderr
            (case / f"{check}.log").write_text(output)
            if check.endswith("CORRUPT_REFERENCE"):
                if r.returncode == 0 or "expected=" not in output:
                    raise RuntimeError(f"{name}/{check}: negative reference control failed")
                tests.append(dict(name=check, status="PASS", expected_rejection=True))
                continue
            if r.returncode or "PASS GPU FP64" not in output:
                raise RuntimeError(f"{name}/{check} failed: {output[-2000:]}")
            row = dict(name=check, status="PASS", expected_rejection=False)
            line = next(l for l in output.splitlines() if "PASS GPU FP64" in l)
            row["pass_line"] = line
            m = re.search(r"cycles=(\d+)", line)
            row["cycles"] = int(m[1]) if m else None
            row["counters"] = {k: int(v) for k, v in re.findall(r" (\w+)=(\d+)", line.split("cycles=", 1)[-1])}
            issue_line=next((l for l in output.splitlines() if l.startswith("[gpu-issue-test]")),"")
            if issue_line:row["issue_counters"]={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",issue_line)}
            if check in ("MISALIGNED_LW","MISALIGNED_FLW","PARTIAL_LW_FAULT","MULTILOAD_FAULT"):
                # The memory admission unit removes faulting lanes at its address check, so a load
                # fault never reaches the LSU (GpuCore asserts it) and a younger instruction of the
                # stream is admitted only after the faulting one is reported. Only MULTILOAD_FAULT
                # has an older valid load, beside which the faulting load must be admitted (that
                # needs room for a second load in flight, LOADS_PER_SLICE > 1).
                multiload=check=="MULTILOAD_FAULT" and config.get("LOADS_PER_SLICE",1)>1
                if multiload and row.get("issue_counters",{}).get("memory_busy_accepts",0)==0:
                    raise RuntimeError(f"{name}/{check}: memory admission beside an older outstanding load was not exercised")
                if check!="PARTIAL_LW_FAULT" and "side_store_request" in output:
                    raise RuntimeError(f"{name}/{check}: younger store escaped after an older load fault")
                # The faulting second load never becomes outstanding (see above): it must be
                # admitted while the older valid load is in flight.
                if multiload and row["issue_counters"].get("memory_max_pending",0)<1:
                    raise RuntimeError(f"{name}/{check}: the older outstanding load was not exercised")
                if check=="PARTIAL_LW_FAULT" and ("request_hold" not in output or "side_store_request" not in output):
                    raise RuntimeError(f"{name}/{check}: surviving lanes or request backpressure were not exercised")
            row["issue_events"]=[json.loads(l[len("[gpu-issue] "):]) for l in output.splitlines() if l.startswith("[gpu-issue] {")]
            tests.append(row)
        observed=[t.get("issue_counters",{}) for t in tests if not t["expected_rejection"]]
        if config.get("ISSUE_SLOTS",1)==1 and any(t.get("pairs",0) for t in observed):
            raise RuntimeError(f"{name}: single-issue mode admitted a pair")
        # Memory beside D arithmetic and beside FP32 issue: required where the front end overlaps work
        # (the fair modes); a front end without collect overlap may not produce the FP32 overlap.
        # Only with at least two warps per partition: in a single-warp partition a D
        # instruction holds the warp's head until the engine finishes, and an accepted memory
        # instruction holds the warp until its last request is sent, so neither overlap can occur.
        streams = config["SLICES"] // config.get("WARP_SLICES", 1)
        if config.get("RF_COLLECT_OVERLAP") and streams >= 2:
            for event in ("memory_darith", "memory_fp32"):
                if not any(t.get(event,0) for t in observed):
                    raise RuntimeError(f"{name}: independent backend never observed {event}")
        ast = case / "resources.tree.json"
        with (case / "resources.log").open("w") as f:
            subprocess.run([*base, "--json-only", "--timing", "--json-only-output", str(ast)],
                           cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=600)
        tree = json.loads(ast.read_text())
        modules = {m["addr"]: m for m in tree["modulesp"]}
        fmas, divs = [], []

        def cells(node):
            if isinstance(node, dict):
                if node.get("type") == "CELL":
                    yield node
                else:
                    for value in node.values():
                        yield from cells(value)
            elif isinstance(node, list):
                for value in node:
                    yield from cells(value)

        def visit(module, path):
            original = module.get("origName", "")
            if original == "CommonFp64FmaPipe":
                fmas.append(path)
            # Partition-local workers sit in each engine's cluster, shared ones in the core's pool.
            if original == "divSqrtRecFN_small" and (".engine[" in path or ".u_fp64_divsqrt_pool[" in path):
                divs.append(path)
            occurrences = {}
            for cell in cells(module):
                index = occurrences.get(cell["name"], 0)
                occurrences[cell["name"]] = index + 1
                visit(modules[cell["modp"]], path + "." + cell["name"] + f"[{index}]")
        visit(tree["modulesp"][0], "Gpu_fp64_core_tb")
        if not args.keep_build: ast.unlink()
        partitions = config.get("PARTITIONS", 2)
        want_fma = partitions * config["FMA_UNITS"]
        want_div = config["DIV_UNITS"] if config.get("DIV_SHARED") else partitions * config["DIV_UNITS"]
        pooled = [d for d in divs if ".u_fp64_divsqrt_pool[" in d]
        if (len(fmas) != want_fma or len(divs) != want_div or
                len(pooled) != (want_div if config.get("DIV_SHARED") else 0)):
            raise RuntimeError(f"{name}: physical unit audit mismatch: FMA={len(fmas)} (want {want_fma}), "
                               f"DIV={len(divs)} (want {want_div}, pooled {len(pooled)})")
        row = dict(name=name, config=config, tests=tests, command=command, status="PASS",
                   physical_fp64_fma=len(fmas), physical_fp64_divsqrt=len(divs),
                   divsqrt_scope="core_shared" if config.get("DIV_SHARED") else "partition_local")
        row["fp64_instance_paths"] = dict(fma=fmas, divsqrt=divs)
        if not args.keep_build:
            subprocess.run(["rm", "-rf", str(case / "obj")], check=True)
        with lock:
            report["cases"].append(row)
        save()
        print(f"PASS GPU FP64 {name}: {len(tests)} checks, FMA={len(fmas)}, DIVSQRT={len(divs)}, cycles "
              + ", ".join(f"{t['name']}={t['cycles']}" for t in tests if t.get("cycles") is not None), flush=True)

    try:
        with ThreadPoolExecutor(max(1, args.jobs)) as pool:
            for future in [pool.submit(run_case, name) for name in args.cases]:
                future.result()
        changed = [f for f, h in hashes.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
        if changed:
            raise RuntimeError(f"Sources changed during qualification: {changed}")
        report["coverage"] = coverage(report["cases"])
        report["issue_coverage"] = issue_coverage(report["cases"])
        if args.require_issue_coverage:
            missing_issue=[k for k,v in report["issue_coverage"].items() if v["max"]==0]
            if not report["issue_coverage"] or missing_issue:
                raise RuntimeError(f"True issue-slot coverage missing: {missing_issue}")
        save()
        print("coverage", json.dumps(report["coverage"]), flush=True)
        missing = [k for k, v in report["coverage"].items() if v["max"] == 0]
        if args.fp_move_priority:
            # Cycles in which a simple FP-register write went first while a backend result waited, per case
            # (the issue_helpers image writes an FP register from an integer beside FMAs in every iteration).
            report["fp_move_first"] = {r["name"]: {t["name"]: t["counters"]["move_first"] for t in r["tests"]
                                                   if t.get("counters", {}).get("move_first")}
                                       for r in report["cases"]}
            save()
            print("fp_move_first", json.dumps(report["fp_move_first"]), flush=True)
            idle = [name for name, tests in report["fp_move_first"].items() if not tests]
            if idle:
                raise RuntimeError(f"FP_MOVE_PRIORITY never acted in {idle}")
        if (args.require_coverage or set(args.cases) == set(CASES)) and missing:
            raise RuntimeError(f"Mixed-program coverage missing: {missing}")
        report["status"] = "PASS"
    except Exception as e:
        report.update(status="FAIL", error=str(e)); raise
    finally:
        save()


if __name__ == "__main__":
    main()
