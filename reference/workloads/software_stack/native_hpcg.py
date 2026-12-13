"""Official HPCG on the host with the software-stack adapter (multicolor SYMGS).

Numerical qualification only: the official framework, generator, validators and
report run natively; the OpenCL kernels execute serially through
native_oracle_transport.c. This is not RTL evidence or a performance result.
The same build without the adapter is the upstream reference for comparison.
"""
import argparse
import json
from pathlib import Path
import sys

from .build import ROOT, HERE, OPENCL_FLAGS
from workloads.hpc.official import upstream
from workloads.hpc.official.hpcg import target
from workloads.hpc.official.hpcg.run_native import run_logged, parse_report, sha256
from workloads.hpc.official.hpcg import run_adapted_native
from tools.lib import experiment_config

REPLACED = ("ComputeSPMV.cpp", "ComputeWAXPBY.cpp", "ComputeDotProduct.cpp",
            "ComputeSYMGS.cpp", "ComputeMG.cpp", "OptimizeProblem.cpp")


def execute(output, dimension=8, defines=(), *, clang):
    """clang: the configured Clang (tools.clang), also the C++ driver (--driver-mode=g++)."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = upstream.verify("hpcg", ROOT/"build/deps/official_hpc")
    spec = target.prepare_target(source, output/"prepared", dimension=dimension,
                                 libcxx_cache=ROOT/"build/deps/official_libcxx_target", parallel=False)
    sources = [entry for entry in spec["sources"] if Path(entry["path"]).name not in REPLACED]
    sources += [{"path": str(HERE/"hpcg_adapter.cpp")}, {"path": str(target.RUNTIME/"heap_freelist.c")},
                {"path": str(target.HERE/"native_bridge.c")}, {"path": str(HERE/"native_oracle_transport.c")},
                {"path": str(HERE/"kernels.cl"), "opencl": True}]
    includes = [*spec["include_dirs"], target.RUNTIME, ROOT/"workloads/runtime/common", HERE]
    tracked = [Path(entry["path"]) for entry in sources] + [Path(p) for p in spec["provenance_files"]]
    tracked += [Path(__file__), HERE/"abi.h"]
    before = {str(path.resolve()): sha256(path) for path in tracked}
    objects, commands = [], []
    for index, entry in enumerate(sources):
        path = Path(entry["path"])
        if path.name == "math.c":
            continue  # native libm, never a target substitute
        obj = output/f"{index:03d}_{path.stem}.o"
        if entry.get("opencl"):
            command = [clang, "-O1", "-ffp-contract=off", "-fno-fast-math", *OPENCL_FLAGS]
        else:
            cpp = path.suffix == ".cpp"
            command = [clang, *(["--driver-mode=g++"] if cpp else []), "-O1", "-ffp-contract=off", "-fno-fast-math",
                       "-fno-builtin", "-Xclang", "-mlong-double-64"]
            if cpp:
                command += ["-std=c++17", "-nostdinc++", "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics"]
            command += ["-D"+d for d in spec["defines"]+spec["per_source_defines"].get(str(path), [])]
        command += ["-D"+d for d in defines]
        for include in includes:
            command += ["-I", str(include)]
        command += ["-c", str(path), "-o", str(obj)]
        record = run_logged(command, output, output/f"{index:03d}.log", 180)
        commands.append(record)
        if record["returncode"]:
            raise RuntimeError("Native multicolor compile failed: "+str(record["log"]))
        objects.append(str(obj))
    executable = output/"xhpcg-multicolor"
    record = run_logged([clang, "--driver-mode=g++", "-nostdlib++", *objects, "-lm", "-o", str(executable)],
                        output, output/"link.log", 120)
    commands.append(record)
    if record["returncode"]:
        raise RuntimeError("Native multicolor link failed")
    run_dir = output/"run"
    run_dir.mkdir()
    run = run_logged([str(executable)], run_dir, output/"run.log", 300)
    reports = list(run_dir.glob("HPCG-Benchmark*"))
    if run["returncode"] or len(reports) != 1:
        raise RuntimeError("Native multicolor execution/report failed; inspect run.log")
    report = parse_report(reports[0].read_text(), dimension)
    if {name: sha256(Path(name)) for name in before} != before:
        raise RuntimeError("Source changed during native qualification; rerun with frozen inputs")
    manifest = {"status": "PASS" if report["numerical_pass"] else "FAIL",
                "execution": "native host, official framework, serial OpenCL transport",
                "rtl_qualified": False, "official_submission_eligible": False,
                "symgs": "multicolor (upstream greedy coloring)", "defines": list(defines),
                "commands": commands, "run": run, "report": report, "source_sha256": before,
                "binary_sha256": sha256(executable), "report_sha256": sha256(reports[0])}
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    if not report["numerical_pass"]:
        raise RuntimeError("Official validators rejected the multicolor port")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dimension", type=int, default=8)
    parser.add_argument("--reference", action="store_true",
                        help="also run the same native build without the adapter (upstream reference)")
    parser.add_argument("--clang", default=experiment_config.tool("clang", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    result = {"multicolor": execute(out/"multicolor", args.dimension, clang=args.clang)["report"]}
    if args.reference:
        source = upstream.verify("hpcg", ROOT/"build/deps/official_hpc")
        result["reference"] = run_adapted_native.execute(source, out/"reference",
                                                         ROOT/"build/deps/official_libcxx_target",
                                                         args.dimension, False, "freelist", clang=args.clang)["report"]
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
