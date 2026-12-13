"""Per-core tuning scans for the direct-path thresholds.

One fixture (scan.c), two images per core: forced direct route and forced
backend route. Both images run the same calls on the same data and must
produce bit-identical outputs. Kernels are compiler-generated only (no manual
register blocking), so the thresholds are the only tuned values. The selection
rule is the same for every core and is fixed before the scan:

* threshold of a class: the largest grid size at which the summed direct
  cycles of the class's operations do not exceed the summed backend cycles;
  0 when the backend wins at every size.

The selected values are frozen for every hardware point of that architecture.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import re
import time

from .build import ROOT, HERE, add_backend, build_program
from tools.lib import experiment_config
from .hpc_config import configuration, point, threads, model_dir, point_defines
from workloads.compiler.official_build import digest, save
from workloads.compiler.fp64_build import validate_runtime_dump
from workloads.runtime.official.target_spec import runtime_spec
from workloads.runtime.common.layout import resolve_layout
from workloads.hpc.official import upstream
from workloads.hpc.official.hpl.target import PARALLEL_WRAPS
from tools.workflows import run_experiment as workflow

L1 = (8, 16, 32, 64, 128, 256)
SQ = (2, 4, 8, 16, 32)
GEMM = ((2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (16, 4))
SPARSE = (8, 16, 32, 64, 128, 256)
DIRECT = {"DLP_T_L1": 1 << 30, "DLP_T_L2": 46340, "DLP_T_GEMM": 46340, "DLP_T_SPARSE": 1 << 30}
BACKEND = {"DLP_T_L1": 0, "DLP_T_L2": 0, "DLP_T_GEMM": 0, "DLP_T_SPARSE": 0}
CLASSES = {"DLP_T_L1": ("copy", "axpy", "scal"), "DLP_T_L2": ("gemv", "ger"),
           "DLP_T_GEMM": ("gemm",), "DLP_T_SPARSE": ("spmv",)}
ROUTES = ("direct", "backend")


def table():
    """Measurement order of scan.c: (operation, size key)."""
    rows = [(op, n) for op in ("copy", "axpy", "scal") for n in L1]
    rows += [(op, n*n) for op in ("gemv", "ger") for n in SQ]
    rows += [("gemm", n*n*k) for n, k in GEMM]
    rows += [("spmv", r) for r in SPARSE]
    return rows


def build(core, directory, config, hardware, route):
    spec = runtime_spec(parallel=core != "rvv", heap_backend="freelist")
    hpl = upstream.verify("hpl", ROOT/"build/deps/official_hpc")
    spec["include_dirs"] += [str(ROOT/"workloads/hpc/official/hpl"), str(hpl/"include")]
    spec["defines"] += ["HPL_CALL_CBLAS", "HPL_NO_MPI_DATATYPE", "DLP_OFFICIAL_TARGET=1",
                        f"TUNE_ROUTE={ROUTES.index(route)}", *point_defines(core, hardware)]
    spec["sources"] += [str(ROOT/"workloads/hpc/official/hpl/cblas.c"), str(HERE/"hpl_adapter.c"), str(HERE/"scan.c")]
    spec["link_flags"] = ["-Wl,--wrap=cblas_"+name for name in PARALLEL_WRAPS]
    spec["metadata"] = {"tuning_scan": True, "not_benchmark_result": True, "route": route, "point": point(hardware)}
    add_backend(spec, core, config["software_stack"], BACKEND if route == "backend" else DIRECT)
    spec["provenance_files"] += [str(Path(__file__)), str(HERE/"hpc_config.py"), *map(str, (hpl/"include").glob("*.h"))]
    return build_program(spec, directory, core,
                         resolve_layout(**config["memory"], **config["runtime"], threads=threads(core, hardware)),
                         experiment_config.resolve_tool(hardware["tools"]["riscv_prefix"]),
                         clang=experiment_config.resolve_tool(hardware["tools"]["clang"]))


def execute(core, image, models, output, route, hardware):
    output.mkdir(parents=True, exist_ok=False)
    model_path = model_dir(models, core, hardware)/"model.json"
    model = json.loads(model_path.read_text())
    compiled = json.loads((image/"compiler_manifest.json").read_text())
    frozen = {**compiled["source_sha256"], **model["inputs_sha256"],
              **{str(ROOT/p): h for p, h in model["hardware_source_sha256"].items()},
              str(model_path): digest(model_path), model["binary"]: model["binary_sha256"],
              **{str(image/p): h for p, h in compiled["artifact_sha256"].items()}}
    def check():
        if any(digest(p) != h for p, h in frozen.items()):
            raise ValueError("Frozen source/model/image changed")
    check()
    symbols = {n: int(a, 16) for a, n in re.findall(r"^([0-9a-f]+) \w (\S+)$", (image/"symbols.txt").read_text(), re.M)}
    command = [model["binary"], "+OFFICIAL_SERVICES=1", "+MEM="+str(image/"main.hex"),
               "+MAX_CYCLES=200000000", "+MARK_START="+hex(symbols["measurement_start"]),
               "+MARK_END="+hex(symbols["measurement_end"]), "+MARK_THREADS="+str(compiled["memory_layout"]["threads"]),
               "+DUMP_MEM="+str(output/"mem_dump.hex"), "+UART_LOG="+str(output/"uart.log")]
    workflow.execute(command, output/"run.log", 43200)
    runtime = validate_runtime_dump(image, output/"mem_dump.hex")
    if not re.search(r"total_cycles=(\d+) tohost=0x00000001 PASS", (output/"run.log").read_text()):
        raise ValueError("No target completion")
    words = [int(w, 16) for w in (output/"mem_dump.hex").read_text().splitlines()]
    read = lambda name, count=1: words[symbols[name]//4:symbols[name]//4+count]
    rows = table()
    if read("tune_done") != [1] or read("tune_count") != [len(rows)]:
        raise ValueError("Scan incomplete or measurement table mismatch")
    check()
    result = {"core": core, "route": route, "runtime": runtime,
              "cycles": read("tune_cycles", len(rows)), "hash": read("tune_hash", len(rows)),
              "frozen_sha256": frozen, "evidence_sha256": {p.name: digest(p) for p in (output/"run.log", output/"mem_dump.hex")}}
    save(output/"result.json", result)
    return result


def select(results):
    """Apply the fixed rule; also verify bit-identical outputs across the two images."""
    chosen, curves = {}, {}
    rows = table()
    for core in sorted({r["core"] for r in results}):
        direct, backend = (next(r for r in results if r["core"] == core and r["route"] == route) for route in ROUTES)
        for row, d, b in zip(rows, direct["hash"], backend["hash"]):
            if d != b:
                raise ValueError(f"Output bits differ: {core} {row}")
        dcyc, bcyc = dict(zip(rows, direct["cycles"])), dict(zip(rows, backend["cycles"]))
        values, curves[core] = {}, {"classes": {}}
        for key, ops in CLASSES.items():
            sizes = sorted({size for op, size in rows if op in ops})
            points = [{"size": s, "direct": sum(dcyc[(op, s)] for op in ops),
                       "backend": sum(bcyc[(op, s)] for op in ops)} for s in sizes]
            wins = [p["size"] for p in points if p["direct"] <= p["backend"]]
            values[key] = max(wins) if wins else 0
            curves[core]["classes"][key] = {"ops": list(ops), "points": points,
                                             "direct_wins_at_largest": bool(points and points[-1]["direct"] <= points[-1]["backend"]),
                                             "monotone": wins == sizes[:len(wins)]}
        chosen[core] = values
    return chosen, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cores", nargs="+", choices=("rvv", "gpu", "carillon"), default=["rvv", "gpu", "carillon"])
    experiment_config.add_selection(parser)
    parser.add_argument("--model-root", type=Path, required=True, help="the model directories of the configuration's (P, N), prepared by workloads/software_stack/models.py")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    config, hardware = configuration(args.config, args.experiment)
    models = Path(args.model_root).resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = {"status": "RUNNING", "phase": "BUILD", "started_unix": time.time(), "rule": __doc__,
              "point": point(hardware), "config": str(args.config), "model_root": str(models),
              "images": [], "results": [], "errors": []}
    save(out/"manifest.json", record)
    plan = [(c, route) for c in args.cores for route in ROUTES]
    images = {}
    for core, route in plan:
        try:
            images[core, route] = build(core, out/"images"/f"{core}-{route}", config, hardware, route)
            record["images"].append({"core": core, "route": route, "path": str(images[core, route])})
        except Exception as error:
            record["errors"].append({"image": f"{core}-{route}", "error": str(error)})
        save(out/"manifest.json", record)
    if not record["errors"]:
        record["phase"] = "RUN"
        save(out/"manifest.json", record)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = {pool.submit(execute, c, images[c, r], models, out/"runs"/f"{c}-{r}", r, hardware): (c, r)
                    for c, r in plan}
            for job in as_completed(jobs):
                c, r = jobs[job]
                try:
                    record["results"].append(job.result())
                except Exception as error:
                    record["errors"].append({"core": c, "route": r, "error": str(error)})
                save(out/"manifest.json", record)
    if not record["errors"]:
        record["selected"], record["curves"] = select(record["results"])
        with open(out/"cycles.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["core", "route", "operation", "size", "cycles", "output_hash"])
            for result in sorted(record["results"], key=lambda r: (r["core"], r["route"])):
                for (op, size), cycles, h in zip(table(), result["cycles"], result["hash"]):
                    writer.writerow([result["core"], result["route"], op, size, cycles, f"{h:08x}"])
    record.update(status="FAIL" if record["errors"] else "PASS", phase="FINISHED", finished_unix=time.time())
    save(out/"manifest.json", record)
    print(json.dumps(record.get("selected", record["errors"]), indent=2))
    raise SystemExit(bool(record["errors"]))


if __name__ == "__main__":
    main()
