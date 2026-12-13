"""Build frozen Verilator models for a software-stack configuration (any N).

Same model builder and staging as run_official_hpc_rtl.py, with N taken from
the configuration. A core whose staged design is unchanged (RVV: N only changes
its software LMUL) may reuse an existing model through --reuse; the builder
verifies the design and sources before reusing it. No synthesis is run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import time

from tools.lib import experiment_config
from .hpc_config import configuration, point
from workloads.compiler.official_build import save
from tools.workflows import run_experiment as workflow
from tools.workflows import run_official_hpc_rtl as official


def build(hardware, row, directory, reuse):
    if reuse:
        try:
            return official.model(hardware, row, directory, Path(reuse).resolve())
        except ValueError as error:
            if "mismatch" not in str(error):
                raise
            shutil.rmtree(directory)  # our own partial output; rebuild from staged RTL
    return official.model(hardware, row, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    experiment_config.add_selection(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cores", nargs="+", choices=("rvv", "gpu", "carillon"), default=["rvv", "gpu", "carillon"])
    parser.add_argument("--reuse", nargs="*", default=[], metavar="CORE=MODEL_DIR",
                        help="existing model to reuse when its design and sources match")
    args = parser.parse_args()
    reuse = dict(item.split("=", 1) for item in args.reuse)
    config, hardware = configuration(args.config, args.experiment)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/"config.json", config)
    save(out/"hardware.json", hardware)
    record = {"status": "RUNNING", "point": point(hardware), "config": str(args.config),
              "started_unix": time.time(), "models": [], "errors": [], "synthesis_used": False}
    save(out/"manifest.json", record)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(build, hardware, row, out/f"{row['core']}-{point(hardware)}", reuse.get(row["core"])): row["core"]
                for row in workflow.plan(hardware) if row["core"] in args.cores}
        for job in as_completed(jobs):
            try:
                record["models"].append(job.result())
            except Exception as error:
                record["errors"].append({"core": jobs[job], "error": str(error)})
            save(out/"manifest.json", record)
    record.update(status="FAIL" if record["errors"] else "PASS", finished_unix=time.time())
    save(out/"manifest.json", record)
    raise SystemExit(bool(record["errors"]))


if __name__ == "__main__":
    main()
