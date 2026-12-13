"""Unattended software-stack pipeline for one (P, N): tune -> apply -> qualify -> compare -> HPL.

Launch it under tools/workflows/run_detached_job.py so it survives SSH or editor
disconnects. Steps run in order and the pipeline stops at the first failure:

1. tune.py scan (selection rule fixed in its docstring);
2. write the selected per-core values into the --config file (previous file kept);
3. native unit tests;
4. RTL qualification with positive and corruption controls;
5. HPL microdiagnostic comparison;
6. official HPL campaign, reference and parallel modes.

pipeline.json in the output root records every step, command, log and status.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .build import ROOT
from tools.lib import experiment_config
from tools.lib.experiment_config import update_tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True, type=Path, help="fresh directory for all step outputs")
    experiment_config.add_selection(parser)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    root = args.out_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    py = [sys.executable, "-B", "-m"]
    record = {"status": "RUNNING", "config": str(args.config), "started_unix": time.time(), "steps": []}

    def publish():
        (root/"pipeline.json").write_text(json.dumps(record, indent=1)+"\n")

    def run(name, command, timeout):
        command = [str(c) for c in command]
        step = {"name": name, "command": command, "log": str(root/f"{name}.log"),
                "status": "RUNNING", "started_unix": time.time()}
        record["steps"].append(step)
        publish()
        with open(root/f"{name}.log", "w") as log:
            try:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        step.update(status="PASS" if code == 0 else "FAIL", returncode=code, finished_unix=time.time())
        publish()
        if code != 0:
            record.update(status="FAIL", failed_step=name, finished_unix=time.time())
            publish()
            raise SystemExit(1)

    config = ["--config", args.config, *(["--experiment", args.experiment] if args.experiment else [])]
    run("tune", [*py, "workloads.software_stack.tune", "--out-dir", root/"tune", "--jobs", args.jobs, *config], 12*3600)

    # Apply the scan's selection (the rule is fixed before the scan; no manual edits).
    scan = json.loads((root/"tune"/"manifest.json").read_text())
    if scan["status"] != "PASS" or "selected" not in scan:
        record.update(status="FAIL", failed_step="apply_tuning")
        publish()
        raise SystemExit(1)
    shutil.copy2(args.config, root/"experiment.previous.json")
    update_tuning(scan["selected"], dict(
        status="SELECTED", point=scan["point"],
        note="Selected by tune.py under the fixed rule (tune.py docstring); see the source scan.",
        source={"manifest": str(root/"tune"/"manifest.json"),
                "sha256": hashlib.sha256((root/"tune"/"manifest.json").read_bytes()).hexdigest(),
                "applied_utc": datetime.now(timezone.utc).isoformat()}), args.config)
    record["steps"].append({"name": "apply_tuning", "status": "PASS", "values": scan["selected"],
                            "experiment_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest()})
    publish()

    run("native_tests", [*py, "unittest", "workloads.tests.test_software_stack"], 3600)
    run("qualify", [*py, "workloads.software_stack.qualify", "--out-dir", root/"qualification", "--negative", *config], 6*3600)
    run("compare", [*py, "workloads.software_stack.compare", "--out-dir", root/"comparison", *config], 4*3600)
    run("official_hpl", [*py, "workloads.software_stack.run_official", "--qualification", root/"qualification"/"manifest.json",
                         "--out-dir", root/"official_hpl", "--benchmarks", "hpl", "--modes", "reference", "parallel",
                         *config], 40*3600)
    record.update(status="PASS", finished_unix=time.time())
    publish()


if __name__ == "__main__":
    main()
