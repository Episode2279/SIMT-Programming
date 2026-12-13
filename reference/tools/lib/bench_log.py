"""Run records: one row per completed RTL simulation, in reports/log.txt.

The log holds the rows of the latest workflow invocation; when a new
invocation starts, its previous rows move to the records archive (both paths:
the recording section of the selected configuration, experiment_config.recording,
which the entry point passes in). Columns are the historical ones, so
old and new rows stay comparable; a field a run does not measure stays empty.
Only runs inside the project's build/ tree are recorded (unit tests and
scratch runs are not).
"""
import csv
import fcntl
from datetime import datetime, timezone
from pathlib import Path

from tools.lib.experiment_config import ROOT

FIELDNAMES = ["timestamp", "core", "mode", "benchmark", "design", "variant", "cycles", "instructions",
              "ipc", "elements", "cycles_per_element", "instructions_per_element", "status", "tohost",
              "area_norm", "energy_norm", "notes", "raw_summary"]
DESIGN_NAMES = {"rvv": "RVV", "carillon": "Carillon SIMD/SPMD", "gpu": "GPU SIMT"}


def paths(recording):
    """The log and the records archive of a recording section ({"log": ..., "records": ...})."""
    return ROOT / recording["log"], ROOT / recording["records"]


def recorded(run_dir):
    return Path(run_dir).resolve().is_relative_to(ROOT / "build")


def start(run_dir, recording):
    """Archive the previous invocation's rows before a new recorded run."""
    if not recorded(run_dir):
        return
    log, records = paths(recording)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = stream.read().splitlines()[1:]
        if rows:
            with records.open("a", encoding="utf-8") as archive:
                # A blank line separates invocations, as in the older records.
                archive.write(("" if archive.tell() else ",".join(FIELDNAMES)) + "\n" + "\n".join(rows) + "\n")
        stream.truncate(0)


def record(run_dir, recording, core, mode, benchmark, variant, cycles, *, instructions=None, elements=None,
           status="PASS", tohost=1, raw_summary=""):
    """Append one completed run; notes hold its result directory."""
    if not recorded(run_dir):
        return
    per = lambda value: f"{value / elements:.4f}" if value is not None and elements else ""
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "core": core,
           "mode": mode, "benchmark": benchmark, "design": DESIGN_NAMES.get(core, core), "variant": variant,
           "cycles": cycles, "instructions": "" if instructions is None else instructions,
           "ipc": f"{instructions / cycles:.4f}" if instructions is not None and cycles else "",
           "elements": "" if elements is None else f"{elements:g}",
           "cycles_per_element": per(cycles), "instructions_per_element": per(instructions),
           "status": status, "tohost": f"0x{tohost:08x}", "area_norm": "", "energy_norm": "",
           "notes": str(Path(run_dir).resolve().relative_to(ROOT)), "raw_summary": raw_summary}
    log = paths(recording)[0]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", newline="", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        if stream.seek(0, 2) == 0:
            writer.writeheader()
        writer.writerow(row)
