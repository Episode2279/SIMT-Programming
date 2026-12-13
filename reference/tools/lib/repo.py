"""Repository root, file digests and logged command execution shared by tools."""
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd, log, expected_returncode=0, timeout=1800):
    """Run from ROOT, logging the command line and combined output to log."""
    with log.open("w") as stream:
        stream.write("Command: " + repr([str(x) for x in cmd]) + "\n")
        stream.flush()
        result = subprocess.run([str(x) for x in cmd], cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode != expected_returncode:
        raise RuntimeError(f"Command returned {result.returncode}, expected {expected_returncode}: {log}")


def execute(command, log, expected=0, timeout=1800):
    """run() with the keyword spelling used by the check runners."""
    run(command, log, expected, timeout)


def material_dir(out):
    """Generated images go to reports/material/ at a report data set's relative path."""
    out, reports = Path(out).resolve(), ROOT / "reports"
    return reports / "material" / out.relative_to(reports) if out.is_relative_to(reports) else out
