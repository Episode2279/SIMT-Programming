#!/usr/bin/env python3
"""Install a separate, pinned CPU-only IREE/Turbine environment.

No changes to .workload-env, the existing MLIR18 installation, system packages,
or RTL. Requires Python 3.12 on Linux x86_64 and system pip with --python support.
The check-only mode performs no installation or network access.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / ".workload-iree-env"
METADATA = ROOT / ".workload-toolchain" / "iree"
REQUIREMENTS = (Path(__file__).with_name("requirements-iree-cpu.txt"),
                Path(__file__).with_name("requirements-iree.txt"))
CHECK = r'''
import importlib.metadata as md
import json
import sys
import torch
import iree.turbine.aot as aot
import iree.compiler as compiler
import iree.runtime as runtime
assert torch.__version__ == "2.6.0+cpu", torch.__version__
assert torch.version.cuda is None, "The verification environment must be CPU-only"
expected = {"iree-turbine": "3.9.0", "iree-base-compiler": "3.9.0",
            "iree-base-runtime": "3.9.0"}
for name, version in expected.items():
    assert md.version(name) == version, (name, md.version(name))
packages = {d.metadata["Name"]: d.version for d in md.distributions()}
assert not any(name.lower().startswith("nvidia-") for name in packages), packages
print(json.dumps({"python": sys.version, "executable": sys.executable,
    "torch_cuda": torch.version.cuda, "packages": dict(sorted(packages.items())),
    "imports": {"iree.turbine.aot": aot.__file__,
                "iree.compiler": compiler.__file__, "iree.runtime": runtime.__file__},
    "apis": {"aot.export": callable(aot.export),
             "compiler.compile_str": callable(compiler.compile_str),
             "runtime.load_vm_flatbuffer": callable(runtime.load_vm_flatbuffer)}}))
'''


def check() -> dict:
    python = ENV / "bin/python"
    if not python.is_file():
        raise SystemExit("IREE environment missing; run bootstrap_iree.py without --check-only")
    result = subprocess.run([str(python), "-c", CHECK], check=True,
                            text=True, capture_output=True)
    verification = json.loads(result.stdout)
    installed = {name.lower().replace("_", "-"): version
                 for name, version in verification["packages"].items()}
    for requirements in REQUIREMENTS:
        for line in requirements.read_text().splitlines():
            if not line.strip() or line.startswith(("#", "--")):
                continue
            name, version = line.split("==", 1)
            actual = installed.get(name.lower().replace("_", "-"))
            if actual != version:
                raise SystemExit(f"Version mismatch: {name} expected {version}, found {actual}")
    return verification


def install() -> dict:
    if (platform.system(), platform.machine(), sys.version_info[:2]) != (
            "Linux", "x86_64", (3, 12)):
        raise SystemExit("This pinned wheel set is qualified on Linux x86_64 / Python 3.12")
    if ENV.exists() and not (ENV / "pyvenv.cfg").is_file():
        raise SystemExit(f"Refusing non-virtual-environment destination: {ENV}")
    if not ENV.exists():
        venv.EnvBuilder(with_pip=False, symlinks=True).create(ENV)
    METADATA.mkdir(parents=True, exist_ok=True)
    for requirements in REQUIREMENTS:
        report = METADATA / (requirements.stem + "-install.json")
        log = METADATA / (requirements.stem + "-install.log")
        command = [sys.executable, "-m", "pip", "--python", str(ENV / "bin/python"),
                   "install", "--disable-pip-version-check", "--no-cache-dir",
                   "--only-binary=:all:", "--report", str(report), "-r", str(requirements)]
        print("Installing", requirements.name, flush=True)
        with log.open("w") as output:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"Installation failed; inspect {log}")
    subprocess.run([sys.executable, "-m", "pip", "--python", str(ENV / "bin/python"),
                    "check"], check=True)
    verification = check()
    verification.update({"schema_version": 1,
                         "checked_utc": datetime.now(timezone.utc).isoformat(),
                         "system_install": False,
                         "isolated_from_first_round_environment": True,
                         "requirements_sha256": {
                             str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in REQUIREMENTS}})
    (METADATA / "manifest.json").write_text(json.dumps(verification, indent=2) + "\n")
    versions = verification["packages"]
    (METADATA / "freeze.txt").write_text("".join(
        f"{name}=={version}\n" for name, version in sorted(versions.items())))
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    result = check() if args.check_only else install()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
