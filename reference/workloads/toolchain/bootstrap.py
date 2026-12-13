#!/usr/bin/env python3
"""Install pinned CPU-only workload tools locally; no sudo or LLVM build.

Supported host: Ubuntu 24.04 amd64, Python 3.12, existing libLLVM18 and
Clang18. The Debian package is extracted, never installed system-wide.
Network access is needed only when this script is explicitly run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[2]
# The one definition of the workload environment this script installs: the frontend's Python and the MLIR
# tools (workloads/compiler/build.py and frontend.py run them from here; nothing else selects them).
ENV = ROOT / ".workload-env"
TOOLS = ROOT / ".workload-toolchain"
PYTHON = ENV / "bin/python"
MLIR_BIN = TOOLS / "mlir18/usr/lib/llvm-18/bin"
URL = ("https://archive.ubuntu.com/ubuntu/pool/universe/l/llvm-toolchain-18/"
       "mlir-18-tools_18.1.3-1ubuntu1_amd64.deb")
SHA256 = "846ca959e01b66b8c14f8c6d9109397e98694f09f4dfb11a1e5897e31dcc988f"


def run(argv):
    subprocess.run([str(x) for x in argv], check=True)


def main():
    if platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise SystemExit("This bootstrap is qualified for x86_64 / Python 3.12 only")
    if not shutil.which("dpkg-deb"):
        raise SystemExit("dpkg-deb is required for local package extraction")
    ENV.mkdir(exist_ok=True)
    if not (ENV / "pyvenv.cfg").is_file():
        venv.EnvBuilder(with_pip=False, symlinks=True).create(ENV)
    run([sys.executable, "-m", "pip", "--python", PYTHON, "install",
         "--disable-pip-version-check", "--no-cache-dir", "-r",
         ROOT / "workloads/toolchain/requirements-cpu.txt"])
    downloads = TOOLS / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    package = downloads / "mlir-18-tools_18.1.3-1ubuntu1_amd64.deb"
    if not package.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            package.write_bytes(response.read())
    if hashlib.sha256(package.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("MLIR package SHA256 mismatch; extraction refused")
    run(["dpkg-deb", "-x", package, TOOLS / "mlir18"])
    opt = MLIR_BIN / "mlir-opt"
    run([opt, "--version"])
    run([PYTHON, "-c",
         "import torch; assert torch.version.cuda is None; print(torch.__version__)"])
    (TOOLS / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "mlir_version": "18.1.3", "package_url": URL,
        "package_sha256": SHA256, "python": platform.python_version(),
        "torch": "2.6.0+cpu", "system_install": False,
        "requirements_sha256": hashlib.sha256(
            (ROOT / "workloads/toolchain/requirements-cpu.txt").read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    print("Ready: .workload-env/bin/python -m workloads.compiler.frontend --out-dir build/workloads/frontend-smoke")


if __name__ == "__main__":
    main()
