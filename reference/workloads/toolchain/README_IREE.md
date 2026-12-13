# IREE and Turbine verification tools

**Archived** (README, [Archived flows](../../README.md#archived-flows)).

This optional toolchain tests the upstream PyTorch frontend and IREE compiler
without replacing the first-round workload compiler or changing the RTL.
It uses released IREE Turbine, compiler and runtime 3.9.0 packages with CPU-only
PyTorch 2.6.0 and NumPy 2.2.6. Linux x86_64 and Python 3.12 are required.

## Install and check

From the repository root:

```sh
python3 workloads/toolchain/bootstrap_iree.py
python3 workloads/toolchain/bootstrap_iree.py --check-only

# Real export, host execution and RV32 static object verification.
.workload-iree-env/bin/python -m workloads.compiler.iree_verify

# Execute the generated kernels on three-core RTL models prepared by
# workloads/compiler/iree_parallel_run.py (one {core}-p8-n8 directory per core).
.workload-iree-env/bin/python -m workloads.compiler.iree_end_to_end --model-root MODELS --seeds 11 29 97
```

The installer creates `.workload-iree-env/`, downloads only binary wheels, and
uses neither sudo nor a source LLVM build. It does not modify `.workload-env/`,
the first-round MLIR18 installation, or system Python. The independent environment
contains another CPU PyTorch installation; it is not a package overlay on the
first-round environment. Both requirements files pin all installed dependencies.
The installed environment occupies approximately 1.3 GiB on this server.

The CPU-only PyTorch wheel is selected explicitly from the official PyTorch
CPU index. IREE packages come from PyPI. A post-installation check imports
`iree.turbine.aot`, `iree.compiler` and `iree.runtime`, checks their pinned versions,
checks dependency consistency, and rejects a CUDA-enabled PyTorch installation.
`--check-only` performs the import/version checks without installing packages or
using the network.
The upstream runtime wheel advertises optional CUDA/HIP/Vulkan drivers loaded
dynamically; no CUDA/HIP toolkit or NVIDIA Python package is installed here, and
this verification uses the CPU drivers.

Installed entry points include:

```text
.workload-iree-env/bin/python
.workload-iree-env/bin/iree-compile
.workload-iree-env/bin/iree-opt
.workload-iree-env/bin/iree-run-module
```

## Dependency provenance

`.workload-toolchain/iree/` contains the installation logs, pip JSON reports with
wheel URLs and hashes, a complete `freeze.txt`, and `manifest.json` with imported
package paths, versions and requirements-file hashes. These are local toolchain
metadata, not workload performance results. Re-running installation refreshes
the reports; already installed packages appear in the complete freeze and
manifest even when pip has nothing new to download.

## Validation boundaries

Successful imports establish that the pinned Python packages load together.
Host execution additionally validates exported model semantics. RISC-V
cross-compilation validates a target code-generation path, but does not establish
that the complete IREE runtime fits the project's 64 KiB memories or executes on
the three RTL cores. Those require separate target ABI, ISA and runtime checks.
The custom GPU and Carillon targets also need their own parallel-work mapping;
an ordinary RISC-V CPU target does not provide it automatically.

The recorded verification
passes GEMM32 and a tiny MLP on the host and emits scalar/vector RV32 objects.
The follow-up RTL integration
executes those objects through a small static executable-library ABI adapter on
all three cores. It supports these two fixed graphs and hart 0 only, not the
full VM/HAL runtime or GPU/Carillon parallel work assignment. See
[execution options and retained-model requirements](../README.md#optional-upstream-ireeturbine-and-end-to-end-rtl-execution).

## Upstream references

- [IREE PyTorch integration and CPU package setup](https://iree.dev/guides/ml-frameworks/pytorch/)
- [IREE Python package names and installation](https://iree.dev/reference/bindings/python/)
- [Turbine AOT frontend](https://github.com/iree-org/iree-turbine)
- [IREE CPU deployment](https://iree.dev/guides/deployment-configurations/cpu/)
- [IREE bare-metal deployment](https://iree.dev/guides/deployment-configurations/bare-metal/)
