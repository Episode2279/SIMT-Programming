# Local workload compiler tools

Run from the repository root:

```sh
python3 workloads/toolchain/bootstrap.py
.workload-env/bin/python -m workloads.compiler.frontend \
  --out-dir build/workloads/frontend-smoke --m 32 --k 32 --n 32 --seed 0
```

The bootstrap uses CPU-only PyTorch 2.6.0, NumPy 2.2.6 and a locally extracted
Ubuntu MLIR 18.1.3 package. It changes neither system Python nor system packages,
does not install CUDA and does not build LLVM from source. Downloads and expanded
tools live in ignored `.workload-env/` and `.workload-toolchain/`; keep these
separate from generated experiment results. The qualified host is Ubuntu 24.04
amd64 with Python 3.12, system pip and libLLVM18; the lowered LLVM IR is compiled for
the host check with the configured `tools.clang`. Missing host prerequisites
produce an error rather than an implicit sudo operation.

The frontend really exports a PyTorch graph, checks its complete operator/shape
subset, translates that graph to `linalg.matmul`, verifies and normalizes it with
`mlir-opt`, and reads the normalized module back through a strict subset parser.
The actual normalized MLIR is also lowered to LLVM IR and compiled/executed on
the host against the deterministic PyTorch oracle. All shapes, inputs and oracles
are preserved in `frontend.json`; target emitters must consume the parsed MLIR.

This is a **project-specific ATen-to-Linalg translator for one static FP32 matrix
multiply**, not torch-mlir and not a general neural-network compiler. Target code
generation is a separate supported-op C/intrinsic bridge; host LLVM validation
does not establish RTL correctness. Unsupported operators, dynamic shapes,
non-FP32 tensors and changed module semantics fail closed.

## FP64 toolchain

The FP64 flow takes its compilers from the configuration: `tools.clang` (LLVM
20.1.8) for the C/LLVM code generation of the RVV and Carillon programs, and the
RISC-V GCC/binutils of `tools.riscv_prefix` for the GPU and MIMD programs (`ilp32`
with the odd f registers reserved) and for assembly, linking and ELF images. Both
are user-local extractions next to the repository (`../llvm-20.1.8`,
`../riscv-toolchain`); no sudo or system package installation is required. A
prefix may name wrappers that supply only their child process with the
extraction's shared-library directory.

The neighboring OSS CAD Suite supplies Verilator 5.051, Yosys 0.67+153 and the
Slang frontend. OpenSTA 2.6.0 is the neighboring user-local OpenROAD package;
the synthesis runner's `opensta_environment()` supplies its bundled library
path. A raw `sta` invocation without that environment can fail even though the
configured synthesis runner works. ASAP7 RVT/TT NLDM and vendored HardFloat
remain in `third_party/`; no library redownload or commercial EDA is involved.

On a host whose tools live elsewhere, select them in a copy of `experiment.json`
(`--config`, make `CONFIG`); no environment variable or `PATH` entry selects a
tool.

Upstream references:

- [Official CPU PyTorch installation versions](https://pytorch.org/get-started/previous-versions/)
- [PyTorch export](https://docs.pytorch.org/docs/stable/export.html)
- [MLIR LLVM lowering](https://mlir.llvm.org/docs/TargetLLVMIR/)
- [Ubuntu MLIR18 package](https://packages.ubuntu.com/noble-updates/mlir-18-tools)
