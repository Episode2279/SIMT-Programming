"""Opt-in target source specifications; production builders remain unchanged."""
from pathlib import Path
import hashlib
import json
import importlib.util


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OPENCL_FLAGS = ["-x", "cl", "-cl-std=CL1.2", "-Xclang", "-finclude-default-header",
                "-Xclang", "-cl-ext=+cl_khr_fp64"]
# One compiler for every target source of all three cores: tools.clang of the
# selected configuration, which the caller passes (build_program's clang).
# Kernel translation units of every core get the same optimization flags; they
# follow (and so override) the framework's -O1 -fno-vectorize -fno-unroll-loops.
KERNEL_FLAGS = ["-O2", "-fvectorize", "-fslp-vectorize", "-funroll-loops"]
# RVV only: the implemented vector profile (ELEN 64, the configuration's exact
# VLEN, so no vlenb reads) and LLVM's vsetvli strip-mining (EVL tail folding;
# not the default in LLVM 20) instead of whole-register VLMAX blocks with a
# scalar remainder loop.
RVV_EVL_FLAGS = ["-mllvm", "-prefer-predicate-over-epilogue=predicate-dont-vectorize",
                 "-mllvm", "-force-tail-folding-style=data-with-evl"]


def rvv_kernel_flags(lmul, vlen):
    """Compiler flags of the RVV kernel unit; LMUL = 2N/P so one instruction covers N doubles."""
    if lmul not in (1, 2, 4, 8) or vlen not in (256, 512):
        raise ValueError("RVV LMUL must be 1, 2, 4 or 8 and VLEN 256 or 512")
    return [*KERNEL_FLAGS, f"-march=rv32ifd_zicsr_zmmul_zve64d_zvl{vlen}b", f"-mrvv-vector-bits={vlen}",
            "-mllvm", f"-riscv-v-register-bit-width-lmul={lmul}", *RVV_EVL_FLAGS]
from .isa import audit_elf
from workloads.compiler.fp64_isa import RECOMMENDED_MARCH
# Process-local builder instance: existing long jobs retain their unchanged
# production builder and narrower FP64 profile.
_spec=importlib.util.spec_from_file_location("_software_stack_builder",ROOT/"workloads/compiler/official_build.py")
_builder=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_builder)
_builder.audit_elf=audit_elf
_build_program=_builder.build_program


def native_isa(spec, core):
    """GPU/Carillon compile every target source for the implemented scalar ISA.

    Framework, runtime, libc, adapters and kernels all get Zmmul, so the
    multiplier counted in the core area is also used by its software. RVV's
    specification is returned unchanged: the official builder already compiles
    its scalar sources for IFD with Zmmul and its vector sources with V added.
    """
    if core == "rvv":
        return spec
    march = "-march=" + RECOMMENDED_MARCH[core]
    sources = []
    for entry in spec["sources"]:
        entry = dict(entry) if isinstance(entry, dict) else {"path": entry}
        entry["flags"] = [*[f for f in entry.get("flags", []) if not f.startswith("-march=")], march]
        sources.append(entry)
    spec["sources"] = sources
    spec.setdefault("metadata", {})["scalar_march"] = RECOMMENDED_MARCH[core]
    return spec


def build_program(spec, directory, core, *args, clang, **kwargs):
    """The official builder with the configured target compiler clang (tools.clang, resolved), which the
    image's metadata records. Last hook before compilation: also covers sources a workflow adds later."""
    if not Path(clang).is_file():
        raise ValueError(f"Target compiler missing: {clang} (tools.clang)")
    spec.setdefault("metadata", {})["target_compiler"] = str(clang)
    return _build_program(native_isa(spec, core), directory, core, *args, clang=str(clang), **kwargs)


TUNABLE = ("DLP_T_L1","DLP_T_L2","DLP_T_GEMM","DLP_T_SPARSE")


def tuning_values(core, stack, overrides=None):
    """Per-core direct-path thresholds (software_stack.tuning of the selected configuration); explicit
    overrides win (scans)."""
    values = dict(stack["tuning"]["cores"][core])
    values.update(overrides or {})
    if set(values) - set(TUNABLE):
        raise ValueError("Unknown tuning parameter: "+", ".join(sorted(set(values)-set(TUNABLE))))
    return values


def defined(spec, name, default):
    """Integer value of a -D define already in the spec (point defines)."""
    values = [d.split("=", 1)[1] for d in spec.get("defines", []) if d.split("=", 1)[0] == name]
    return int(values[-1]) if values else default


def add_backend(spec, core, stack, tuning=None):
    """Mutates a new build spec only; never rewrites frozen production sources. stack: the software_stack
    section of the selected configuration; the metadata records the tuning it gives (build_program records the
    compiler)."""
    spec.setdefault("include_dirs", []).append(str(HERE))
    spec.setdefault("provenance_files", []).extend(str(p) for p in (HERE/"abi.h",Path(__file__),HERE/"isa.py"))
    values = tuning_values(core, stack, tuning)
    spec["defines"] = [d for d in spec.get("defines", []) if d.split("=")[0] not in values]
    spec["defines"] += [f"{name}={value}" for name, value in sorted(values.items())]
    if core == "rvv":
        # Scalar launcher; the kernels are the only vector translation unit.
        flags = rvv_kernel_flags(defined(spec, "DLP_RVV_LMUL", 2), defined(spec, "DLP_RVV_VLEN", 256))
        spec["sources"] += [str(HERE/"rvv_backend.c"),{"path":str(HERE/"rvv_kernels.c"),"vector":True,"flags":flags}]
        spec.setdefault("metadata",{}).update(backend="plain C kernels, compiler-vectorized for RVV",
            kernel_flags=flags,kernel_sha256=hashlib.sha256((HERE/"rvv_kernels.c").read_bytes()).hexdigest(),
            kernel_form="output index innermost; per-output reference order")
    else:
        # Kernel and launcher use the core's implemented scalar ISA (Zmmul);
        # build_program() extends the same flag to every other source.
        march=["-march="+RECOMMENDED_MARCH[core]]
        spec["sources"] += [{"path":str(HERE/"opencl_runtime.c"),"flags":march},
                           {"path":str(HERE/"kernels.cl"),"flags":[*OPENCL_FLAGS,*KERNEL_FLAGS,*march]}]
        spec.setdefault("callbacks",{}).update({f:["dlp_opencl_worker"] for f in ("official_dispatch","official_worker_loop","main")})
        spec.setdefault("metadata",{}).update(backend="OpenCL C AOT "+core,
            full_opencl_runtime=False,pocl_used=False,kernel_sha256=hashlib.sha256((HERE/"kernels.cl").read_bytes()).hexdigest(),
            kernel_march=RECOMMENDED_MARCH[core],kernel_flags=[*KERNEL_FLAGS,*march],
            kernel_form="one output per work-item; grid-stride",
            workgroup_policy="one resident group; local_size <= hardware contexts; zero global offset; grid-stride BLAS/HPCG kernels",
            local_storage="256 target bytes in unified uncached memory; not a new SRAM")
    spec["metadata"].update(software_stack_abi=3,numerical_mode="strict source order, no contraction",
                           kernel_code="compiler-generated only: no intrinsics, no manual blocking or unrolling",
                           hardware_modified=False,tuning=values)
    return spec
