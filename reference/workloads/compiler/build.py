"""Supported-op MLIR/C bridge to real LLVM RISC-V objects and RTL images.

This is not a general-purpose MLIR backend. The PyTorch frontend's normalized
Linalg operation is validated and consumed by a narrow target mapper; generated
C/intrinsics then pass through LLVM IR and Clang's RISC-V backend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

from workloads.registry import load_manifest, validate_manifest
from tools.lib import experiment_config
from tools.lib.experiment_config import digest as config_digest
from tools.lib.kernel_images import INTEGER_HELPERS_SOURCE, check_image_isa, integer_runtime
from tools.lib.kernel_images import CODE_BYTES, LEGACY_DMEM, REPRODUCIBLE_LINK, _layout, require_cold_cache, require_one_pass
from workloads.runtime.common.layout import main_memory_map

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "workloads/runtime"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Capture the source closure when this module loads, before the emitters are
# imported. Refuse to label already-imported code with a later on-disk revision.
# The closure is every file an image depends on: the emitters, the runtime, and the
# image helpers of tools/lib/kernel_images.py with the integer-helper source they compile.
SOURCE_FILES = [Path(__file__), ROOT / "workloads/registry.py",
                ROOT / "workloads/compiler/backends.py", ROOT / "workloads/compiler/frontend.py",
                ROOT / "workloads/ml/matmul.py", RUNTIME / "bin2words.py",
                RUNTIME / "startup.s", RUNTIME / "link.ld", RUNTIME / "provenance.json",
                RUNTIME / "include/gpu_simt.h", *sorted((ROOT / "workloads/hpc").glob("*.py")),
                ROOT / "tools/lib/kernel_images.py", INTEGER_HELPERS_SOURCE,
                *sorted(INTEGER_HELPERS_SOURCE.parent.glob("*.h"))]
SOURCE_HASHES = {str(path.relative_to(ROOT)): sha(path) for path in SOURCE_FILES}


def verify_image(image, manifest_sha256=None):
    """Reject changed compiler evidence before accepting an RTL measurement."""
    image = Path(image)
    manifest = image / "compiler_manifest.json"
    digest = sha(manifest)
    if manifest_sha256 is not None and digest != manifest_sha256:
        raise ValueError("Compiler manifest changed during simulation")
    record = json.loads(manifest.read_text())
    for name, expected_hash in record["artifact_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid compiler artifact path")
        path = image / relative
        if not path.is_file() or sha(path) != expected_hash:
            raise ValueError(f"Compiler artifact changed: {name}")
    return digest


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def execute(argv, logfile, timeout=300):
    argv = list(map(str, argv))
    with Path(logfile).open("w") as stream:
        subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)
    return argv


def frontend_python():
    """The Python of the workload environment that workloads/toolchain/bootstrap.py installs (its PYTHON)."""
    from workloads.toolchain.bootstrap import PYTHON
    if not PYTHON.is_file():
        raise ValueError("Missing workload Python environment; see workloads/README.md setup")
    return PYTHON


def preflight(specs, clang):
    """specs: validated workload definitions (workloads.registry.load_manifest); clang: the configured Clang
    (tools.clang, resolved)."""
    if not Path(clang).is_file():
        raise ValueError(f"Clang required for registered workload LLVM code generation (tools.clang): {clang}")
    for spec in specs:
        if spec["kind"] == "pytorch":
            frontend_python()


def prepare_ir(directory, spec, clang):
    if spec["kind"] == "pytorch":
        from workloads.compiler.frontend import extract_matmul_ir
        frontend_dir = directory / "frontend"
        s = spec["shape"]
        execute([frontend_python(), "-m", "workloads.compiler.frontend",
                 "--out-dir", frontend_dir, "--m", s["m"], "--k", s["k"],
                 "--n", s["n"], "--seed", spec["seed"], "--host-clang", clang], directory / "frontend.log")
        front = json.loads((frontend_dir / "frontend.json").read_text())
        # Consume actual normalized MLIR. This extractor rejects other operations
        # and must agree with the graph's data shapes, not simply the filename.
        semantic = extract_matmul_ir(frontend_dir / "normalized.mlir")
        if semantic["shape"] != spec["shape"] or semantic["op"] != spec["op"]:
            raise ValueError("Normalized MLIR differs from requested workload contract")
        ir = {**semantic, "inputs": {"input_a": front["inputs"]["a"],
                                      "input_b": front["inputs"]["b"]},
              "expected": front["expected"], "frontend": front,
              "arithmetic": {"fmas": s["m"]*s["k"]*s["n"],
                             "flops": 2*s["m"]*s["k"]*s["n"]}}
    else:
        from workloads.hpc.jacobi2d import build_ir
        ir = build_ir(spec["shape"]["n"], spec["shape"]["steps"])
    ir.update(schema_version=1, name=spec["name"], dtype="float32",
              tolerance=spec["tolerance"], workload_spec=spec)
    # Reference checking precedes codegen; target expected[] is never the host oracle.
    reference = reference_values(ir)
    check_values(ir["expected"], reference, ir["tolerance"], "Frontend reference")
    save(directory / "canonical_ir.json", ir)
    return ir


def reference_values(ir):
    if ir.get("dtype") != "float32":
        raise ValueError("Oracle requires float32")
    s, inputs = ir["shape"], ir["inputs"]
    fields = {"matmul": {"m", "k", "n"}, "jacobi2d": {"n", "steps"}}.get(ir.get("op"))
    if fields is None or not isinstance(s, dict) or set(s) != fields or any(
            type(value) is not int or value <= 0 for value in s.values()):
        raise ValueError("Invalid canonical operation shape")
    if ir["op"] == "jacobi2d" and s["n"] < 3:
        raise ValueError("Jacobi requires an interior grid")
    a, b = inputs["input_a"], inputs["input_b"]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in [*a, *b]):
        raise ValueError("Nonfinite or invalid input data")
    if ir["op"] == "matmul":
        m, k, n = s["m"], s["k"], s["n"]
        if len(a) != m*k or len(b) != k*n:
            raise ValueError("Matmul input shape/count mismatch")
        return [f32(math.fsum(a[i*k+t] * b[t*n+j] for t in range(k)))
                for i in range(m) for j in range(n)]
    if ir["op"] == "jacobi2d":
        from workloads.hpc.jacobi2d import reference
        if len(a) != s["n"]**2 or len(b) != s["n"]**2:
            raise ValueError("Jacobi input shape/count mismatch")
        return reference(a, b, s["n"], s["steps"])
    raise ValueError("Unsupported oracle operation")


def check_values(actual, expected, tolerance, label):
    if not isinstance(tolerance, dict) or set(tolerance) != {"atol", "rtol"} or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in tolerance.values()) or tolerance["rtol"] >= 1:
        raise ValueError(f"{label} invalid tolerance")
    if len(actual) != len(expected) or not actual:
        raise ValueError(f"{label} shape/count mismatch")
    if any(not math.isfinite(x) for x in [*actual, *expected]):
        raise ValueError(f"{label} nonfinite value")
    errors = [abs(x-y) for x, y in zip(actual, expected)]
    if any(e > tolerance["atol"] + tolerance["rtol"]*abs(y)
           for e, y in zip(errors, expected)):
        raise ValueError(f"{label} tolerance failure; maximum absolute error={max(errors)}")
    return {"max_abs_error": max(errors), "elements": len(actual),
            "atol": tolerance["atol"], "rtol": tolerance["rtol"]}


def validate_result(image, actual_bits):
    ir = json.loads((Path(image) / "canonical_ir.json").read_text())
    reference = reference_values(ir)
    check_values(ir["expected"], reference, ir["tolerance"], "Immutable frontend oracle")
    if any(type(x) is not int or not 0 <= x <= 0xffffffff for x in actual_bits):
        raise ValueError("Invalid output word")
    actual = [struct.unpack("<f", struct.pack("<I", word))[0] for word in actual_bits]
    return {"independent_host_oracle": "PASS",
            **check_values(actual, reference, ir["tolerance"], "RTL output")}


def data_header(ir):
    lines = ["#include <stdint.h>"]
    for name in ("input_a", "input_b"):
        values = ir["inputs"][name]
        # Non-const arrays deliberately live in the data region, not in .rodata beside the code.
        lines.append(f"float {name}[{len(values)}] __attribute__((aligned(64))) = {{" +
                     ",".join(float(f32(x)).hex() + "f" for x in values) + "};")
    lines.append(f"uint32_t expected[{len(ir['expected'])}] = {{" +
                 ",".join(f"0x{f32bits(x):08x}U" for x in ir["expected"]) + "};")
    return "\n".join(lines) + "\n"


def build_workload(out, core, tasks, physical_lanes, spec, prefix, *, clang, hardware_elements=None,
                   dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES, warmup="none", warm_dcache=False):
    """spec: the validated definition of the workload (workloads.registry.load_manifest of the run's
    configuration); the image records its digest. prefix and clang: the configured RISC-V toolchain prefix and
    Clang (tools.riscv_prefix, tools.clang). dmem_bytes, code_bytes: the main memory (memory_config); the link
    addresses, the stack bound and the image size follow its map (kernel_images._layout, main_memory_map), as the
    kernel images do. One pass, no data-cache warm-up: warmup must be "none" and warm_dcache false."""
    from workloads.compiler.backends import emit_program
    if core not in ("rvv", "gpu", "carillon"):
        raise ValueError("Unknown architecture")
    require_one_pass("the registered workloads", warmup)
    require_cold_cache("the registered workloads", warm_dcache)
    spec = validate_manifest(json.loads(json.dumps(spec)))
    name = spec["name"]
    source_hashes = dict(SOURCE_HASHES)
    definition = config_digest(spec)

    def unchanged():
        return all(sha(ROOT / path) == value for path, value in source_hashes.items())

    if not unchanged():
        raise ValueError("Workload compiler sources changed after import; restart the run")
    d = Path(out) / "images" / f"{core}-p{physical_lanes}-n{tasks}-{name}"
    d.mkdir(parents=True, exist_ok=False)
    # The link script of the main memory: workloads/runtime/link.ld at 64 KiB + 64 KiB, else generated.
    script, _, stack_bottom = _layout(d, dmem_bytes, RUNTIME / "link.ld", rodata_in_dmem=False, code_bytes=code_bytes)
    ir = prepare_ir(d, spec, clang)
    (d / "data.h").write_text(data_header(ir))
    (d / "program.c").write_text(emit_program(ir, core, tasks, physical_lanes, hardware_elements=hardware_elements))
    # The implemented ISA of each core (RVV: I, Zmmul, F, D, V, Zicsr; the others: I, Zmmul, F, Zicsr).
    isa = "rv32ifdv_zicsr_zmmul" if core == "rvv" else "rv32if_zicsr_zmmul"
    flags = ["--target=riscv32-unknown-elf", "-march="+isa, "-mabi=ilp32f", "-O1",
             "-ffp-contract=off", "-fno-fast-math", "-fno-builtin", "-fno-vectorize",
             "-fno-slp-vectorize", "-fno-unroll-loops", "-ffreestanding", "-fno-pic",
             "-fno-pie", "-msmall-data-limit=0", "-mno-relax", "-I", str(d),
             "-I", str(RUNTIME / "include")]
    commands = []
    commands.append(execute([clang, *flags, "-S", "-emit-llvm", d / "program.c", "-o", d / "target.ll"], d / "llvm.log"))
    commands.append(execute([clang, *flags, "-fstack-usage", "-c", d / "target.ll", "-o", d / "program.o"], d / "compile.log"))
    commands.append(execute([prefix+"gcc", "-march="+isa, "-mabi=ilp32f", "-ffreestanding",
                            "-nostdlib", "-static", "-fno-pie", "-no-pie", *REPRODUCIBLE_LINK,
                            "-Wl,--no-relax", "-Wl,-T,"+str(script),
                            "-Wl,-Map,"+str(d / "program.map"), RUNTIME / "startup.s",
                            d / "program.o", integer_runtime(d, prefix), "-o", d / "program.elf"], d / "link.log"))
    for args, log in ((["objdump", "-h"], "sections.txt"), (["objdump", "-d"], "disassembly.txt"), (["nm", "-n"], "symbols.txt")):
        execute([prefix+args[0], *args[1:], d / "program.elf"], d / log)
    if ".got" in (d / "sections.txt").read_text():
        raise ValueError("Unexpected GOT in bare-metal workload")
    check_image_isa(d / "disassembly.txt", core)
    symbols = (d / "symbols.txt").read_text()
    bss = re.search(r"^([0-9a-f]+) \w __bss_end$", symbols, re.M)
    # The 32 thread stacks of 512 B below the stack top of the link script.
    if not bss or int(bss[1], 16) >= stack_bottom:
        raise ValueError("Workload data collides with reserved thread stacks")
    stack_rows = [line.split("\t") for file in d.glob("*.su") for line in file.read_text().splitlines()]
    if not stack_rows or any(len(row) < 3 or row[2] != "static" for row in stack_rows):
        raise ValueError("Missing/static stack-usage proof")
    stack = sum(int(row[1]) for row in stack_rows)
    if stack > 512:
        raise ValueError("Workload exceeds 512-byte per-thread stack")
    # The one image of the main memory (code region at 0, data region at its base).
    execute([prefix+"objcopy", "-O", "binary", d / "program.elf", d / "main.bin"], d / "main_objcopy.log")
    execute([sys.executable, RUNTIME / "bin2words.py", d / "main.bin", d / "main.hex",
             hex(main_memory_map(code_bytes, dmem_bytes)["main_bytes"])], d / "main_image.log")
    expected = re.search(r"^([0-9a-f]+) [Dd] expected$", symbols, re.M)
    if not expected:
        raise ValueError("Missing writable expected[]")
    words = (d / "main.hex").read_text().splitlines()
    index = int(expected[1], 16)//4 + len(ir["expected"])-1
    # A finite, large corruption is outside the tolerance and tests the last index.
    words[index] = f"{f32bits(1000000.0):08x}"
    (d / "main_bad.hex").write_text("\n".join(words)+"\n")
    if not unchanged():
        raise ValueError("Workload compiler sources changed during compilation")
    record = {"schema_version": 1, "name": name, "core": core, "physical_lanes": physical_lanes,
              "tasks": tasks, "compiler_path": (
                  "supported-op MLIR/C bridge -> LLVM IR -> LLVM RISC-V -> GNU link"
                  if spec["kind"] == "pytorch" else
                  "HPC semantic IR -> generated C/intrinsics -> LLVM IR -> LLVM RISC-V -> GNU link"),
              "frontend_kind": spec["kind"], "commands": commands, "stack_bound_bytes": stack,
              "clang_version": subprocess.check_output([clang, "--version"], text=True).splitlines()[0],
              "linker_driver_version": subprocess.check_output([prefix+"gcc", "--version"], text=True).splitlines()[0],
              "source_sha256": source_hashes, "workload_definition_sha256": definition,
              "artifact_sha256": {str(p.relative_to(d)): sha(p) for p in d.rglob("*") if p.is_file()},
              "commercial_eda_used": False}
    if core == "rvv" and hardware_elements is not None and hardware_elements != physical_lanes:
        record.update(rvv_hardware_n=hardware_elements, rvv_vlen_bits=32 * hardware_elements,
                      rvv_dlen_bits=32 * physical_lanes, rvv_lmul=tasks // hardware_elements)
    save(d / "compiler_manifest.json", record)
    return d, len(ir["expected"]), stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=experiment_config.PATH,
                        help="experiment.json (any of its workload_definitions), or a frozen run copy "
                             "(the definitions it carries) (default: %(default)s)")
    parser.add_argument("--workload", required=True)
    parser.add_argument("--core", choices=("rvv", "gpu", "carillon"), required=True)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--physical-lanes", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    parser.add_argument("--clang", default=experiment_config.tool("clang", experiment_config.PATH))
    args = parser.parse_args()
    value = json.loads(args.config.read_text())
    definitions = (experiment_config.section("workload_definitions", args.config)
                   if value.get("schema_version") == 2 else value.get("workload_definitions", {}))
    spec = load_manifest(args.workload, definitions)
    preflight([spec], args.clang)
    image, count, stack = build_workload(args.out_dir, args.core, args.tasks, args.physical_lanes, spec, args.prefix,
                                         clang=args.clang)
    print(json.dumps({"image": str(image), "outputs": count, "stack_bound_bytes": stack}))


if __name__ == "__main__":
    main()
