"""Independent upstream Turbine/IREE smoke test, not a three-core RTL backend.

Run with .workload-iree-env/bin/python -m workloads.compiler.iree_verify.
Exports static FP32 GEMM and an MLP, executes both on the host, then emits
RV32 static executable libraries and audits their machine instructions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from tools.lib import experiment_config

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ("rv32-scalar", "rv32-vector")


def target_flags(target, object_path, dump_dir):
    if target not in TARGETS:
        raise ValueError(f"Unknown target: {target}")
    # The vector probe is code-generation evidence, not qualification against
    # this project's incomplete comparison-core RVV instruction subset.
    features = "+f,+zmmul,+zicsr,-m,-a,-d,-c"
    if target == "rv32-vector":
        features += ",+zve32f,+zvl256b"
    return ["--iree-hal-target-device=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
            "--iree-llvmcpu-target-triple=riscv32-pc-linux-elf",
            "--iree-llvmcpu-target-cpu=generic-rv32",
            "--iree-llvmcpu-target-abi=ilp32f",
            f"--iree-llvmcpu-target-cpu-features={features}",
            "--iree-llvmcpu-link-embedded=false", "--iree-llvmcpu-link-static",
            f"--iree-llvmcpu-static-library-output-path={object_path}",
            "--iree-vm-target-index-bits=32",
            "--iree-llvmcpu-enable-ukernels=none",
            "--iree-llvmcpu-disable-distribution=true",
            "--iree-stream-partitioning-favor=min-peak-memory",
            f"--iree-hal-dump-executable-files-to={dump_dir}"]


def disassembly_mnemonics(text):
    result = set()
    # GNU objdump emits a 4/8-digit encoding; LLVM may emit spaced bytes.
    pattern = r"^\s*[0-9a-fA-F]+:\s+(?:(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{4}|[0-9a-fA-F]{2})\s+)+([a-z][a-z0-9_.]*)\b"
    for line in text.splitlines():
        match = re.match(pattern, line)
        if match:
            result.add(match.group(1))
    return sorted(result)


def audit_mnemonics(mnemonics, target):
    if target not in TARGETS:
        raise ValueError(f"Unknown target: {target}")
    vectors = sorted(m for m in mnemonics if m.startswith("v"))
    forbidden = []
    for mnemonic in mnemonics:
        parts = mnemonic.split(".")
        if (mnemonic.startswith(("div", "rem", "amo", "lr.", "sc.", "c.")) or
                mnemonic in ("fld", "fsd") or
                (mnemonic.startswith("f") and "d" in parts) or
                (target == "rv32-scalar" and mnemonic.startswith("v"))):
            forbidden.append(mnemonic)
    return {"forbidden_mnemonics": sorted(set(forbidden)),
            "vector_mnemonics": vectors}


def check_numeric(actual, expected, atol=2e-5, rtol=2e-5):
    import numpy as np
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (actual.shape != expected.shape or not actual.size or
            not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        raise ValueError("Shape mismatch, empty output, or nonfinite output")
    if not (0 <= atol < float("inf") and 0 <= rtol < 1):
        raise ValueError("Invalid tolerance")
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    if np.any(error > atol + rtol * np.abs(expected)):
        raise ValueError(f"Numerical tolerance failure: {float(error.max())}")
    return {"max_abs_error": float(error.max()), "elements": int(actual.size),
            "atol": atol, "rtol": rtol}


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def execute(command, logfile, timeout=180):
    command = list(map(str, command))
    with Path(logfile).open("w") as output:
        subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)
    return command


def capture(command, path):
    text = subprocess.check_output(list(map(str, command)), text=True)
    Path(path).write_text(text)
    return text


def verify(out, prefix):
    """prefix: the configured RISC-V binutils prefix (tools.riscv_prefix) of the object inspection."""
    import numpy as np
    import torch
    import iree.turbine.aot as aot
    import iree.runtime as runtime
    from workloads.ml.matmul import Matmul

    torch.set_num_threads(1)
    torch.manual_seed(20261015)
    mlp = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(),
                              torch.nn.Linear(16, 4)).eval()
    cases = [("gemm32", Matmul().eval(), [(32, 32), (32, 32)]),
             ("tiny_mlp", mlp, [(4, 8)])]
    compiler = Path(sys.executable).parent / "iree-compile"
    if not compiler.is_file():
        raise ValueError("Use the isolated IREE environment; iree-compile is missing")
    for tool in (prefix + name for name in ("objdump", "readelf", "nm", "size")):
        if not shutil.which(tool):
            raise ValueError(f"Required object-inspection tool missing: {tool}")
    out.mkdir(parents=True, exist_ok=False)
    records = []
    summary = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
               "status": "RUNNING", "scope": "host execution and RV32 static code generation",
               "rtl_execution": "NOT_RUN", "parallel_target_mapping": "NOT_IMPLEMENTED",
               "default_workflow_changed": False,
               "packages": {p: importlib.metadata.version(p) for p in
                            ("torch", "numpy", "iree-turbine", "iree-base-compiler", "iree-base-runtime")},
               "cases": records}
    save(out / "results.json", summary)
    capture([compiler, "--version"], out / "compiler-version.txt")
    try:
        for name, model, shapes in cases:
            print(f"[iree] {name}: export + host execution", flush=True)
            d = out / name
            d.mkdir()
            generator = torch.Generator().manual_seed(11)
            args = tuple(torch.randn(shape, generator=generator) * 0.25 for shape in shapes)
            program = torch.export.export(model, args)
            torch.export.save(program, d / "model.pt2")
            (d / "exported_graph.txt").write_text(str(program.graph_module.graph) + "\n")
            exported = aot.export(model, args=args)
            exported.save_mlir(str(d / "turbine.mlir"))
            host_cmd = execute([compiler, d / "turbine.mlir",
                                "--iree-hal-target-device=local",
                                "--iree-hal-local-target-device-backends=llvm-cpu",
                                "--iree-llvmcpu-target-cpu=host",
                                "--iree-llvmcpu-enable-ukernels=none",
                                "-o", d / "host.vmfb"], d / "host-compile.log")
            module = runtime.load_vm_flatbuffer((d / "host.vmfb").read_bytes(), driver="local-sync")
            trials = []
            for seed in (11, 29, 97):
                generator.manual_seed(seed)
                inputs = tuple(torch.randn(shape, generator=generator) * 0.25 for shape in shapes)
                with torch.no_grad():
                    reference = model(*inputs).numpy()
                actual = module.main(*(x.numpy() for x in inputs)).to_host()
                result = check_numeric(actual, reference)
                # Deliberately alter one result; the same independent checker
                # must reject it without changing the real output.
                bad = actual.copy()
                bad.flat[-1] += 1.0
                try:
                    check_numeric(bad, reference)
                except ValueError:
                    negative = "PASS"
                else:
                    raise ValueError("Negative numerical control was incorrectly accepted")
                np.savez(d / f"trial-{seed}.npz", **{f"input{i}": x.numpy() for i, x in enumerate(inputs)},
                         expected=reference, actual=actual)
                trials.append({"seed": seed, "status": "PASS", "negative_control": negative, **result})
            record = {"case": name, "input_shapes": shapes, "export": "PASS",
                      "host_status": "PASS", "host_command": host_cmd, "host_trials": trials, "targets": []}
            records.append(record)
            save(out / "results.json", summary)
            for target in TARGETS:
                print(f"[iree] {name}: {target}", flush=True)
                target_dir = d / target
                target_dir.mkdir()
                obj = target_dir / "kernel.o"
                command = [compiler, d / "turbine.mlir", *target_flags(target, obj, target_dir / "dump"),
                           "-o", target_dir / "model.vmfb"]
                target_record = {"target": target, "command": list(map(str, command)),
                                 "rtl_execution": "NOT_RUN"}
                record["targets"].append(target_record)
                try:
                    execute(command, target_dir / "compile.log")
                    asm = capture([prefix + "objdump", "-d", "-M", "no-aliases", obj],
                                  target_dir / "disassembly.txt")
                    attrs = capture([prefix + "readelf", "-hA", obj], target_dir / "elf-attributes.txt")
                    undefined = capture([prefix + "nm", "-u", obj], target_dir / "undefined-symbols.txt")
                    capture([prefix + "size", "-A", obj], target_dir / "section-sizes.txt")
                    mnemonics = disassembly_mnemonics(asm)
                    if not mnemonics or "ELF32" not in attrs or "RISC-V" not in attrs:
                        raise ValueError("No decoded instructions or wrong object architecture")
                    if re.search(r"^\s*[0-9a-fA-F]+:.*\.(?:word|[248]byte)\b", asm, re.MULTILINE):
                        raise ValueError("Undecoded instruction/data in executable section; manual audit required")
                    audit = audit_mnemonics(mnemonics, target)
                    target_record.update(codegen_status="PASS", **audit, mnemonics=mnemonics,
                                         object_bytes=obj.stat().st_size,
                                         undefined_symbols=undefined.splitlines(),
                                         isa_audit="PASS" if not audit["forbidden_mnemonics"] else "FAIL",
                                         vector_instructions_present=bool(audit["vector_mnemonics"]))
                except (subprocess.SubprocessError, ValueError, OSError) as error:
                    target_record.update(codegen_status="FAIL", error=str(error))
                save(out / "results.json", summary)
        summary["status"] = "PASS" if all(t.get("codegen_status") == "PASS" and t.get("isa_audit") == "PASS"
                                             for r in records for t in r["targets"]) else "PARTIAL"
    except BaseException as error:
        summary.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["artifact_sha256"] = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(out.rglob("*")) if p.is_file() and p.name != "results.json"}
        summary["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (Path(__file__), ROOT / "workloads/ml/matmul.py")}
        save(out / "results.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build/workloads" /
                        ("iree-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    parser.add_argument("--prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    result = verify(args.out_dir.resolve(), args.prefix)
    print(json.dumps({"status": result["status"], "results": str(args.out_dir / "results.json")}))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
