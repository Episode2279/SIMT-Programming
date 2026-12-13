"""Controlled, distributed IREE kernels for the three-core parallel experiment.

Only compiler lowering configurations are changed: arithmetic remains the
Turbine-exported PyTorch graph.  Distribution tiles own disjoint output regions;
the reduction dimension is never distributed (no split-K).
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
from workloads.compiler.iree_verify import (
    ROOT, audit_mnemonics, capture, check_numeric, disassembly_mnemonics,
    execute, save, target_flags,
)

CASES = {
    "gemm32": {"m": 32, "k": 32, "n": 32, "dispatch_shapes": [(32, 32, 32)]},
    "mlp32": {"m": 32, "k": 8, "n": 32,
              "dispatch_shapes": [(32, 32, 8), (32, 32, 32)]},
    "gemm_tail": {"m": 5, "k": 7, "n": 13, "dispatch_shapes": [(5, 13, 7)]},
    "gemm_idle": {"m": 2, "k": 7, "n": 13, "dispatch_shapes": [(2, 13, 7)]},
}


def configure_tiles(text: str, *, columns: int, rows: int) -> str:
    """Replace CPU lowering tiles, failing closed on unsupported op/rank.

    The current fixed graphs use rank-two output elementwise ops and rank-three
    matmul loop nests (M,N,K).  Distribution and vector tiles agree so every
    dispatch invocation computes exactly one rectangular output tile.
    """
    if columns not in (1, 4, 8, 16, 32) or rows not in (1, 2):
        raise ValueError("Unsupported output tile")
    seen = 0

    def replace(match):
        nonlocal seen
        old = match.group(1)
        vectors = re.search(r"vector_common_parallel = \[([^]]+)\]", old)
        if vectors is None:
            raise ValueError(f"Missing parallel vector tiling: {old}")
        rank = len(vectors.group(1).split(","))
        if rank not in (2, 3):
            raise ValueError(f"Unsupported loop rank: {rank}")
        tile = [rows, columns] + ([0] if rank == 3 else [])
        parts = ["distribution = " + str(tile),
                 "vector_common_parallel = " + str(tile)]
        if rank == 3:
            parts.append("vector_reduction = [0, 0, 1]")
        seen += 1
        return "#iree_cpu.lowering_config<" + ", ".join(parts) + ">"

    result = re.sub(r"#iree_cpu\.lowering_config<([^>]+)>", replace, text)
    if not seen:
        raise ValueError("No CPU lowering configurations found")
    return result


def preserve_resources(configured: str, source: str) -> str:
    """Retain Turbine tensor resources across textual compile phase boundaries.

    IREE 3.9's compile-to text output references resources but omits their payload
    block.  Copy the original immutable resource block, never synthesize values.
    Unknown/newly generated resources fail closed instead of becoming zeros.
    """
    references = set(re.findall(r"dense_resource<([^>]+)>", configured))
    if not references or "{-#" in configured:
        return configured
    if "{-#" not in source:
        raise ValueError("Compiler output requires absent tensor resources")
    resources = source[source.index("{-#"):]
    definitions = set(re.findall(r"^\s*([A-Za-z0-9_.]+):\s*\"0x", resources, re.MULTILINE))
    if not references <= definitions:
        raise ValueError(f"Unresolved tensor resources: {references - definitions}")
    return configured + "\n\n" + resources


def extract_grids(hal_text: str):
    constants = {name: int(value) for name, value in
                 re.findall(r"(%[A-Za-z0-9_-]+) = arith\.constant (-?\d+) : index", hal_text)}
    grids = []
    for values in re.findall(r"hal\.command_buffer\.dispatch[^\n]+workgroups\(\[([^]]+)\]\)", hal_text):
        grid = [constants[x.strip()] for x in values.split(",")]
        if len(grid) != 3 or any(x <= 0 for x in grid):
            raise ValueError(f"Invalid dispatch grid: {grid}")
        grids.append(grid)
    if not grids:
        raise ValueError("No constant dispatch grids found")
    return grids


def vector_contract(asm: str, n: int):
    """Prove every emitted vector configuration has VLMAX <= requested N."""
    settings = re.findall(r"\bvset(?:i)?vli\s+([^\n]+)", asm)
    if not settings:
        raise ValueError("Vector target has no vector configuration instructions")
    states = []
    for setting in settings:
        match = re.search(r",e(\d+),m(f?[1248]),", setting)
        if not match:
            raise ValueError(f"Unknown vector setting: {setting}")
        sew = int(match.group(1))
        lmul = 1 / int(match.group(2)[1:]) if match.group(2).startswith("f") else int(match.group(2))
        vlmax = int(256 * lmul / sew)
        if sew != 32 or vlmax > n or lmul > n / 8:
            raise ValueError(f"RVV N{n} vector contract violated: {setting}")
        states.append({"sew": sew, "lmul": lmul, "vlmax": vlmax})
    return {"vlen_bits": 256, "requested_n": n, "max_vlmax": max(x["vlmax"] for x in states),
            "max_lmul": max(x["lmul"] for x in states), "settings": states}


def comparison_isa_unsupported(mnemonics, target):
    """Reject instructions disabled in the frozen comparison RTL profile.

    VID and mask-prefix operations share ENABLE_VECTOR_PERMUTE with slides in
    this implementation. LLVM may emit VID for masked tails even when the
    source graph contains no explicit permutation.
    """
    permute_prefixes = ("vslide", "vfslide", "vrgather", "vcompress",
                        "vid.", "viota.", "vmsbf.", "vmsif.", "vmsof.")
    # Scalar Zmmul (MUL, MULH, MULHSU, MULHU) is implemented by every core, the RVV scalar core included.
    return sorted(m for m in mnemonics if m in {"lbu", "lhu"} or
                  (target == "rv32-vector" and m.startswith(permute_prefixes + ("vdiv", "vrem"))))


def tensor_contract(case: str):
    spec = CASES[case]
    tensors = {"input0": {"shape": [spec["m"], spec["k"]], "source": "input0"},
               "output": {"shape": [spec["m"], spec["n"]], "source": "output"}}
    if case == "mlp32":
        tensors.update(packed_weights={"shape": [1280], "source": "packed_weights"},
                       temporary={"shape": [32, 32], "source": "temporary"})
        bindings = [["input0", "packed_weights", "temporary"],
                    ["temporary", "packed_weights", "output"]]
    else:
        tensors["input1"] = {"shape": [spec["k"], spec["n"]], "source": "input1"}
        bindings = [["input0", "input1", "output"]]
    return tensors, bindings


def ownership_contract(m: int, n: int, rows: int, columns: int):
    """Check the flattened tile bijection, including clipped final tiles."""
    column_tiles = (n + columns - 1) // columns
    groups = ((m + rows - 1) // rows) * column_tiles
    counts = [[0] * n for _ in range(m)]
    for group in range(groups):
        row = (group // column_tiles) * rows
        col = (group % column_tiles) * columns
        for i in range(row, min(row + rows, m)):
            for j in range(col, min(col + columns, n)):
                counts[i][j] += 1
    if any(count != 1 for row_counts in counts for count in row_counts):
        raise ValueError("Missing or duplicated output ownership")
    return {"workgroups": groups, "elements": m * n, "every_output_owned_once": True,
            "partial_row_tile": bool(m % rows), "partial_column_tile": bool(n % columns)}


def audit_workgroup_reads(dump: Path, exports):
    """Check each final LLVM dispatch actually reads its workgroup ID."""
    text = "\n".join(p.read_text() for p in dump.glob("*.optimized.ll"))
    evidence = []
    for name in exports:
        pattern = r'^define[^\n]*@"' + re.escape(name) + r'"\(([^\n]+)\)[^\n]*\{(.*?)^\}'
        match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
        if not match:
            raise ValueError(f"Dispatch missing from final LLVM IR: {name}")
        last_arg = match.group(1).rsplit(",", 1)[-1]
        pointer = re.search(r"(%[A-Za-z0-9_]+)\s*$", last_arg)
        if pointer is None or not re.search(r"load i32, ptr " + re.escape(pointer.group(1)) + r"(?:,|\s)", match.group(2)):
            raise ValueError(f"Dispatch does not read workgroup X ID: {name}")
        evidence.append({"export": name, "reads_workgroup_x_id": True})
    return evidence


def compile_target(source: Path, target: str, n: int, variant: str, out: Path, *, prefix: str):
    """prefix: the configured RISC-V binutils prefix (tools.riscv_prefix) of the object inspection."""
    if n not in (8, 16, 32) or variant not in ("baseline", "reuse2"):
        raise ValueError("Unsupported experiment configuration")
    compiler = Path(sys.executable).parent / "iree-compile"
    out.mkdir(parents=True, exist_ok=False)
    obj = out / "kernel.o"
    flags = [x for x in target_flags(target, obj, out / "dump")
             if not x.startswith("--iree-llvmcpu-disable-distribution=")]
    # Both targets keep +zmmul,-m from target_flags: the RVV scalar core implements Zmmul like the
    # other cores, and no core has an integer divider.
    flags += ["--iree-llvmcpu-disable-distribution=false",
              "--iree-llvmcpu-loop-vectorization=false",
              "--iree-llvmcpu-slp-vectorization=false"]
    if target == "rv32-vector":
        flags += [f"--riscv-v-fixed-length-vector-lmul-max={n // 8}",
                  "--riscv-v-vector-bits-min=256"]
    configured = out / "configured.mlir"
    commands = [execute([compiler, source, *flags,
                         "--compile-to=executable-configurations", "-o", configured],
                        out / "configure.log")]
    columns = n if target == "rv32-vector" else 1
    rows = 1 if variant == "baseline" else 2
    tiled = out / "tiled.mlir"
    tiled.write_text(preserve_resources(
        configure_tiles(configured.read_text(), columns=columns, rows=rows), source.read_text()))
    hal = out / "hal.mlir"
    commands.append(execute([compiler, tiled, *flags,
                             "--compile-from=executable-configurations", "--compile-to=hal",
                             "-o", hal], out / "compile.log"))
    hal.write_text(preserve_resources(hal.read_text(), source.read_text()))
    commands.append(execute([compiler, hal, "--compile-from=hal", "--iree-vm-target-index-bits=32",
                             "-o", out / "model.vmfb"], out / "serialize.log"))
    asm = capture([prefix + "objdump", "-d", "-M", "no-aliases", obj],
                  out / "disassembly.txt")
    mnemonics = disassembly_mnemonics(asm)
    audit = audit_mnemonics(mnemonics, target)
    unsupported = comparison_isa_unsupported(mnemonics, target)
    if audit["forbidden_mnemonics"] or unsupported:
        raise ValueError(f"Forbidden instructions: {audit['forbidden_mnemonics'] + unsupported}")
    undefined = capture([prefix + "nm", "-u", obj], out / "undefined-symbols.txt")
    if undefined.strip():
        raise ValueError(f"Unexpected unresolved kernel helper calls: {undefined.strip()}")
    case = source.parent.name
    spec = CASES[case]
    exports = re.findall(r"hal\.executable\.export public @([^ ]+) ordinal", configured.read_text())
    expected_exports = [f"main$async_dispatch_{i}_matmul_{m}x{cols}x{k}_f32"
                        for i, (m, cols, k) in enumerate(spec["dispatch_shapes"])]
    if exports != expected_exports:
        raise ValueError(f"Unexpected dispatch sequence: {exports}")
    grids = extract_grids(hal.read_text())
    expected_grid = [((spec["m"] + rows - 1) // rows) * ((spec["n"] + columns - 1) // columns), 1, 1]
    if grids != [expected_grid] * len(exports):
        raise ValueError(f"Compiler grid differs from output tiling contract: {grids}")
    if case == "mlp32":
        if "binding(1) alignment(64) offset(%c4096)" not in configured.read_text():
            raise ValueError("MLP packed weight0 layout changed")
        if "binding(1) alignment(64) offset(%c0)" not in configured.read_text():
            raise ValueError("MLP packed weight1 layout changed")
    query = re.findall(r"\n([A-Za-z0-9_$]+_library_query)\(", (out / "kernel.h").read_text())
    if len(query) != 1:
        raise ValueError(f"Unexpected query symbols: {query}")
    tensors, bindings = tensor_contract(case)
    record = {"schema_version": 1, "case": case, "target": target, "n": n,
              "variant": variant, "tile": [rows, columns], "commands": commands,
              "object": "kernel.o", "header": "kernel.h", "query_symbol": query[0],
              "model_case": case, "tensors": tensors, "output_tensor": "output",
              "dispatches": [{"export": export, "grid": grid, "bindings": binding,
                               "constants": [], "scratch_bytes": 0}
                              for export, grid, binding in zip(exports, grids, bindings)],
              "output_ownership": "x-only flattened row-major tile ID; column tile changes fastest",
              "ownership_check": ownership_contract(spec["m"], spec["n"], rows, columns),
              "llvm_workgroup_read_check": audit_workgroup_reads(out / "dump", exports),
              "split_k": False, "mnemonics": mnemonics, **audit,
              "max_kernel_frame_bytes": max([0] + [int(x) for x in re.findall(r"addi\s+sp,sp,-(\d+)", asm)]),
              "vector_contract": vector_contract(asm, n) if target == "rv32-vector" else None}
    save(out / "artifact.json", record)
    return record


def qualify_host_tiling(source: Path, rows: int, columns: int, out: Path, seeds):
    """Execute the exact distribution tiling on the host with IREE's runtime."""
    import numpy as np
    import iree.runtime as runtime
    compiler = Path(sys.executable).parent / "iree-compile"
    out.mkdir()
    flags = ["--iree-hal-target-device=local",
             "--iree-hal-local-target-device-backends=llvm-cpu",
             "--iree-llvmcpu-target-cpu=host", "--iree-llvmcpu-enable-ukernels=none",
             "--iree-llvmcpu-disable-distribution=false"]
    configured = out / "configured.mlir"
    execute([compiler, source, *flags, "--compile-to=executable-configurations", "-o", configured],
            out / "configure.log")
    tiled = out / "tiled.mlir"
    tiled.write_text(preserve_resources(
        configure_tiles(configured.read_text(), columns=columns, rows=rows), source.read_text()))
    execute([compiler, tiled, *flags, "--compile-from=executable-configurations",
             "-o", out / "model.vmfb"], out / "compile.log")
    module = runtime.load_vm_flatbuffer((out / "model.vmfb").read_bytes(), driver="local-sync")
    results = []
    for seed in seeds:
        with np.load(source.parent / f"trial-{seed}.npz", allow_pickle=False) as data:
            inputs = [data[key] for key in sorted(data.files) if key.startswith("input")]
            actual = module.main(*inputs).to_host()
            result = check_numeric(actual, data["expected"])
            bad = actual.copy()
            bad.flat[-1] += 1.0
            try:
                check_numeric(bad, data["expected"])
            except ValueError:
                pass
            else:
                raise ValueError("Tiled host negative control accepted corrupted output")
            results.append({"seed": seed, "status": "PASS", "negative_control": "PASS", **result})
    save(out / "results.json", {"status": "PASS", "tile": [rows, columns], "trials": results})
    return results


def export_cases(out: Path, seeds=(11, 29, 97), cases=("gemm32", "mlp32")):
    """Export the fixed workload graphs and independent PyTorch references."""
    import numpy as np
    import torch
    import iree.turbine.aot as aot
    import iree.runtime as runtime
    from workloads.ml.matmul import Matmul

    torch.set_num_threads(1)
    torch.manual_seed(20261015)
    mlp = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(),
                              torch.nn.Linear(32, 32)).eval()

    class ContiguousWeightMlp(torch.nn.Module):
        """Same FP32 MLP, with compile-time contiguous (K,N) weight storage.

        Applied to all architectures.  This avoids RVV permutation instructions
        disabled in the comparison core; it is a tensor-layout transformation,
        not a hand-written compute kernel or a change to reduction ownership.
        """
        def __init__(self, original):
            super().__init__()
            self.register_buffer("weight0_t", original[0].weight.detach().T.contiguous())
            self.register_buffer("bias0", original[0].bias.detach())
            self.register_buffer("weight1_t", original[2].weight.detach().T.contiguous())
            self.register_buffer("bias1", original[2].bias.detach())

        def forward(self, x):
            return torch.relu(x @ self.weight0_t + self.bias0) @ self.weight1_t + self.bias1

    compiled_mlp = ContiguousWeightMlp(mlp).eval()
    workloads = [(name, mlp if name == "mlp32" else Matmul().eval(),
                  [(CASES[name]["m"], CASES[name]["k"])] +
                  ([] if name == "mlp32" else [(CASES[name]["k"], CASES[name]["n"])]))
                 for name in cases]
    compiler = Path(sys.executable).parent / "iree-compile"
    records = []
    for name, model, shapes in workloads:
        d = out / name
        d.mkdir()
        generator = torch.Generator().manual_seed(11)
        args = tuple(torch.randn(shape, generator=generator) * 0.25 for shape in shapes)
        program = torch.export.export(model, args)
        torch.export.save(program, d / "model.pt2")
        (d / "exported_graph.txt").write_text(str(program.graph_module.graph) + "\n")
        compiled_model = compiled_mlp if name == "mlp32" else model
        compiled_program = torch.export.export(compiled_model, args)
        torch.export.save(compiled_program, d / "compiled_model.pt2")
        (d / "compiled_graph.txt").write_text(str(compiled_program.graph_module.graph) + "\n")
        aot.export(compiled_model, args=args).save_mlir(str(d / "turbine.mlir"))
        host_command = execute([compiler, d / "turbine.mlir",
                                "--iree-hal-target-device=local",
                                "--iree-hal-local-target-device-backends=llvm-cpu",
                                "--iree-llvmcpu-target-cpu=host",
                                "--iree-llvmcpu-enable-ukernels=none",
                                "-o", d / "host.vmfb"], d / "host-compile.log")
        module = runtime.load_vm_flatbuffer((d / "host.vmfb").read_bytes(), driver="local-sync")
        trials = []
        for seed in seeds:
            generator.manual_seed(seed)
            inputs = tuple(torch.randn(shape, generator=generator) * 0.25 for shape in shapes)
            with torch.no_grad():
                reference = model(*inputs).numpy()
            actual = module.main(*(x.numpy() for x in inputs)).to_host()
            result = check_numeric(actual, reference)
            arrays = {f"input{i}": x.numpy() for i, x in enumerate(inputs)}
            arrays.update(expected=reference, actual=actual)
            if name == "mlp32":
                arrays.update(weight0=program.state_dict["0.weight"].detach().numpy(),
                              bias0=program.state_dict["0.bias"].detach().numpy(),
                              weight1=program.state_dict["2.weight"].detach().numpy(),
                              bias1=program.state_dict["2.bias"].detach().numpy())
                arrays["packed_weights"] = np.concatenate((arrays["weight1"].T.ravel(), arrays["weight0"].T.ravel()))
            np.savez(d / f"trial-{seed}.npz", **arrays)
            trials.append({"seed": seed, "status": "PASS", **result})
        records.append({"case": name, "input_shapes": shapes,
                        "output_shape": list(reference.shape), "host_command": host_command,
                        "host_trials": trials, "targets": []})
    return records


def verify_parallel(out: Path, ns=(8, 16, 32), variants=("baseline", "reuse2"),
                    seeds=(11, 29, 97), cases=("gemm32", "mlp32"), *, prefix: str):
    """Export, host-qualify, compile and audit the controlled parallel kernels."""
    out = out.resolve()
    if not ns or any(n not in (8, 16, 32) for n in ns):
        raise ValueError("N must be a nonempty subset of 8,16,32")
    if not variants or any(v not in ("baseline", "reuse2") for v in variants):
        raise ValueError("Unknown variant")
    if not cases or any(c not in CASES for c in cases) or not seeds:
        raise ValueError("Unknown workload or empty seed list")
    out.mkdir(parents=True, exist_ok=False)
    source_files = (Path(__file__), ROOT / "workloads/compiler/iree_verify.py",
                    ROOT / "workloads/ml/matmul.py")
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    summary = {"schema_version": 1, "status": "RUNNING",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "distributed IREE target code generation and host numeric qualification",
               "rtl_execution": "NOT_RUN", "ns": list(ns), "variants": list(variants),
               "seeds": list(seeds), "physical_lanes": 8,
               "scalar_code_shared_between_gpu_and_carillon": True,
               "mlp_weight_layout": "immutable transposed (K,N) weights for all targets; original nn.Linear oracle retained",
               "packages": {p: importlib.metadata.version(p) for p in
                            ("torch", "numpy", "iree-turbine", "iree-base-compiler", "iree-base-runtime")},
               "source_sha256": source_hashes, "cases": []}
    save(out / "results.json", summary)
    try:
        summary["cases"] = export_cases(out, seeds, cases)
        for record in summary["cases"]:
            case = record["case"]
            source = out / case / "turbine.mlir"
            targets = [("rv32-scalar", 8, "scalar")] + [("rv32-vector", n, f"vector-n{n}") for n in ns]
            for target, n, group in targets:
                for variant in variants:
                    print(f"[iree-parallel] {case} {group} {variant}", flush=True)
                    d = out / case / group / variant
                    result = compile_target(source, target, n, variant, d, prefix=prefix)
                    rows, columns = result["tile"]
                    result["host_tiled_trials"] = qualify_host_tiling(source, rows, columns, d / "host-tiled", seeds)
                    result["status"] = "PASS"
                    save(d / "artifact.json", result)
                    record["targets"].append({"path": str(d.relative_to(out)), "status": "PASS",
                                               "target": target, "n": n, "variant": variant})
                    save(out / "results.json", summary)
        final_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
        if final_hashes != source_hashes:
            raise ValueError("Frontend source changed during qualification")
        summary["status"] = "PASS"
    except BaseException as error:
        summary.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["artifact_sha256"] = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(out.rglob("*")) if p.is_file() and p != out / "results.json"}
        save(out / "results.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target", choices=("rv32-scalar", "rv32-vector"))
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--variant", choices=("baseline", "reuse2"), default="baseline")
    parser.add_argument("--ns", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--variants", nargs="+", choices=("baseline", "reuse2"), default=["baseline", "reuse2"])
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=["gemm32", "mlp32"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 97])
    parser.add_argument("--prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    if args.source:
        if not args.target:
            parser.error("--source requires --target")
        result = compile_target(args.source.resolve(), args.target, args.n,
                                args.variant, args.out_dir.resolve(), prefix=args.prefix)
    else:
        result = verify_parallel(args.out_dir, args.ns, args.variants, args.seeds, args.cases, prefix=args.prefix)
    print(json.dumps({"status": result.get("status", "PASS"), "output": str(args.out_dir)}))
