"""Narrow, executable torch.export -> Linalg -> LLVM frontend.

The target backends must consume ``extract_matmul_mlir``'s result. This is a
project-specific ATen subset translator, not torch-mlir or general PyTorch
compilation. Only one static rank-two FP32 matmul is currently accepted.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import subprocess

from workloads.toolchain.bootstrap import MLIR_BIN

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run(argv, log):
    result = subprocess.run([str(x) for x in argv], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=120, check=False)
    Path(log).write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}")
    return result.stdout


def _tool(name, override=None):
    """An MLIR tool: the explicit override, else the one workloads/toolchain/bootstrap.py installed (MLIR_BIN)."""
    value = str(override or MLIR_BIN / name)
    if not Path(value).is_file():
        raise RuntimeError(f"Missing {name}; run workloads/toolchain/bootstrap.py")
    return value


def inspect_exported_matmul(exported):
    """Reject every graph outside the supported pure two-input matmul subset."""
    import torch

    nodes = list(exported.graph_module.graph.nodes)
    inputs = [node for node in nodes if node.op == "placeholder"]
    calls = [node for node in nodes if node.op == "call_function"]
    outputs = [node for node in nodes if node.op == "output"]
    if len(nodes) != 4 or len(inputs) != 2 or len(calls) != 1 or len(outputs) != 1:
        raise ValueError("Only two user tensors -> one matmul -> one output is supported")
    call = calls[0]
    if call.target not in (torch.ops.aten.matmul.default, torch.ops.aten.mm.default):
        raise ValueError(f"Unsupported ATen operator: {call.target}")
    if tuple(call.args) != tuple(inputs) or call.kwargs:
        raise ValueError("Matmul must consume the two graph inputs in order")
    if tuple(outputs[0].args) != ((call,),):
        raise ValueError("Only the matmul tensor may be returned")
    values = [node.meta.get("val") for node in [*inputs, call]]
    if any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32
           or value.ndim != 2 for value in values):
        raise ValueError("Only rank-two float32 tensors are supported")
    shapes = [tuple(value.shape) for value in values]
    if any(type(dim) is not int or dim <= 0 for shape in shapes for dim in shape):
        raise ValueError("Only positive static dimensions are supported")
    (m, k), (kb, n), output_shape = shapes
    if kb != k or output_shape != (m, n):
        raise ValueError("Matmul graph shape mismatch")
    return {"op": "matmul", "shape": {"m": m, "k": k, "n": n},
            "dtype": "float32", "aten_operator": str(call.target)}


def emit_matmul_mlir(semantic):
    m, k, n = (semantic["shape"][x] for x in ("m", "k", "n"))
    a, b, c = f"memref<{m}x{k}xf32>", f"memref<{k}x{n}xf32>", f"memref<{m}x{n}xf32>"
    return f'''module {{
  func.func @workload_matmul(%a: {a}, %b: {b}, %c: {c}) {{
    %zero = arith.constant 0.0 : f32
    linalg.fill ins(%zero : f32) outs(%c : {c})
    linalg.matmul ins(%a, %b : {a}, {b}) outs(%c : {c})
    return
  }}
}}
'''


def extract_matmul_mlir(path):
    """Consume the validated normalized module, rejecting extra operations.

    This strict subset parser is intentionally not a general MLIR parser; the
    official mlir-opt parser/verifier runs before it. The entire module must
    match, including zero-initialization and operand order, not just its name.
    """
    text = Path(path).read_text()
    ssa = r"%[A-Za-z0-9_.$-]+"
    pattern = rf'''\s*module\s*\{{\s*
      func\.func\s+@workload_matmul\s*\(
      (?P<a>{ssa})\s*:\s*memref<(?P<m>\d+)x(?P<k>\d+)xf32>\s*,\s*
      (?P<b>{ssa})\s*:\s*memref<(?P<kb>\d+)x(?P<n>\d+)xf32>\s*,\s*
      (?P<c>{ssa})\s*:\s*memref<(?P<mc>\d+)x(?P<nc>\d+)xf32>\s*\)\s*\{{
      \s*(?P<zero>{ssa})\s*=\s*arith\.constant\s+(?:0(?:\.0*)?(?:e[+-]?0+)?)\s*:\s*f32
      \s*linalg\.fill\s+ins\(\s*(?P=zero)\s*:\s*f32\s*\)\s*
      outs\(\s*(?P=c)\s*:\s*memref<(?P=mc)x(?P=nc)xf32>\s*\)
      \s*linalg\.matmul\s+ins\(\s*(?P=a)\s*,\s*(?P=b)\s*:\s*
      memref<(?P=m)x(?P=k)xf32>\s*,\s*memref<(?P=kb)x(?P=n)xf32>\s*\)\s*
      outs\(\s*(?P=c)\s*:\s*memref<(?P=mc)x(?P=nc)xf32>\s*\)
      \s*(?:func\.)?return\s*\}}\s*\}}\s*'''
    match = re.fullmatch(pattern, text, re.VERBOSE)
    if not match:
        raise ValueError("MLIR is outside the supported zero-initialized matmul subset")
    dims = {key: int(match[key]) for key in ("m", "k", "n", "kb", "mc", "nc")}
    if (min(dims.values()) <= 0 or dims["k"] != dims["kb"] or
            dims["m"] != dims["mc"] or dims["n"] != dims["nc"]):
        raise ValueError("Invalid MLIR matmul dimensions")
    return {"op": "matmul", "shape": {key: dims[key] for key in ("m", "k", "n")},
            "dtype": "float32", "mlir_sha256": sha256(path)}


# Public target-backend spelling: the returned semantics come from actual IR.
extract_matmul_ir = extract_matmul_mlir


def _host_check(out, semantic, inputs, expected, mlir_opt, mlir_translate, clang):
    """Execute the actual Linalg->LLVM lowering with a bare-pointer ABI."""
    lowered, llvm, library = out / "lowered.mlir", out / "kernel.ll", out / "kernel.so"
    pipeline = ["--convert-linalg-to-loops", "--lower-affine", "--convert-scf-to-cf",
                "--convert-arith-to-llvm", "--convert-index-to-llvm",
                "--convert-cf-to-llvm", "--finalize-memref-to-llvm",
                "--convert-func-to-llvm=use-bare-ptr-memref-call-conv",
                "--reconcile-unrealized-casts"]
    _run([mlir_opt, out / "normalized.mlir", *pipeline, "-o", lowered], out / "lowering.log")
    _run([mlir_translate, "--mlir-to-llvmir", lowered, "-o", llvm], out / "translation.log")
    _run([clang, "-O1", "-shared", "-fPIC", "-ffp-contract=off", llvm, "-o", library],
         out / "host_compile.log")
    fn = ctypes.CDLL(str(library.resolve())).workload_matmul
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * 3
    fn.restype = None
    a = (ctypes.c_float * len(inputs["a"]))(*inputs["a"])
    b = (ctypes.c_float * len(inputs["b"]))(*inputs["b"])
    c = (ctypes.c_float * len(expected))()
    fn(a, b, c)
    errors = [abs(float(x) - y) for x, y in zip(c, expected)]
    ok = all(error <= 1e-5 + 1e-5 * abs(y) for error, y in zip(errors, expected))
    if not ok:
        raise ValueError(f"Lowered MLIR host oracle mismatch: max_abs_error={max(errors)}")
    return {"status": "PASS", "elements": len(expected), "max_abs_error": max(errors),
            "llvm_ir_sha256": sha256(llvm), "lowering_passes": pipeline,
            "implementation": "mlir18 Linalg->loops->LLVM; Clang shared library; ctypes"}


def export_matmul(out_dir, m=16, k=16, n=16, seed=0, *, mlir_opt=None,
                  mlir_translate=None, host_clang=None, host_validate=True):
    import torch
    from workloads.ml.matmul import Matmul

    if any(type(x) is not int or x <= 0 for x in (m, k, n)):
        raise ValueError("m, k and n must be positive static integers")
    if max(m, k, n) > 1024 or m*k + k*n + m*n > 1_000_000:
        raise ValueError("Frontend safety budget exceeded; target memory checks are separate")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    opt, translate = _tool("mlir-opt", mlir_opt), _tool("mlir-translate", mlir_translate)
    clang = host_clang   # the configured Clang (tools.clang), passed by the caller
    if host_validate and not (clang and Path(clang).is_file()):
        raise RuntimeError(f"Clang required for lowered-LLVM host validation (tools.clang): {clang}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randint(-8, 9, (m, k), generator=generator).to(torch.float32) / 8
    b = torch.randint(-8, 9, (k, n), generator=generator).to(torch.float32) / 8
    model = Matmul().eval()
    with torch.no_grad():
        expected = model(a, b).flatten().tolist()
        exported = torch.export.export(model, (a, b), strict=True)
    semantic = inspect_exported_matmul(exported)
    torch.export.save(exported, out / "model.pt2")
    (out / "exported_graph.txt").write_text(str(exported.graph_module.graph) + "\n")
    (out / "input.mlir").write_text(emit_matmul_mlir(semantic))
    _run([opt, out / "input.mlir", "--canonicalize", "--cse", "-o", out / "normalized.mlir"],
         out / "normalization.log")
    consumed = extract_matmul_mlir(out / "normalized.mlir")
    if any(consumed[key] != semantic[key] for key in ("op", "shape", "dtype")):
        raise ValueError("Exported graph and consumed MLIR disagree")
    inputs = {"a": a.flatten().tolist(), "b": b.flatten().tolist()}
    host = (_host_check(out, semantic, inputs, expected, opt, translate, clang)
            if host_validate else {"status": "NOT_RUN"})
    manifest = {"schema_version": 1, "op": "matmul", "shape": semantic["shape"],
                "dtype": "float32", "layout": "row-major", "inputs": inputs,
                "expected": expected, "seed": seed,
                "tolerance": {"atol": 1e-5, "rtol": 1e-5},
                "numeric_contract": {"precision": "FP32", "atol": 1e-5, "rtol": 1e-5,
                                     "finite_inputs_only": True,
                                     "fma": "allowed; same tolerance on all targets",
                                     "oracle": "deterministic CPU PyTorch matmul"},
                "source": "torch.export", "frontend": "project ATen-to-Linalg static-matmul subset",
                "graph_operator": semantic["aten_operator"],
                "artifacts": {"exported_program": "model.pt2", "graph": "exported_graph.txt",
                              "mlir": "normalized.mlir", "llvm_ir": "kernel.ll" if host_validate else None},
                "provenance": {"torch_version": torch.__version__, "torch_cuda": torch.version.cuda,
                               "mlir_version": _run([opt, "--version"], out / "mlir_version.txt").strip(),
                               "exported_program_sha256": sha256(out / "model.pt2"),
                               "mlir_sha256": consumed["mlir_sha256"],
                               "frontend_sha256": sha256(__file__)},
                "host_validation": host}
    result = out / "frontend.json"
    result.write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host-clang", required=True,
                        help="Clang of the lowered-LLVM host validation (tools.clang of the configuration)")
    args = parser.parse_args()
    print(export_matmul(args.out_dir, args.m, args.k, args.n, args.seed, host_clang=args.host_clang))


if __name__ == "__main__":
    main()
