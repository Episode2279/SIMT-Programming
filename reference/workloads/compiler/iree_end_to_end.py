"""PyTorch -> Turbine -> IREE RV32 object -> static dispatch adapter -> RTL.

This bounded smoke executes hart 0 only, with RVV vector code and scalar code
on GPU/Carillon. It is not a parallel performance comparison or full VM port.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import Lock
import traceback

from workloads.compiler.iree_verify import verify, save
from workloads.compiler.iree_rtl_build import build_image
from tools.lib import experiment_config
from workloads.compiler.iree_rtl_run import ROOT, run_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build/workloads" /
                        ("iree-rtl-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    parser.add_argument("--config", type=Path, default=experiment_config.PATH,
                        help="experiment.json (its workloads_first_round experiment), or a frozen run copy")
    parser.add_argument("--model-root", type=Path, required=True,
                        help="{core}-p8-n8 model directories prepared by workloads/compiler/iree_parallel_run.py")
    parser.add_argument("--frontend", type=Path,
                        help="Reuse a hashed iree_verify output; omit for fresh PyTorch export/codegen")
    parser.add_argument("--cores", nargs="+", choices=("rvv", "gpu", "carillon"),
                        default=["rvv", "gpu", "carillon"])
    parser.add_argument("--cases", nargs="+", choices=("gemm32", "tiny_mlp"),
                        default=["gemm32", "tiny_mlp"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(11, 29, 97), default=[11])
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3,
                        help="Maximum simultaneous RTL simulations; image builds are serialized")
    args = parser.parse_args()
    if any(len(values) != len(set(values)) for values in (args.cores, args.cases, args.seeds)):
        parser.error("cores, cases and seeds must not contain duplicates")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    results = []
    summary = {"schema_version": 1, "status": "RUNNING", "active_harts": [0],
               "scope": "two fixed graphs, static IREE executable ABI, real RTL execution",
               "parallel_performance_comparison": False, "commercial_eda_used": False,
               "rtl_changed": False, "results": results}
    source_files = [*sorted((ROOT / "workloads/compiler").glob("iree*.py")),
                    ROOT / "workloads/runtime/iree_startup.s", ROOT / "workloads/runtime/iree_link.ld",
                    *sorted(p for p in (ROOT / "workloads/runtime/iree").rglob("*") if p.is_file())]
    summary["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in source_files}
    summary["jobs"] = args.jobs
    save(out / "results.json", summary)
    try:
        frontend = args.frontend.resolve() if args.frontend else out / "frontend"
        if args.frontend is None:
            if verify(frontend, experiment_config.tool("riscv_prefix", args.config))["status"] != "PASS":
                raise ValueError("Upstream validation failed")
        summary["frontend"] = str(frontend)
        # torch.export.load uses a process-global deserializer. Keep host image
        # construction serial while the substantially longer RTL runs overlap.
        build_lock = Lock()
        def one_point(core, case, seed):
            label = f"{core}-{case}-seed{seed}"
            print(f"[iree-rtl] {label}", flush=True)
            record = {"core": core, "case": case, "seed": seed}
            try:
                image = out / "images" / label
                with build_lock:
                    metadata = build_image(frontend, core, case, seed, image,
                                           prefix=experiment_config.tool("riscv_prefix", args.config),
                                           clang=experiment_config.tool("clang", args.config))
                record.update(run_image(core, image, out / "runs" / label,
                                        args.model_root / f"{core}-p8-n8", args.config, metadata=metadata))
            except Exception as error:
                record.update(status="FAIL", error=f"{type(error).__name__}: {error}")
                traceback.print_exc()
            return record
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(one_point, core, case, seed)
                       for case in args.cases for seed in args.seeds for core in args.cores]
            for future in as_completed(futures):
                results.append(future.result())
                save(out / "results.json", summary)
        if any(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest
               for p, digest in summary["source_sha256"].items()):
            raise ValueError("Integration sources changed during execution")
        results.sort(key=lambda r: (r["core"], r["case"], r["seed"]))
        summary["status"] = "PASS" if all(r["status"] == "PASS" for r in results) else "PARTIAL"
    except BaseException as error:
        summary.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save(out / "results.json", summary)
    print(json.dumps({"status": summary["status"], "results": str(out / "results.json")}))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
