"""Run the exact earlier HPL microdiagnostic through the new software backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import time
from .build import ROOT,HERE,add_backend,build_program
from tools.lib import experiment_config
from .hpc_config import configuration,point,threads,model_dir,point_defines
from workloads.runtime.official.target_spec import runtime_spec
from workloads.runtime.common.layout import resolve_layout
from workloads.hpc.official import upstream
from workloads.hpc.official.hpl.target import PARALLEL_WRAPS
from workloads.compiler.official_build import save,digest
from tools.checks.common.run_hpl_parallel_diagnosis import execute


def build(core,directory,config,hardware):
    spec=runtime_spec(parallel=True,heap_backend="freelist")
    hpl=upstream.verify("hpl",ROOT/"build/deps/official_hpc")
    spec["include_dirs"] += [str(ROOT/"workloads/hpc/official/hpl"),str(hpl/"include")]
    spec["defines"] += ["HPL_CALL_CBLAS","HPL_NO_MPI_DATATYPE","DLP_OFFICIAL_TARGET=1","DIAG_WRAPPED=1","DLP_DIRECT_THRESHOLD=32",
                        *point_defines(core,hardware)]
    spec["sources"] += [str(ROOT/"workloads/hpc/official/hpl/cblas.c"),str(HERE/"hpl_adapter.c"),
                        str(ROOT/"workloads/tests/fixtures/official_hpl_diagnosis.c")]
    spec["link_flags"]=["-Wl,--wrap=cblas_"+name for name in PARALLEL_WRAPS]
    spec["metadata"]={"diagnostic_only":True,"not_full_hpl":True,"variant":"software_stack"}
    add_backend(spec,core,config["software_stack"])
    for caller in ("official_dispatch","official_worker_loop","main"):
        spec["callbacks"].setdefault(caller,[]).append("diag_work_item")
    spec["provenance_files"] += [str(Path(__file__)),str(HERE/"hpc_config.py"),*map(str,(hpl/"include").glob("*.h"))]
    return build_program(spec,directory,core,resolve_layout(**config["memory"],**config["runtime"],threads=threads(core,hardware)),
                         experiment_config.resolve_tool(hardware["tools"]["riscv_prefix"]),
                         clang=experiment_config.resolve_tool(hardware["tools"]["clang"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",required=True,type=Path)
    experiment_config.add_selection(parser)
    parser.add_argument("--model-root",type=Path,required=True,help="the model directories of the configuration's (P, N), prepared by workloads/software_stack/models.py")
    args=parser.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    config,hardware=configuration(args.config, args.experiment)
    models=Path(args.model_root).resolve()
    record={"status":"RUNNING","phase":"BUILD","started_unix":time.time(),"point":point(hardware),
            "config":str(args.config),"model_root":str(models),"results":[],"errors":[]}
    save(out/"manifest.json",record)
    images={}
    for core in ("rvv","gpu","carillon"):
        try:images[core]=build(core,out/"images"/core,config,hardware)
        except Exception as error:record["errors"].append({"core":core,"error":str(error)})
        save(out/"manifest.json",record)
    if not record["errors"]:
        record["phase"]="RUN";save(out/"manifest.json",record)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs={pool.submit(execute,c,"software_stack",i,model_dir(models,c,hardware),
                 out/"runs"/c,3600,10000000):c for c,i in images.items()}
            for job in as_completed(jobs):
                try:record["results"].append(job.result())
                except Exception as error:record["errors"].append({"core":jobs[job],"error":str(error)})
                save(out/"manifest.json",record)
    record.update(status="FAIL" if record["errors"] else "PASS",phase="FINISHED",finished_unix=time.time())
    save(out/"manifest.json",record);raise SystemExit(bool(record["errors"]))


if __name__=="__main__":main()
