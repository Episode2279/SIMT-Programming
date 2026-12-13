"""Opt-in official HPL/HPCG campaign using the new target software backends."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util
import json
from pathlib import Path
import threading
import time
from .build import ROOT,HERE,add_backend,build_program
from .hpc_config import configuration,point,threads,model_dir,point_defines
from workloads.compiler.official_build import digest,save
from tools.lib import bench_log, experiment_config
from tools.workflows import run_official_hpc_rtl as official


def finalize_runtime(spec,core):
    """Retain numerical parallel mode without inventing RVV scalar workers."""
    if core=="rvv":
        spec["defines"]=[d for d in spec.get("defines",[])
                         if not d.startswith("OFFICIAL_PARALLEL_KERNELS=")]
        spec["defines"].append("OFFICIAL_PARALLEL_KERNELS=0")
        for caller in ("official_dispatch","official_worker_loop","main"):
            spec.get("callbacks",{}).pop(caller,None)
    spec.setdefault("metadata",{}).update(
        parallel_callbacks=[] if core=="rvv" else ["dlp_opencl_worker"],
        scalar_worker_dispatch=core!="rvv")
    return spec


# Upstream files whose optimized hooks the software-stack adapters define.
ADAPTER_REPLACES={"hpl":("parallel_blas.c",),
                  "hpcg":("parallel_kernels.cpp","ComputeSYMGS.cpp","ComputeMG.cpp","OptimizeProblem.cpp")}


def build_image(config,hardware,core,out,benchmark,negative=False,threshold=32,mode="parallel"):
    # Isolated workflow module selects our audited builder, not the production
    # global. Source-spec hooks are used only during sequential image builds.
    # Both modes compile through build.build_program (native scalar ISA).
    name="workloads.hpc.official."+benchmark+".target"
    import importlib
    target=importlib.import_module(name)
    original=target.prepare_target
    def prepare(*args,**kwargs):
        spec=original(*args,**kwargs)
        spec.setdefault("provenance_files",[]).append(str(Path(__file__)))
        if mode=="reference":
            spec.setdefault("metadata",{}).update(scope="official full program, reference kernels, native scalar ISA")
            return spec
        def source_path(entry):
            return Path(entry["path"] if isinstance(entry,dict) else entry)
        spec["sources"]=[s for s in spec["sources"] if source_path(s).name not in ADAPTER_REPLACES[benchmark]]
        adapter=HERE/("hpl_adapter.c" if benchmark=="hpl" else "hpcg_adapter.cpp")
        spec["sources"].append({"path":str(adapter),"flags":["-nostdinc++"]} if benchmark=="hpcg" else str(adapter))
        spec.setdefault("defines",[]).append(f"DLP_DIRECT_THRESHOLD={threshold}")
        spec["defines"]+=point_defines(core,hardware)
        add_backend(spec,core,config["software_stack"])
        spec["metadata"].update(scope="official full program + opt-in software-stack backend",
                                direct_threshold=threshold,
                                accumulation_policy="left-to-right outputs; no contraction; HPCG multicolor SYMGS "
                                                    "with upstream greedy coloring, identical on all cores",
                                parallel_scratch="static HPCG dot-product and color-row arrays (heap only above capacity); "
                                                 "OpenCL group scratch 256 bytes")
        return spec
    target.prepare_target=prepare
    try:
        loader=importlib.util.spec_from_file_location("_software_stack_official_workflow",official.__file__)
        instance=importlib.util.module_from_spec(loader);loader.loader.exec_module(instance)
        # The frozen workflow lays out eight contexts; use this configuration's N.
        layout=instance.resolve_layout
        instance.resolve_layout=lambda **kwargs:layout(**{**kwargs,"threads":threads(core,hardware)})
        def compile_image(spec,*args,**kwargs):
            return build_program(finalize_runtime(spec,core) if mode=="parallel" else spec,*args,**kwargs)
        instance.build_program=compile_image
        return instance.build_image(config,hardware,core,out,benchmark,negative,parallel=mode=="parallel")
    finally:
        target.prepare_target=original


def run_case(core,benchmark,negative,image,models,output,timeout,max_cycles,hardware,recording):
    model=json.loads((model_dir(models,core,hardware)/"model.json").read_text())
    compiler=json.loads((image/"compiler_manifest.json").read_text())
    frozen={**compiler["source_sha256"],**model["inputs_sha256"],
            **{str(ROOT/p):h for p,h in model["hardware_source_sha256"].items()}}
    def check():
        if any(digest(p)!=h for p,h in frozen.items()):raise ValueError("Frozen build/model source changed")
    check()
    result=official.run_image(model_dir(models,core,hardware),image,output,timeout,max_cycles,benchmark,negative,
                              recording=recording)
    check()
    result.update(software_stack_backend=compiler["port_metadata"].get("backend","reference kernels"),
                  scalar_march=compiler["port_metadata"].get("scalar_march","rv32ifd_zicsr"),
                  frozen_source_sha256=frozen,baseline_replaced=False)
    save(output/"result.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",required=True,type=Path)
    parser.add_argument("--qualification",required=True,type=Path)
    experiment_config.add_selection(parser)
    parser.add_argument("--model-root",type=Path,required=True,help="the model directories of the configuration's (P, N), prepared by workloads/software_stack/models.py")
    parser.add_argument("--benchmarks",nargs="+",choices=("hpl","hpcg"),default=["hpl","hpcg"])
    parser.add_argument("--modes",nargs="+",choices=("reference","parallel"),default=["reference","parallel"])
    parser.add_argument("--cores",nargs="+",choices=("rvv","gpu","carillon"),default=["rvv","gpu","carillon"])
    parser.add_argument("--direct-threshold",type=int,default=32)
    # Wall-clock safety limits, not runtime estimates: shared-host simulation
    # speed has varied between about 4k and 10k cycles/s per process.
    # N32 GPU thread-0 scalar code is >=4.5x slower than at N8, so HPL keeps
    # the HPCG wall-clock limit and a 1e9-cycle cap.
    parser.add_argument("--hpl-timeout",type=int,default=86400)
    parser.add_argument("--hpcg-timeout",type=int,default=86400)
    parser.add_argument("--hpl-max-cycles",type=int,default=1000000000)
    parser.add_argument("--hpcg-max-cycles",type=int,default=2000000000)
    parser.add_argument("--build-only",action="store_true")
    args=parser.parse_args()
    if not 0<=args.direct_threshold<=4096:parser.error("Invalid threshold")
    if min(args.hpl_timeout,args.hpcg_timeout)<=0:parser.error("Invalid timeout")
    if min(args.hpl_max_cycles,args.hpcg_max_cycles)<=0:parser.error("Invalid cycle cap")
    config,hardware=configuration(args.config, args.experiment)
    models=Path(args.model_root).resolve()
    record_point=point(hardware)
    qualification=json.loads(args.qualification.read_text())
    if qualification["status"]!="PASS":raise ValueError("Kernel RTL qualification has not passed")
    if qualification.get("point","p8-n8")!=record_point:
        raise ValueError(f"Qualification is for {qualification.get('point','p8-n8')}, campaign is {record_point}")
    qualified={(r["core"],r["negative_control"]) for r in qualification["results"] if r["status"]=="PASS"}
    if any((c,n) not in qualified for c in args.cores for n in (False,True)):
        raise ValueError("Require positive AND actual target-corruption qualification")
    # Reject stale gates even when their JSON still says PASS.
    for r in qualification["results"]:
        if any(digest(p)!=h for p,h in r["frozen_sha256"].items()):raise ValueError("Stale qualification inputs")
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    recording=experiment_config.recording(args.config)
    if not args.build_only:bench_log.start(out,recording)
    save(out/"config.json",config)
    record=dict(status="RUNNING",phase="BUILD",started_unix=time.time(),point=record_point,config=str(args.config),
                model_root=str(models),images=[],cases=[],errors=[],
                qualification_sha256=digest(args.qualification),synthesis_used=False,baseline_replaced=False)
    def publish():save(out/"manifest.json",record)
    publish();images={}
    record["modes"]=args.modes
    for benchmark in args.benchmarks:
        for mode in args.modes:
            for core in args.cores:
                for negative in ((False,True) if benchmark=="hpl" else (False,)):
                    key=(core,benchmark,mode,negative)
                    directory=out/"images"/benchmark/mode/core/("negative" if negative else "positive")
                    try:
                        images[key]=build_image(config,hardware,core,directory,benchmark,negative,args.direct_threshold,mode)
                        record["images"].append(dict(core=core,benchmark=benchmark,mode=mode,negative=negative,image=str(images[key])))
                    except Exception as error:
                        record["errors"].append(dict(core=core,benchmark=benchmark,mode=mode,negative=negative,error=str(error)))
                    publish()
    if not record["errors"] and not args.build_only:
        record["phase"]="RUN";publish();lock=threading.Lock()
        def sequence(work):
            core,benchmark,mode=work
            passed=True
            for negative in ((False,True) if benchmark=="hpl" else (False,)):
                item=dict(core=core,benchmark=benchmark,mode=mode,negative=negative,status="RUNNING",started_unix=time.time())
                with lock:record["cases"].append(item);publish()
                if not passed:
                    with lock:item.update(status="SKIPPED",reason="Earlier case failed");publish()
                    continue
                try:
                    result=run_case(core,benchmark,negative,images[core,benchmark,mode,negative],models,
                                    out/"runs"/benchmark/mode/core/("negative" if negative else "positive"),
                                    args.hpcg_timeout if benchmark=="hpcg" else args.hpl_timeout,
                                    args.hpcg_max_cycles if benchmark=="hpcg" else args.hpl_max_cycles,hardware,recording)
                    with lock:item.update(status="PASS",result=result,finished_unix=time.time());publish()
                except Exception as error:
                    passed=False
                    with lock:
                        item.update(status="FAIL",error=str(error),finished_unix=time.time())
                        record["errors"].append(dict(core=core,benchmark=benchmark,mode=mode,negative=negative,error=str(error)));publish()
        # Modes are independent images; the positive -> negative order (and its
        # skip-on-failure) is kept within each (core, benchmark, mode). Running
        # modes concurrently keeps N32 GPU HPL inside the caller's wall clock.
        work=[(c,b,m) for b in args.benchmarks for m in args.modes for c in args.cores]
        with ThreadPoolExecutor(max_workers=min(6,len(work))) as pool:
            for result in pool.map(sequence,work):pass
    record.update(status="FAIL" if record["errors"] else "BUILT_NOT_EXECUTED" if args.build_only else "PASS",
                  phase="FINISHED",finished_unix=time.time())
    publish();print(out/"manifest.json",flush=True)
    raise SystemExit(bool(record["errors"]))


if __name__=="__main__":main()
