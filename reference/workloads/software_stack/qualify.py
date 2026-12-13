"""Build and qualify actual OpenCL and compiler-vectorized RVV code on existing target RTL models."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import struct
import time

from .build import ROOT, HERE, add_backend, build_program
from tools.lib import experiment_config
from .hpc_config import configuration, point, threads, model_dir, point_defines
from workloads.compiler.official_build import digest, save
from workloads.compiler.fp64_build import validate_runtime_dump
from workloads.runtime.official.target_spec import runtime_spec
from workloads.runtime.common.layout import resolve_layout
from tools.workflows import run_experiment as workflow


def build(core,out,config,hardware,negative=False):
    spec=runtime_spec(parallel=core!="rvv",heap_backend="freelist")
    spec["metadata"]={"qualification":"software-stack kernels; not full HPL/HPCG","negative_control":negative,
                      "point":point(hardware)}
    if negative:spec["defines"].append("DLP_CORRUPT=1")
    spec["defines"]+=point_defines(core,hardware)
    spec["sources"].append(str(HERE/"qualification.c"))
    add_backend(spec,core,config["software_stack"])
    spec["provenance_files"]+=[str(Path(__file__)),str(HERE/"hpc_config.py")]
    return build_program(spec,out,core,resolve_layout(**config["memory"],**config["runtime"],threads=threads(core,hardware)),
                         experiment_config.resolve_tool(hardware["tools"]["riscv_prefix"]),
                         clang=experiment_config.resolve_tool(hardware["tools"]["clang"]))


def nondyadic():
    """Exact host replay of the non-dyadic target case: same values, same order."""
    a=[(((i*7)%23)-11)*(1.0/17.0) for i in range(63)]
    b=[(((i*5+3)%19)-9)*(1.0/13.0) for i in range(77)]
    c=[(((i*3+1)%29)-14)*(1.0/11.0) for i in range(99)]
    x=[(((i*4+1)%9)-4)*(1.0/7.0) for i in range(7)]
    y=[(((i*2+5)%11)-5)*(1.0/3.0) for i in range(9)]
    gemm,gemv=[],[]
    for o in range(99):
        i,j,s=o%9,o//9,0.0
        for l in range(7):s+=a[i+l*9]*b[l+j*7]
        gemm.append(1.0*c[o]+(-1.0)*s)
    for i in range(9):
        s=0.0
        for j in range(7):s+=a[i+j*9]*x[j]
        gemv.append(-0.7*y[i]+1.3*s)
    return gemm,gemv


def symgs_case():
    """Exact host replay of the 5x5x4 multicolor SYMGS case in qualification.c."""
    values,columns,diagonal,r,x,groups=[],[],[],[],[],[[] for _ in range(8)]
    kv=kd=kr=kx=0;row=0
    for z in range(4):
        for y in range(5):
            for xx in range(5):
                vals,cols=[],[]
                for dz in (-1,0,1):
                    for dy in (-1,0,1):
                        for dx in (-1,0,1):
                            if not(0<=xx+dx<=4 and 0<=y+dy<=4 and 0<=z+dz<=3):continue
                            if dx==dy==dz==0:
                                diagonal.append(len(vals));vals.append(26.0+kd*(1.0/13.0))
                                kd=kd+1 if kd+1<7 else 0
                            else:
                                vals.append(-1.0-kv*(1.0/17.0));kv+=3
                                if kv>=5:kv-=5
                            cols.append(row+dx+5*dy+25*dz)
                values.append(vals);columns.append(cols)
                r.append((kr-5)*(1.0/7.0));kr+=4
                if kr>=11:kr-=11
                x.append((kx-6)*(1.0/19.0));kx+=5
                if kx>=13:kx-=13
                groups[(xx&1)+2*(y&1)+4*(z&1)].append(row);row+=1
    for c in [*range(8),*range(7,-1,-1)]:
        for i in groups[c]:
            d=values[i][diagonal[i]];s=r[i]
            for v,col in zip(values[i],columns[i]):s-=v*x[col]
            s+=x[i]*d;x[i]=s/d
    return x


def expected(local):
    a=[((i%7)-3)*0.25 for i in range(128)]
    reduced=[0.]*64
    for n,sz in ((35,local),(13,max(1,local//2))):
        for group in range((n+sz-1)//sz):
            reduced[group]=sum(a[group*sz:min(n,(group+1)*sz)])
    strided=[123.]*70
    for i in range(35):strided[2*i]=a[2*i]
    strided_gemm=[123.]*32
    for i in range(5):
        for j in range(3):strided_gemm[6*i+2*j]=2*sum(a[i*7+k]*0.5 for k in range(7))
    values={"stack_copy":a[:35],"stack_axpy":[2*x for x in a[:35]],
            "stack_gemv":[sum(a[i+k*5] for k in range(7)) for i in range(5)],
            "stack_gemm":[sum(a[i+k*5] for k in range(7)) for j in range(3) for i in range(5)],
            "stack_reduce":reduced,"stack_strided":strided,"stack_strided_gemm":strided_gemm,
            "stack_spmv":[sum((i+j)*.25*.5 for j in range(3)) for i in range(5)],
            "stack_products":[x*.5 for x in a[:5]],"stack_waxpby":[x+1 for x in a[:5]]}
    for name in ("stack_copy","stack_axpy","stack_gemv","stack_gemm","stack_reduce"):
        values[name+"f"]=values[name]
    values["stack_nd_c"],values["stack_nd_y"]=nondyadic()
    values["stack_nd_c2"]=list(values["stack_nd_c"])
    values["stack_sg_x"]=symgs_case()
    ids=[item for i in range(35) for item in (i,i%local,i//local,((35+local-1)//local)*local,local)]
    return values,ids+[0]*(200-len(ids))


def inspect_dump(image,dump,negative=False):
    compiled=json.loads((image/"compiler_manifest.json").read_text())
    symbols={n:int(a,16) for a,n in re.findall(r"^([0-9a-f]+) \w (\S+)$",(image/"symbols.txt").read_text(),re.M)}
    words=[int(w,16) for w in dump.read_text().splitlines()]
    def read(name,count):
        begin=symbols[name]//4;result=words[begin:begin+count]
        if len(result)!=count:raise ValueError("Truncated output "+name)
        return result
    values,ids=expected(compiled["memory_layout"]["threads"])
    mismatches=[]
    for name,want in values.items():
        is_float=name.endswith("f");raw=read(name,len(want)*(1 if is_float else 2))
        actual=struct.unpack("<"+("f" if is_float else "d")*len(want),struct.pack("<"+"I"*len(raw),*raw))
        if list(actual)!=want:mismatches.append(name)
    if read("stack_ids",200)!=ids:mismatches.append("stack_ids")
    if read("stack_invalid",7)!=[1]*7 or read("stack_done",1)!=[1]:mismatches.append("geometry/completion")
    if mismatches != (["stack_gemm"] if negative else []):
        raise ValueError("Unexpected numerical/control mismatches: "+repr(mismatches))
    threads=compiled["memory_layout"]["threads"]
    participation=read("dlp_thread_work",threads)
    if not all(participation):raise ValueError("No actual target work on some contexts")
    if compiled["core"]=="rvv" and read("hpl_vector_chunks",1)[0]<2:raise ValueError("Vectorized kernels were not exercised")
    return {"exact_dyadic_outputs_passed":not negative,"bitwise_nondyadic_gemm_gemv_passed":not negative,
            "expected_corruption_detected":negative,
            "mismatches":mismatches,"thread_work_items":participation,
            "vector_kernel_launches":read("hpl_vector_chunks",1)[0] if compiled["core"]=="rvv" else None,
            "launches":read("dlp_launch_count",1)[0],"geometry_rejections_passed":True,
            "ticks":read("stack_ticks",12)}


def execute(core,image,models,output,hardware,negative=False):
    output.mkdir(parents=True,exist_ok=False)
    model_path=model_dir(models,core,hardware)/"model.json"
    model=json.loads(model_path.read_text());compiled=json.loads((image/"compiler_manifest.json").read_text())
    frozen={**compiled["source_sha256"],**model["inputs_sha256"],
            **{str(ROOT/p):h for p,h in model["hardware_source_sha256"].items()},
            str(model_path):digest(model_path),str(image/"compiler_manifest.json"):digest(image/"compiler_manifest.json"),
            model["binary"]:model["binary_sha256"],
            **{str(image/p):h for p,h in compiled["artifact_sha256"].items()}}
    def check():
        if any(digest(p)!=h for p,h in frozen.items()):raise ValueError("Frozen source/model/image changed")
    check()
    if any(compiled["memory_layout"][k]!=model["memory"][k] for k in ("code_bytes","data_bytes")):raise ValueError("Memory mismatch")
    symbols={n:int(a,16) for a,n in re.findall(r"^([0-9a-f]+) \w (\S+)$",(image/"symbols.txt").read_text(),re.M)}
    command=[model["binary"],"+OFFICIAL_SERVICES=1","+MEM="+str(image/"main.hex"),
             "+MAX_CYCLES=10000000","+MARK_START="+hex(symbols["measurement_start"]),
             "+MARK_END="+hex(symbols["measurement_end"]),"+MARK_THREADS="+str(compiled["memory_layout"]["threads"]),
             "+DUMP_MEM="+str(output/"mem_dump.hex"),"+UART_LOG="+str(output/"uart.log")]
    workflow.execute(command,output/"run.log",3600)
    runtime=validate_runtime_dump(image,output/"mem_dump.hex")
    numerical=inspect_dump(image,output/"mem_dump.hex",negative)
    match=re.search(r"total_cycles=(\d+) tohost=0x00000001 PASS",(output/"run.log").read_text())
    if not match:raise ValueError("No target completion")
    check()
    result={"status":"PASS","core":core,"negative_control":negative,"execution":"RTL",
            "total_cycles":int(match[1]),"runtime":runtime,"numerical":numerical,
            "frozen_sha256":frozen,"evidence_sha256":{p.name:digest(p) for p in
            (output/"run.log",output/"uart.log",output/"mem_dump.hex")},"synthesis_used":False}
    save(output/"result.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",required=True,type=Path)
    parser.add_argument("--cores",nargs="+",choices=("rvv","gpu","carillon"),default=["rvv","gpu","carillon"])
    experiment_config.add_selection(parser)
    parser.add_argument("--model-root",type=Path,required=True,help="the model directories of the configuration's (P, N), prepared by workloads/software_stack/models.py")
    parser.add_argument("--negative",action="store_true",help="also run actual target-output corruption controls")
    parser.add_argument("--build-only",action="store_true")
    args=parser.parse_args()
    config,hardware=configuration(args.config, args.experiment)
    models=args.model_root
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    record={"status":"RUNNING","phase":"BUILD","started_unix":time.time(),"point":point(hardware),
            "config":str(args.config),"model_root":str(models),"images":[],"results":[],"errors":[]}
    save(out/"manifest.json",record);images={}
    pairs=[(c,n) for n in ([False,True] if args.negative else [False]) for c in args.cores]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(build,c,out/"images"/c/("negative" if n else "positive"),config,hardware,n):(c,n) for c,n in pairs}
        for job in as_completed(jobs):
            c,n=jobs[job]
            try:
                images[c,n]=job.result();record["images"].append({"core":c,"negative":n,"path":str(images[c,n])})
            except Exception as error:record["errors"].append({"core":c,"negative":n,"error":str(error)})
            save(out/"manifest.json",record)
    if not record["errors"] and not args.build_only:
        record["phase"]="RUN";save(out/"manifest.json",record)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs={pool.submit(execute,c,i,Path(models).resolve(),out/"runs"/c/("negative" if n else "positive"),hardware,n):(c,n)
                  for (c,n),i in images.items()}
            for job in as_completed(jobs):
                c,n=jobs[job]
                try:record["results"].append(job.result())
                except Exception as error:record["errors"].append({"core":c,"negative":n,"error":str(error)})
                save(out/"manifest.json",record)
    record.update(status="FAIL" if record["errors"] else "BUILT_NOT_EXECUTED" if args.build_only else "PASS",
                  phase="FINISHED",finished_unix=time.time())
    save(out/"manifest.json",record);print(out/"manifest.json",flush=True)
    raise SystemExit(bool(record["errors"]))


if __name__=="__main__":main()
