"""Controlled IREE parallel-kernel comparison on unchanged P8 RTL.

Each point executes actual generated object code with positive and bad-reference
controls. RVV N is vector capacity; GPU/Carillon N is active logical contexts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
import traceback

from workloads.compiler.iree_rtl_build import ROOT, save, sha
from workloads.compiler.iree_parallel_build import build_image
from workloads.compiler.iree_parallel_run import configuration, prepare_model, run_image
from tools.lib import experiment_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=ROOT/'build/workloads'/('iree-parallel-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    parser.add_argument('--frontend',type=Path,help='Reuse a hash-verified parallel frontend export')
    parser.add_argument('--config',type=Path,default=experiment_config.PATH,
                        help='experiment.json (its workloads_first_round experiment), or a frozen run copy')
    parser.add_argument('--model-root',type=Path,help='{core}-p8-n{N} model directories prepared by iree_parallel_run.py; otherwise build them')
    parser.add_argument('--tasks',nargs='+',type=int,choices=(8,16,32),default=[8,16,32])
    parser.add_argument('--cores',nargs='+',choices=('rvv','gpu','carillon'),default=['rvv','gpu','carillon'])
    parser.add_argument('--cases',nargs='+',choices=('gemm32','mlp32','gemm_tail','gemm_idle'),default=['gemm32','mlp32'])
    parser.add_argument('--variants',nargs='+',choices=('baseline','reuse2'),default=['baseline','reuse2'])
    parser.add_argument('--seeds',nargs='+',type=int,choices=(11,29,97),default=[11])
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=2)
    parser.add_argument('--max-cycles',type=int,default=5_000_000)
    args=parser.parse_args()
    if not 1 <= args.max_cycles <= 10_000_000: parser.error('max-cycles must be in [1, 10000000]')
    for values in (args.tasks,args.cores,args.cases,args.variants,args.seeds):
        if len(values)!=len(set(values)): parser.error('Duplicate configuration entries')
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    records=[]
    summary={'schema_version':1,'status':'RUNNING','physical_lanes':8,
             'scope':'Fixed-graph controlled output tiling, static task distribution, unchanged RTL',
             'commercial_eda_used':False,'rtl_modified':False,
             'tasks':args.tasks,'cores':args.cores,'cases':args.cases,'variants':args.variants,'seeds':args.seeds,
             'comparison_contract':{'rvv':'N vector-element capacity (VL <= N, LMUL <= N/8)',
                 'gpu':'N active scalar lanes, four per SIMT warp','carillon':'N independent scalar thread contexts',
                 'algorithm':'full K reduction per output, no split-K','dtype':'FP32','atol':2e-5,'rtol':2e-5,
                 'baseline_rows_per_tile':1,'reuse2_rows_per_tile':2,
                 'timing':'first participant start to last participant end, includes dispatch execution and graph barriers'},
             'results':records}
    source_paths=[*sorted((ROOT/'workloads/compiler').glob('iree*.py')),
                  *sorted(p for p in (ROOT/'workloads/runtime/iree_parallel').rglob('*') if p.suffix in ('.c','.h','.S','.ld')),
                  *sorted((ROOT/'workloads/runtime/iree').rglob('*.h'))]
    summary['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
    save(out/'results.json',summary)
    try:
        frontend=args.frontend.resolve() if args.frontend else out/'frontend'
        if args.frontend is None:
            from workloads.compiler.iree_parallel_frontend import verify_parallel
            verify_parallel(frontend,ns=tuple(args.tasks),variants=tuple(args.variants),seeds=tuple(args.seeds),cases=tuple(args.cases),
                            prefix=experiment_config.tool('riscv_prefix',args.config))
        if json.loads((frontend/'results.json').read_text())['status']!='PASS':
            raise ValueError('Parallel frontend not qualified')
        summary['frontend']=str(frontend)
        configs={n:configuration(n,args.config) for n in args.tasks}
        for n,c in configs.items(): save(out/f'config-n{n}.json',c)
        model_root=args.model_root.resolve() if args.model_root else out/'models'
        if args.model_root is None:
            # RVV N is a software choice: its N16/N32 points reuse the identical N8 model when one was prepared.
            for n in sorted(args.tasks):
                for core in args.cores:
                    first=model_root/f'{core}-p8-n{min(args.tasks)}'
                    reuse=first if core=='rvv' and n!=min(args.tasks) else None
                    prepare_model(core,model_root/f'{core}-p8-n{n}',configs[n],model_from=reuse)
        summary['model_root']=str(model_root)
        lock=Lock()
        def point(core,case,n,variant,seed):
            label=f'{core}-{case}-n{n}-{variant}-seed{seed}'
            print('[iree-parallel] '+label,flush=True)
            record={'core':core,'case':case,'tasks':n,'variant':variant,'seed':seed}
            try:
                image=out/'images'/label
                # torch.export.load uses a process-global deserializer.
                with lock: metadata=build_image(frontend,core,case,n,variant,seed,image,
                                                prefix=experiment_config.tool('riscv_prefix',args.config),
                                                clang=experiment_config.tool('clang',args.config))
                record.update(run_image(core,image,out/'runs'/label,model_root/f'{core}-p8-n{n}',configs[n],metadata=metadata,max_cycles=args.max_cycles))
                record.update(image=str(image),run=str(out/'runs'/label))
            except Exception as error:
                traceback.print_exc()
                record.update(status='FAIL',error=f'{type(error).__name__}: {error}')
            return record
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(point,core,case,n,variant,seed)
                     for case in args.cases for n in args.tasks for variant in args.variants
                     for seed in args.seeds for core in args.cores]
            for future in as_completed(futures):
                records.append(future.result());save(out/'results.json',summary)
        for path,digest in summary['source_sha256'].items():
            if sha(ROOT/path)!=digest: raise ValueError(f'Sources changed during run: {path}')
        records.sort(key=lambda r:(r['case'],r['tasks'],r['variant'],r['seed'],r['core']))
        summary['status']='PASS' if all(r['status']=='PASS' for r in records) else 'PARTIAL'
    except BaseException as error:
        summary.update(status='FAIL',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        save(out/'results.json',summary)
    print(json.dumps({'status':summary['status'],'results':str(out/'results.json')}))
    return 0 if summary['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
