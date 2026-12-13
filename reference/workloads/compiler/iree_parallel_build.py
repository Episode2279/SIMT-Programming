"""Build bounded, distributed IREE images without reimplementing arithmetic."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys

from tools.lib.kernel_images import check_image_isa
from workloads.compiler.iree_rtl_build import ROOT, RUNTIME, execute, float_array, save, sha
from workloads.compiler.iree_verify import audit_mnemonics, disassembly_mnemonics
from workloads.compiler.iree_parallel_frontend import comparison_isa_unsupported
from tools.lib.kernel_images import REPRODUCIBLE_LINK

PARALLEL = RUNTIME / "iree_parallel"


def validate_spec(spec, tasks, core):
    if core not in ("rvv", "gpu", "carillon") or tasks not in (8, 16, 32):
        raise ValueError("Require P8 comparison core and N8/16/32")
    tensors = spec["tensors"]
    if not tensors or "output" not in tensors:
        raise ValueError("Missing tensor contract")
    for name, desc in tensors.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Invalid tensor C identifier")
        if not desc["shape"] or any(type(n) is not int or n < 1 for n in desc["shape"]):
            raise ValueError("Invalid tensor shape")
    if not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", spec["query_symbol"]):
        raise ValueError("Invalid query identifier")
    if not 1 <= len(spec["dispatches"]) <= 8:
        raise ValueError("Unsupported dispatch count")
    for dispatch in spec["dispatches"]:
        if len(dispatch["grid"]) != 3 or any(type(n) is not int or n < 1 for n in dispatch["grid"]):
            raise ValueError("Invalid dispatch grid")
        if not dispatch["bindings"] or any(name not in tensors for name in dispatch["bindings"]):
            raise ValueError("Invalid tensor binding")
    return spec


def elements(desc):
    n = 1
    for dim in desc["shape"]:
        n *= dim
    return n


def generate_program(spec, arrays, expected, threads, stack_bytes):
    """Only bindings, runtime synchronization and checking; math stays in kernel.o."""
    stages = len(spec["dispatches"])
    text = '#include <stdint.h>\n#include <stddef.h>\n#include "kernel.h"\n#include "parallel_dispatch.h"\n'
    for name, desc in spec["tensors"].items():
        size = elements(desc)
        if name in arrays:
            if len(arrays[name]) != size:
                raise ValueError(f"Wrong tensor element count: {name}")
            text += float_array(name, arrays[name])
        else:
            text += f'float {name}[{size}] __attribute__((aligned(64))) = {{[0 ... {size-1}] = __builtin_nanf("")}};\n'
    text += f'uint32_t expected[{len(expected)}] = {{' + ','.join(f'0x{x:08x}U' for x in expected) + '};\n'
    text += f'''volatile uint32_t measurement_start[{threads}], measurement_end[{threads}];
volatile uint32_t dispatch_done[{stages * threads}], completed[{stages * threads}];
static volatile int worker_status[{stages * threads}], prepare_status;
static dlp_iree_prepared_dispatch_t prepared[{stages}];
static dlp_iree_parallel_barrier_t rendezvous;
extern uint32_t __stack_top[];
'''
    for d, dispatch in enumerate(spec["dispatches"]):
        text += f'static void *bindings{d}[] = {{' + ','.join(dispatch['bindings']) + '};\n'
        text += f'static const size_t lengths{d}[] = {{' + ','.join('sizeof('+name+')' for name in dispatch['bindings']) + '};\n'
        text += f'static const uint32_t grid{d}[3] = {{' + ','.join(map(str,dispatch['grid'])) + '};\n'
        constants = dispatch.get('constants', [])
        if constants:
            text += f'static const uint32_t constants{d}[] = {{' + ','.join(str(x)+'U' for x in constants) + '};\n'
    text += 'int main(unsigned tid) {\n    if (tid == 0) {\n'
    for d, dispatch in enumerate(spec['dispatches']):
        constants = dispatch.get('constants', [])
        text += f'''        if (!prepare_status) prepare_status = dlp_iree_parallel_prepare(
            &prepared[{d}], {spec['query_symbol']}, {json.dumps(dispatch['export'])},
            {len(dispatch['bindings'])}, bindings{d}, lengths{d}, grid{d}, {threads},
            {f'constants{d}' if constants else '0'}, {len(constants)});
'''
    text += f'''    }}
    dlp_iree_parallel_barrier(&rendezvous, tid, {threads}, 1);
    if (prepare_status) return 0x20000001;
    measurement_start[tid] = 1;
'''
    for d in range(stages):
        text += f'''    {{
        uint32_t count = 0;
        const unsigned slot = {d * threads} + tid;
        worker_status[slot] = dlp_iree_parallel_run(&prepared[{d}], tid, 0, 0, &count);
        completed[slot] = count;
        dispatch_done[slot] = worker_status[slot] == 0;
        dlp_iree_parallel_barrier(&rendezvous, tid, {threads}, {d + 2});
    }}
'''
    text += f'''    measurement_end[tid] = 1;
    dlp_iree_parallel_barrier(&rendezvous, tid, {threads}, {stages + 2});
    if (tid != 0) return 0;
    for (unsigned i = 0; i < {stages * threads}; ++i)
        if (worker_status[i]) return 0x20000002;
    for (unsigned thread = 0; thread < {threads}; ++thread) {{
        const uint32_t *guard = (const uint32_t *)((uintptr_t)__stack_top - (thread+1)*{stack_bytes});
        for (unsigned i = 0; i < 16; ++i)
            if (guard[i] != 0xa5a5a5a5U) return 0x20000003;
    }}
    for (unsigned i = 0; i < {len(expected)}; ++i) {{
        union {{float f; uint32_t u;}} actual, reference;
        actual.f = output[i]; reference.u = expected[i];
        if ((actual.u & 0x7f800000U) == 0x7f800000U ||
            (reference.u & 0x7f800000U) == 0x7f800000U) return 0x40000000U | (i+1);
        float delta = actual.f-reference.f;
        if (delta < 0) delta = -delta;
        float magnitude = reference.f;
        if (magnitude < 0) magnitude = -magnitude;
        if (delta > 2e-5f + 2e-5f*magnitude) return 0x40000000U | (i+1);
    }}
    return 1;
}}
'''
    return text


def build_image(frontend, core, case, tasks, variant, seed, out, stack_bytes=1024, *, prefix, clang):
    """prefix and clang: the configured RISC-V toolchain prefix and Clang (tools.riscv_prefix, tools.clang)."""
    import numpy as np
    import torch
    frontend, out = Path(frontend).resolve(), Path(out).resolve()
    manifest = json.loads((frontend/'results.json').read_text())
    if manifest['status'] != 'PASS':
        raise ValueError('Require qualified parallel frontend')
    for name, digest in manifest['artifact_sha256'].items():
        if sha(frontend/name) != digest:
            raise ValueError(f'Changed frontend artifact: {name}')
    target = f'vector-n{tasks}' if core == 'rvv' else 'scalar'
    compiled = frontend/case/target/variant
    spec = validate_spec(json.loads((compiled/'artifact.json').read_text()), tasks, core)
    threads = 1 if core == 'rvv' else tasks
    if stack_bytes < 256 or stack_bytes % 64 or stack_bytes*threads >= 0xffc0 - 0x100:
        raise ValueError('Invalid per-hart stack budget')
    exported = torch.export.load(frontend/case/'model.pt2')
    trial = np.load(frontend/case/f'trial-{seed}.npz', allow_pickle=False)
    input_keys = sorted(k for k in trial.files if k.startswith('input'))
    with torch.no_grad():
        reference = exported.module()(*(torch.from_numpy(trial[k]) for k in input_keys)).numpy()
    if reference.dtype != np.float32 or not np.isfinite(reference).all() or not np.array_equal(reference,trial['expected']):
        raise ValueError('Saved graph/input/reference mismatch')
    if case == 'mlp32':
        packed = np.concatenate([exported.state_dict['2.weight'].detach().numpy().T.reshape(-1),
                                 exported.state_dict['0.weight'].detach().numpy().T.reshape(-1)])
        if not np.array_equal(packed, trial['packed_weights']):
            raise ValueError('Packed constant weights differ from the original PyTorch model')
    arrays = {}
    for name, desc in spec['tensors'].items():
        source = desc['source']
        if source in ('temporary','output'): continue
        value = exported.state_dict[source[len('state_dict.'):]].detach().numpy() if source.startswith('state_dict.') else trial[source]
        if list(value.shape) != desc['shape'] or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f'Invalid tensor source: {name}')
        arrays[name] = value.reshape(-1).tolist()
    expected = reference.reshape(-1).view(np.uint32).tolist()
    if len(expected) != elements(spec['tensors']['output']):
        raise ValueError('Wrong output shape')
    sources = [Path(__file__), RUNTIME/'bin2words.py', *sorted(p for p in PARALLEL.rglob('*') if p.suffix in ('.c','.h','.S','.ld')),
               *sorted((RUNTIME/'iree').rglob('*.h'))]
    source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    out.mkdir(parents=True, exist_ok=False)
    for name in ('kernel.o','kernel.h','artifact.json'): shutil.copy2(compiled/name,out/name)
    (out/'program.c').write_text(generate_program(spec,arrays,expected,threads,stack_bytes))
    save(out/'expected_words.json',expected)
    # The common wrapper/runtime code is compiled for the scalar ISA of all three cores:
    # RV32IF_Zicsr with Zmmul (no integer division).
    flags = ['--target=riscv32-unknown-elf','-march=rv32if_zicsr_zmmul','-mabi=ilp32f','-O1',
             '-ffreestanding','-fno-builtin','-fno-vectorize','-fno-slp-vectorize','-ffp-contract=off',
             '-fno-fast-math','-fno-pic','-fno-pie','-mno-relax','-msmall-data-limit=0',
             '-ffunction-sections','-fdata-sections','-fstack-usage',
             '-I',out,'-I',PARALLEL,'-I',RUNTIME/'iree/include']
    commands = []
    for source,name in ((out/'program.c','program'),(PARALLEL/'parallel_dispatch.c','parallel_dispatch')):
        commands.append(execute([clang,*flags,'-c',source,'-o',out/f'{name}.o'],out/f'{name}-compile.log'))
    commands.append(execute([clang,*flags,f'-DDLP_IREE_THREADS={threads}',f'-DDLP_IREE_STACK_BYTES={stack_bytes}',
                             '-c',PARALLEL/'startup.S','-o',out/'startup.o'],out/'startup-compile.log'))
    isa = 'rv32if_zicsr_zmmul_zve32f_zvl256b' if core=='rvv' else 'rv32if_zicsr_zmmul'
    commands.append(execute([prefix+'gcc','-march='+isa,'-mabi=ilp32f','-nostdlib','-static','-fno-pie','-no-pie',
         '-Wl,--gc-sections','-Wl,--no-relax','-Wl,--no-check-sections',*REPRODUCIBLE_LINK,
         f'-Wl,--defsym=__iree_threads={threads}',f'-Wl,--defsym=__iree_stack_bytes={stack_bytes}',
         '-Wl,-T,'+str(PARALLEL/'link.ld'),'-Wl,-Map,'+str(out/'program.map'),
         out/'startup.o',out/'program.o',out/'parallel_dispatch.o',out/'kernel.o','-o',out/'program.elf'],out/'link.log'))
    for tool,options,log in (('objdump',['-d','-M','no-aliases'],'disassembly.txt'),('objdump',['-h'],'sections.txt'),('nm',['-n'],'symbols.txt')):
        execute([prefix+tool,*options,out/'program.elf'],out/log)
    symbols={name:int(address,16) for address,_,name in re.findall(r'^([0-9a-fA-F]+) (\w) (\S+)$',(out/'symbols.txt').read_text(),re.M)}
    if symbols['__data_start']!=0x100 or symbols['__bss_end']>symbols['__stack_bottom']:
        raise ValueError('Invalid Harvard layout/stack overlap')
    if '.got' in (out/'sections.txt').read_text(): raise ValueError('Unexpected GOT')
    asm=(out/'disassembly.txt').read_text(); check_image_isa(asm,core); mnemonics=disassembly_mnemonics(asm)
    audit=audit_mnemonics(mnemonics,'rv32-vector' if core=='rvv' else 'rv32-scalar')
    unsupported=comparison_isa_unsupported(mnemonics,'rv32-vector' if core=='rvv' else 'rv32-scalar')
    if unsupported:
        raise ValueError(f'Instructions disabled in comparison profile: {unsupported}')
    if audit['forbidden_mnemonics'] or re.search(r'^\s*[0-9a-fA-F]+:.*\.(?:word|[248]byte)\b',asm,re.M):
        raise ValueError(f'Linked ISA outside common subset: {audit}, unsigned loads={set(mnemonics)&{"lbu","lhu"}}')
    # The one image of the 128 KiB main memory of iree_parallel/link.ld (code at 0, data region at 0x10000).
    execute([prefix+'objcopy','-O','binary',out/'program.elf',out/'main.bin'],out/'main-objcopy.log')
    execute([sys.executable,RUNTIME/'bin2words.py',out/'main.bin',out/'main.hex','0x20000'],out/'main-image.log')
    words=(out/'main.hex').read_text().splitlines(); words[symbols['expected']//4+len(expected)-1]='49742400'
    (out/'main_bad.hex').write_text('\n'.join(words)+'\n')
    if any(sha(ROOT/p)!=h for p,h in source_hashes.items()): raise ValueError('Image sources changed during build')
    totals=[d['grid'][0]*d['grid'][1]*d['grid'][2] for d in spec['dispatches']]
    counts=[max(0,(total+threads-1-tid)//threads) for total in totals for tid in range(threads)]
    record={'schema_version':1,'case':case,'core':core,'tasks':tasks,'variant':variant,'seed':seed,'target':target,
       'active_harts':list(range(threads)),'parallel_mapping':True,'frontend':str(frontend),
       'frontend_manifest_sha256':sha(frontend/'results.json'),'kernel_object_sha256':sha(out/'kernel.o'),
       'commands':commands,'output_address':symbols['output'],'output_count':len(expected),
       'marker_start_address':symbols['measurement_start'],'marker_end_address':symbols['measurement_end'],'marker_threads':threads,
       'dispatch_done_address':symbols['dispatch_done'],'dispatch_count':len(totals),'dispatch_done_count':len(counts),
       'completed_address':symbols['completed'],'expected_completed':counts,
       'negative_tohost':0x40000000|len(expected),'atol':2e-5,'rtol':2e-5,'data_end':symbols['__bss_end'],
       'stack_top':symbols['__stack_top'],'stack_bottom':symbols['__stack_bottom'],'stack_stride':stack_bytes,
       'stack_threads':threads,'guard_bytes':64,'isa_audit':audit,'source_sha256':source_hashes,
       'artifact_sha256':{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    save(out/'image.json',record)
    return record
