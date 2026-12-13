#!/usr/bin/env python3
"""Check exact-cycle FP64 and ordinary load/FP completion arbitration in the real core."""
# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
import hashlib
import json
import resource
from pathlib import Path
import subprocess
from tools.lib import experiment_config
ROOT=Path(__file__).resolve().parents[3]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out-dir',required=True,type=Path)
p.add_argument('--verilator',default=experiment_config.tool("verilator", experiment_config.PATH))
a=p.parse_args();resource.setrlimit(resource.RLIMIT_CORE,(0,0));out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=False)
files=[ROOT/'GPU-RTL/GpuCore.sv',ROOT/'tests/rtl/gpu_fp64_writeback_tb.sv',Path(__file__)]
hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
cmd=[a.verilator,'--binary','--timing','--assert','-j','2','-Wno-fatal','-Wno-WIDTH',
     '-Wno-PINMISSING','-Werror-UNOPTFLAT','-Werror-LATCH','--top-module','Gpu_fp64_writeback_tb',
     '-IGPU-RTL','-f','GPU-RTL/filelist_pwidth.f','tests/rtl/gpu_fp64_writeback_tb.sv',
     '--Mdir',str(out/'obj')]
with (out/'build.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
r=subprocess.run([str(out/'obj/VGpu_fp64_writeback_tb')],cwd=ROOT,text=True,capture_output=True,timeout=60)
(out/'run.log').write_text(r.stdout+r.stderr)
assert r.returncode==0 and 'PASS GPU FP64 exact-cycle' in r.stdout,r.stdout+r.stderr
assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in hashes.items())
(out/'manifest.json').write_text(json.dumps(dict(status='PASS',source_sha256=hashes,
    scope='Forced exact-cycle real-core writeback arbitration; full-core request/response qualification is separate.',
    command=cmd,pass_line=next(x for x in r.stdout.splitlines() if x.startswith('PASS'))),indent=2)+'\n')
print(r.stdout)
