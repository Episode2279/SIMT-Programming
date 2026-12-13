#!/usr/bin/env python3
"""Directed GPU divergence checks of the PC-group leader policy (Verilator only, no EDA).

Runs tests/rtl/gpu_divergence_tb.sv: CASE 0 (if/else join and a loop with lane-dependent trip
counts; results checked against an in-testbench reference), CASE 1 (a spin-wait inside a warp:
even threads spin on a flag that their odd neighbour sets at higher PCs) and CASE 2/3 (a FENCE, or FP64
instructions, in a lane group that reaches a barrier after the other group of its warp arrived; neither
may wait for the collecting barrier generation) and CASE 4/5 (a lane group halts, by ECALL in one partition
and by an illegal word in the other, while a barrier generation collects arrivals: in CASE 4 before its
warp-mates reach the barrier, in CASE 5 as the last lanes the generation waits for, which must then complete
without another arrival). Each case runs under
GROUP_POLICY 0 (round-robin) and 1 (min-PC with its forward-progress guard), with 1 and 2 warps per
partition. Expected outcomes: every run passes, except min-PC without the guard (MINPC_GUARD=0) on
CASE 1, which must time out (the livelock the guard prevents). A reference-corruption negative
control runs on the first variant. Each run keeps its issue trace (+TRACE) and summary counts:
executed instructions, those with a lane mask below the warp's live lanes, scheduler starts.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tools.lib import experiment_config

ROOT = Path(__file__).resolve().parents[3]
TB = ROOT / 'tests/rtl/gpu_divergence_tb.sv'
FILELIST = ROOT / 'GPU-RTL/filelist_pwidth.f'
# (case, policy, guard): expected status.
VARIANTS = {
    (0, 0, 64): 'PASS', (0, 1, 64): 'PASS',
    (0, 1, 4): 'PASS', (0, 1, 16): 'PASS',
    (1, 0, 64): 'PASS', (1, 1, 64): 'PASS', (1, 1, 16): 'PASS', (1, 1, 4): 'PASS', (1, 1, 0): 'TIMEOUT',
    (2, 0, 64): 'PASS', (2, 1, 64): 'PASS', (3, 0, 64): 'PASS', (3, 1, 64): 'PASS',
    (4, 0, 64): 'PASS', (4, 1, 64): 'PASS', (5, 0, 64): 'PASS', (5, 1, 64): 'PASS',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--slices', nargs='+', type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--cases', nargs='+', type=int, choices=[0, 1, 2, 3, 4, 5], default=[0, 1, 2, 3, 4, 5])
    parser.add_argument('--fp-move-priority', type=int, choices=[0, 1, 2], default=0,
                        help='FP result channel (FP_MOVE_PRIORITY): 0 the RTL default and the fair point, '
                             "1 organization C's value; 2 needs HEAD_INT_PRIORITY, which this testbench does not set")
    parser.add_argument('--verilator', default=experiment_config.tool("verilator", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = [ROOT / line.strip() for line in FILELIST.read_text().splitlines()
             if line.strip() and not line.strip().startswith(('#', '//'))]
    inputs = list(dict.fromkeys([FILELIST, *files, TB, Path(__file__)]))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    cases = [(*key, warps) for key in VARIANTS for warps in args.slices if key[0] in args.cases]
    manifest = dict(status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
                    commercial_eda_used=False, synthesis_used=False, source_sha256=hashes, results=[],
                    tool=subprocess.check_output([args.verilator, '--version'], text=True).strip(),
                    note='Directed divergence checks; results compared to an in-testbench reference.')

    def save():
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    def run(item):
        case, policy, guard, warps = item
        label = f'case{case}-policy{policy}-guard{guard}-w{warps}'
        directory = out / label
        directory.mkdir()
        params = dict(CASE=case, GROUP_POLICY=policy, MINPC_GUARD=guard, SLICES=warps)
        if args.fp_move_priority:
            params['FP_MOVE_PRIORITY'] = args.fp_move_priority
        command = [args.verilator, '--binary', '--timing', '--assert', '-j', '2', '-Wno-PINMISSING',
                   '-Wno-fatal', '-Werror-UNOPTFLAT', '-Werror-LATCH', '--unroll-count', '1024',
                   '--top-module', 'Gpu_divergence_tb', *[f'-G{k}={v}' for k, v in params.items()],
                   f'-I{ROOT / "GPU-RTL"}', *map(str, files), str(TB), '--Mdir', str(directory / 'obj')]
        with (directory / 'build.log').open('w') as stream:
            stream.write('Command: ' + repr(command) + '\n'); stream.flush()
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800, check=True)
        binary = directory / 'obj/VGpu_divergence_tb'
        proc = subprocess.run([str(binary), '+TRACE'], cwd=directory, text=True, capture_output=True, timeout=600)
        output = proc.stdout + proc.stderr
        (directory / 'run.log').write_text(output)
        rows = [json.loads(m) for m in re.findall(r'^\[gpu-divergence\] (\{.*\})$', output, re.M)]
        expected = VARIANTS[(case, policy, guard)]
        if len(rows) != 1 or rows[0]['status'] != expected or (expected == 'PASS') != (proc.returncode == 0):
            raise RuntimeError(f'{label}: expected {expected}; inspect {directory / "run.log"}')
        record = dict(name=label, parameters=params, expected=expected, status='PASS', result=rows[0],
                      command=command)
        if (case, policy, guard, warps) == cases[0]:
            negative = subprocess.run([str(binary), '+CORRUPT_REFERENCE'], cwd=directory,
                                      text=True, capture_output=True, timeout=600)
            (directory / 'negative.log').write_text(negative.stdout + negative.stderr)
            if negative.returncode == 0 or 'FAIL tid=0' not in negative.stdout + negative.stderr:
                raise RuntimeError(f'{label}: reference-corruption negative control did not fail')
            record['negative_control'] = 'PASS'
        shutil.rmtree(directory / 'obj')
        print('[gpu-divergence-pass]', label, rows[0], flush=True)
        return record

    save()
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for record in pool.map(run, cases):
                manifest['results'].append(record)
                save()
        changed = [path for path, digest in hashes.items() if sha(ROOT / path) != digest]
        if changed:
            raise RuntimeError('Sources changed during checks: ' + repr(changed))
        manifest['status'] = 'PASS'
    except Exception as error:
        manifest.update(status='FAIL', error=str(error))
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
