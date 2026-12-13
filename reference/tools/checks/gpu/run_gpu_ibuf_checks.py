#!/usr/bin/env python3
"""Directed GPU front-end control-flow checks (Verilator only, no EDA).

Runs tests/rtl/gpu_ibuf_control_tb.sv (divergent loops, forward/backward
branches and JALs, call/return, barrier) with instruction-buffer variants
(fetch width, depth) on the banked FP RF, and a reference-corruption negative
control. Since the 11-07 pruning the instruction buffer is the only GPU front
end and always predicts and bypasses. Cycles are directed-test diagnostics,
not benchmark results.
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
TB = ROOT / 'tests/rtl/gpu_ibuf_control_tb.sv'
FILELIST = ROOT / 'GPU-RTL/filelist_pwidth.f'
VARIANTS = {
    'ibuf': dict(FETCH_WIDTH=4, DEPTH=8),
    'ibuf-w1': dict(FETCH_WIDTH=1, DEPTH=2),
    'ibuf-w2-d4': dict(FETCH_WIDTH=2, DEPTH=4),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--slices', nargs='+', type=int, choices=[1, 2, 4], default=[1, 2, 4])
    parser.add_argument('--variants', nargs='+', choices=sorted(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--group-policy', type=int, choices=[0, 1], default=0,
                        help='PC-group leader policy of the scheduler (0 round-robin, 1 min-PC)')
    parser.add_argument('--fp-move-priority', type=int, choices=[0, 1, 2], default=0,
                        help='FP result channel (FP_MOVE_PRIORITY): 0 the RTL default and the fair point, '
                             "1 organization C's value; 2 needs HEAD_INT_PRIORITY, which this testbench does not set")
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--verilator', default=experiment_config.tool("verilator", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = [ROOT / line.strip() for line in FILELIST.read_text().splitlines()
             if line.strip() and not line.strip().startswith(('#', '//'))]
    inputs = list(dict.fromkeys([FILELIST, *files, TB, Path(__file__)]))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    cases = [(name, warps) for name in args.variants for warps in args.slices]
    manifest = dict(status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
                    commercial_eda_used=False, synthesis_used=False, source_sha256=hashes, results=[],
                    tool=subprocess.check_output([args.verilator, '--version'], text=True).strip(),
                    note='Directed control-flow checks; values compared to an in-testbench reference.')

    def save():
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    def run(case):
        name, warps = case
        label = f'{name}-w{warps}'
        directory = out / label
        directory.mkdir()
        params = dict(VARIANTS[name], SLICES=warps)
        if args.group_policy:
            params['GROUP_POLICY'] = args.group_policy
        if args.fp_move_priority:
            params['FP_MOVE_PRIORITY'] = args.fp_move_priority
        command = [args.verilator, '--binary', '--timing', '--assert', '-j', '2', '-Wno-PINMISSING',
                   '-Wno-fatal', '-Werror-UNOPTFLAT', '-Werror-LATCH', '--unroll-count', '1024',
                   '--top-module', 'Gpu_ibuf_control_tb', *[f'-G{k}={v}' for k, v in params.items()],
                   f'-I{ROOT / "GPU-RTL"}', *map(str, files), str(TB), '--Mdir', str(directory / 'obj')]
        with (directory / 'build.log').open('w') as stream:
            stream.write('Command: ' + repr(command) + '\n'); stream.flush()
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1800, check=True)
        binary = directory / 'obj/VGpu_ibuf_control_tb'
        proc = subprocess.run([str(binary)], cwd=directory, text=True, capture_output=True, timeout=600)
        output = proc.stdout + proc.stderr
        (directory / 'run.log').write_text(output)
        rows = [json.loads(m) for m in re.findall(r'^\[gpu-ibuf-control\] (\{.*\})$', output, re.M)]
        if proc.returncode or len(rows) != 1 or rows[0]['status'] != 'PASS':
            raise RuntimeError(f'{label} failed; inspect {directory / "run.log"}')
        record = dict(name=label, variant=name, parameters=params, status='PASS', result=rows[0], command=command)
        if name == 'ibuf':
            negative = subprocess.run([str(binary), '+CORRUPT_REFERENCE'], cwd=directory,
                                      text=True, capture_output=True, timeout=600)
            (directory / 'negative.log').write_text(negative.stdout + negative.stderr)
            if negative.returncode == 0 or 'FAIL tid=0' not in negative.stdout + negative.stderr:
                raise RuntimeError(f'{label}: reference-corruption negative control did not fail')
            record['negative_control'] = 'PASS'
        shutil.rmtree(directory / 'obj')
        print('[gpu-ibuf-pass]', label, rows[0]['cycles'], flush=True)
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
