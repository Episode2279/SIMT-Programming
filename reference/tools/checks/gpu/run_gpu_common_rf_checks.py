#!/usr/bin/env python3
"""Directed GPU common-FP-RF integration checks (Verilator only, no EDA).

Runs tests/rtl/gpu_common_rf_tb.sv on Gpu_partitionedCore (banked FP RF and
instruction-buffer front end, the only GPU configuration since the 11-07
pruning) with optional fair-mode switches. Use --source-root for another source
tree of the same generation, and --baseline-manifest to compare final memory
(and, for a record of the same name, cycles) with an earlier manifest. This
runner never updates RTL. Cycles are directed-test diagnostics, not benchmark
performance results.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[3]
from tools.lib import experiment_config
from tools.lib.verilator_limits import gpu_collector_replication_args
# Testbench parameters settable with --core-param: the 11-06 issue switches, and (11-09) the FP move
# priority, the instruction cache and the GPU front-end options.
CORE_PARAMS = ('ISSUE_SLOTS', 'HEAD_INT_PRIORITY', 'RF_BANK_WRITE_PORTS', 'LOADS_PER_SLICE', 'WARP_SLICES',
               'FP_MOVE_PRIORITY', 'ICACHE', 'ICACHE_SHARE', 'ICACHE_BANKS', 'ICACHE_MERGE',
               'ICACHE_CAPACITY', 'ICACHE_REFILL_LATENCY', 'ICACHE_L0_PER_STREAM', 'FETCH_ALIGN',
               # RF networks and bank mapping.
               'RF_READ_NETWORK', 'RF_WRITE_NETWORK', 'RF_NETWORK_GROUPS', 'RF_BANK_MAPPING')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--source-root', type=Path, default=ROOT)
    parser.add_argument('--baseline-manifest', type=Path)
    parser.add_argument('--slices', nargs='+', type=int, choices=[1, 2, 4], default=[1, 2, 4])
    # Only the banked RF and the instruction buffer remain (11-07); the options stay for old command lines.
    parser.add_argument('--modes', nargs='+', choices=['banked'], default=['banked'])
    parser.add_argument('--banks', type=int, default=8)
    parser.add_argument('--bank-read-ports', type=int, default=3)
    parser.add_argument('--collector-slots', type=int, default=4)
    parser.add_argument('--wb-depth', type=int, default=2)
    parser.add_argument('--load-policy', type=int, choices=[0, 1], default=1)
    parser.add_argument('--fetch', nargs='+', choices=['ibuf'], default=['ibuf'],
                        help='GPU front end: per-stream instruction buffers (the only one since 11-07).')
    parser.add_argument('--collect-overlap', action='store_true',
                        help='Also set RF_COLLECT_OVERLAP=1 (GpuCore.sv).')
    parser.add_argument('--core-param', action='append', default=[], metavar='NAME=VALUE',
                        help='Also set one of ' + ', '.join(CORE_PARAMS) + ' (repeatable; WARP_SLICES 2 needs '
                             '--slices 2 4, WARP_SLICES 4 (11-09) --slices 4).')
    parser.add_argument('--verilator', default=experiment_config.tool("verilator", experiment_config.PATH))
    parser.add_argument('--keep-build', action='store_true', help='Keep disposable Verilator C++/object files.')
    args = parser.parse_args()
    core_params = {}
    for item in args.core_param:
        name, _, value = item.partition('=')
        if name not in CORE_PARAMS or not value.isdigit():
            parser.error(f'--core-param {item!r}: unknown name or non-integer value')
        core_params[name] = int(value)
    beats = core_params.get('WARP_SLICES', 1)
    if beats > 1 and any(w % beats for w in args.slices):
        parser.error(f'WARP_SLICES={beats} needs slice counts divisible by {beats}: --slices '
                     + ' '.join(str(w) for w in (1, 2, 4) if w % beats == 0))
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_root = args.source_root.resolve()
    filelist = source_root/'GPU-RTL/filelist_pwidth.f'
    files = [source_root/line.strip() for line in filelist.read_text().splitlines()
             if line.strip() and not line.strip().startswith(('#', '//'))]
    tb = ROOT/'tests/rtl/gpu_common_rf_tb.sv'
    inputs = list(dict.fromkeys([filelist, *files, tb, Path(__file__), ROOT/'tools/lib/verilator_limits.py']))
    source_hashes = {str(p): sha(p) for p in inputs}
    manifest = dict(status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
                    source_root=str(source_root), source_sha256=source_hashes,
                    commercial_eda_used=False, synthesis_used=False, jobs_per_build=2,
                    results=[],
                    tool=subprocess.check_output([args.verilator, '--version'], text=True).strip(),
                    note='Directed architectural checks only; exact FP32 small integers, no numeric tolerance.')
    baseline = json.loads(args.baseline_manifest.read_text()) if args.baseline_manifest else None
    if baseline and baseline.get('status') != 'PASS':
        raise ValueError('Reference manifest must have status PASS')

    def save():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

    save()
    try:
        for warps in args.slices:
            for fetch, mode in [(f, m) for f in args.fetch for m in args.modes]:
                overlap = args.collect_overlap
                extra = core_params
                name = (f'{mode}-w{warps}-b{args.banks}-r{args.bank_read_ports}-wb{args.wb_depth}'
                        + ('-ibuf' if fetch == 'ibuf' else '') + ('-overlap' if overlap else '')
                        + ''.join(f'-{k.lower()}{v}' for k, v in extra.items()))
                case = out/name
                case.mkdir()
                command = [args.verilator, '--binary', '--timing', '--assert', '-j', '2', '-Wno-PINMISSING',
                           '--unroll-count', '1024',
                           '--top-module', 'Gpu_common_rf_tb', f'-GSLICES={warps}',
                           f'-GRF_BANKS={args.banks}',
                           f'-GRF_BANK_READ_PORTS={args.bank_read_ports}',
                           f'-GRF_COLLECTOR_SLOTS={args.collector_slots}', f'-GRF_LANE_WB_DEPTH={args.wb_depth}',
                           f'-GLOAD_POLICY={args.load_policy}', f'-I{source_root/"GPU-RTL"}',
                           *(['-GRF_COLLECT_OVERLAP=1'] if overlap else []),
                           *[f'-G{k}={v}' for k, v in extra.items()],
                           # WARP_SLICES 4 with 6 or 8 slots: the collector's operand-buffer reset exceeds
                           # Verilator's default replication limit (WIDTHCONCAT); no flag otherwise.
                           *gpu_collector_replication_args(args.collector_slots, beats),
                           *map(str, files), str(tb), '--Mdir', str(case/'obj')]
                print('[gpu-common-rf-build]', name, flush=True)
                with (case/'build.log').open('w') as stream:
                    stream.write('Command: '+repr(command)+'\n'); stream.flush()
                    subprocess.run(command, cwd=source_root, stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=1800, check=True)
                binary = case/'obj/VGpu_common_rf_tb'
                run_command = [str(binary), '+CHECK_ILLEGAL_RM']
                proc = subprocess.run(run_command, cwd=case, text=True, capture_output=True, timeout=180)
                output = proc.stdout+proc.stderr
                (case/'run.log').write_text(output)
                if proc.returncode:
                    raise RuntimeError(f'{name} failed; inspect {case/"run.log"}')
                rows = [json.loads(m) for m in re.findall(r'^\[gpu-common-rf\] (\{.*\})$', output, re.M)]
                if len(rows) != 3 or any(r['status'] != 'PASS' for r in rows):
                    raise RuntimeError('Missing directed-case PASS markers')
                illegal_checks = [json.loads(m) for m in re.findall(
                    r'^\[gpu-common-rf-illegal\] (\{.*\})$', output, re.M)]
                if ([r['rounding_mode'] for r in illegal_checks] != [5, 6] or
                        any(r['status'] != 'PASS' for r in illegal_checks)):
                    raise RuntimeError('Missing illegal-rounding-mode halt/drain checks')
                memory = re.findall(r'^\[gpu-common-rf-memory\] (\d+) (\d+) ([0-9a-f]{8})$', output, re.M)
                if len(memory) != 3*1024:
                    raise RuntimeError('Missing complete final memory snapshots')
                for row in rows:
                    values = [(int(index), value) for scenario, index, value in memory
                              if int(scenario) == row['scenario']]
                    if [index for index, _ in values] != list(range(1024)):
                        raise RuntimeError('Missing/duplicate memory index')
                    row['memory_sha256'] = hashlib.sha256(''.join(value for _, value in values).encode()).hexdigest()
                # A corrupt expected result must be rejected by the same binary.
                negative = subprocess.run([str(binary), '+CORRUPT_REFERENCE'], cwd=case,
                                          text=True, capture_output=True, timeout=180)
                (case/'negative.log').write_text(negative.stdout+negative.stderr)
                if negative.returncode == 0 or 'expected=' not in negative.stdout+negative.stderr:
                    raise RuntimeError('Reference-corruption negative control did not fail as intended')
                # Every configuration must leave the reference's final memory (any record of
                # this warp count); a record of the same name must also keep its cycles.
                if baseline:
                    same = next((r for r in baseline['results'] if r['name'] == name), None)
                    ref = same or next((r for r in baseline['results'] if r['warps'] == warps), None)
                    if ref is None:
                        raise RuntimeError(f'No reference W{warps} record')
                    if [r['memory_sha256'] for r in rows] != [r['memory_sha256'] for r in ref['cases']]:
                        raise RuntimeError(f'{name}: final memory differs from the reference')
                    if same and [r['cycles'] for r in rows] != [r['cycles'] for r in same['cases']]:
                        raise RuntimeError(f'{name}: cycles differ from the reference record of the same name')
                record = dict(name=name, mode=mode, warps=warps, fetch=fetch, collect_overlap=overlap,
                              cases=rows, status='PASS',
                              command=command, run_command=run_command,
                              illegal_rm_checks=illegal_checks,
                              binary_sha256=sha(binary), negative_control='PASS',
                              configuration=dict(partitions=2, lanes_per_partition=4,
                                  banks=args.banks, bank_read_ports=args.bank_read_ports,
                                  collector_slots_per_partition=args.collector_slots,
                                  writeback_depth_per_port=args.wb_depth, load_policy=args.load_policy))
                manifest['results'].append(record)
                save()
                print('[gpu-common-rf-pass]',name,[r['cycles'] for r in rows],flush=True)
                if not args.keep_build:
                    # Only this freshly-created case's disposable compiler output.
                    shutil.rmtree(case/'obj')
        changed = [path for path, digest in source_hashes.items() if sha(Path(path)) != digest]
        if changed:
            raise RuntimeError('Source changed during qualification: '+repr(changed))
        manifest['status'] = 'PASS'
    except Exception as error:
        manifest.update(status='FAIL', error=str(error))
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
