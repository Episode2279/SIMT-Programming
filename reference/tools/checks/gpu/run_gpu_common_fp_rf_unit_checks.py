#!/usr/bin/env python3
"""Focused banked GPU FP RF adapter checks (Verilator, not full GPU or EDA).

--flen 64 runs the register-pair storage (GpuCommonFpRf FLEN 64): every register one 32-bit word, pair
writes of both channels (the odd word through each lane's one-entry FIFO on the same ingress), pair
commands (the odd words of pair sources: partner-beat items with BEATS 2 and 4, extra items with BEATS 1)
and FSD store reads, against a reference model of the words, with the negative controls of the pair
ordering checks."""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
from tools.lib import experiment_config
from tools.lib.verilator_limits import gpu_collector_replication_args
SOURCES = (ROOT / 'rtl-common/rf/filelist.f').read_text().splitlines() + [
    'rtl-common/rf/CommonRfPairedWriteback.sv',
    'GPU-RTL/backend/GpuCommonFpRf.sv', 'tests/rtl/gpu_common_fp_rf_tb.sv',
    'tools/checks/gpu/run_gpu_common_fp_rf_unit_checks.py', 'rtl-common/rf/filelist.f',
    'tools/lib/verilator_limits.py']
# Testbench defaults of the parameters that size the collector's operand buffer.
TB_COLLECTOR_SLOTS, TB_BEATS = 4, 1
TOP = 'GpuCommonFpRfTb'
CASES = [
    ('p8_w1_baseline', dict(SLICE_COUNT=1), []),
    ('p8_w3_capacity', {}, [
        ('bad_read_warp', 'GPU common RF read warp out of range'),
        ('bad_write_warp', 'GPU common RF write warp out of range')]),
    ('p8_w2_conflicts', dict(SLICE_COUNT=2, BANKS=4, BANK_READ_PORTS=1,
                             COLLECTOR_SLOTS=1, WB_DEPTH=1), []),
    ('p4_w4', dict(PARTITIONS=1, SLICE_COUNT=4, BANKS=4,
                   COLLECTOR_SLOTS=3, WB_DEPTH=3), []),
    ('p8_w4_b16', dict(SLICE_COUNT=4, BANKS=16, BANK_READ_PORTS=2,
                       COLLECTOR_SLOTS=3, WB_DEPTH=3), []),
    ('p8_w4_b32_1r', dict(SLICE_COUNT=4, BANKS=32, BANK_READ_PORTS=1,
                         COLLECTOR_SLOTS=4), []),
    ('p8_w2_b4_2w', dict(SLICE_COUNT=2, BANKS=4, BANK_READ_PORTS=1,
                        BANK_WRITE_PORTS=2, COLLECTOR_SLOTS=1, WB_DEPTH=1), []),
    # 11-08: the SPLIT_WRITES load channel (always on in the GPU since 11-11) beside the result
    # channel (its write ports follow all result ports, also with the paired FLEN 64 words), with 2
    # and with 1 bank write port.
    ('p8_w2_split', dict(SLICE_COUNT=2, SPLIT_WRITES=1, BANK_WRITE_PORTS=2), []),
    ('p8_w2_split_1w', dict(SLICE_COUNT=2, SPLIT_WRITES=1, BANK_WRITE_PORTS=1), []),
    ('p4_w4_split', dict(PARTITIONS=1, SLICE_COUNT=4, SPLIT_WRITES=1, BANK_WRITE_PORTS=2), []),
    # Temporal-warp commands (BEATS 2: lane l reads warp w+l/4; FLEN 64: pair commands of one beat with
    # the odd words in the partner beat's items), also with the load channel and with bank conflicts.
    ('p8_w4_beats2', dict(SLICE_COUNT=4, BEATS=2), []),
    ('p4_w4_beats2_split', dict(PARTITIONS=1, SLICE_COUNT=4, BEATS=2, SPLIT_WRITES=1, BANK_WRITE_PORTS=2), []),
    ('p8_w2_beats2_conflicts', dict(SLICE_COUNT=2, BEATS=2, BANKS=4, BANK_READ_PORTS=1,
                                    COLLECTOR_SLOTS=2, WB_DEPTH=1), []),
    # 11-09: 8 collector slots at the GPU fair point (BEATS 2), and temporal warps of four warps
    # (BEATS 4: 16-lane commands, lane l reads warp w+l/4), also with the load channel, 8 slots and
    # bank conflicts in both fabrics.
    ('p4_w4_beats2_slots8', dict(PARTITIONS=1, SLICE_COUNT=4, BEATS=2, COLLECTOR_SLOTS=8, SPLIT_WRITES=1,
                                 BANK_WRITE_PORTS=2), []),
    ('p8_w4_beats4', dict(SLICE_COUNT=4, BEATS=4), []),
    ('p4_w8_beats4_split', dict(PARTITIONS=1, SLICE_COUNT=8, BEATS=4, SPLIT_WRITES=1, BANK_WRITE_PORTS=2), []),
    ('p4_w8_beats4_slots8', dict(PARTITIONS=1, SLICE_COUNT=8, BEATS=4, COLLECTOR_SLOTS=8, SPLIT_WRITES=1,
                                 BANK_WRITE_PORTS=2), []),
    ('p8_w4_beats4_conflicts', dict(SLICE_COUNT=4, BEATS=4, BANKS=4, BANK_READ_PORTS=1,
                                    COLLECTOR_SLOTS=2, WB_DEPTH=1), []),
    # 11-09 GPU fair point: 6 collector slots with BEATS 2 and BEATS 4 (BEATS 4 with 6 or 8 slots needs a
    # raised --replication-limit, see tools/lib/verilator_limits.py), P4 and P8, with the load channel.
    ('p8_w4_beats2_slots6', dict(SLICE_COUNT=4, BEATS=2, COLLECTOR_SLOTS=6, SPLIT_WRITES=1,
                                 BANK_WRITE_PORTS=2), []),
    ('p4_w8_beats4_slots6', dict(PARTITIONS=1, SLICE_COUNT=8, BEATS=4, COLLECTOR_SLOTS=6, SPLIT_WRITES=1,
                                 BANK_WRITE_PORTS=2), []),
    ('p8_w8_beats4_slots6', dict(SLICE_COUNT=8, BEATS=4, COLLECTOR_SLOTS=6, SPLIT_WRITES=1,
                                 BANK_WRITE_PORTS=2), []),
]
# FLEN 64 only: negative controls of the pair ordering checks (GpuCommonFpRf g_pair_checks and the pair
# command assertion): a read beside a write of its word, of the odd word of a pair read, and of the odd
# word of a pair write; a pair command with lanes in both beats of a beat pair (BEATS 2 and 4).
_PAIR_ORDER = [('read_beside_write', 'GPU pair RF: read of word'),
               ('pair_read_beside_write', 'GPU pair RF: read of word'),
               ('pair_write_beside_read', 'GPU pair RF: read of word')]
_PAIR_BEATS = [('bad_pair_beats', 'GPU pair RF: a pair command with lanes in two beats')]
FLEN64_NEGATIVES = {
    'p8_w3_capacity': _PAIR_ORDER,
    'p4_w4_beats2_split': _PAIR_ORDER + _PAIR_BEATS,
    'p4_w8_beats4_split': _PAIR_ORDER + _PAIR_BEATS,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(command, log, timeout=600, expected_error=None):
    start = time.monotonic()
    with log.open('w') as stream:
        stream.write(json.dumps([str(x) for x in command]) + '\n')
        stream.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    output = log.read_text()
    if expected_error is None:
        if result.returncode:
            raise RuntimeError(f'{log}\n{output[-2500:]}')
    elif result.returncode == 0 or expected_error not in output:
        raise RuntimeError(f'Negative control did not fail as intended: {log}\n{output[-2500:]}')
    return dict(returncode=result.returncode, elapsed_seconds=round(time.monotonic()-start, 3), log=str(log))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--flen', type=int, choices=[32,64], default=32)
    parser.add_argument('--verilator', default=experiment_config.tool('verilator', experiment_config.PATH))
    parser.add_argument('--keep-build', action='store_true')
    args = parser.parse_args()
    if not args.verilator or args.jobs < 1:
        parser.error('Verilator and positive --jobs required')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
                    sources={f:sha(ROOT/f) for f in SOURCES}, cases=[],
                    scope='Standalone GPU common FP RF adapter only; no core ISA execution',
                    commercial_eda_used=False, synthesis_used=False,
                    verilator_version=subprocess.check_output([args.verilator, '--version'], text=True).strip())

    def save():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

    def run_case(case):
        name, original_params, negatives = case
        params = dict(original_params, FLEN=args.flen)
        if args.flen == 64:
            negatives = negatives + FLEN64_NEGATIVES.get(name, [])
        case_dir = out/name
        case_dir.mkdir()
        obj = case_dir/'obj'
        command = [args.verilator, '--binary', '--timing', '--assert', '--unroll-count', '1024',
                   '--top-module', TOP, '-f', 'rtl-common/rf/filelist.f',
                   'rtl-common/rf/CommonRfPairedWriteback.sv',
                   'GPU-RTL/backend/GpuCommonFpRf.sv', 'tests/rtl/gpu_common_fp_rf_tb.sv',
                   '--Mdir', str(obj), '-j', '2']
        command += [f'-G{k}={v}' for k,v in params.items()]
        command += gpu_collector_replication_args(params.get('COLLECTOR_SLOTS', TB_COLLECTOR_SLOTS),
                                                  params.get('BEATS', TB_BEATS))
        try:
            build = execute(command, case_dir/'build.log')
            run = execute([str(obj/f'V{TOP}')], case_dir/'run.log', timeout=60)
            if 'PASS GPU common FP RF' not in (case_dir/'run.log').read_text():
                raise RuntimeError(f'Missing PASS marker: {name}')
            negative_results = [execute([str(obj/f'V{TOP}'), '+'+flag], case_dir/f'{flag}.log',
                                        timeout=60, expected_error=reason) for flag,reason in negatives]
            return dict(name=name, status='PASS', parameters=params, build=build, run=run,
                        negative_controls=negative_results)
        finally:
            # Only remove generated compiler artifacts in this newly-created case.
            if not args.keep_build and obj.is_dir() and not obj.is_symlink():
                shutil.rmtree(obj)

    save()
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(run_case,c):c[0] for c in CASES}
            for future in as_completed(pending):
                try:
                    row = future.result()
                except Exception as error:
                    row = dict(name=pending[future], status='FAIL', error=str(error))
                manifest['cases'].append(row)
                save()
                print(row['name'], row['status'], flush=True)
        if any(row['status'] != 'PASS' for row in manifest['cases']):
            raise RuntimeError('One or more GPU common RF unit cases failed')
        if any(sha(ROOT/f)!=digest for f,digest in manifest['sources'].items()):
            raise RuntimeError('Sources changed during regression; rerun stable snapshot')
        manifest['status'] = 'PASS'
        manifest['logs_sha256'] = {str(f.relative_to(out)):sha(f) for f in out.rglob('*.log')}
    except Exception as error:
        manifest.update(status='FAIL', error=str(error))
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
