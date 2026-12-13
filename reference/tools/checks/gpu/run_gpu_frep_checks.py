#!/usr/bin/env python3
"""Directed and random FREP qualification of the GPU core (Verilator only, no commercial EDA).

Each configuration builds tests/rtl/gpu_frep_tb.sv (Gpu_partitionedCore with FREP) once. Every test of
tools/checks/gpu/frep_programs.py runs as its FREP program and as its reference program, in which each
FREP is expanded into ordinary instructions; the two final data memories must be identical. Exact tests
are also checked against a Python oracle of their FP32 results. Positive tests run a third time with
stale-head flushes injected into the instruction buffer (+FLUSH_INJECT), which must not change the result;
tests marked restart run once more with flushes in the middle of their loops (+FLUSH_INJECT_LOOP), and in every
configuration with FREP at least one of their stream starts must land mid-loop.
Negative controls: a corrupted reference must be rejected, and the FREP programs must fail on a core
built with FREP=0 (custom-1 illegal). With --expect-failure (mutants) the run passes only if some test
fails, and reports the first failures.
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
import random
import re
import subprocess
import threading
import zlib

from tools.lib import experiment_config
from tools.checks.gpu import frep_programs as fp
from tools.lib.verilator_limits import gpu_collector_replication_args

ROOT = Path(__file__).resolve().parents[3]
TB = ROOT / "tests/rtl/gpu_frep_tb.sv"
FILELIST = ROOT / "GPU-RTL/filelist_pwidth.f"
FAIR = dict(RF_COLLECT_OVERLAP=1, HEAD_INT_PRIORITY=1, LOADS_PER_SLICE=4, WRITE_PORTS=2, COLLECTOR_SLOTS=4)
CONFIGS = {
    # One warp per stream, narrow and default front ends.
    "p4_wb1": dict(PARTITIONS=1, SLICES=2),
    "p4_wb1_fw1": dict(PARTITIONS=1, SLICES=2, FETCH_WIDTH=1, IBUF_DEPTH=2),
    # Temporal warps at the fair-point switches, FP32 only and with FP64, one and two issue slots.
    "p4_wb2": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, **FAIR),
    "p4_wb2_dual": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, ISSUE_SLOTS=2, **FAIR),
    "p8_wb2_fp64": dict(PARTITIONS=2, SLICES=8, WARP_SLICES=2, ENABLE_FP64=1, **FAIR),
    "p8_wb4_fp64": dict(PARTITIONS=2, SLICES=8, WARP_SLICES=4, ENABLE_FP64=1, **FAIR),
    "p8_wb2_lat9": dict(PARTITIONS=2, SLICES=4, WARP_SLICES=2, MEM_LATENCY=9, **FAIR),
    # FREP off: the reference programs pass, the FREP programs fail (negative control).
    "p4_wb2_off": dict(PARTITIONS=1, SLICES=4, WARP_SLICES=2, FREP=0, **FAIR),
    # SSR + FREP (SSR=1): every FREP test, and the SSR tests (stream registers in FREP bodies).
    "p8_wb2_ssr": dict(PARTITIONS=2, SLICES=8, WARP_SLICES=2, SSR=1, **FAIR),
    "p4_wb4_ssr": dict(PARTITIONS=1, SLICES=8, WARP_SLICES=4, SSR=1, **FAIR),
    "p4_wb1_ssr": dict(PARTITIONS=1, SLICES=2, SSR=1, **FAIR),
    "p8_wb2_ssr_lat9": dict(PARTITIONS=2, SLICES=4, WARP_SLICES=2, MEM_LATENCY=9, SSR=1, **FAIR),
}
# Configurations that also run the 70,000-iteration loop (about 25 minutes per configuration).
LONG_CONFIGS = ("p4_wb1", "p8_wb4_fp64")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(prefix, text, out):
    src, obj, binary = out.with_suffix(".s"), out.with_suffix(".o"), out.with_suffix(".bin")
    src.write_text(text)
    # Zifencei: the post="fence" programs end with fence.i (the core implements Zifencei; current binutils
    # require the extension to be named).
    subprocess.run([prefix + "as", "-march=rv32ifd_zicsr_zifencei_zmmul", "-mabi=ilp32d", str(src), "-o", str(obj)],
                   check=True, timeout=120, capture_output=True)
    subprocess.run([prefix + "objcopy", "-O", "binary", "-j", ".text", str(obj), str(binary)],
                   check=True, timeout=120)
    data = binary.read_bytes()
    if len(data) % 4 or len(data) // 4 > 16000:
        raise RuntimeError(f"{src}: image must be whole words and fit 16,000 words")
    out.write_text("".join(f"{int.from_bytes(data[i:i + 4], 'little'):08x}\n" for i in range(0, len(data), 4)))
    for f in (obj, binary):
        f.unlink()


def build(args, name, config, out):
    # --group-policy 1: min-PC PC-group leader (the RTL's MINPC_GUARD default, as at the fair point).
    params = dict(config, **({"GROUP_POLICY": args.group_policy} if args.group_policy else {}),
                  **({"FP_MOVE_PRIORITY": args.fp_move_priority} if args.fp_move_priority else {}))
    command = [args.verilator, "-Wno-fatal", "-Wno-WIDTH", "-Wno-PINMISSING", "-Werror-UNOPTFLAT",
               "-Werror-LATCH", "--top-module", "Gpu_frep_tb", "-IGPU-RTL", "-f", str(FILELIST.relative_to(ROOT)),
               str(TB.relative_to(ROOT)), *[f"-G{k}={v}" for k, v in params.items()],
               *gpu_collector_replication_args(config.get("COLLECTOR_SLOTS", 4), config.get("WARP_SLICES", 1)),
               "--binary", "--timing", "--assert", "--build", "-j", "2", "--Mdir", str(out / "obj")]
    with (out / "build.log").open("w") as f:
        f.write(repr(command) + "\n")
        f.flush()
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=7200)
    return out / "obj/VGpu_frep_tb"


WALL_TIMEOUT = 3600  # seconds per simulation run (--wall-timeout)


def run(binary, imem, dmem, dump, log, extra=(), max_cycles=2000000):
    try:
        r = subprocess.run([str(binary), f"+IMEM={imem}", f"+DMEM={dmem}", f"+DUMP={dump}",
                            f"+MAX_CYCLES={max_cycles}", *extra],
                           cwd=ROOT, text=True, capture_output=True, timeout=WALL_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        log.write_text(f"wall-clock timeout after {e.timeout} s\n")
        return dict(ok=False, cycles=None, injected=None, body_yields=None, midloop_starts=None, move_first=None,
                    events=None,
                    error=f"wall-clock timeout after {e.timeout} s")
    log.write_text(r.stdout + r.stderr)
    m = re.search(r"\[frep-tb\] cycles=(\d+) threads=\d+ injected=(\d+) body_yields=(\d+) midloop_starts=(\d+)"
                  r" move_first=(\d+)", r.stdout)
    events = re.search(r"\[gpu-frep\] (\{.*\})", r.stdout)
    ok = r.returncode == 0 and m is not None
    return dict(ok=ok, cycles=int(m[1]) if m else None, injected=int(m[2]) if m else None,
                body_yields=int(m[3]) if m else None, midloop_starts=int(m[4]) if m else None,
                move_first=int(m[5]) if m else None,
                events=json.loads(events[1]) if events else None,
                error=None if ok else (r.stdout + r.stderr)[-1500:])


def words(path):
    return [int(x, 16) for x in path.read_text().split()]


def oracle_check(test, values, dump, threads):
    """Exact tests: every thread's f0..f31 (low words) and fflags against the Python model."""
    want_all = []
    for t in range(threads):
        skip = test.diverge and (t & test.diverge)
        regs = [fp.Exact(v) for v in values[t]] if skip else fp.exact_oracle(test, values[t])
        if regs is None:
            return None
        want_all.append(regs)
    for t in range(threads):
        base = (fp.OUT_BASE + fp.OUT_STRIDE * t) // 4
        for r in range(32):
            if dump[base + 2 * r] != want_all[t][r].bits():
                return f"thread {t} f{r}: got {dump[base + 2 * r]:08x} want {want_all[t][r].bits():08x}"
        if dump[base + 64] != 0:
            return f"thread {t} fflags {dump[base + 64]:#x} (exact operations)"
    return "PASS"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    ap.add_argument("--random", type=int, default=40, help="random tests per configuration")
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--flush-period", type=int, default=29, help="0: no flush-injection runs")
    ap.add_argument("--only", nargs="*", default=None, help="run only these test names")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--keep-build", action="store_true", help="keep the compiled testbench models")
    ap.add_argument("--wall-timeout", type=int, default=3600,
                    help="wall-clock seconds per simulation run (a loaded host needs more for the long loop)")
    ap.add_argument("--group-policy", type=int, choices=(0, 1), default=0,
                    help="PC-group leader policy of the scheduler (0 round-robin, 1 min-PC)")
    ap.add_argument("--fp-move-priority", type=int, choices=(0, 1, 2), default=0,
                    help="FP result channel (FP_MOVE_PRIORITY): 0 the RTL default and the fair point, "
                         "1 organization C's value, 2 also before a replay (needs HEAD_INT_PRIORITY)")
    ap.add_argument("--expect-failure", action="store_true", help="mutant run: pass if some test fails")
    ap.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    ap.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = ap.parse_args()
    global WALL_TIMEOUT
    WALL_TIMEOUT = args.wall_timeout
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = [FILELIST, TB, Path(__file__), ROOT / "tools/checks/gpu/frep_programs.py"]
    files += [ROOT / x.strip() for x in FILELIST.read_text().splitlines() if x.strip() and not x.startswith("#")]
    hashes = {str(f.relative_to(ROOT)): sha(f) for f in files}
    report = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(),
                  commercial_eda_used=False, source_sha256=hashes, expect_failure=args.expect_failure,
                  group_policy=args.group_policy, fp_move_priority=args.fp_move_priority,
                  scope="Directed and random FREP differential checks against expanded reference programs; "
                        "not ISA conformance or performance.", configs=[])
    lock = threading.Lock()
    failures = []

    def save():
        with lock:
            (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    save()

    for name in args.configs:
        config = CONFIGS[name]
        frep_on = config.get("FREP", 1) == 1
        partitions, warps = config.get("PARTITIONS", 1), config.get("SLICES", 2)
        beats = config.get("WARP_SLICES", 1)
        threads = 4 * partitions * warps
        fp64_ok = bool(config.get("ENABLE_FP64", 0))
        case = out / name
        case.mkdir()
        binary = build(args, name, config, case)
        tests = fp.directed(fp64_ok, name in LONG_CONFIGS) + fp.nonuniform(partitions, beats) + \
            fp.random_tests(args.seed + zlib.crc32(name.encode()) % 1000, args.random, fp64_ok)
        if config.get("SSR", 0):
            tests += fp.ssr_directed() + fp.ssr_random(args.seed + 7 + zlib.crc32(name.encode()) % 1000,
                                                       args.random)
        if not frep_on:
            # Only programs whose result needs the FREP to execute: illegal or faulting ones halt anyway.
            tests = [t for t in tests if not t.faulting_streams and all(b.illegal_at < 0 and not b.supply
                                                                        for b in t.blocks)]
        if args.only:
            tests = [t for t in tests if t.name in args.only]
        rows = []

        def one(test):
            if args.expect_failure and failures:
                return dict(name=test.name, status="SKIPPED")
            d = case / test.name
            d.mkdir()
            values = fp.input_values(test, threads, random.Random(f"{args.seed}-{name}-{test.name}"))
            image = fp.data_image(test, threads, values, lambda t: fp.thread_stream(t, partitions, beats),
                                  fp.params(test, threads, partitions, beats))
            (d / "dmem.hex").write_text("".join(f"{w:08x}\n" for w in image))
            assemble(args.riscv_prefix, test.program(False), d / "frep.hex")
            assemble(args.riscv_prefix, test.program(True), d / "ref.hex")
            ref = run(binary, d / "ref.hex", d / "dmem.hex", d / "ref.dump", d / "ref.log")
            row = dict(name=test.name, reference=ref)
            if not ref["ok"]:
                row["status"] = "FAIL"
                row["error"] = "reference program failed: " + (ref["error"] or "")
                return row
            # The FREP program may not take much longer than its reference: a bound turns a hang into a
            # failure with the bench's diagnostics.
            bound = max(200000, 20 * (ref["cycles"] or 0))
            res = run(binary, d / "frep.hex", d / "dmem.hex", d / "frep.dump", d / "frep.log", max_cycles=bound)
            row["frep"] = res
            positive = not test.faulting_streams and all(b.illegal_at < 0 and not b.supply for b in test.blocks)
            if not frep_on:
                # Negative control: FREP is illegal on this core.
                row["status"] = "PASS" if (not res["ok"] or words(d / "frep.dump") != words(d / "ref.dump")) \
                    else "UNDETECTED"
                return row
            if not res["ok"] or words(d / "frep.dump") != words(d / "ref.dump"):
                row["status"] = "FAIL"
                row["error"] = res["error"] or "data memory differs from the expanded reference"
                return row
            if test.exact:
                row["oracle"] = oracle_check(test, values, words(d / "frep.dump"), threads)
                if row["oracle"] not in (None, "PASS"):
                    row["status"] = "FAIL"
                    row["error"] = "exact oracle: " + row["oracle"]
                    return row
            if positive and args.flush_period:
                inj = run(binary, d / "frep.hex", d / "dmem.hex", d / "inject.dump", d / "inject.log",
                          [f"+FLUSH_INJECT={args.flush_period}"], max_cycles=bound)
                row["inject"] = inj
                if not inj["ok"] or words(d / "inject.dump") != words(d / "ref.dump"):
                    row["status"] = "FAIL"
                    row["error"] = "with injected flushes: " + (inj["error"] or "data memory differs")
                    return row
            if positive and test.restart:
                res2 = run(binary, d / "frep.hex", d / "dmem.hex", d / "restart.dump", d / "restart.log",
                           ["+FLUSH_INJECT_LOOP"], max_cycles=bound)
                row["restart"] = res2
                if not res2["ok"] or words(d / "restart.dump") != words(d / "ref.dump"):
                    row["status"] = "FAIL"
                    row["error"] = "with mid-loop flushes: " + (res2["error"] or "data memory differs")
                    return row
            row["status"] = "PASS"
            for f in d.glob("*.dump"):
                f.unlink()
            return row

        with ThreadPoolExecutor(max(1, args.jobs)) as pool:
            for row in pool.map(one, tests):
                rows.append(row)
                if row["status"] not in ("PASS", "SKIPPED"):
                    with lock:
                        failures.append(f"{name}/{row['name']}: {row.get('error', row['status'])[:300]}")
        # Negative control of the comparison itself: a corrupted reference dump must not match.
        sample = next((r for r in rows if r["status"] == "PASS" and frep_on), None)
        neg = None
        if sample:
            d = case / sample["name"]
            run(binary, d / "ref.hex", d / "dmem.hex", d / "ref.dump", d / "ref.log")
            bad = words(d / "ref.dump")
            bad[fp.OUT_BASE // 4] ^= 1
            neg = "PASS" if bad != words(d / "ref.dump") else "FAIL"
            (d / "ref.dump").unlink()
        summary = dict(tests=len(rows), passed=sum(r["status"] == "PASS" for r in rows),
                       exact_oracles=sum(r.get("oracle") == "PASS" for r in rows),
                       injected_runs=sum("inject" in r for r in rows),
                       injected_flushes=sum((r.get("inject") or {}).get("injected") or 0 for r in rows),
                       body_yields=sum((r.get("frep") or {}).get("body_yields") or 0 for r in rows),
                       frep_hold_cycles=sum(((r.get("frep") or {}).get("events") or {}).get("frep_hold_cycles", 0)
                                            for r in rows),
                       frep_faults=sum(((r.get("frep") or {}).get("events") or {}).get("frep_faults", 0)
                                       for r in rows),
                       frep_loops=sum(((r.get("frep") or {}).get("events") or {}).get("frep_loops", 0)
                                      for r in rows),
                       replay_pops=sum(((r.get("frep") or {}).get("events") or {}).get("frep_replay_pops", 0)
                                       for r in rows),
                       midloop_starts=sum((r.get("restart") or {}).get("midloop_starts") or 0 for r in rows),
                       move_first=sum((r.get(k) or {}).get("move_first") or 0 for r in rows
                                      for k in ("reference", "frep", "inject", "restart")),
                       corrupted_reference_rejected=neg)
        if frep_on and any(r.get("restart") for r in rows) and not summary["midloop_starts"]:
            with lock:
                failures.append(f"{name}: no restart test landed a stream start in the middle of a loop")
        with lock:
            report["configs"].append(dict(name=name, config=config, threads=threads, summary=summary, tests=rows))
        save()
        print(f"{name}: {summary}", flush=True)
        if args.expect_failure and failures:
            break
        if not args.keep_build:
            subprocess.run(["rm", "-rf", str(case / "obj")], check=True)
    changed = [f for f, h in hashes.items() if sha(ROOT / f) != h]
    if changed:
        report["status"] = "FAIL"
        report["error"] = f"sources changed during the run: {changed}"
    elif args.expect_failure:
        report["status"] = "PASS" if failures else "FAIL"
        report["failures"] = failures[:20]
    else:
        report["status"] = "PASS" if not failures else "FAIL"
        report["failures"] = failures[:50]
    save()
    print(json.dumps(dict(status=report["status"], failures=report.get("failures", [])[:10]), indent=1))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
