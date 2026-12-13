#!/usr/bin/env python3
"""GPU collective sum and max (Gpu_collectiveUnit) against an exact oracle; open source only.

tests/rtl/gpu_collective_tb.sv runs every configuration of CONFIGS (the unit's LANES, TREE_LANES = P and
SLICES = N/4 of the GPU core): the thesis points P4 N16/N32 and P8 N16/N32/N64, N64 at P4, and P4 N4, P8 N8,
P16 N64/N128. Each case is one generation with a random arrival order; the testbench reports four error
classes, all of which must be zero:
* value: the result bits against an exact oracle (sums whose every partial is exactly representable:
  zero signs, small integers, the subnormal range, 2^100; random participations with halted lanes and
  halted slices, also halting while the generation collects) and maximumNumber on raw bits;
* flags: the exception flags of the whole reduction, which the core accrues into the fflags of every
  recipient lane (sum: NV for a signaling NaN and for inf - inf, OF|NX, NX; max: NV for a signaling NaN);
  the collectives round to nearest-even by encoding;
* latency: a sum responds within 2 + (launches - 1) + TL + merges * (TL + 1) cycles of its completing edge
  (TL = COMMON_FMA_STAGES * log2(TREE_LANES); one launch per cycle of TREE_LANES/LANES adjacent slices,
  then the written partials merged TREE_LANES at a time until one value remains);
* protocol: one response per participating slice with its rd and lane mask; no completion while a live
  lane has not arrived.
Negative controls: +CORRUPT (a corrupted expected result must be reported) and the mutants of MUTANTS,
copies of the unit with one deliberate defect each, which must fail on MUTANT_CONFIG.
Core stage (--core-configs): an assembled program on Gpu_partitionedCore (the program testbench of the SSR
checks, tests/rtl/gpu_ssr_tb.sv; every thread takes part) runs the sum with a signaling NaN in one lane, an
overflowing sum, an inexact sum, the max with a signaling NaN and an all -0.0 sum, each followed by a read and
a clear of fflags: every lane must hold the broadcast result and the flags of the whole reduction, which the
core accrues into the fflags of every participating lane. Its negative control: a corrupted expected word.
--source-root builds the RTL of another tree (the testbenches and the mutants stay this tree's).
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from tools.checks.gpu import run_gpu_ssr_checks as program_tb
from tools.checks.gpu.run_gpu_zmmul_checks import OUT, STRIDE, run_case
from tools.lib import experiment_config
from tools.lib.repo import ROOT, execute, sha

UNIT = "GPU-RTL/exe/fp/GpuCollectiveUnit.sv"
RTL = ["rtl-common/fp/CommonFpConfig.sv", "rtl-common/fp/CommonFpTypes.sv", "rtl-common/fp/CommonFpGroupMax.sv",
       "rtl-common/fp/CommonFpFma.sv", "rtl-common/fp/CommonFpTreeReducePipe.sv", "RVV-RTL/common/RvvTypes.sv",
       UNIT]
TB = "tests/rtl/gpu_collective_tb.sv"
# name -> (LANES, TREE_LANES, SLICES): P = TREE_LANES, N = LANES * SLICES.
CONFIGS = {
    "p4_n4": (4, 4, 1), "p4_n16": (4, 4, 4), "p4_n32": (4, 4, 8), "p4_n64": (4, 4, 16),
    "p8_n8": (4, 8, 2), "p8_n16": (4, 8, 4), "p8_n32": (4, 8, 8), "p8_n64": (4, 8, 16),
    "p16_n64": (4, 16, 16), "p16_n128": (4, 16, 32),
}
# Mutants of the unit: (text, replacement), each applying exactly once. P8 N64 merges eight partials of
# two slices each, so every defect is visible there.
MUTANT_CONFIG = "p8_n64"
MUTANTS = {
    # The earlier defect: the merge takes every slot, also the unwritten +0.0 ones.
    "merge_every_slot": ("merge_count_q <= partial_count_q + 1'b1;", "merge_count_q <= (SLICE_W+1)'(SLICES);"),
    # Partials written at the slice index instead of in launch order.
    "partial_at_slice_index": ("partial_sum_q[int'(partial_count_q)] <= tree_result;",
                               "partial_sum_q[tree_tag_warp_q[TREE_LATENCY - 1]] <= tree_result;"),
    # The tree adders raise no flags.
    "tree_flags_off": (".ENABLE_FFLAGS(Common_fp_config::COMMON_FP_SEMANTICS != 1)", ".ENABLE_FFLAGS(1'b0)"),
    # The final merge forgets the flags of the slice-level passes.
    "merge_drops_slice_flags": (
        "                    reduction_fflags_q <= local_fflags_q | tree_fflags;\n"
        "                    state_q <= COLL_RESPOND;\n"
        "                end else begin\n"
        "                    partial_sum_q[int'(merge_base_q) / TREE_LANES] <= tree_result;",
        "                    reduction_fflags_q <= tree_fflags;\n"
        "                    state_q <= COLL_RESPOND;\n"
        "                end else begin\n"
        "                    partial_sum_q[int'(merge_base_q) / TREE_LANES] <= tree_result;"),
    # One merge level too many (bitwise the same results: only the latency bound sees it).
    "extra_merge_level": ("if (int'(merge_count_q) <= TREE_LANES) begin",
                          "if (int'(merge_count_q) <= TREE_LANES / 2) begin"),
}
# Core stage: (offset of the result word, its flags word follows) per reduction; f4 the operand, f5 the result.
SUM, MAX = ".insn r 0x53, 0, 0x7b, f5, f4, f0", ".insn r 0x53, 0, 0x7c, f5, f4, f0"
SNAN_LANE, MAX_SNAN_LANE = 5, 3


def core_program(threads):
    """Program lines and expected output words of the core stage (x6 = thread id, x2 = output area)."""
    def reduce(op, offset):
        return [f"    {op}", f"    fsw f5, {offset}(x2)", "    csrr x12, fflags", f"    sw x12, {offset + 4}(x2)",
                "    csrwi fflags, 0"]
    lines = ["    li x10, 0x3f800000", f"    li x11, {SNAN_LANE}", "    bne x6, x11, 1f", "    li x10, 0x7fa00001",
             "1:  fmv.w.x f4, x10", *reduce(SUM, 0),
             "    li x10, 0x7f7fffff", "    fmv.w.x f4, x10", *reduce(SUM, 8),
             "    li x10, 0x2b800000", "    bnez x6, 2f", "    li x10, 0x3f800000", "2:  fmv.w.x f4, x10",
             *reduce(SUM, 16),
             "    addi x13, x6, 1", "    fcvt.s.w f4, x13", f"    li x11, {MAX_SNAN_LANE}", "    bne x6, x11, 3f",
             "    li x10, 0x7fa00001", "    fmv.w.x f4, x10", "3:", *reduce(MAX, 24),
             "    li x10, 0x80000000", "    fmv.w.x f4, x10", *reduce(SUM, 32)]
    float_of = lambda n: (127 + n.bit_length() - 1) << 23 | ((n << (24 - n.bit_length())) & 0x7fffff)
    words = [0x7fc00000, 0x10, 0x7f800000, 0x05, 0x3f800000, 0x01, float_of(threads), 0x10, 0x80000000, 0x00]
    memory = {OUT + STRIDE * t + 4 * i: w for t in range(threads) for i, w in enumerate(words)}
    return lines, memory


def core_stage(verilator, prefix, rtl, config, directory):
    threads = 4 * program_tb.CONFIGS[config]["PARTITIONS"] * program_tb.CONFIGS[config]["SLICES"]
    binary = program_tb.build(verilator, config, rtl, directory / "build")
    lines, memory = core_program(threads)
    row = run_case(binary, prefix, "flags", threads, directory / "flags", lines, memory, list(range(threads)))
    negative = run_case(binary, prefix, "negative", threads, directory / "negative", lines, memory,
                        list(range(threads)), corrupt=True)
    return dict(config=config, threads=threads, status=row["status"], errors=row["errors"],
                negative_detected=negative["status"] == "FAIL")


SUMMARY = re.compile(r"SUMMARY .* cases=(\d+) value_errors=(\d+) flag_errors=(\d+) latency_errors=(\d+) "
                     r"protocol_errors=(\d+)")


def run(verilator, rtl_root, unit, config, directory, plus=()):
    """Build and run one configuration; returns the summary counts and the failing case lines."""
    lanes, tree, slices = CONFIGS[config]
    directory.mkdir(parents=True)
    sources = [rtl_root / f for f in RTL if f != UNIT] + [unit, ROOT / TB]
    execute([verilator, "--binary", "--timing", "--assert", "-Wno-fatal", "--top-module", "Gpu_collective_tb",
             f"-GLANES={lanes}", f"-GTREE_LANES={tree}", f"-GSLICES={slices}", *sources,
             "--build", "-j", "2", "--Mdir", directory / "obj"], directory / "build.log", timeout=1800)
    log = directory / "run.log"
    try:
        execute([directory / "obj/VGpu_collective_tb", *plus], log, timeout=600)
    except Exception as exc:                         # a $fatal or a timeout is a failure of the case
        return dict(config=config, status="FAIL", error=repr(exc)[:500])
    text = log.read_text()
    match = SUMMARY.search(text)
    if not match:
        return dict(config=config, status="FAIL", error="no summary line")
    cases, value, flags, latency, protocol = map(int, match.groups())
    passed = "PASS gpu collective" in text and value + flags + latency + protocol == 0
    return dict(config=config, lanes=lanes, tree_lanes=tree, slices=slices, cases=cases, value_errors=value,
                flag_errors=flags, latency_errors=latency, protocol_errors=protocol,
                status="PASS" if passed else "FAIL",
                failures=[line for line in text.splitlines() if line.startswith("FAIL")][:20])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--mutants", nargs="*", choices=MUTANTS, default=list(MUTANTS),
                        help="mutants to run (each must fail); none: --mutants")
    parser.add_argument("--core-configs", nargs="*", choices=program_tb.CONFIGS, default=["p8_wb2", "p4_wb4"],
                        help="program-testbench configurations of the core stage; none: --core-configs")
    parser.add_argument("--source-root", type=Path, default=ROOT, help="RTL tree to build (default: this tree)")
    parser.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    parser.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rtl = args.source_root.resolve()
    manifest = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
                    source_root=str(rtl), sources={f: sha(rtl / f) for f in RTL},
                    testbench={TB: sha(ROOT / TB)}, results=[], negative_control=None, mutants=[], core=[])

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    try:
        for config in args.configs:
            row = run(args.verilator, rtl, rtl / UNIT, config, out / config)
            manifest["results"].append(row)
            save()
            print(f"[gpu-collective] {config}: {row['status']} " + " ".join(
                f"{k}={row[k]}" for k in ("cases", "value_errors", "flag_errors", "latency_errors", "protocol_errors")
                if k in row), flush=True)
        control = args.configs[0]
        negative = run(args.verilator, rtl, rtl / UNIT, control, out / "negative-corrupt", ["+CORRUPT"])
        manifest["negative_control"] = dict(config=control, detected=negative["status"] == "FAIL")
        save()
        print(f"[gpu-collective] negative control ({control}): "
              f"{'detected' if negative['status'] == 'FAIL' else 'NOT DETECTED'}", flush=True)
        text = (rtl / UNIT).read_text()
        for name in args.mutants:
            old, new = MUTANTS[name]
            if text.count(old) != 1:
                raise RuntimeError(f"mutant {name} does not apply to {UNIT}")
            directory = out / f"mutant-{name}"
            directory.mkdir()
            unit = directory / "GpuCollectiveUnit.sv"
            unit.write_text(text.replace(old, new))
            row = run(args.verilator, rtl, unit, MUTANT_CONFIG, directory / "run")
            row.update(mutant=name, detected=row["status"] == "FAIL")
            manifest["mutants"].append(row)
            save()
            print(f"[gpu-collective] mutant {name}: {'detected' if row['detected'] else 'NOT DETECTED'} " + " ".join(
                f"{k}={row[k]}" for k in ("value_errors", "flag_errors", "latency_errors", "protocol_errors")
                if k in row), flush=True)
        for config in args.core_configs:
            row = core_stage(args.verilator, args.riscv_prefix, rtl, config, out / f"core-{config}")
            manifest["core"].append(row)
            save()
            negative = "detected" if row["negative_detected"] else "NOT DETECTED"
            print(f"[gpu-collective] core {config}: {row['status']} negative={negative} " + "; ".join(row["errors"][:4]),
                  flush=True)
        failed = [r["config"] for r in manifest["results"] if r["status"] != "PASS"]
        failed += [f"core-{r['config']}" for r in manifest["core"] if r["status"] != "PASS" or not r["negative_detected"]]
        missed = [m["mutant"] for m in manifest["mutants"] if not m["detected"]]
        ok = not failed and manifest["negative_control"]["detected"] and not missed
        manifest.update(status="PASS" if ok else "FAIL", failed=failed, mutants_missed=missed)
    except Exception as exc:
        manifest.update(status="FAIL", error=repr(exc)[:2000])
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"[gpu-collective] {manifest['status']}")
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
