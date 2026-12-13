#!/usr/bin/env python3
"""Exception flags of fexp.approx.s on the GPU core (the EXP contract of rtl-common/fp/README.md); open source only.

An assembled program runs on Gpu_partitionedCore through the program testbench of the SSR checks
(tests/rtl/gpu_ssr_tb.sv: every thread runs it, the data memory is dumped after all lanes halted). Each EXP is
followed at once by a read of fflags (which waits for the EXP of its lane) and a clear:
* per lane: thread t takes the input of class t mod 4 (a signaling NaN, an overflowing, an underflowing and an
  ordinary input), so the lanes of one warp raise different flags in one instruction; every lane must hold its
  own result and flags;
* every class in turn (tools/lib/kernel_images.EXP_FLAG_INPUTS: also a subnormal result and the classes without
  flags), in every lane;
* accrual: a signaling NaN and an overflow without a clear in between, on top of DZ set before: DZ|NV|OF|NX.
Expected words come from the bit-exact model and the flag oracle (tools/lib/kernel_images.exp_approx_bits,
exp_approx_flags). Negative control: a corrupted expected word must be reported. --source-root builds the RTL of
another tree (the testbench and this program stay this tree's).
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

from tools.checks.gpu import run_gpu_ssr_checks as program_tb
from tools.checks.gpu.run_gpu_zmmul_checks import OUT, STRIDE, run_case
from tools.lib import experiment_config
from tools.lib.kernel_images import EXP_FLAG_INPUTS, exp_approx_bits, exp_approx_flags
from tools.lib.repo import ROOT, sha

FEXP = ".insn r 0x53, 0, 0x7a, f5, f4, f0"
LANE_CLASSES = ("ordinary", "snan", "overflow", "underflow")   # class of thread t: LANE_CLASSES[t % 4]
DZ = 0x08


def program(threads):
    """Program lines (x6 = thread id, x2 = output area) and the expected output words of every thread."""
    def exp(offset):
        return [f"    {FEXP}", "    csrr x13, fflags", f"    fsw f5, {offset}(x2)", f"    sw x13, {offset + 4}(x2)",
                "    csrwi fflags, 0"]
    lines = ["    csrwi fflags, 0", "    andi x11, x6, 3", f"    li x10, {EXP_FLAG_INPUTS[LANE_CLASSES[0]]:#x}"]
    for k, name in enumerate(LANE_CLASSES[1:], start=1):
        lines += [f"    li x12, {k}", f"    bne x11, x12, {k}f", f"    li x10, {EXP_FLAG_INPUTS[name]:#x}", f"{k}:"]
    lines += ["    fmv.w.x f4, x10", *exp(0)]
    for i, bits in enumerate(EXP_FLAG_INPUTS.values()):
        lines += [f"    li x10, {bits:#x}", "    fmv.w.x f4, x10", *exp(8 + 8 * i)]
    accrual = 8 + 8 * len(EXP_FLAG_INPUTS)
    lines += [f"    csrwi fflags, {DZ}", f"    li x10, {EXP_FLAG_INPUTS['snan']:#x}", "    fmv.w.x f4, x10",
              f"    {FEXP}", f"    li x10, {EXP_FLAG_INPUTS['overflow']:#x}", "    fmv.w.x f4, x10", *exp(accrual)]
    memory = {}
    for t in range(threads):
        base, own = OUT + STRIDE * t, EXP_FLAG_INPUTS[LANE_CLASSES[t % 4]]
        memory.update({base: exp_approx_bits(own), base + 4: exp_approx_flags(own)})
        for i, bits in enumerate(EXP_FLAG_INPUTS.values()):
            memory.update({base + 8 + 8 * i: exp_approx_bits(bits), base + 12 + 8 * i: exp_approx_flags(bits)})
        memory.update({base + accrual: exp_approx_bits(EXP_FLAG_INPUTS["overflow"]),
                       base + accrual + 4: DZ | exp_approx_flags(EXP_FLAG_INPUTS["snan"]) |
                       exp_approx_flags(EXP_FLAG_INPUTS["overflow"])})
    return lines, memory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", choices=program_tb.CONFIGS, default=["p8_wb2", "p4_wb4"],
                        help="program-testbench configurations")
    parser.add_argument("--source-root", type=Path, default=ROOT, help="RTL tree to build (default: this tree)")
    parser.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    parser.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rtl = args.source_root.resolve()
    manifest = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
                    source_root=str(rtl), sources={f: sha(rtl / f) for f in ("GPU-RTL/exe/fp/GpuFpBackend.sv",
                                                                            "RVV-RTL/exe/fp/RvvFpExpApprox.sv",
                                                                            "rtl-common/fp/CommonFpExpApprox.sv")},
                    testbench={str(program_tb.TB.relative_to(ROOT)): sha(program_tb.TB)}, inputs={
                        name: f"{bits:#010x}" for name, bits in EXP_FLAG_INPUTS.items()}, configs=[])

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    try:
        for config in args.configs:
            threads = 4 * program_tb.CONFIGS[config]["PARTITIONS"] * program_tb.CONFIGS[config]["SLICES"]
            binary = program_tb.build(args.verilator, config, rtl, out / config / "build")
            lines, memory = program(threads)
            row = run_case(binary, args.riscv_prefix, "flags", threads, out / config / "flags", lines, memory,
                           list(range(threads)))
            negative = run_case(binary, args.riscv_prefix, "negative", threads, out / config / "negative", lines,
                                memory, list(range(threads)), corrupt=True)
            row.update(config=config, negative_detected=negative["status"] == "FAIL")
            manifest["configs"].append(row)
            save()
            print(f"[gpu-exp-flags] {config}: {row['status']} threads={threads} negative="
                  f"{'detected' if row['negative_detected'] else 'NOT DETECTED'} " + "; ".join(row["errors"][:4]),
                  flush=True)
        failed = [r["config"] for r in manifest["configs"] if r["status"] != "PASS" or not r["negative_detected"]]
        manifest.update(status="PASS" if not failed else "FAIL", failed=failed)
    except Exception as exc:
        manifest.update(status="FAIL", error=repr(exc)[:2000])
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"[gpu-exp-flags] {manifest['status']}")
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
