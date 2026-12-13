#!/usr/bin/env python3
"""Reserved rounding modes on the GPU core: an illegal instruction for the lanes that execute one.

Assembled programs run on Gpu_partitionedCore through the program testbench of the SSR checks
(tests/rtl/gpu_ssr_tb.sv: every thread runs the same program, the data memory is dumped after all lanes
halted). Every thread stores a marker in front of one replaced FP word, then x9 by a store that does not
depend on the word (a lane that halts at the word must not execute it, so the word cannot leave younger
instructions running, as a pipelined FP32 instruction would), and the word's result behind it:
* dynamic-<instruction>-frm<5|6|7>: the odd threads set frm to the reserved value, the even threads to RNE,
  then every thread executes the instruction with rm = DYN. The odd lanes must halt there (marker present,
  no result, no done marker) while the even lanes of the same warps finish with the correct result: the
  fault is per lane. FP32 arithmetic (FMA family, divide, square root), FP32 conversions to an x and to an
  f register, and in the FP64 build FP64 add, divide, conversion to an integer and FCVT.D.S;
* static-<instruction>-rm<5|6>: the odd threads branch into the word with a reserved static rm (illegal at
  decode) and halt there; the even threads skip it and finish;
* control-<instruction>: the dynamic program with frm = 4 (RMM) in the odd threads: every lane finishes with
  the same exact result;
* negative-oracle: a corrupted expected result must be reported.
--source-root runs the programs on another tree's RTL (the testbench stays this tree's). Cycles are
diagnostics, not benchmark results.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

from tools.checks.gpu import run_gpu_ssr_checks as tb
from tools.checks.gpu.run_gpu_zmmul_checks import DONE, DONE_OFFSET, OUT, STRIDE, run_case
from tools.lib import experiment_config

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ("p8_wb2", "p8_wb1_fp32")
BEFORE, BEHIND, INDEPENDENT = 0x1f0, 0x1e8, 0x1e0   # BEHIND is 8-byte aligned for FSD
DYN = 7


def op_fp(funct7, rs2, rs1, rm, rd):
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (rm << 12) | (rd << 7) | 0x53


def op_fma(fmt, rs3, rs2, rs1, rm, rd):
    return (rs3 << 27) | (fmt << 25) | (rs2 << 20) | (rs1 << 15) | (rm << 12) | (rd << 7) | 0x43


def fsd(rs2, imm, rs1=2):
    return ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((imm & 0x1f) << 7) | 0x27


# f1 = 1.5, f2 = 2.25, f3 = 3.0 (singles); f4/f5 = 1.5, f6/f7 = 2.25, f10/f11 = 3.0 (doubles); x9 = 7.
# name -> (encoder of the word for rm, result kind, expected result words, needs FP64). Every result is exact.
INSTRUCTIONS = {
    "fadd.s": (lambda rm: op_fp(0x00, 2, 1, rm, 12), "f", [0x40700000], False),
    "fmadd.s": (lambda rm: op_fma(0, 1, 2, 1, rm, 12), "f", [0x409c0000], False),
    "fdiv.s": (lambda rm: op_fp(0x0c, 1, 3, rm, 12), "f", [0x40000000], False),
    "fsqrt.s": (lambda rm: op_fp(0x2c, 0, 2, rm, 12), "f", [0x3fc00000], False),
    "fcvt.w.s": (lambda rm: op_fp(0x60, 0, 2, rm, 13), "x", [2], False),
    "fcvt.s.w": (lambda rm: op_fp(0x68, 0, 9, rm, 12), "f", [0x40e00000], False),
    "fadd.d": (lambda rm: op_fp(0x01, 6, 4, rm, 12), "d", [0x00000000, 0x400e0000], True),
    "fdiv.d": (lambda rm: op_fp(0x0d, 4, 10, rm, 12), "d", [0x00000000, 0x40000000], True),
    "fcvt.w.d": (lambda rm: op_fp(0x61, 0, 6, rm, 13), "x", [2], True),
    "fcvt.d.s": (lambda rm: op_fp(0x21, 0, 1, rm, 12), "d", [0x00000000, 0x3ff80000], True),
}
STATIC = (("fadd.s", 5), ("fcvt.w.s", 6), ("fadd.d", 5), ("fcvt.d.s", 6))
SETUP = ["    li x10, 0x3fc00000", "    fmv.w.x f1, x10", "    li x10, 0x40100000", "    fmv.w.x f2, x10",
         "    li x10, 0x40400000", "    fmv.w.x f3, x10", "    li x9, 7"]
SETUP_D = [f"    .word {op_fp(0x21, 0, 1, 0, 4):#010x}", f"    .word {op_fp(0x21, 0, 2, 0, 6):#010x}",
           f"    .word {op_fp(0x21, 0, 3, 0, 10):#010x}"]


def store(kind):
    if kind == "f":
        return [f"    fsw f12, {BEHIND}(x2)"]
    if kind == "x":
        return [f"    sw x13, {BEHIND}(x2)"]
    return [f"    .word {fsd(12, BEHIND):#010x}"]


def program(name, threads, fp64, mode, value):
    """mode dynamic (value: the odd threads' frm) or static (value: the word's rm). Returns lines, memory, finished."""
    encode, kind, result, _ = INSTRUCTIONS[name]
    lines = list(SETUP) + (SETUP_D if fp64 else []) + ["    andi x25, x6, 1"]
    memory, finished = {}, []
    if mode == "dynamic":
        lines += ["    beqz x25, 1f", f"    li x28, {value}", "    csrw frm, x28", "    j 2f", "1:  csrwi frm, 0",
                  "2:  li x26, 0x1234", f"    sw x26, {BEFORE}(x2)", f"    .word {encode(DYN):#010x}",
                  f"    sw x9, {INDEPENDENT}(x2)", *store(kind)]
        for t in range(threads):
            base = OUT + STRIDE * t
            memory[base + BEFORE] = 0x1234
            if value <= 4 or t % 2 == 0:
                for i, word in enumerate(result):
                    memory[base + BEHIND + 4 * i] = word
                memory[base + INDEPENDENT] = 7
                finished.append(t)
    else:
        lines += ["    beqz x25, 2f", "    li x26, 0x1234", f"    sw x26, {BEFORE}(x2)",
                  f"    .word {encode(value):#010x}", f"    sw x9, {INDEPENDENT}(x2)", *store(kind), "2:"]
        for t in range(threads):
            if t % 2:
                memory[OUT + STRIDE * t + BEFORE] = 0x1234
            else:
                finished.append(t)
    return lines, memory, finished


def cases(config, threads):
    fp64 = bool(tb.CONFIGS[config]["ENABLE_FP64"])
    rows = []
    for name, (_, _, _, needs_fp64) in INSTRUCTIONS.items():
        if needs_fp64 and not fp64:
            continue
        for frm in (5, 6, 7):
            rows.append((f"dynamic-{name}-frm{frm}", *program(name, threads, fp64, "dynamic", frm)))
        rows.append((f"control-{name}", *program(name, threads, fp64, "dynamic", 4)))
    for name, rm in STATIC:
        if INSTRUCTIONS[name][3] and not fp64:
            continue
        rows.append((f"static-{name}-rm{rm}", *program(name, threads, fp64, "static", rm)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--source-root", type=Path, default=ROOT, help="RTL tree to build (default: this tree)")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    parser.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rtl = args.source_root.resolve()
    sources = [rtl / "GPU-RTL/front/GpuDecoder.sv", rtl / "GPU-RTL/GpuCore.sv", tb.TB, Path(__file__).resolve()]
    manifest = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
                    synthesis_used=False, source_root=str(rtl), configs={},
                    source_sha256={str(p): tb.sha(p) for p in sources},
                    scope="reserved rounding modes (DYN with frm 5-7, static rm 5/6) of the GPU core")

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    failures = 0
    try:
        for config in args.configs:
            threads = 4 * tb.CONFIGS[config]["PARTITIONS"] * tb.CONFIGS[config]["SLICES"]
            binary = tb.build(args.verilator, config, rtl, out / config / "build")
            rows_in = cases(config, threads)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                rows = list(pool.map(lambda c: run_case(binary, args.riscv_prefix, c[0], threads, out / config / c[0],
                                                        c[1], c[2], c[3]), rows_in))
            name, lines, memory, finished = next(c for c in rows_in if c[0].startswith("control-"))
            corrupted = dict(memory)
            corrupted[OUT + BEHIND] ^= 1                      # thread 0's result
            negative = run_case(binary, args.riscv_prefix, "negative-oracle", threads, out / config / "negative-oracle",
                                lines, corrupted, finished)
            detected = negative["status"] == "FAIL"
            failed = [r["test"] for r in rows if r["status"] != "PASS"]
            failures += len(failed) + (not detected)
            manifest["configs"][config] = dict(threads=threads, parameters=tb.CONFIGS[config], cases=rows,
                                               negative_oracle_detected=detected, failed=failed)
            save()
            for r in rows:
                print(f"[gpu-rm] {config} {r['test']}: {r['status']} finished={r['finished_threads']}/{threads} "
                      f"cycles={r['cycles']} {'; '.join(r['errors'][:2])}", flush=True)
            print(f"[gpu-rm] {config} negative-oracle: {'detected' if detected else 'NOT DETECTED'}", flush=True)
        manifest["status"] = "PASS" if failures == 0 else "FAIL"
    except Exception as exc:
        manifest["status"] = "FAIL"
        manifest["error"] = repr(exc)[:2000]
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"[gpu-rm] {manifest['status']} failures={failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
