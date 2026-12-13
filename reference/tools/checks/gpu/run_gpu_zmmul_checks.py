#!/usr/bin/env python3
"""Zmmul checks of the GPU core: the multiplier works, the integer divisions are illegal.

Assembled programs run on Gpu_partitionedCore through the program testbench of the SSR checks
(tests/rtl/gpu_ssr_tb.sv: every thread runs the same program, the data memory is dumped after all lanes
halted). A Python model of the four Zmmul instructions gives the expected output area of every thread.

* arithmetic: MUL, MULH, MULHSU and MULHU on sign corner cases (0x80000000 * -1 in both orders, -1 * -1,
  the largest magnitudes, zero); thread 0 uses the exact corner operands, the other threads perturb them.
* pipeline: dependent products on rs1 and rs2, rd = x0 and x0 as a source, a product at a branch on which
  the threads diverge, a product as a store address.
* illegal-<name>: the odd threads execute one word that is an M division (DIV, DIVU, REM, REMU) or an OP
  funct7/funct3 combination outside RV32I and Zmmul. They must halt there: their store behind the word
  and their done marker must be missing, their store in front of it present. The even threads skip the
  word and must finish.
* control-<name>: the same program with each Zmmul encoding in that place; every thread must finish and
  the store behind the word must hold the product.
* negative-oracle: a corrupted expected product must be reported.
Cycles are diagnostics, not benchmark results.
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
import re
import subprocess

from tools.lib import experiment_config
from tools.checks.gpu import run_gpu_ssr_checks as tb

ROOT = Path(__file__).resolve().parents[3]
# The fair point's shape at N32 with FP64, and an FP32-only build (hardware variants of the testbench).
CONFIGS = ("p8_wb2", "p8_wb1_fp32")
OUT, STRIDE, DONE_OFFSET, DONE = 0x4000, 0x200, 0x1fc, 0x600D
BEFORE, BEHIND = 0x1f0, 0x1f4
MASK = 0xffffffff
CORNERS = [(0x80000000, 0xffffffff), (0xffffffff, 0x80000000), (0xffffffff, 0xffffffff),
           (0x80000000, 0x80000000), (0x7fffffff, 0x7fffffff), (0x12345678, 0xfffffff9),
           (0x00000000, 0xdeadbeef), (0x00000007, 0xfffffff9)]
# Encodings of OP that must halt a lane: the M divisions and funct7/funct3 combinations that are no RV32I
# or Zmmul instruction (the same set as the RVV and MIMD checks).
ILLEGAL = {"div": (0x01, 4), "divu": (0x01, 5), "rem": (0x01, 6), "remu": (0x01, 7),
           "f7-20-sll": (0x20, 1), "f7-20-slt": (0x20, 2), "f7-20-and": (0x20, 7), "f7-02-add": (0x02, 0),
           "f7-21-mul": (0x21, 0), "f7-40-add": (0x40, 0), "f7-41-srl": (0x41, 5), "f7-7f-or": (0x7f, 6)}
CONTROL = {"mul": (0x01, 0), "mulh": (0x01, 1), "mulhsu": (0x01, 2), "mulhu": (0x01, 3)}
HEADER = """.option norvc
.text
    csrr x6, mhartid
    slli x7, x6, 9
    li x2, {out}
    add x2, x2, x7
"""
FOOTER = """    li x30, {done}
    sw x30, {offset}(x2)
    ebreak
"""


def signed(x):
    return x - (1 << 32) if x >> 31 else x


def products(a, b):
    """MUL, MULH (signed x signed), MULHSU (signed x unsigned), MULHU (unsigned x unsigned)."""
    return [(a * b) & MASK, ((signed(a) * signed(b)) >> 32) & MASK, ((signed(a) * b) >> 32) & MASK,
            ((a * b) >> 32) & MASK]


def r_type(funct7, funct3, rd, rs1, rs2):
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x33


def arithmetic(threads, corners=CORNERS):
    lines, memory = [], {}
    for i, (a, b) in enumerate(corners):
        lines += [f"    li x10, {a:#x}", f"    li x11, {b:#x}", f"    slli x12, x6, {3 + i}",
                  "    xor x10, x10, x12", "    xor x11, x11, x6"]
        for k, op in enumerate(("mul", "mulh", "mulhsu", "mulhu")):
            lines += [f"    {op} x13, x10, x11", f"    sw x13, {16 * i + 4 * k}(x2)"]
        for t in range(threads):
            for k, value in enumerate(products((a ^ (t << (3 + i))) & MASK, b ^ t)):
                memory[OUT + STRIDE * t + 16 * i + 4 * k] = value
    return lines, memory


def pipeline(threads):
    lines = ["    addi x10, x6, 7", "    li x11, -3",
             "    mul x13, x10, x11", "    mul x13, x13, x10", "    mulh x14, x11, x13", "    mulhu x15, x13, x14",
             "    sw x13, 0x80(x2)", "    sw x14, 0x84(x2)", "    sw x15, 0x88(x2)",
             "    mul x0, x10, x11", "    mulhsu x16, x0, x10", "    add x16, x16, x0", "    sw x16, 0x8c(x2)",
             "    mul x17, x10, x10", "    li x18, 49", "    beq x17, x18, 1f", "    addi x17, x17, 100",
             "1:  sw x17, 0x90(x2)",
             "    li x20, 4", "    addi x21, x6, 1", "    mul x22, x21, x20", "    add x22, x22, x2",
             "    sw x21, 0x100(x22)"]
    memory = {}
    for t in range(threads):
        base = OUT + STRIDE * t
        a, b = 7 + t, (-3) & MASK
        p = products(products(a, b)[0], a)[0]
        h = products(b, p)[1]
        memory.update({base + 0x80: p, base + 0x84: h, base + 0x88: products(p, h)[3], base + 0x8c: 0,
                       base + 0x90: a * a if a * a == 49 else a * a + 100, base + 0x100 + 4 * (t + 1): t + 1})
    return lines, memory


def replaced_word(threads, code, legal):
    """Odd threads execute the word (rd x27, rs1 x10, rs2 x11); even threads branch around it."""
    a, b = 0x80000000, 0xffffffff
    lines, memory = arithmetic(threads, corners=CORNERS[:1])
    lines += [f"    li x10, {a:#x}", f"    li x11, {b:#x}", "    xor x10, x10, x6", "    li x27, 0x5a5a",
              "    andi x25, x6, 1", "    beqz x25, 2f", "    li x26, 0x1234", f"    sw x26, {BEFORE}(x2)",
              f"    .word {r_type(*code, 27, 10, 11):#010x}", f"    sw x27, {BEHIND}(x2)", "2:"]
    finished = []
    for t in range(threads):
        base = OUT + STRIDE * t
        if t % 2:
            memory[base + BEFORE] = 0x1234
            if legal:
                memory[base + BEHIND] = products(a ^ t, b)[code[1]]
        if legal or not t % 2:
            finished.append(t)
    return lines, memory, finished


def run_case(binary, prefix, name, threads, directory, lines, memory, finished, corrupt=False):
    directory.mkdir(parents=True, exist_ok=True)
    text = HEADER.format(out=OUT) + "\n".join(lines) + "\n" + FOOTER.format(done=DONE, offset=DONE_OFFSET)
    tb.assemble(prefix, text, directory / "program.hex")
    expected = dict(memory)
    for t in finished:
        expected[OUT + STRIDE * t + DONE_OFFSET] = DONE
    if corrupt:
        expected[OUT] ^= 1
    (directory / "dmem.hex").write_text("00000000\n" * 16384)
    command = [str(binary), f"+IMEM={directory / 'program.hex'}", f"+DMEM={directory / 'dmem.hex'}",
               f"+DUMP={directory / 'dump.hex'}", "+MAX_CYCLES=200000"]
    r = subprocess.run(command, cwd=directory, text=True, capture_output=True, timeout=1200)
    output = r.stdout + r.stderr
    (directory / "run.log").write_text("Command: " + repr(command) + "\n" + output)
    rows = [json.loads(m) for m in re.findall(r"^\[gpu-ssr-tb\] (\{.*\})$", output, re.M)]
    errors = []
    if r.returncode or len(rows) != 1:
        errors.append(f"simulation failed (exit {r.returncode})")
    elif not rows[0]["finished"]:
        errors.append("timeout: not every lane halted")
    else:
        dump = [int(x, 16) for x in (directory / "dump.hex").read_text().split()]
        # Every word of every thread's output area, also the words that must stay unwritten.
        for address in range(OUT, OUT + STRIDE * threads, 4):
            want = expected.get(address, 0)
            if dump[address // 4] != want:
                errors.append(f"{address:#06x}: got {dump[address // 4]:08x} expected {want:08x}")
                if len(errors) >= 8:
                    break
    return dict(test=name, status="FAIL" if errors else "PASS", errors=errors, threads=threads,
                finished_threads=len(finished), cycles=rows[0]["cycles"] if rows else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--verilator", default=experiment_config.tool("verilator", experiment_config.PATH))
    parser.add_argument("--riscv-prefix", default=experiment_config.tool("riscv_prefix", experiment_config.PATH))
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = [ROOT / "GPU-RTL/front/GpuDecoder.sv", ROOT / "GPU-RTL/GpuCore.sv", tb.TB, Path(__file__).resolve(),
               Path(tb.__file__).resolve()]
    manifest = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
                    synthesis_used=False, configs={}, source_sha256={str(p.relative_to(ROOT)): tb.sha(p) for p in sources},
                    scope="RV32 Zmmul and illegal OP encodings of the GPU core; not exhaustive conformance")

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    failures = 0
    try:
        for config in args.configs:
            threads = 4 * tb.CONFIGS[config]["PARTITIONS"] * tb.CONFIGS[config]["SLICES"]
            binary = tb.build(args.verilator, config, ROOT, out / config / "build")
            cases = [("arithmetic", *arithmetic(threads), list(range(threads)), False),
                     ("pipeline", *pipeline(threads), list(range(threads)), False)]
            cases += [(f"illegal-{name}", *replaced_word(threads, code, False), False) for name, code in ILLEGAL.items()]
            cases += [(f"control-{name}", *replaced_word(threads, code, True), False) for name, code in CONTROL.items()]
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                rows = list(pool.map(lambda c: run_case(binary, args.riscv_prefix, c[0], threads, out / config / c[0],
                                                        c[1], c[2], c[3]), cases))
            # The oracle must notice one wrong expected product.
            negative = run_case(binary, args.riscv_prefix, "negative-oracle", threads, out / config / "negative-oracle",
                                *arithmetic(threads), list(range(threads)), corrupt=True)
            detected = negative["status"] == "FAIL" and negative["errors"][0].startswith(f"{OUT:#06x}:")
            failed = [r["test"] for r in rows if r["status"] != "PASS"]
            failures += len(failed) + (not detected)
            manifest["configs"][config] = dict(threads=threads, parameters=tb.CONFIGS[config], cases=rows,
                                               negative_oracle_detected=detected, failed=failed)
            save()
            for r in rows:
                print(f"[gpu-zmmul] {config} {r['test']}: {r['status']} threads={threads} "
                      f"finished={r['finished_threads']} cycles={r['cycles']} {'; '.join(r['errors'][:2])}", flush=True)
            print(f"[gpu-zmmul] {config} negative-oracle: {'detected' if detected else 'NOT DETECTED'}", flush=True)
        manifest["status"] = "PASS" if failures == 0 else "FAIL"
    except Exception as exc:
        manifest["status"] = "FAIL"
        manifest["error"] = repr(exc)[:2000]
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    print(f"[gpu-zmmul] {manifest['status']} failures={failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
