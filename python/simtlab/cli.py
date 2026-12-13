"""Command line of the toolchain: toolchain/simt and toolchain/simtcc."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import build, config
from .errors import BuildError

OPTION_PREFIXES = ("-D", "-U", "-I", "-O", "-W", "-f", "-m", "-g", "-std=", "-cl-")


def split_options(arguments: list[str]) -> tuple[list[str], list[str]]:
    """Separate compiler options (-D..., -O2, ...) from the tool's own arguments."""
    ours, theirs, index = [], [], 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in ("-D", "-I", "-U") and index + 1 < len(arguments):
            theirs += [argument, arguments[index + 1]]
            index += 2
            continue
        if argument.startswith(OPTION_PREFIXES) and argument not in ("-o",):
            theirs.append(argument)
        else:
            ours.append(argument)
        index += 1
    return ours, theirs


def mode_of(sources: list[str], mode: str | None) -> str:
    return mode or ("cl" if all(s.endswith(".cl") for s in sources) else "bare")


def simtcc_main(argv: list[str] | None = None) -> int:
    ours, options = split_options(list(sys.argv[1:] if argv is None else argv))
    parser = argparse.ArgumentParser(
        prog="simtcc", description="Compile OpenCL C kernels (.cl) or bare-metal C/assembly for the SIMT core. "
        "Compiler options (-D, -I, -O...) are passed through.")
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--config", help="hardware configuration (default: $SIMT_CONFIG or p4n16)")
    parser.add_argument("--mode", choices=("cl", "bare"), help="default: cl for .cl files, else bare")
    parser.add_argument("-o", dest="out", help="output directory (default: a cache directory under build/)")
    parser.add_argument("--name", help="name of the image files")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--from-runtime", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(ours)
    try:
        cfg = config.load(args.config)
        if args.from_runtime:
            # Called by clBuildProgram: the options are in <source stem>.opts; both files are ours to remove.
            source = Path(args.sources[0])
            text = source.read_text()
            opts_file = source.with_suffix(".opts")
            options = opts_file.read_text().split() if opts_file.is_file() else []
            name = "program"
            staged = Path(cfg["build_dir"]) / "programs" / "sources"
            staged.mkdir(parents=True, exist_ok=True)
            kept = staged / f"{name}-{build.digest(text)[:16]}.cl"
            kept.write_text(text)
            source.unlink(missing_ok=True)
            opts_file.unlink(missing_ok=True)
            result = build.compile_program(cfg, [kept], mode="cl", options=options, name=name)
        else:
            result = build.compile_program(cfg, [Path(s) for s in args.sources], mode=mode_of(args.sources, args.mode),
                                           options=options, name=args.name,
                                           out_dir=Path(args.out) if args.out else None, use_cache=not args.no_cache)
    except BuildError as error:
        print(error)
        return 1
    if result["log"]:
        print(result["log"])
    print(f"SIMT-MANIFEST: {result['manifest']}")
    return 0


def run_image(cfg: dict, manifest: Path, extra: list[str], *, trace: bool) -> int:
    directory = build.device_dir(cfg, trace=trace)
    return subprocess.call([str(directory / "simt-run"), str(manifest), *extra])


def trace_program(cfg: dict, sources: list[Path], options: list[str], limit: int, from_cycle: int) -> int:
    """The issue log of a run, joined with the disassembly: SIMT made visible.

    One line per warp-level instruction that left an instruction buffer.  The thread column
    shows which threads of the warp executed it (# = executed, . = at another PC or halted);
    with warp_slices = 2 the eight threads of a warp are two groups of four lanes that run in
    consecutive cycles."""
    import re
    result = build.compile_program(cfg, sources, mode="bare", options=options)
    directory = build.device_dir(cfg)
    log = result["dir"] / "issues.txt"
    status = subprocess.call([str(directory / "simt-run"), str(result["manifest"]), "--issues", str(log)])
    instructions = {}
    for line in (result["dir"] / (result["manifest"].stem + ".dis")).read_text().splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(.*)$", line)
        if match:
            instructions[int(match.group(1), 16)] = " ".join(match.group(2).split())
    width = cfg["threads_per_warp"]
    kinds = {0: "", 1: "(memory)", 2: "(partial: other slices follow)"}
    print(f"{'cycle':>7}  warp  {'pc':>6}  {'threads':<{width}}  instruction")
    shown = 0
    for line in log.read_text().splitlines():
        cycle, partition, warp, pc, mask, kind = line.split()
        if int(cycle) < from_cycle:
            continue
        if limit and shown >= limit:
            print(f"... (use --limit 0 for everything, --from-cycle N to start later; full log: {log})")
            break
        bits = int(mask, 16)
        threads = "".join("#" if bits >> i & 1 else "." for i in range(width))
        name = f"{partition}.{warp}" if cfg["partitions"] > 1 else warp
        print(f"{cycle:>7}  {name:<4}  {int(pc, 16):>6x}  {threads}  {instructions.get(int(pc, 16), '?')} {kinds[int(kind)]}")
        shown += 1
    return status


def simt_main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="simt", description="SIMT lab toolchain")
    parser.add_argument("--config", help="hardware configuration (default: $SIMT_CONFIG or p4n16)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="show the hardware configuration and the memory map")
    commands.add_parser("configs", help="list the available configurations")
    device = commands.add_parser("device", help="build the simulated device (Verilator) and the firmware")
    device.add_argument("--trace", action="store_true", help="with waveform (VCD) support")
    run = commands.add_parser("run", help="compile (if given C/assembly) and run a bare-metal program")
    run.add_argument("program", nargs="+", help="C/assembly sources, or one .simt image")
    run.add_argument("--stats", action="store_true", help="print the statistics of the run as JSON")
    run.add_argument("--trace", metavar="VCD", help="write a waveform (uses the trace build of the device)")
    run.add_argument("--issues", metavar="FILE", help="write one line per issued instruction")
    run.add_argument("--max-cycles", type=int)
    run.add_argument("--dump", nargs=2, metavar=("ADDR", "WORDS"), help="print memory words after the run")
    flags = commands.add_parser("hostflags", help="compiler flags to build a C/C++ OpenCL host program")
    flags.add_argument("--trace", action="store_true", help="link the waveform-capable device")
    trace = commands.add_parser("trace", help="run a bare-metal program and print every issued instruction: "
                                "cycle, warp, PC, which threads executed it, and the instruction")
    trace.add_argument("program", nargs="+", help="C/assembly sources")
    trace.add_argument("--limit", type=int, default=200, help="lines to print (0: all)")
    trace.add_argument("--from-cycle", type=int, default=0)
    cc = commands.add_parser("cc", help="compile only (same as simtcc)")
    cc.add_argument("rest", nargs=argparse.REMAINDER)
    ours, options = split_options(arguments) if arguments and arguments[0] != "cc" and "cc" not in arguments[:3] else (arguments, [])
    args = parser.parse_args(ours)
    try:
        if args.command == "configs":
            for path in sorted((config.ROOT / "config").glob("*.json")):
                print(config.describe(config.load(path.stem)))
            return 0
        cfg = config.load(args.config)
        if args.command == "info":
            print(config.describe(cfg))
            print(cfg["description"])
            print(f"  code            0x{0:08x} .. 0x{cfg['code_bytes']:08x}")
            print(f"  system data     0x{cfg['sys_data_start']:08x} .. 0x{cfg['sys_data_end']:08x}")
            print(f"  mmio            mark 0x{cfg['mmio_mark']:x}, cycle 0x{cfg['mmio_cycle']:x}, "
                  f"uart 0x{cfg['mmio_uart']:x}, tohost 0x{cfg['tohost']:x}")
            print(f"  heap            0x{cfg['heap_start']:08x} .. 0x{cfg['heap_end']:08x}")
            print(f"  stacks          0x{cfg['stack_bottom']:08x} .. 0x{cfg['stack_top']:08x} "
                  f"({cfg['threads']} x {cfg['stack_bytes']} bytes)")
            print("  verilator -G    " + " ".join(f"{k}={v}" for k, v in cfg["verilator_params"].items()))
            return 0
        if args.command == "hostflags":
            directory = Path(cfg["build_dir"]) / ("trace" if args.trace else "")
            print(f"-I{config.ROOT / 'runtime/host/include'} -L{directory} -lsimtcl -Wl,-rpath,{directory}")
            return 0
        if args.command == "device":
            out = build.build_device(cfg, trace=args.trace)
            print(f"[simt] device ready: {out}")
            return 0
        if args.command == "cc":
            rest = [a for a in args.rest if a != "--"]
            return simtcc_main((["--config", args.config] if args.config else []) + rest)
        if args.command == "trace":
            return trace_program(cfg, [Path(p) for p in args.program], options, args.limit, args.from_cycle)
        if args.command == "run":
            if len(args.program) == 1 and args.program[0].endswith(".simt"):
                manifest = Path(args.program[0])
            else:
                result = build.compile_program(cfg, [Path(p) for p in args.program], mode="bare", options=options)
                if result["log"]:
                    print(result["log"], file=sys.stderr)
                manifest = result["manifest"]
            extra = []
            if args.stats:
                extra.append("--stats")
            if args.trace:
                extra += ["--trace", args.trace]
            if args.issues:
                extra += ["--issues", args.issues]
            if args.max_cycles:
                extra += ["--max-cycles", str(args.max_cycles)]
            if args.dump:
                extra += ["--dump", *args.dump]
            return run_image(cfg, manifest, extra, trace=bool(args.trace))
    except BuildError as error:
        print(error, file=sys.stderr)
        return 1
    return 0
