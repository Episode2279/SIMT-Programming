#!/usr/bin/env python3
"""Directed checks of the GPU core on the scratchpad organization (Gpu_partitionedCore DSIDE = 3, organization
B); Verilator and GCC only.

One model at the GPU fair point (P lanes, N threads; the experiment flow's parameters with core_overrides.gpu
DSIDE = 3 and the default tcdm block: 64 KiB TCDM at 0x10000000 in 2P banks, the DMA registers at 0x11000000,
four DMA commands in flight, external memory --latency cycles away) on the external-memory harness runs the
cases of tests/assumption1/gpu_tcdm_directed.c (every thread runs the program; stacks in the TCDM):
  dma         every partition's first thread programs its own staging copy at the same time: 2D inbound
              (rows inside external beats, untouched destination padding), DONE polling and a barrier
              before the other partition's threads check the tile; 2D outbound after a barrier, checked by
              the threads and in the final memory dump; a burst of commands beyond the queue depth;
  dma_nopoll  negative control: the inbound check without the DONE poll must fail;
  barrier     rounds of TCDM and external stores, a barrier and loads of another partition's words, with
              an inbound DMA running; stores of one request whose four lanes share a bank, a barrier, the
              other partition's loads; a long inbound transfer issued directly before a barrier must be
              incomplete right after it (the barrier does not wait for the DMA);
  apertures   accesses that must pass (TCDM word/halfword/byte/FLW/FSW/FLD/FSD at both ends, word reads of
              the DMA registers, the last external word) and ones that must fault (past the TCDM, the DMA
              window and the external memory, misaligned, byte/halfword/FLD accesses to the DMA registers):
              the "after" flag of a faulting lane stays 0;
  merge_uniform, merge_distinct
              loads inside the measurement window: the word-load and TCDM-access counters must be one per
              request when the four lanes of a request read one word, four otherwise;
  multilane   four lanes of one request read a DMA register: the simulation assertion must stop the run.
Mutant (a copy of GpuPartitionedCore.sv): dma_idle, a partition's memory idle also waits for the DMA; the
barrier case must then fail (the long transfer is complete after the barrier).

Organization D (P >= 8): a second model with private per-partition regions and the DMA broadcast (tcdm.mapping
per_source, tcdm.dma_broadcast; Gpu_partitionedCore TCDM_MAPPING = TCDM_BROADCAST = 1; the stacks at the top of each
partition's region) runs
  regions     inbound DMA into every region by its partition, checked by that partition; a broadcast 2D tile and
              a long broadcast into every region while another partition loads its banks, checked in every
              region; an unmasked command after the broadcasts writes only its own region; outbound DMA from
              every region (checked by the other partition and in the memory dump); a long inbound transfer
              before a barrier is incomplete right after it; a masked command crossing the region boundary is
              illegal and writes nothing;
  escape      a lane of partition 1 loads a word of partition 0's region: the fabric's region assertion must
              stop the run (negative test).
Mutants of that model (copies of the RTL file named), each must make the regions case fail: dma_idle (as above);
the four broadcast mutants of run_tcdm_checks.py (a target region dropped, the one-shot mask kept for the next
command, a lane completed at its first region's grant, a region-crossing masked command accepted); the region
of a requester judged by its port instead of its partition; the TCDM bank of a word without its region.

--ssr (organization C on the scratchpad): both models are built with organization C's GPU keys
(fair_point.organization_keys: ssr.gpu, FREP 1 and FP_MOVE_PRIORITY 1). Every case above runs on them, and the
stream cases of the program:
  streams     (CASE 8, shared mapping) TCDM read and write streams; under FREP a read stream and the write stream
              that alternate TCDM and external words (a one-cycle TCDM response of a slice behind its external one);
              a read stream whose words all lie in one bank, with repeat, beside a replayed window;
  streams_bad negative control: one expected value of the streams case off by one (thread 0 must fail at it);
  streams_d   (CASE 9, model D) the same streams inside the partition's own region, streams_d_bad its control.
Stream mutants (each must make its case fail): ring_out_of_order (a source of the wide front end exposes a complete
younger response before an incomplete older one, run_tcdm_wide_checks.py; streams and streams_d) and
response_pointer_stuck (a stream response does not advance its slice's FIFO pointer, GpuSsr.sv; streams).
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
import shutil
import subprocess
import sys
from tools.lib import experiment_config, fair_point, kernel_images
from tools.lib.base_profile import fetch_words
from tools.lib.memory_config import memory_map
from tools.lib.repo import ROOT, sha
from tools.lib.kernel_images import REPRODUCIBLE_LINK

PROGRAM = ROOT / "tests/assumption1/gpu_tcdm_directed.c"
START = ROOT / "tests/assumption1/scaling_start_tcdm.S"
HARNESS = ROOT / "workloads/runtime/external_sim.cpp"
FILELIST = "GPU-RTL/filelist_pwidth.f"
DMEM_BYTES = 524288   # the data region; the main memory is twice as large (data region at 512 KiB)
MAIN_BYTES = 2 * DMEM_BYTES
TCDM_BASE, TCDM_BYTES, DMA_BASE = 0x10000000, 65536, 0x11000000
LOADS = 16
# The access table of CASE 3: the first ten pass, the last ten fault.
APERTURE_PASS = [True] * 10 + [False] * 10
# name, defines, expected tohost (None: any failure; ("assertion", text): the simulation stops with text)
CASES = [("dma", ["-DCASE=1"], 1), ("dma_nopoll", ["-DCASE=1", "-DNO_POLL=1"], None),
         ("barrier", ["-DCASE=2"], 1), ("apertures", ["-DCASE=3"], 1),
         ("merge_uniform", ["-DCASE=4", "-DUNIFORM=1", f"-DLOADS={LOADS}"], 1),
         ("merge_distinct", ["-DCASE=4", "-DUNIFORM=0", f"-DLOADS={LOADS}"], 1),
         ("multilane", ["-DCASE=5"], ("assertion", "DMA register access with more than one lane"))]
# Organization D (the private-region model, P >= 8).
CASES_D = [("regions", ["-DCASE=6"], 1), ("escape", ["-DCASE=7"], ("assertion", "outside its private region"))]
# --ssr: the stream cases (the negative controls must fail at thread 0's first check of (a), code 0x800).
CASES_SSR = [("streams", ["-DCASE=8"], 1), ("streams_bad", ["-DCASE=8", "-DBAD=1"], 0x40000800)]
CASES_SSR_D = [("streams_d", ["-DCASE=9"], 1), ("streams_d_bad", ["-DCASE=9", "-DBAD=1"], 0x40000800)]
CORE = "GPU-RTL/GpuPartitionedCore.sv"
DMA = "rtl-common/tcdm/CommonTcdmDma.sv"
# Deliberate bugs: name -> (file, [(old text, new text), ...]) in a copy of that file.
DMA_IDLE = (CORE, [("assign prt_mem_idle=core_idle;", "assign prt_mem_idle=fabric_idle;"),
                   ("(DSIDE == 3) ? (src_slots[part] == '0) : prt_mem_idle",
                    "(DSIDE == 3) ? (src_slots[part] == '0 && prt_mem_idle) : prt_mem_idle")])
MUTANTS = {
    # A partition's memory idle includes the DMA (the cluster's fabric idle): barriers wait for prefetches.
    "dma_idle": DMA_IDLE}
MUTANTS_D = {
    "dma_idle_d": DMA_IDLE,
    # The broadcast mutants of run_tcdm_checks.py: a target region dropped, the one-shot mask kept for the next
    # command, a lane completed at its first region's grant, a region-crossing masked command accepted.
    "bcast_drops_target": (DMA, [("in_target[w] = (head_cmask != '0) ? head_cmask :",
                                  "in_target[w] = (head_cmask != '0) ? (head_cmask & (head_cmask - 1'b1)) :")]),
    "bcast_mask_kept": (DMA, [("if (BC) bmask_stage_q[i] <= '0;", "")]),
    "bcast_lane_done_early": (DMA, [("in_complete[w] = (in_left[w] & ~t_grant_rg[w]) == '0;",
                                     "in_complete[w] = in_left[w] == '0 || t_grant_rg[w] != '0;")]),
    "bcast_crossing_legal": (DMA, [("(chk_mask_q != '0 && (!chk_in ||", "(chk_mask_q != '0 && (!chk_in || 1'b0 &&")]),
    # The private region of a requester judged by its port instead of its source (run_tcdm_wide_checks.py).
    "region_by_port": ("rtl-common/tcdm/CommonTcdmFabric.sv", [("!= i / RQ_PER_REGION)", "!= i)")]),
    # A word's bank without its region (run_tcdm_checks.py per_core_drops_region): the regions share banks.
    "region_bank_dropped": ("rtl-common/tcdm/CommonTcdm.sv",
                            [("if (REGIONS > 1) return B_W'((int'(w) / RWORDS) * RBANKS + int'(w) % RBANKS);",
                              "if (REGIONS > 1) return B_W'(int'(w) % RBANKS);")])}
WIDE = "rtl-common/dside/CommonDsideWideL1.sv"
RING_OUT_OF_ORDER = (WIDE, [("ex[s]=head[s];", "ex[s]=(count[s]>CW'(1) && !(issued[s][head[s]] && "
                                               "complete[s][head[s]])) ? next_slot(head[s]) : head[s];")])
# --ssr: mutants of the stream path (B model: streams; D model: streams_d).
MUTANTS_SSR = {
    # A complete younger response of a source exposed before its incomplete older one (the order SSR relies on).
    "ring_out_of_order": RING_OUT_OF_ORDER,
    # A stream response fills the slice's FIFO entry without advancing the slice's response pointer.
    "response_pointer_stuck": ("GPU-RTL/ssr/GpuSsr.sv", [("rptr_q[r][c][b] <= rptr_q[r][c][b] + PW'(1);", "")])}
MUTANTS_SSR_D = {"ring_out_of_order_d": RING_OUT_OF_ORDER}
# The case each mutant runs and the result it must give: thread 0's check 0x30 (the long transfer is
# complete right after the barrier); "failure": a failing check, an assertion or no completion.
MUTANT_CASES = {"dma_idle": ("barrier", 0x40000030), "dma_idle_d": ("regions", 0x40000030),
                **{name: ("regions", "failure") for name in MUTANTS_D if name != "dma_idle_d"},
                **{name: ("streams", "failure") for name in MUTANTS_SSR},
                **{name: ("streams_d", "failure") for name in MUTANTS_SSR_D}}


def experiment_view(config, p, n, latency, private=False, ssr=False):
    """The fair point at (P, N) on the default scratchpad (private: as per-partition regions with the DMA
    broadcast; ssr: with organization C's GPU keys, SSR, FREP and FP_MOVE_PRIORITY 1), validated by the experiment
    flow."""
    from tools.workflows import run_experiment
    view = experiment_config.experiment("archived_kernels", config)
    view.update(architectures=["gpu"], workloads=["gemm64tc"], physical_lanes=p, task_counts=[n])
    view = fair_point.apply(view, "gpu", p, n)
    view = experiment_config.merge(view, {"core_overrides": {"gpu": {"DSIDE": 3}},
                                          "memory": {"data_bytes": DMEM_BYTES, "latency_cycles": latency},
                                          "tcdm": {"backing": {"refill_latency_cycles": latency},
                                                   **({"mapping": "per_source", "dma_broadcast": True}
                                                      if private else {})}})
    if ssr:
        keys = fair_point.organization_keys("gpu", p, "c")
        view = experiment_config.merge(view, {"ssr": keys["ssr"], "core_overrides": keys["core_overrides"]})
    return run_experiment.validate(view)


def stage(view, n, d):
    """The experiment flow's staged sources and parameters of the GPU design (run_experiment.simulate)."""
    from tools.workflows import run_experiment
    from tools.synthesis.stage_sources import stage_sources
    d.mkdir(parents=True)
    profile = d / "profile.json"
    profile.write_text(json.dumps(run_experiment.profile_for(view, n, True), indent=2) + "\n")
    paths = stage_sources("gpu", d / "rtl", profile)
    staged = json.loads(paths["manifest"].read_text())
    files = [d / "rtl" / name for name in paths["filelist"].read_text().splitlines()]
    return staged["design"]["core_parameters"], files


def build(verilator, params, files, view, d, jobs, mutant=None):
    """Verilator model of Gpu_partitionedCore with the experiment flow's harness and flags; mutant: textual
    replacements in a copy of the RTL file it names."""
    d.mkdir(parents=True)
    if mutant:
        source, edits = {**MUTANTS, **MUTANTS_D, **MUTANTS_SSR, **MUTANTS_SSR_D}[mutant]
        name = Path(source).name
        copy = d / name
        text = next(f for f in files if f.name == name).read_text()
        for old, new in edits:
            if text.count(old) != 1:
                raise RuntimeError(f"mutant {mutant}: {old!r} not found once")
            text = text.replace(old, new)
        copy.write_text(text)
        files = [copy if f.name == name else f for f in files]
    flags = (f"-O2 -DCORE_GPU_PARTITIONED -DMEM_LINE_BYTES={params['MEM_LINE_BYTES']} "
             f"-DFETCH_WORDS={fetch_words('gpu', params)} -DMAIN_BYTES={memory_map(view)['main_bytes']} "
             f"-DINSN_ADDR_BITS={params['INSN_ADDR']}")
    cmd = [verilator, "-Wno-fatal", "-Werror-UNOPTFLAT", "-Werror-LATCH", "--assert", "--unroll-count", "1024",
           "--output-groups", "0", "--output-split", "20000", "--output-split-cfuncs", "4000",
           "--top-module", "Gpu_partitionedCore", *map(str, files), *[f"-G{k}={v}" for k, v in params.items()],
           "--cc", "--exe", str(HARNESS), "--build", "-j", str(jobs), "--Mdir", str(d / "obj"), "-CFLAGS", flags]
    with (d / "build.log").open("w") as log:
        if subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT).returncode:
            raise RuntimeError(f"Build failed: {d}/build.log")
    return d / "obj/VGpu_partitionedCore"


def compile_program(d, prefix, defines, n, sources, private=False):
    """An image of the directed program (the kernel images' compiler flags, the D extension for FLD/FSD, no
    jump tables: their read-only data would sit beside the code), with the scratchpad images' per-thread
    stack in the TCDM (private: at the top of the thread's partition region, as the kernel images of
    organization D) and their stack check."""
    d.mkdir(parents=True)
    script, data_start, _ = kernel_images._layout(d, DMEM_BYTES, ROOT / "tests/link.ld", rodata_in_dmem=False)
    flags = [f"-DTEST_THREADS={n}", f"-DSOURCES={sources}", f"-DTCDM_BASE={TCDM_BASE:#x}u",
             f"-DTCDM_BYTES={TCDM_BYTES}u", f"-DDMA_BASE={DMA_BASE:#x}u", f"-DMAIN_BYTES={MAIN_BYTES}u",
             *kernel_images.tcdm_stack_flags(),
             *(kernel_images.tcdm_region_flags("gpu", sources, n // sources, TCDM_BYTES // sources) if private else []),
             *defines]
    kernel_images.run([prefix + "gcc", "-march=rv32ifd_zicsr_zmmul", "-mabi=ilp32f", "-O1", "-ffp-contract=off",
                       "-fno-builtin", "-fno-tree-vectorize", "-fno-unroll-loops", "-fno-jump-tables", "-ffreestanding", "-nostdlib",
                       "-static", "-fno-pic", "-fno-pie", "-no-pie", *REPRODUCIBLE_LINK, "-fstack-usage", "-I",
                       str(ROOT / "tests/dlpbench"), *flags, str(PROGRAM), str(START), "-Wl,-T," + str(script),
                       kernel_images.integer_runtime(d, prefix), "-o", str(d / "program.elf")], d / "compile.log")
    kernel_images.run([prefix + "objdump", "-d", str(d / "program.elf")], d / "disassembly.txt")
    kernel_images.check_image_isa(d / "disassembly.txt", "gpu")
    kernel_images.stack_bound(d, kernel_images.TCDM_STACK_BYTES)
    kernel_images.run([prefix + "nm", "-n", str(d / "program.elf")], d / "symbols.txt")
    kernel_images._export(d, prefix, DMEM_BYTES, data_start)
    text = (d / "symbols.txt").read_text()
    return {name: int(m[1], 16) for name in ("ext_out", "ext_seen", "ext_flags", "measurement_start",
                                             "measurement_end") if (m := re.search(rf"^([0-9a-f]+) \w {name}$", text, re.M))}


def run_case(binary, c, symbols, name, n, markers):
    dump = c / "dump.hex"
    cmd = [str(binary), f"+MEM={c}/main.hex", f"+DUMP_MEM={dump}", "+MAX_CYCLES=2000000"]
    if markers:
        cmd += [f"+MARK_START={symbols['measurement_start']:x}", f"+MARK_END={symbols['measurement_end']:x}",
                f"+MARK_THREADS={n}"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    out = r.stdout + r.stderr
    (c / "run.log").write_text("Command: " + repr(cmd) + "\n" + out)
    match = re.search(r"total_cycles=(\d+) tohost=0x([0-9a-f]{8}) (PASS|FAIL)", out)
    measure = re.search(r"\[measure\] (\{.*\})", out)
    mem = [int(x, 16) for x in dump.read_text().split()] if dump.exists() else None
    return r.returncode, out, (int(match[1]), int(match[2], 16)) if match else None, \
        json.loads(measure[1]) if measure else None, mem


def check(name, expected, rc, out, status, measure, mem, symbols, p, n):
    """Status and details of one case."""
    detail = {}
    if isinstance(expected, tuple):
        ok = rc != 0 and expected[1] in out
        return ok, {"exit": rc, "assertion": expected[1] in out}
    if status is None:
        # A run without a completion line (an assertion, the cycle limit): what a mutant may give ("failure").
        return expected == "failure", {"exit": rc, "tail": out[-600:]}
    detail.update(cycles=status[0], tohost=f"{status[1]:08x}")
    if expected in (None, "failure"):
        if name == "dma_nopoll" and mem is not None:
            detail["incomplete_after_barrier"] = mem[symbols["ext_seen"] // 4 + 2]
        return status[1] != 1, detail
    ok = status[1] == expected
    if name == "regions" and mem is not None:
        detail["incomplete_after_barrier"] = mem[symbols["ext_seen"] // 4]
    if name in ("dma", "regions") and ok:
        # The outbound tiles: rows of 10 words at stride 20 from word 1 of each partition's area, zero elsewhere.
        bad = 0
        for q in range(p // 4):
            base = symbols["ext_out"] // 4 + 512 * q
            for i in range(512):
                r, c = divmod(i - 1, 20)
                want = (0xa0000000 | (q << 16) | (r << 8) | c) if (i >= 1 and r < 8 and c < 10) else 0
                bad += mem[base + i] != want
        detail["dump_mismatches"] = bad
        ok = bad == 0
    if name == "barrier" and mem is not None:
        detail["incomplete_after_barrier"] = mem[symbols["ext_seen"] // 4]
        detail["busy_after_barrier"] = mem[symbols["ext_seen"] // 4 + 1]
    if name == "apertures" and ok:
        before = mem[symbols["ext_flags"] // 4: symbols["ext_flags"] // 4 + len(APERTURE_PASS)]
        after = mem[symbols["ext_flags"] // 4 + 64: symbols["ext_flags"] // 4 + 64 + len(APERTURE_PASS)]
        detail["passed"] = [i for i, v in enumerate(after) if v]
        ok = all(before) and [bool(v) for v in after] == APERTURE_PASS
    if name.startswith("merge") and ok:
        requests = LOADS * n // 4                       # one request per slice and load instruction
        want = requests if name == "merge_uniform" else 4 * requests
        detail.update({k: measure[k] for k in ("loads", "tcdm_accesses", "tcdm_conflicts", "l2_core_accesses")},
                      expected_loads=want)
        ok = measure["loads"] == want and measure["tcdm_accesses"] == want and measure["l2_core_accesses"] == 2 * n - 1
    return ok, detail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=experiment_config.PATH,
                    help="experiment.json whose archived_kernels experiment is the base view (default: %(default)s)")
    ap.add_argument("--lanes", type=int, choices=[4, 8, 16], default=8)
    ap.add_argument("--threads", type=int, default=32, help="N (the aperture table needs at least 20 threads)")
    ap.add_argument("--latency", type=int, default=50, help="external memory latency")
    ap.add_argument("--build-jobs", type=int, default=4)
    ap.add_argument("--mutants", nargs="*", default=None,
                    help="mutants to run (default: dma_idle, and at P >= 8 those of the private-region model)")
    ap.add_argument("--prefix", help="RISC-V toolchain prefix (default: tools.riscv_prefix of --config)")
    ap.add_argument("--verilator", help="default: tools.verilator of --config")
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--keep-models", action="store_true", help="keep the compiled models (debugging)")
    ap.add_argument("--ssr", action="store_true",
                    help="build both models with SSR and FREP and add the stream cases and their mutants")
    args = ap.parse_args()
    args.prefix = args.prefix or experiment_config.tool("riscv_prefix", args.config)
    args.verilator = args.verilator or experiment_config.tool("verilator", args.config)
    if args.threads < len(APERTURE_PASS):
        ap.error(f"--threads must be at least {len(APERTURE_PASS)}")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    p, n = args.lanes, args.threads
    # Organization D needs two or more partitions; its region layout (tests/assumption1/gpu_tcdm_directed.c CASE 6)
    # needs regions of 32 KiB.
    private = p // 4 >= 2 and TCDM_BYTES // (p // 4) >= 32768
    model_b = {**MUTANTS, **(MUTANTS_SSR if args.ssr else {})}
    model_d = {**MUTANTS_D, **(MUTANTS_SSR_D if args.ssr else {})} if private else {}
    mutants = args.mutants if args.mutants is not None else [*model_b, *model_d]
    unknown = [mu for mu in mutants if mu not in model_b and mu not in model_d]
    if unknown:
        ap.error(f"unknown mutants at P{p}{' with --ssr' if args.ssr else ''}: {unknown}")
    view = experiment_view(args.config, p, n, args.latency, ssr=args.ssr)
    params, files = stage(view, n, out / "staged")
    tracked = [HARNESS, Path(__file__), PROGRAM, START, ROOT / FILELIST,
               *[ROOT / line.strip() for line in (ROOT / FILELIST).read_text().splitlines() if line.strip()]]
    m = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), commercial_eda_used=False,
             lanes=p, threads=n, ssr=args.ssr, parameters=params,
             source_sha256={str(f): sha(f) for f in tracked}, results=[], mutants=[])
    models = {"B": (view, params, files)}
    if private:
        view_d = experiment_view(args.config, p, n, args.latency, private=True, ssr=args.ssr)
        params_d, files_d = stage(view_d, n, out / "staged_d")
        models["D"] = (view_d, params_d, files_d)
        m["parameters_d"] = params_d

    def save():
        (out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")

    save()
    try:
        binary = build(args.verilator, params, files, view, out / "device", args.build_jobs)
        m["binary_sha256"] = sha(binary)
        cases_b = CASES + (CASES_SSR if args.ssr else [])
        cases_d = CASES_D + (CASES_SSR_D if args.ssr else [])
        runs = [("B", name, defines, expected, None) for name, defines, expected in cases_b]
        defines_of = {name: defines for name, defines, _ in cases_b + cases_d}
        runs += [("B", MUTANT_CASES[mu][0], defines_of[MUTANT_CASES[mu][0]], MUTANT_CASES[mu][1], mu)
                 for mu in mutants if mu in model_b]
        if private:
            runs += [("D", name, defines, expected, None) for name, defines, expected in cases_d]
            runs += [("D", MUTANT_CASES[mu][0], defines_of[MUTANT_CASES[mu][0]], MUTANT_CASES[mu][1], mu)
                     for mu in mutants if mu in model_d]
        binaries = {("B", None): binary}
        for model, name, defines, expected, mutant in runs:
            mview, mparams, mfiles = models[model]
            if (model, mutant) not in binaries:
                device = (out / "device_d" if mutant is None else out / f"mutant_{mutant}") if model == "D" else \
                    out / f"mutant_{mutant}"
                binaries[(model, mutant)] = build(args.verilator, mparams, mfiles, mview, device, args.build_jobs, mutant)
                if model == "D" and mutant is None:
                    m["binary_d_sha256"] = sha(binaries[(model, mutant)])
            c = out / "cases" / (name if mutant is None else f"{name}_{mutant}")
            symbols = compile_program(c, args.prefix, defines, n, p // 4, private=model == "D")
            rc, text, status, measure, mem = run_case(binaries[(model, mutant)], c, symbols, name, n,
                                                      name.startswith("merge"))
            ok, detail = check(name, expected, rc, text, status, measure, mem, symbols, p, n)
            result = dict(case=name, mutant=mutant, defines=defines, status="PASS" if ok else "FAIL", **detail,
                          **({"model": "D"} if model == "D" else {}))
            (m["mutants"] if mutant else m["results"]).append(result)
            label = (name if mutant is None else f"{name} on mutant {mutant} (must fail)")
            organization = (" D (private regions, broadcast)" if model == "D" else "") + (" SSR+FREP" if args.ssr else "")
            print(f"[gpu-tcdm] P{p} N{n}{organization} {label}: {result['status']} {json.dumps(detail)}", flush=True)
            if ok and not args.keep_images:
                shutil.rmtree(c, ignore_errors=True)
            save()
        changed = [path for path, digest in m["source_sha256"].items() if sha(Path(path)) != digest]
        if changed:
            raise RuntimeError("Sources changed during validation: " + repr(changed))
        m["status"] = "PASS" if all(r["status"] == "PASS" for r in m["results"] + m["mutants"]) else "FAIL"
    except Exception as exc:
        m.update(status="FAIL", error=str(exc))
        raise
    finally:
        m["finished_utc"] = datetime.now(timezone.utc).isoformat()
        for d in [] if args.keep_models else [out / "device", out / "device_d", *out.glob("mutant_*")]:
            shutil.rmtree(d / "obj", ignore_errors=True)
        save()
    print(f"[gpu-tcdm] P{p} N{n} cases={len(m['results'])} mutants={len(m['mutants'])} status={m['status']}", flush=True)
    if m["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
