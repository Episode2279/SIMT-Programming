"""Multi-translation-unit official benchmark build, separate from tiny kernels.

Only sources explicitly supplied by a provenance-bearing port specification
are linked. No host computation, default libc, soft FP, or automatic ISA waiver.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

from tools.lib.kernel_images import check_image_isa
from workloads.compiler.fp64_isa import audit_elf, INTEGER_HELPERS, PAIR_CORES
from workloads.compiler.fp64_memory import audit_memory_sections
from workloads.runtime.common.layout import checked, write_layout
from tools.lib.kernel_images import REPRODUCIBLE_LINK

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "workloads/runtime/common"
OFFICIAL = ROOT / "workloads/runtime/official"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def lower_unsigned_loads(assembly):
    """Carillon has LB/LH but no LBU/LHU: exact local lowering without scratch.

    Run before assembly, so labels, relocations, and call addresses are rebuilt.
    rd==base is valid: the load consumes the original address before masking.
    The effective memory access, byte enables, and fault behavior are unchanged.
    """
    counts = {"lbu": 0, "lhu": 0}
    lines = []
    pattern = re.compile(r"^(\s*)(lbu|lhu)\s+([a-z][a-z0-9]*),\s*(.*?)(\s*#.*)?$")
    for line in assembly.splitlines():
        match = pattern.match(line)
        if not match:
            lines.append(line)
            continue
        indent, opcode, register, address, comment = match.groups()
        counts[opcode] += 1
        lines.append(f"{indent}{'lb' if opcode == 'lbu' else 'lh'} {register}, {address}{comment or ''}")
        if opcode == "lbu":
            lines.append(f"{indent}andi {register}, {register}, 255")
        else:
            lines.extend((f"{indent}slli {register}, {register}, 16",
                          f"{indent}srli {register}, {register}, 16"))
    return "\n".join(lines) + "\n", counts


def run(command, log, timeout=180):
    command = list(map(str, command))
    with log.open("w") as stream:
        process = subprocess.run(command, cwd=ROOT, stdout=stream,
                                 stderr=subprocess.STDOUT, timeout=timeout)
    if process.returncode:
        raise RuntimeError(f"Command exited {process.returncode}; see {log}")
    return command


def object_functions(obj, prefix):
    # Extract only definitions from our individually compiled, recorded inputs;
    # unresolved external calls never enter the allowlist. Final ELF is audited
    # again including all encodings and every helper symbol.
    reader = shutil.which(prefix + "readelf") or shutil.which("readelf")
    if not reader:
        raise ValueError("readelf is required for explicit object function provenance")
    raw = subprocess.check_output([reader, "-Ws", str(obj)], text=True)
    return {match[1] for match in re.finditer(
        r"^\s*\d+:\s+[0-9a-f]+\s+\d+\s+FUNC\s+\S+\s+\S+\s+(?!UND\b)\S+\s+(\S+)\s*$", raw, re.M)}


def constructor_callbacks(elf, prefix):
    """Resolve exactly the linked .init_array data, not arbitrary function names."""
    symbols = subprocess.check_output([prefix + "nm", "-n", str(elf)], text=True)
    records = [(int(a, 16), kind, name) for a, kind, name in re.findall(
        r"^([0-9a-f]+) (\w) (\S+)$", symbols, re.M)]
    named = {name: address for address, _, name in records}
    start, end = named["__init_array_start"], named["__init_array_end"]
    if start % 4 or end < start or (end-start) % 4:
        raise ValueError("Malformed constructor array")
    raw = elf.read_bytes()
    shoff = struct.unpack_from("<I", raw, 32)[0]
    shnum = struct.unpack_from("<H", raw, 48)[0]
    pointers = None
    for i in range(shnum):
        section = struct.unpack_from("<10I", raw, shoff + 40*i)
        if section[1] == 1 and section[2] & 2 and not section[2] & 4 and section[3] <= start <= end <= section[3]+section[5]:
            offset = section[4]+start-section[3]
            pointers = struct.unpack_from("<"+"I"*((end-start)//4), raw, offset)
            break
    if pointers is None:
        raise ValueError("Constructor array is not initialized target data")
    functions = {address: name for address, kind, name in records if kind in ("t", "T")}
    if any(pointer not in functions for pointer in pointers):
        raise ValueError("Constructor pointer does not resolve to a function")
    return [functions[pointer] for pointer in pointers]


# The official builds are archived (README, "Archived flows"): they compile with Clang for the ilp32d ABI,
# which the cores that keep FP64 values in f-register pairs cannot run (their images are ilp32 with the odd
# f registers reserved, which Clang cannot produce; the runtime's context switch saves odd f registers).
ARCHIVED_PAIR_CORE = ("the official HPL/HPCG builds are archived and cannot target {core}: it keeps FP64 values in "
                      "f-register pairs (fp64_isa.PAIR_CORES), whose images are ilp32 with the odd f registers "
                      "reserved, which the Clang ilp32d build cannot produce")


def build_program(spec, directory, core, layout, prefix, *, clang, timeout=180):
    """spec: explicit sources/includes/defines/per-source flags and callbacks; prefix and clang: the configured
    RISC-V toolchain prefix and Clang (tools.riscv_prefix, tools.clang).

    Source lists may contain paths or dictionaries with path/defines/flags.
    Full official programs may recurse. Stack canaries and per-function .su
    records are recorded; summing frames is NOT claimed as recursion proof.
    A register-pair core (fp64_isa.PAIR_CORES) is refused before any tool runs.
    """
    if core in PAIR_CORES:
        raise ValueError(ARCHIVED_PAIR_CORE.format(core=core))
    if core not in ("rvv", "carillon"):
        raise ValueError("Unknown architecture")
    layout = checked(layout)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    files = write_layout(directory, layout)
    if spec.get("constructors"):
        # Constructor pointers are copied as ordinary initialized data and are
        # called once by the explicit platform entry after heap initialization.
        # TLS, GOT, PLT and unsupported destructors remain fail-closed.
        linker = files["linker"].read_text()
        linker = linker.replace("    __bench_data_end = .; __data_end = .;", """    . = ALIGN(4); __init_array_start = .;
    KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*))) KEEP(*(.init_array))
    __init_array_end = .;
    __bench_data_end = .; __data_end = .;""")
        linker = linker.replace("*(.init_array*) ", "")
        files["linker"].write_text(linker)
    # Enabling V globally also lets LLVM lower ordinary aggregate copies to
    # vector operations outside the reviewed subset. Only vector kernel TUs
    # receive V; the official framework and platform stay scalar IFD (RVV: with
    # the Zmmul it implements).
    march = "rv32ifd_zicsr_zmmul" if core == "rvv" else "rv32ifd_zicsr"
    flags = ["--target=riscv32-unknown-elf", "-march=" + march, "-mabi=ilp32d",
             "-O1", "-ffreestanding", "-fno-builtin", "-fno-vectorize", "-fno-slp-vectorize",
             "-fno-unroll-loops", "-fno-pic", "-fno-pie", "-fno-strict-aliasing",
             "-fno-optimize-sibling-calls", "-fno-jump-tables", "-ffp-contract=off", "-fno-fast-math",
             "-msmall-data-limit=0", "-mno-relax", "-fstack-usage", "-ffunction-sections",
             "-fdata-sections", "-I", COMMON, "-I", OFFICIAL, "-include", files["config"]]
    flags += [f"-D{x}" for x in spec.get("defines", [])]
    for include in spec.get("include_dirs", []):
        flags.extend(("-I", include))
    flags += spec.get("flags", [])
    sources = [dict(entry) if isinstance(entry, dict) else {"path": entry} for entry in spec["sources"]]
    for entry in sources:
        entry["defines"] = [*entry.get("defines", []), *spec.get("per_source_defines", {}).get(str(entry["path"]), [])]
    before = {str(Path(s["path"]).resolve()): digest(s["path"]) for s in sources}
    for include in spec.get("provenance_files", []):
        before[str(Path(include).resolve())] = digest(include)
    before[str(Path(__file__))] = digest(__file__)
    for support in (COMMON / "benchmark_runtime.h", COMMON / "layout.py",
                    Path(__file__).with_name("fp64_isa.py"), Path(__file__).with_name("fp64_memory.py"),
                    ROOT / "workloads/runtime/bin2words.py"):
        before[str(support)] = digest(support)
    objects, commands, functions, lowerings, frames = [], [], set(), {}, []
    for index, entry in enumerate(sources):
        source = Path(entry["path"])
        local_march = ("rv32ifdv_zicsr_zmmul" if core == "rvv" and
                       (entry.get("vector") or str(source) in spec.get("vector_sources", [])) else march)
        name = f"{index:03d}_{source.stem}"
        obj, asm = directory / (name + ".o"), directory / (name + ".s")
        local = [*flags, "-march=" + local_march, *[f"-D{x}" for x in entry.get("defines", [])], *entry.get("flags", [])]
        if source.suffix in (".cc", ".cpp", ".cxx"):
            local += ["-std=c++17", "-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics"]
        if source.suffix.lower() == ".s":
            commands.append(run([clang, *local, "-c", source, "-o", obj], directory / (name + ".log"), timeout))
        else:
            commands.append(run([clang, *local, "-S", source, "-o", asm], directory / (name + ".log"), timeout))
            if core == "carillon":
                original = asm.read_text()
                transformed, count = lower_unsigned_loads(original)
                if any(count.values()):
                    (directory / (name + ".original.s")).write_text(original)
                    asm.write_text(transformed)
                    lowerings[name] = count
            commands.append(run([clang, "--target=riscv32-unknown-elf", "-march=" + local_march,
                                 "-mabi=ilp32d", "-mno-relax", "-c", asm, "-o", obj],
                                directory / (name + "_assemble.log"), timeout))
        objects.append(obj)
        functions |= object_functions(obj, prefix)
    functions.add("_start")
    elf = directory / "program.elf"
    commands.append(run([prefix + "gcc", "-march=" + march, "-mabi=ilp32d", "-nostdlib",
                         "-static", "-no-pie", *REPRODUCIBLE_LINK, "-Wl,--no-relax",
                         "-Wl,--no-check-sections", "-Wl,--gc-sections",
                         "-Wl,-u,bench_participants", "-Wl,-u,bench_guard_pattern", "-Wl,-u,bench_barrier_generation",
                         "-Wl,-Map," + str(directory / "program.map"),
                         "-Wl,-T," + str(files["linker"]), *objects,
                         *spec.get("link_flags", []), "-o", elf], directory / "link.log", timeout))
    # A reference scalar framework on RVV must not be required to contain
    # vector FMA. Actual scalar/vector FP64 operations are counted explicitly.
    linked_functions = object_functions(elf, prefix)
    proposed_callbacks = dict(spec.get("callbacks", {}))
    callbacks = {caller: [name for name in targets if name in linked_functions]
                 for caller, targets in proposed_callbacks.items() if caller in linked_functions}
    callbacks = {caller: targets for caller, targets in callbacks.items() if targets}
    if spec.get("constructors"):
        constructors = constructor_callbacks(elf, prefix)
        if not constructors:
            raise ValueError("Constructors enabled but linked array empty; disable the runtime call path")
        callbacks["official_run_constructors"] = constructors
    audit = audit_elf(elf, core, require_fp64=False, allowed_functions=functions,
                      allowed_integer_helpers=functions & INTEGER_HELPERS,
                      allowed_indirect_calls=callbacks,
                      allowed_noreturn_functions=linked_functions & {"exit", "_Exit", "abort", "official_longjmp", "official_platform_fail"},
                      allowed_fp64_conversion_helpers=spec.get("fp64_conversion_helpers", []))
    arithmetic = {name: count for name, count in audit["instruction_counts"].items()
                  if name in ("fadd.d", "fsub.d", "fmul.d", "fdiv.d", "fsqrt.d", "fmadd.d", "vfmacc.vv", "vfmacc.vf")}
    if not arithmetic:
        raise ValueError("Official numerical image contains no actual FP64 arithmetic")
    memory = audit_memory_sections(elf, layout)
    for tool, args, filename in (("nm", ["-n"], "symbols.txt"), ("objdump", ["-d"], "disassembly.txt")):
        commands.append(run([prefix + tool, *args, elf], directory / filename, timeout))
    check_image_isa(directory / "disassembly.txt", core)
    for report in directory.glob("*.su"):
        for row in report.read_text().splitlines():
            fields = row.rsplit("\t", 2)
            if len(fields) != 3 or fields[2] != "static":
                raise ValueError(f"Unbounded/dynamic frame in {report}: {row}")
            frames.append({"source_function": fields[0], "bytes": int(fields[1])})
    if not frames or max(row["bytes"] for row in frames) > layout["usable_stack_bytes"]:
        raise ValueError("Missing frame accounting or one frame exceeds the private stack")
    # The one image of the main memory: every loaded section at its address.
    binary = directory / "main.bin"
    commands.append(run([prefix + "objcopy", "-O", "binary", elf, binary], directory / "main_objcopy.log", timeout))
    commands.append(run([sys.executable, ROOT / "workloads/runtime/bin2words.py", binary, directory / "main.hex",
                         hex(layout["main_bytes"])], directory / "main_image.log", timeout))
    if {name: digest(name) for name in before} != before:
        raise ValueError("Source changed during official program compilation")
    save(directory / "isa_audit.json", audit)
    save(directory / "memory_audit.json", memory)
    record = {"status": "BUILT_NOT_EXECUTED", "core": core, "memory_layout": layout,
              "commands": commands, "source_sha256": before, "port_metadata": spec.get("metadata", {}),
              "isa_audit": audit, "memory_audit": memory, "fp64_instructions": arithmetic,
              "source_callback_contract": proposed_callbacks, "linked_callback_contract": callbacks,
              "carillon_unsigned_load_lowering": lowerings, "stack_frames": frames,
              "stack_method": "Per-function static sizes plus runtime canary/high-water; recursive call-depth proof is separate, not a summed-frame claim",
              "tool_versions": {tool: subprocess.check_output([tool, "--version"], text=True).splitlines()[0]
                                for tool in (clang, prefix + "gcc", prefix + "objcopy", prefix + "nm")},
              "artifact_sha256": {p.name: digest(p) for p in (elf, directory / "main.hex",
                                                               directory / "symbols.txt", files["linker"], files["config"])}}
    save(directory / "compiler_manifest.json", record)
    return directory
