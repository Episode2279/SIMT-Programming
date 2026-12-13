"""Target images of the classic FP32 kernels and of standalone assembly tests.

GEMM/reduction/FMA (`compile_case`) and stable softmax (`compile_softmax`) use
small exactly representable data, so host oracles are independent of the
kernels; each image also gets a deliberately corrupted copy (one data word) for
negative controls. Sizes come from the case name (gemm64, reduce65536, softmax16384, ...).

Main memory (workloads/runtime/common/layout.py, main_memory_map): one address space
and one image (main.hex, the words of [0, main_bytes)). The code and its read-only
data sit in the 64 KiB code region from address 0; the data region starts at
DATA_BASE (a multiple of its size, memory.data_bytes). A 64 KiB data region uses
tests/link.ld; a larger one places the data 64 KiB above DATA_BASE, above the MMIO
hole (DATA_BASE + 0xffc0 .. 0xffff, tohost at DATA_BASE + 0xfff8), and the
32 x 512 B thread stacks at the top of the data region, as the common runtime does.
"""
import math
from pathlib import Path
import re
import struct
import sys

from tools.lib.repo import ROOT, run
from tools.lib.tcdm_config import PRIVATE_MAPPINGS as PRIVATE_TCDM_MAPPINGS, tcdm_source_lanes

# Every link of a RISC-V image or test program adds these flags. No build id; and the compiler keeps its
# intermediate files next to the output under names derived from it (-save-temps=obj). An assembly source
# has no FILE symbol of its own, so the linker adds one with the name of its object file, which is a random
# temporary name otherwise: the same sources would give a different ELF on every build. With the flags the
# same sources and tools give the same ELF (tests/assumption1/test_image_reproducibility.py).
REPRODUCIBLE_LINK = ("-Wl,--build-id=none", "-save-temps=obj")


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def dataset(kind, size):
    # Small dyadic values: every product and accumulated sum is exactly FP32.
    # Integer reference arithmetic is independent of the target kernel.
    count = size if kind == 0 else size * size
    ai = [((i * 7 + i // 5) % 17) - 8 for i in range(count)]
    bi = [((i * 11 + i // 7) % 19) - 9 for i in range(count)]
    ci = [(i % 13) - 6 for i in range(count)]
    if kind == 0:
        ref = [(ai[i] * bi[i] + 4 * ci[i]) / 16 for i in range(count)]
    else:
        ref = [sum(ai[r * size + k] * bi[k * size + c] for k in range(size)) / 16
               for r in range(size) for c in range(size)]
    return ai, bi, ci, ref


PROBE_REPS = 256


def probe_reference(n, rows):
    """vfmacc.vf probe: output[r][c] = PROBE_REPS * a[r] * b[c] for r < rows, with a = ai/4 and b = bi/4 of
    dataset(0, n); every partial sum is a multiple of 1/16 below 2^11, so exact in FP32."""
    ai, bi = dataset(0, n)[:2]
    return [PROBE_REPS * ai[r] * bi[c] / 16 for r in range(rows) for c in range(n)]


def gather_dataset(n=1024):
    """GATHER1024: out[i] = c[i] + a[perm[i]]*b[i] on the dyadic data of dataset(0, n), so every
    result is exact in FP32. perm is a fixed pseudo-random permutation (an LCG Fisher-Yates
    shuffle, independent of the Python version)."""
    ai, bi, ci, _ = dataset(0, n)
    perm, state = list(range(n)), 20261103
    for i in range(n - 1, 0, -1):
        state = (state * 1103515245 + 12345) % 2**31
        j = state % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    ref = [(ai[perm[i]] * bi[i] + 4 * ci[i]) / 16 for i in range(n)]
    return ai, bi, ci, perm, ref


def inputs(n):
    # Bounded but not pre-shifted: the kernel must compute and subtract the max.
    return [((i*37+i//7)%129-64)/16 for i in range(n)]


def reference(values):
    maximum=max(values)
    exps=[math.exp(x-maximum) for x in values]
    total=math.fsum(exps)
    return [x/total for x in exps]


def softmax_bound(harness):
    """(rtol, atol) of the error bound with which a softmax harness (daily_softmax.c, llvm/harness.c) checks each
    output against its expected value: |output - expected| <= expected*rtol + atol."""
    found = re.search(r"check_rtol\s*=\s*([0-9.eE+-]+)f\s*,\s*check_atol\s*=\s*([0-9.eE+-]+)f", Path(harness).read_text())
    if not found:
        raise ValueError(f"No softmax error bound in {harness}")
    return float(found[1]), float(found[2])


def softmax_negative_word(word, harness):
    """The expected word of a softmax negative control: the reference doubled (exponent + 1). It is finite and
    positive, so the non-finite guard passes it and the error bound must reject it: an output within the bound
    of the true reference (at most reference*(1 + rtol) + atol) is still farther from the doubled value than
    that value's bound."""
    rtol, atol = softmax_bound(harness)
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    doubled = word + (1 << 23)
    bad = struct.unpack("<f", struct.pack("<I", doubled))[0]
    if not (value > 0 and math.isfinite(bad) and bad == 2 * value):
        raise ValueError(f"softmax reference 0x{word:08x} cannot be doubled exactly")
    if not 2 * value - (value * (1 + rtol) + atol) > bad * rtol + atol:
        raise ValueError(f"softmax reference 0x{word:08x}: the doubled value lies within the error bound")
    return doubled


# The legacy region size: the code region of every kernel image and the data region of tests/link.ld.
LEGACY_DMEM = 0x10000
CODE_BYTES = LEGACY_DMEM
# The scalar and vector ISA the RVV core implements (I, Zmmul, F, D, V, Zicsr: no division, no A or C),
# and the scalar ISA of GPU, Carillon and MIMD images (I, Zmmul, F, Zicsr).
RVV_MARCH = "rv32ifdv_zicsr_zmmul"
SCALAR_MARCH = "rv32if_zicsr_zmmul"

# Image guard, shared by all cores. Every core implements RV32I (FENCE included) with Zmmul (multiply only: no
# core has an integer divider), F and D, Zicsr, and the project's instructions on custom-0, custom-1 and OP-FP;
# no core implements A or C; the SPMD cores add Zifencei, the RVV core adds V (and has no Zifencei).
ISA_CORES = ("rvv", "gpu", "carillon", "mimd")
_INSTRUCTION_LINE = re.compile(r"^\s*([0-9a-f]+):\t([0-9a-f]{8}|[0-9a-f]{4}) +\t(\S+)", re.M)
_DATA_DIRECTIVES = (".word", ".byte", ".short", ".half", ".long", ".dword", ".2byte", ".4byte", ".8byte")


def outside_isa(word, core):
    """Why a 32-bit instruction word lies outside the ISA of core (None: it is inside). Instruction
    classes are told apart by the major opcode, the function fields of OP and of the immediate shifts,
    and the width field of the FP/vector memory instructions; which F, D or V instructions and which
    CSRs a hardware configuration implements is not judged here."""
    opcode, funct3, funct7 = word & 0x7f, (word >> 12) & 7, word >> 25
    if opcode == 0x33:
        if funct7 == 0x01:
            return None if funct3 < 4 else "M division: the cores implement Zmmul, not DIV/DIVU/REM/REMU"
        if funct7 == 0x00 or (funct7 == 0x20 and funct3 in (0, 5)):
            return None
        return "OP encoding outside RV32I and Zmmul"
    if opcode == 0x13:
        if (funct3 == 1 and funct7 != 0x00) or (funct3 == 5 and funct7 not in (0x00, 0x20)):
            return "immediate shift outside RV32I"
        return None
    if opcode in (0x07, 0x27):
        if funct3 in (2, 3):
            return None
        if funct3 in (0, 5, 6, 7):
            return None if core == "rvv" else "vector memory instruction on a core without V"
        return "FP memory width outside F and D"
    if opcode == 0x57:
        return None if core == "rvv" else "vector instruction on a core without V"
    if opcode == 0x2f:
        return "A extension"
    if opcode == 0x0f:
        # MISC-MEM: FENCE (every core), FENCE.I (Zifencei: the SPMD cores; the RVV core does not implement it).
        if funct3 == 0:
            return None
        if funct3 == 1:
            return "FENCE.I: the RVV core does not implement Zifencei" if core == "rvv" else None
        return "MISC-MEM encoding outside FENCE and FENCE.I"
    if opcode in (0x37, 0x17, 0x6f, 0x67, 0x63, 0x03, 0x23, 0x73, 0x43, 0x47, 0x4b, 0x4f, 0x53, 0x0b, 0x2b):
        return None
    return "major opcode outside the ISA"


def check_image_isa(disassembly, core):
    """Fails when the disassembly of a final image (GNU objdump -d, with or without aliases; a path or the
    text) holds an instruction outside the ISA of core, whatever brought it in: compiled code, assembly,
    or a member of a linked library. The encoding is judged (outside_isa), not the mnemonic: objdump
    prints an instruction that the image's own -march attribute does not cover as .insn, and one of a
    linked object built for another -march under its name. A 16-bit parcel is a compressed instruction.
    Words that the assembler marked as data (.word and the like: constants in the text, the custom
    instructions written that way, the deliberately illegal words of directed tests) are no
    instructions of the image and are skipped."""
    if core not in ISA_CORES:
        raise ValueError(f"Unknown core {core!r}")
    is_path = hasattr(disassembly, "read_text")
    for address, raw, mnemonic in _INSTRUCTION_LINE.findall(disassembly.read_text() if is_path else disassembly):
        if mnemonic in _DATA_DIRECTIVES:
            continue
        reason = "compressed instruction: no core implements C" if len(raw) == 4 else outside_isa(int(raw, 16), core)
        if reason:
            raise RuntimeError(f"{disassembly if is_path else 'image'}: instruction outside the ISA of {core} at "
                               f"{address}: {raw} {mnemonic} ({reason})")


# Software integer division. No core has an integer divider, so a program that divides by a variable calls
# the compiler's helpers (__divsi3, __udivsi3, __modsi3, __umodsi3, their 64-bit forms). The installed GNU
# toolchain is a Linux RV64 one without an RV32 multilib: its libgcc cannot be linked into an RV32 image
# (the linker refuses it), and it ships no ar. The helpers therefore come from the reviewed source of the
# official runtime, compiled for the image's ABI as plain RV32I (as that source requires) and packed here.
INTEGER_HELPERS_SOURCE = ROOT/"workloads/runtime/official/integer_helpers.c"


def integer_runtime(d, prefix, abi="ilp32f"):
    """The static library d/libdlpint.a of the software integer helpers; returns its path as a link
    argument. The linker takes its one member only when the image calls a helper, so an image that
    needs none is byte for byte what it is without the library."""
    base = {"ilp32f": "rv32if_zicsr", "ilp32d": "rv32ifd_zicsr"}[abi]
    obj, library = d/"dlpint.o", d/"libdlpint.a"
    run([prefix+"gcc", "-march="+base, "-mabi="+abi, "-O1", "-ffreestanding", "-fno-builtin", "-fno-pic", "-fno-pie",
         "-I", str(INTEGER_HELPERS_SOURCE.parent), "-c", str(INTEGER_HELPERS_SOURCE), "-o", str(obj)],
        d/"dlpint_compile.log")
    run([prefix+"nm", "-g", "--defined-only", str(obj)], d/"dlpint_symbols.txt")
    symbols = re.findall(r"^[0-9a-f]+ [A-Z] (\S+)$", (d/"dlpint_symbols.txt").read_text(), re.M)
    if "__divsi3" not in symbols:
        raise RuntimeError(f"Integer helpers missing from {obj}")
    # A GNU ar archive of the one object with its symbol index (the "/" member: count, one member offset
    # per symbol, the names), fixed dates and owners.
    def header(name, size):
        return f"{name:<16}{0:<12}{0:<6}{0:<6}{'644':<8}{size:<10}`\n".encode()
    names = b"".join(s.encode() + b"\0" for s in symbols)
    size = 4 + 4 * len(symbols) + len(names)
    member = 8 + 60 + size + size % 2
    data = obj.read_bytes()
    library.write_bytes(b"!<arch>\n" + header("/", size) + struct.pack(f">{len(symbols) + 1}I", len(symbols),
                                                                        *[member] * len(symbols))
                        + names + b"\n" * (size % 2) + header(obj.name + "/", len(data)) + data + b"\n" * (len(data) % 2))
    return str(library)


# ---------------------------------------------------------------------------------------------------------
# Stack bound of an image: the deepest call chain of the linked image from its entry point _start, every
# function counted with its frame from the compiler's stack-usage reports (-fstack-usage: the *.su files in the
# image directory). The call graph comes from the instruction words of the final disassembly (objdump -d), so it
# covers the start code, every linked library member and both passes of a two-pass image: JAL and the
# AUIPC + JALR pair are direct transfers to their target; a branch, jump or call into another function and the
# fall-through into the next function (a function that does not end in an unconditional jump) are edges of the
# graph; a tail transfer is counted as a call (an upper bound). Rejected, because no static bound exists: an
# indirect call or jump (JALR that is not a return or an AUIPC pair), recursion, a frame the report calls dynamic
# without a bound, and a function without a report that writes sp other than by addi sp, sp, imm (a function
# without a report, e.g. assembly, is counted with the sum of its sp decrements). The entry point sets sp: its
# sp writes are the stack set-up, not a frame. A clone's report carries the symbol name without its numeric
# suffix (f.constprop for f.constprop.0); reports of one name are merged by their largest frame.
_FUNCTION_LINE = re.compile(r"^([0-9a-f]+) <([^>]+)>:$", re.M)
_WORD_LINE = re.compile(r"^\s*([0-9a-f]+):\t([0-9a-f]{8}) ", re.M)


def _writes_x(w):
    """Whether the 32-bit instruction w writes its integer destination register rd: RV32I and Zicsr, the FP
    compares, conversions and moves to an integer register, vsetvl* and the vector moves/counts to an
    integer register; custom opcodes count as writing rd."""
    opcode, funct3 = w & 0x7f, (w >> 12) & 7
    if opcode in (0x03, 0x13, 0x17, 0x33, 0x37, 0x67, 0x6f, 0x0b, 0x2b, 0x5b, 0x7b):
        return True
    if opcode == 0x73:
        return funct3 != 0
    if opcode == 0x53:
        return w >> 25 in (0x50, 0x51, 0x60, 0x61, 0x70, 0x71)
    if opcode == 0x57:
        return funct3 == 7 or (funct3 == 2 and w >> 26 == 0x10)
    return False


def _stack_frames(d):
    """Frame bytes by function name from the stack-usage reports d/*.su."""
    reports = sorted(Path(d).glob("*.su"))
    if not reports:
        raise RuntimeError(f"Missing compiler stack report: {d}")
    frames = {}
    for report in reports:
        for line in report.read_text().splitlines():
            location, size, qualifier = line.split("\t")
            name = location.rsplit(":", 1)[1]
            if qualifier not in ("static", "dynamic,bounded"):
                raise RuntimeError(f"Unbounded stack frame of {name} ({qualifier}): {report}")
            frames[name] = max(frames.get(name, 0), int(size))
    return frames


def _code(disassembly):
    """Functions of an objdump -d listing in address order: (name, start, [(address, word)]) with the
    32-bit words of each (instructions and the words the assembler marked as data)."""
    functions = []
    for line in disassembly.splitlines():
        header = _FUNCTION_LINE.match(line)
        if header:
            functions.append((header[2], int(header[1], 16), []))
        elif functions and (word := _WORD_LINE.match(line)):
            functions[-1][2].append((int(word[1], 16), int(word[2], 16)))
    return sorted(functions, key=lambda f: f[1])


def _transfers(name, words, owner, index):
    """Successor functions of one function (indexes, see stack_bound) and the sum of its sp decrements, or
    RuntimeError for an indirect transfer. A sp write other than addi sp, sp, imm sets the third value."""
    successors, decrements, other_sp_write = set(), 0, None
    previous = None
    for pc, w in words:
        opcode, rd, funct3, rs1 = w & 0x7f, (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31
        target = None
        if opcode == 0x6f:                                  # JAL
            target = pc + _signed(((w >> 31) & 1) << 20 | ((w >> 12) & 0xff) << 12 | ((w >> 20) & 1) << 11
                                  | ((w >> 21) & 0x3ff) << 1, 21)
        elif opcode == 0x67:                                # JALR
            if not (rd == 0 and rs1 == 1 and w >> 20 == 0):  # not a return
                if previous is None or previous[1] & 0x7f != 0x17 or (previous[1] >> 7) & 31 != rs1 \
                        or previous[0] != pc - 4:
                    raise RuntimeError(f"Indirect {'call' if rd else 'jump'} at {pc:#x} in {name}: the stack bound "
                                       f"needs a static call graph")
                target = previous[0] + _signed(previous[1] & 0xfffff000, 32) + _signed(w >> 20, 12)
        elif opcode == 0x63:                                # branches
            target = pc + _signed(((w >> 31) & 1) << 12 | ((w >> 7) & 1) << 11 | ((w >> 25) & 0x3f) << 5
                                  | ((w >> 8) & 0xf) << 1, 13)
        if target is not None:
            callee = owner(target)
            if callee is None:
                raise RuntimeError(f"Transfer at {pc:#x} in {name} to {target:#x}, outside the code")
            if callee == index and opcode != 0x63 and rd != 0:
                raise RuntimeError(f"Recursive call at {pc:#x} in {name}: no static stack bound")
            if callee != index:
                successors.add(callee)
        if rd == 2 and _writes_x(w):
            if opcode == 0x13 and funct3 == 0 and rs1 == 2:
                decrements += max(0, -_signed(w >> 20, 12))
            elif other_sp_write is None:
                other_sp_write = pc
        previous = (pc, w)
    return successors, decrements, other_sp_write


def stack_bound(d, limit, entry="_start"):
    """The deepest call chain of the image in directory d (disassembly.txt and the *.su reports) in bytes;
    RuntimeError when it exceeds limit (the per-thread stack of the image) or has no static bound. Writes the
    chain to d/stack.json."""
    import bisect
    import json
    frames = _stack_frames(d)
    functions = _code((Path(d) / "disassembly.txt").read_text())
    starts = [start for _, start, _ in functions]
    ends = [starts[i + 1] if i + 1 < len(functions) else (f[2][-1][0] + 4 if f[2] else f[1])
            for i, f in enumerate(functions)]

    def owner(address):
        i = bisect.bisect_right(starts, address) - 1
        return i if i >= 0 and address < ends[i] else None

    memo, path = {}, []

    def chain(i):
        if i in memo:
            return memo[i]
        name, _, words = functions[i]
        if i in path:
            raise RuntimeError("Recursive call chain " + " -> ".join(functions[j][0] for j in path[path.index(i):])
                               + f" -> {name}: no static stack bound")
        successors, decrements, other_sp_write = _transfers(name, words, owner, i)
        last = words[-1][1] if words else None
        if last is not None and not (last & 0x7f in (0x67, 0x6f) and (last >> 7) & 31 == 0) and \
                i + 1 < len(functions) and starts[i + 1] == words[-1][0] + 4:
            successors.add(i + 1)                           # falls through into the next function
        key = re.sub(r"(\.\d+)+$", "", name)
        if key in frames:
            frame = frames[key]
        elif name == entry:
            frame = 0
        elif other_sp_write is not None:
            raise RuntimeError(f"{name} has no stack-usage report and writes sp at {other_sp_write:#x}: no "
                               f"static stack bound")
        else:
            frame = decrements
        path.append(i)
        deepest = max((chain(j) for j in sorted(successors)), default=(0, ()), key=lambda c: c[0])
        path.pop()
        memo[i] = (frame + deepest[0], ((name, frame),) + deepest[1])
        return memo[i]

    roots = [i for i, f in enumerate(functions) if f[0] == entry]
    if len(roots) != 1:
        raise RuntimeError(f"Missing or repeated entry point {entry}: {Path(d) / 'disassembly.txt'}")
    bound, links = chain(roots[0])
    (Path(d) / "stack.json").write_text(json.dumps({"bound_bytes": bound, "limit_bytes": limit, "chain": [
        {"function": name, "frame_bytes": frame} for name, frame in links]}, indent=2) + "\n")
    if bound > limit:
        raise RuntimeError(f"Stack bound {bound} B exceeds the {limit}-byte per-thread stack: deepest call chain "
                           + " -> ".join(f"{name} ({frame} B)" for name, frame in links) + f" ({d})")
    return bound


# scaling_start.s and the LLVM harness give each of up to 32 threads THREAD_STACK_BYTES below __stack_top.
THREAD_STACK_BYTES = 512
STACK_REGION = 32 * THREAD_STACK_BYTES
LARGE_LINK = """/* Generated: one main memory; code region of {code} bytes from 0, data region of {data} bytes at
   0x{base:08x}. Data above the MMIO hole of the data region, thread stacks at its top. */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY {{
  CODE (rx)  : ORIGIN = 0x00000000, LENGTH = {code}
  DATA (rwx) : ORIGIN = 0x{start:08x}, LENGTH = {length}
}}

SECTIONS {{
  .text : {{
    *(.init)
    *(.text*){text_rodata}
  }} > CODE

  .data : ALIGN(16) {{
    __data_start = .;
    {data_rodata}*(.data*) *(.sdata*)
    __data_end = .;
  }} > DATA

  .bss (NOLOAD) : ALIGN(4) {{
    __bss_start = .;
    *(.bss*) *(.sbss*) *(COMMON)
    __bss_end = .;
  }} > DATA

  PROVIDE(uart_tx  = 0x{uart:08X});
  PROVIDE(fromhost = 0x{fromhost:08X});
  PROVIDE(tohost   = 0x{tohost:08X});

  __stack_top = 0x{top:08x};
  __stack_stride = 0x00000200;
}}
"""


def _layout(d, dmem_bytes, legacy_script, rodata_in_dmem, code_bytes=CODE_BYTES):
    """Link script, address of the first data-region image byte, and the lowest stack address."""
    from workloads.runtime.common.layout import main_memory_map
    if dmem_bytes & (dmem_bytes - 1) or not LEGACY_DMEM <= dmem_bytes <= 1 << 20:
        raise ValueError("data_bytes must be a power of two from 64 KiB to 1 MiB")
    m = main_memory_map(code_bytes, dmem_bytes)
    base = m["data_base"]
    if dmem_bytes == LEGACY_DMEM and code_bytes == CODE_BYTES:
        return legacy_script, base, base + 0xffc0 - STACK_REGION
    script = d/"link.ld"
    script.write_text(LARGE_LINK.format(code=code_bytes, data=dmem_bytes, base=base, start=base + LEGACY_DMEM,
                                        length=dmem_bytes - LEGACY_DMEM - STACK_REGION, top=base + dmem_bytes,
                                        uart=m["uart_tx"], fromhost=m["fromhost"], tohost=m["tohost"],
                                        text_rodata="" if rodata_in_dmem else "\n    *(.rodata*)",
                                        data_rodata="*(.rodata*) *(.srodata*) " if rodata_in_dmem else ""))
    return script, base + LEGACY_DMEM, base + dmem_bytes - STACK_REGION


def main_image(elf, d, prefix, main_bytes, name="main"):
    """The one image of a program: every loaded section of the ELF at its address (one objcopy),
    as the words of [0, main_bytes) in d/<name>.hex."""
    run([prefix+"objcopy","-O","binary",str(elf),str(d/f"{name}.bin")],d/f"{name}_objcopy.log")
    run([sys.executable,str(ROOT/"workloads/runtime/bin2words.py"),str(d/f"{name}.bin"),str(d/f"{name}.hex"),
         hex(main_bytes)],d/f"{name}_image.log")
    return d/f"{name}.hex"


def _export(d, prefix, dmem_bytes=LEGACY_DMEM, data_start=0, code_bytes=CODE_BYTES):
    from workloads.runtime.common.layout import main_memory_map
    main_image(d/"program.elf", d, prefix, main_memory_map(code_bytes, dmem_bytes)["main_bytes"])


# ---------------------------------------------------------------------------------------------------------
# Measurement convention (warmup): where the measured window of a kernel image starts.
#   "none"   one pass: the window starts with a cold instruction cache (the image of every earlier result).
#   "dummy"  two passes of the same code (tests/assumption1/kernel_warmup.h): the kernel first runs on a separate
#            dummy data set between scratch markers, then on the real data set between the measurement
#            markers. The window starts with the kernel's code in the instruction cache and with no word of
#            the real data set touched.
# The dummy problem has the shape of the real one: every trip count, stride and tile size stays a compile-time
# constant shared by both passes, so the loops of a two-pass image are those of the one-pass image, and only
# the base addresses of the kernel's arrays are parameters. Its storage is one region of the size of the
# largest array the kernel touches, which all its arrays alias (the warm-up results are never checked), plus
# valid copies of the tables that steer addresses or control flow (gather offsets, forest features, partition,
# CSR and chain tables). The region, the tables, the scratch markers and the pass table are objects of
# warmup_align bytes (or a multiple) in the .warmup section at the end of .data: with warmup_align at least the
# span of one data-cache line in every bank (BANKS lines) they share no cache line and no bank slice with the real
# data. The real data keep the layout of the one-pass image
# (link_image). WARMUP_ALIGN is the default and the minimum (64-byte lines in four banks span 256 bytes).
WARMUP_MODES = ("dummy", "none")
WARMUP_ALIGN = 256


class WarmupDoesNotFit(RuntimeError):
    """The two-pass image does not fit the data memory (its one-pass image does): the dummy data set needs the
    size of the largest array of the kernel."""


def _collision(message, warm_record):
    """The data/stack collision error of a builder: WarmupDoesNotFit for a two-pass image."""
    return WarmupDoesNotFit(message + " (with the dummy data set of the warm-up pass)") if warm_record else \
        RuntimeError(message)


def _dummy_values(count, salt):
    """Small dyadic values k/4, |k| <= 8, like the real inputs (no oracle looks at the dummy results)."""
    return [(((i * 5 + salt) % 17) - 8) / 4 for i in range(count)]


def _dummy_offsets(count):
    """Byte offsets of a fixed permutation of count words (the gather kernels' index array)."""
    perm, state = list(range(count)), 20261116
    for i in range(count - 1, 0, -1):
        state = (state * 1103515245 + 12345) % 2**31
        j = state % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return [4 * x for x in perm]


WARMUP_LINK = """    /* Dummy data set of a two-pass image (tests/assumption1/kernel_warmup.h): whole blocks of {align}
       bytes after the real data, then the pad that keeps the block phase of everything that follows. */
    __kernel_data_end = .;
    *(.warmup)
    . += ALIGN(__kernel_data_end, {word}) % {align};
"""


def warmup_header(arrays, align=WARMUP_ALIGN):
    """data.h lines of a two-pass image and the record of its dummy data set.

    arrays: (parameter type, name, words, table values or None) of every array of data.h the kernel reads or
    writes, in parameter order; the kernel's parameter of that name shadows the global array. An array with
    table values gets a copy of its own (a uint32_t table); every other array aliases the shared float region
    (dummy values), whose size is that of the largest of them. align: block size of the warm-up objects (a
    power of two, at least WARMUP_ALIGN)."""
    if type(align) is not int or align < WARMUP_ALIGN or align & (align - 1):
        raise ValueError(f"warmup_align must be a power of two of at least {WARMUP_ALIGN} bytes")
    if any(count < 1 or (values is not None and len(values) != count) for _, _, count, values in arrays):
        raise ValueError(f"dummy arrays need a positive size and complete tables: {[a[:3] for a in arrays]}")
    aliased = {name: count for _, name, count, values in arrays if values is None}
    tables = {name: values for _, name, _, values in arrays if values is not None}
    region = max(aliased.values(), default=1)
    members = [f"    float region[{region}];", *[f"    uint32_t {name}[{len(v)}];" for name, v in tables.items()]]
    inits = ["    .region = {" + ",".join(float(v).hex() + "f" for v in _dummy_values(region, 3)) + "},",
             *[f"    .{name} = {{" + ",".join(str(int(x)) for x in v) + "}," for name, v in tables.items()]]
    fields = [f"F({ptype}, {name})" for ptype, name, _, _ in arrays]
    warm = [f"kernel_dummy.{name}" if name in tables else "kernel_dummy.region" for _, name, _, _ in arrays]
    lines = ["// Warm-up pass (tests/assumption1/kernel_warmup.h): the dummy data set and the data-set records of the",
             "// warm-up pass and of the measured pass. KERNEL_ONE_PASS: the builder's one-pass twin (layout reference).",
             "#ifndef KERNEL_ONE_PASS",
             f"#define KERNEL_WARMUP_ALIGN {align}",
             "static struct {", *members,
             "} __attribute__((aligned(KERNEL_WARMUP_ALIGN))) kernel_dummy __attribute__((section(\".warmup\"))) = {",
             *inits, "};",
             "#define KERNEL_SET_FIELDS(F) " + " ".join(fields),
             "#define KERNEL_SET_WARM " + ", ".join(warm),
             "#define KERNEL_SET_REAL " + ", ".join(name for _, name, _, _ in arrays),
             "#endif"]
    record = {"aliased_arrays": aliased, "region_words": region,
              "tables": {name: len(v) for name, v in tables.items()},
              "bytes": 4 * (region + sum(len(v) for v in tables.values())), "align_bytes": align}
    return lines, record


def check_dummy_covers(d, record):
    """Every array of data.h but the oracle (expected) is a field of the pass record, so the kernel reaches
    no real array through its global name in the warm-up pass."""
    declared = {name for line in re.findall(r"^(?:float|uint32_t) .*$", (d/"data.h").read_text(), re.M)
                for name in re.findall(r"\b(\w+)\[\d+\]", line)} - {"expected"}
    fields = set(record["aliased_arrays"]) | set(record["tables"])
    if declared != fields:
        raise RuntimeError(f"dummy data set does not cover data.h: missing {sorted(declared - fields)}, "
                           f"extra {sorted(fields - declared)}")


def _data_objects(symbols_text):
    """Objects of the data memory in address order, from nm -n: (initialized, uninitialized) name lists and
    the address of every data symbol. Symbols of the link script (__name) are not objects."""
    rows = [(int(address, 16), kind, name) for address, kind, name in
            re.findall(r"^([0-9a-f]+) ([BbDdGgSs]) (\S+)$", symbols_text, re.M)]
    order = lambda kinds: [name for _, kind, name in rows if kind in kinds and not name.startswith("__")]
    return order("DdGg"), order("BbSs"), {name: address for address, _, name in rows}


def warmup_link_script(text, align, word, data=(), bss=()):
    """A link script with the .warmup blocks after the real data of .data and the pad that keeps the block
    phase of what follows (word: the alignment of the .data end in the original script), and, when given, the
    real data objects of .data and .bss in the order of the one-pass twin (input sections of -fdata-sections)."""
    anchor = "*(.data*) *(.sdata*)"
    if text.count(anchor) != 1 or text.count("*(.bss*)") != 1:
        raise RuntimeError("unexpected link script for a two-pass image")
    head, tail = text.split(anchor)
    line_end = tail.index("\n") + 1
    ordered = "".join(f"*(.data.{name}) *(.sdata.{name}) " for name in data)
    text = (head + ordered + anchor + tail[:line_end] + WARMUP_LINK.format(align=align, word=word)
            + tail[line_end:])
    return text.replace("*(.bss*)", "".join(f"*(.bss.{name}) *(.sbss.{name}) " for name in bss) + "*(.bss*)")


def link_image(d, command, script, prefix, record=None):
    """Compile and link an image with the builders' gcc command (script: its link script; the command names it
    as -Wl,-T,<script>). record: the dummy-data record of a two-pass image, or None for a one-pass image.

    A two-pass image must lay out the real data set exactly as the one-pass image does, so that the only
    difference between the two conventions is the warm-up pass: the compiler orders the variables of a
    translation unit freely, and that order changes with the pass table. The builder therefore first links the
    one-pass twin of the same sources (KERNEL_ONE_PASS hides the warm-up lines of data.h), reads the order of
    its data objects, and links the two-pass image with one section per variable (-fdata-sections) and its own
    copy of the link script, which lists the real objects in that order and places the .warmup blocks after
    them (warmup_link_script). Checked afterwards: every initialized object has the twin's address, every
    uninitialized object the twin's offset in .bss, and .bss moved by whole blocks."""
    if record is None:
        run(command, d/"compile.log")
        return
    twin = [x for x in command if x != "-fstack-usage"]
    twin[twin.index("-o") + 1] = str(d/"one_pass.elf")
    twin = [x if not x.startswith("-Wl,-Map,") else "-Wl,-Map," + str(d/"one_pass.map") for x in twin]
    twin.insert(1, "-DKERNEL_ONE_PASS")
    run(twin, d/"one_pass_compile.log")
    run([prefix+"nm", "-n", str(d/"one_pass.elf")], d/"one_pass_symbols.txt")
    data, bss, twin_at = _data_objects((d/"one_pass_symbols.txt").read_text())
    text = warmup_link_script(Path(script).read_text(), record["align_bytes"], 4, data, bss)
    (d/"link_two_pass.ld").write_text(text)
    ordered = [x if x != "-Wl,-T," + str(script) else "-Wl,-T," + str(d/"link_two_pass.ld") for x in command]
    if ordered == command:
        raise RuntimeError("the gcc command does not name the link script")
    try:
        run([ordered[0], "-fdata-sections", *ordered[1:]], d/"compile.log")
    except RuntimeError:
        if re.search(r"will not fit in region|overflowed by", (d/"compile.log").read_text()):
            raise WarmupDoesNotFit(f"the two-pass image overflows the data memory: {d/'compile.log'}")
        raise
    run([prefix+"nm", "-n", str(d/"program.elf")], d/"two_pass_symbols.txt")
    _, _, at = _data_objects((d/"two_pass_symbols.txt").read_text())
    align = record["align_bytes"]
    shift = at["__bss_start"] - twin_at["__bss_start"]
    moved = [name for name in data if at.get(name) != twin_at[name]]
    moved += [name for name in bss if at.get(name) != twin_at[name] + shift]
    if moved or shift <= 0 or shift % align:
        raise RuntimeError(f"two-pass image does not keep the one-pass data layout (moved: {moved}, .bss shift "
                           f"{shift}): {d/'two_pass_symbols.txt'}")
    record["real_data_objects"] = len(data) + len(bss)
    record["bss_shift_bytes"] = shift
    for name in ("one_pass.elf", "one_pass.map"):
        (d/name).unlink()


def check_warmup_image(d, record):
    """Checks of a two-pass image after linking: kernel() exists once and is called from one site (both
    passes run the same code), and the dummy data set lies in .data after the real data, in blocks of its
    own. Writes warmup.json (the dummy problem and its size) into the image directory."""
    import json
    disassembly = (d/"disassembly.txt").read_text()
    functions = re.findall(r"^[0-9a-f]+ <(kernel(?:\.[\w.]+)?)>:$", disassembly, re.M)
    calls = re.findall(r"\tjalr?\t[^\n]*<(kernel(?:\.[\w.]+)?)>", disassembly)
    if len(functions) != 1 or len(calls) != 1:
        raise RuntimeError(f"two-pass image needs one kernel() with one call site; found functions {functions}, "
                           f"calls {calls}: {d/'disassembly.txt'}")
    # Data symbols only: the instruction memory has its own address space.
    symbols = {name: int(address, 16) for address, name in
               re.findall(r"^([0-9a-f]+) [BbDd] (\S+)$", (d/"symbols.txt").read_text(), re.M)}
    check_dummy_covers(d, record)
    own = ("kernel_dummy", "kernel_passes", "kernel_scratch_markers")
    if any(name not in symbols for name in own):
        raise RuntimeError(f"two-pass image without its warm-up objects: {d/'symbols.txt'}")
    align = record["align_bytes"]
    start, end, real_end = min(symbols[name] for name in own), symbols["__data_end"], symbols["__kernel_data_end"]
    # Whole blocks after the real data, then the link script's pad: what follows .data keeps its block phase.
    if (start % align or start - real_end >= align or not symbols["__data_start"] <= real_end <= start < end
            or (end - (real_end + 3) // 4 * 4) % align):
        raise RuntimeError(f"warm-up objects are not a block-aligned tail of .data: {d/'symbols.txt'}")
    inside = sorted(name for name, address in symbols.items()
                    if start <= address < end and name not in own and not name.startswith("__"))
    if inside:
        raise RuntimeError(f"objects of the real data set inside the warm-up blocks: {inside}")
    (d/"warmup.json").write_text(json.dumps({"warmup": "dummy", "warmup_section_bytes": end - start,
                                             "dummy": record}, indent=2) + "\n")


def require_one_pass(builder, warmup):
    """A builder of one-pass images only: reject a request for the two-pass image (WARMUP_MODES)."""
    if warmup not in WARMUP_MODES:
        raise ValueError(f"warmup must be one of {WARMUP_MODES}")
    if warmup != "none":
        raise ValueError(f"{builder} builds one-pass images only (warmup none), not warmup {warmup}")


def require_cold_cache(builder, warm_dcache):
    """A builder whose images do not load their data set into the data cache: reject simulation.warm_dcache."""
    if type(warm_dcache) is not bool:
        raise ValueError("warm_dcache must be boolean")
    if warm_dcache:
        raise ValueError(f"{builder} images do not load their data set into the data cache (simulation.warm_dcache)")


def _check_warmup_mode(warmup, core):
    if warmup not in WARMUP_MODES:
        raise ValueError(f"warmup must be one of {WARMUP_MODES}")
    # Carillon (archived) has no hardware barrier to bring its threads back together after the warm-up pass.
    if warmup == "dummy" and core == "carillon":
        raise ValueError("warmup dummy is implemented for rvv, gpu and mimd; carillon images are one-pass")


# simulation.warm_dcache: the image loads its data set into the data cache before every start marker
# (tests/assumption1/kernel_warmup.h KERNEL_WARM_SET), with the KERNEL_WARM_STACK_BYTES below main's stack pointer
# where kernel() and its callees keep their frames (the deepest chain below main of every image that accepts it is
# at most 48 B; the packed controls reach 128 B and keep a cold cache).
KERNEL_WARM_STACK_BYTES = 64


def warm_set_lines(header, skip=()):
    """The data.h line of an image with the data set in the data cache: KERNEL_WARM_SET(F) = F(name, words) for every
    array of data.h (header: its text) but the oracle and skip (arrays that the kernel neither reads nor writes)."""
    arrays = [(name, int(words)) for line in re.findall(r"^(?:float|uint32_t) .*$", header, re.M)
              for name, words in re.findall(r"\b(\w+)\[(\d+)\]", line) if name != "expected" and name not in skip]
    if not arrays:
        raise ValueError("an image with the data set in the data cache needs arrays in data.h")
    return ["#define KERNEL_WARM_SET(F) " + " ".join(f"F({name}, {words})" for name, words in arrays)]


def check_warm_stack(d):
    """An image with the data set in the data cache: the deepest call chain below main (d/stack.json of stack_bound)
    lies in the KERNEL_WARM_STACK_BYTES of stack that the warm-up loads, so the window makes no access to a cold
    stack line. Writes warm_dcache.json (the warmed arrays of data.h and the stack) into the image directory: the
    image's record that it loads its data set into the data cache."""
    import json
    chain = json.loads((Path(d) / "stack.json").read_text())["chain"]
    names = [link["function"] for link in chain]
    below = sum(link["frame_bytes"] for link in chain[names.index("main") + 1:]) if "main" in names else None
    if below is None or below > KERNEL_WARM_STACK_BYTES:
        raise RuntimeError(f"the warm-up of the data cache loads {KERNEL_WARM_STACK_BYTES} B of stack below main; the "
                           f"call chain below main needs {below} B: {Path(d) / 'stack.json'}")
    warmed = re.search(r"^#define KERNEL_WARM_SET\(F\) (.*)$", (Path(d) / "data.h").read_text(), re.M)
    if not warmed:
        raise RuntimeError(f"an image with the data set in the data cache needs KERNEL_WARM_SET in {Path(d) / 'data.h'}")
    (Path(d) / "warm_dcache.json").write_text(json.dumps({
        "warm_dcache": True, "arrays": dict((name, int(words)) for name, words in
                                            re.findall(r"F\((\w+), (\d+)\)", warmed[1])),
        "stack_bytes": KERNEL_WARM_STACK_BYTES, "stack_below_main_bytes": below}, indent=2) + "\n")


def _scaling_dummy(arrays, kind, n):
    """Dummy arrays of a scaling.c or scratchpad image: the arrays of data.h (name, words) with the gather
    offsets (kind 4) as a table of their own, a permutation of the region's first n words."""
    out = []
    for name, words in arrays:
        if name == "off":
            out.append(("const uint32_t *", "off", words, _dummy_offsets(words)))
        else:
            out.append(("float *" if name == "output" else "const float *", name, words, None))
    return out


# tcdm.kernel_mode -> TC_DMA_MODE of the scratchpad kernels (tcdm_kernels.c, tcdm_kernels_rvv.c).
TCDM_KERNEL_MODES = {"double": 0, "serial": 1, "single": 2, "resident": 3}
TCDM_DEFAULTS = {"base": 0x10000000, "capacity_bytes": 65536, "dma_base": 0x11000000,
                 "kernel_mode": "double", "threads_per_core": 1, "mapping": "word_interleaved",
                 "dma_broadcast": False}
# Per-hart stack of the images whose stacks are in the TCDM (scaling_start_tcdm.S: the MIMD scratchpad
# organizations, the RVV and the GPU core on the scratchpad): one size for the three cores, below the top of the
# TCDM (with private per-core regions, of the hart's core region). It is the smallest power of two (the start code
# shifts the hart id by TC_STACK_SHIFT) that is a multiple of 16 bytes (the RISC-V stack alignment) and holds the
# deepest call chain (stack_bound) of every scratchpad image of the three cores (all kernels, inner loops, kernel
# modes, mappings and both warm-up conventions; MIMD P4/P8 with 1, 2 and 4 threads per core, RVV P4/P8, GPU N16 to
# N64): at most 224 B, of the two-pass FREP GEMM gemm128tcf on per-core regions (main 32 B + kernel 192 B). The
# tile rules leave it free for every thread, and the image builder rejects a scratchpad image whose deepest chain
# exceeds it.
TCDM_STACK_BYTES = 256


def tcdm_stack_bytes(threads):
    """TCDM bytes that the stacks of threads harts take (below the top of the TCDM or of a core region)."""
    return TCDM_STACK_BYTES * threads


def tcdm_stack_flags():
    """Compile flags of the scratchpad start code scaling_start_tcdm.S: the per-hart stack as a shift."""
    return [f"-DTC_STACK_SHIFT={TCDM_STACK_BYTES.bit_length() - 1}"]


def tcdm_region_flags(core, sources, threads_per_source, region):
    """Compile flags of the private per-source regions (tcdm.mapping per_source) for scaling_start_tcdm.S and
    tcdm_kernels.c: TC_PER_CORE, the region size and the hart fields of the start code. The source of a hart is
    the field at bit TC_T_SHIFT: the MIMD numbers the threads of a core contiguously (the low field is the thread);
    the GPU's hart is 4 * partition + lane + P * slice, so its lane is the low field and, with more than one
    slice, its slice lies above the TC_SRC_BITS-wide partition field."""
    low = threads_per_source if core == "mimd" else tcdm_source_lanes(core, 4 * sources)
    return ["-DTC_PER_CORE=1", f"-DTC_REGION_BYTES={region}", f"-DTC_REGION_SHIFT={region.bit_length() - 1}",
            f"-DTC_T_SHIFT={low.bit_length() - 1}",
            *([f"-DTC_SRC_BITS={sources.bit_length() - 1}"] if low < threads_per_source else [])]


def _gemm_block(n, threads):
    """Rows and column quads (TC_RB, TC_CB) of the shared-mapping GEMM tile of threads threads, one 4x4 block each:
    two block rows of threads/2 quads when the thread count and N allow it, otherwise one block row."""
    if threads % 4 == 0 and n % 32 == 0:
        return 8, threads // 2              # 2 block rows x threads/2 quads
    return 4, threads


def shared_gemm_tile(n, threads, tcdm_bytes, taller=True):
    """The GEMM tile of the SPMD cores (MIMD cluster and GPU) on the shared mapping: one rule for every core and
    kernel that takes it (the scratchpad kernels gemm{n}tc, tcpk6, tcsg, tcs/tcf/tcsf of tcdm_kernels.c, their resident
    layouts, and the cache-side controls gemm{n}cb, cbk, cbpk6, cbx of cache_blocked_kernels.c and
    cache_packed_kernels.c). TC_RB rows x TC_CB column quads (a column group of 4*TC_CB contiguous columns) hold one
    4x4 block per thread (TC_RB/4 * TC_CB = threads); the k chunk TC_KB of a shape is the largest power of two (up
    to n) whose double-buffered A (rows padded by one word), B and C tiles fit the scratchpad of tcdm_bytes below the
    thread stacks (TCDM_STACK_BYTES per thread). Of the plain tile (_gemm_block) and its taller shapes with the same
    threads (twice the rows, half the column quads, repeatedly), the tile is the one with the largest k chunk, the
    shortest of equals: a full-k chunk whenever one fits (GEMM128 at 32 threads: 16 x 32 instead of 8 x 64 with two
    k chunks; at 64 threads 32 x 32 with k chunks of 64 instead of 8 x 128 with chunks of 32). Fewer, longer steps
    spread the per-step work over more FMAs, every B tile crosses the memory once per column group instead of once
    per step, and the cache-side controls reload no partial C sum. taller=False: the plain tile (the GPU ablation
    cases gemm{n}tcx{L}{U}0)."""
    stacks = tcdm_stack_bytes(threads)
    rb, cb = _gemm_block(n, threads)
    if n % rb or n % (4 * cb):
        raise ValueError(f"gemm{n} on the scratchpad needs {threads} threads to tile N = {n} (TC_RB {rb}, TC_CB {cb})")

    def k_chunk(r, c):
        k = n
        while k > 4 and 4 * (2 * r * (k + 1) + 2 * k * 4 * c + 2 * r * 4 * c) + stacks > tcdm_bytes:
            k //= 2
        return k if 4 * (2 * r * (k + 1) + 2 * k * 4 * c + 2 * r * 4 * c) + stacks <= tcdm_bytes else None

    best = (k_chunk(rb, cb), rb, cb)
    if best[0] is None:
        raise ValueError(f"gemm{n} tiles do not fit a {tcdm_bytes}-byte scratchpad")
    r, c = rb, cb
    while taller and c % 2 == 0:
        r, c = 2 * r, c // 2
        if n % r:
            break
        k = k_chunk(r, c)
        if k is not None and k > best[0]:
            best = (k, r, c)
    return {"TC_RB": best[1], "TC_CB": best[2], "TC_KB": best[0]}


def tcdm_tile_params(kind, n, threads, tcdm_bytes, cores=None, broadcast=False, source_tile=False, taller=True):
    """Compile-time tile parameters of tests/assumption1/tcdm_kernels.c (the MIMD and GPU scratchpad kernels), and
    the blocking of their cache-side controls (cache_blocked_kernels.c, cache_packed_kernels.c).
    GEMM on the shared mapping: shared_gemm_tile, the one tile rule of the SPMD cores (taller=False: its plain
    tile, only for the GPU ablation cases gemm{n}tcx{L}{U}0). AXPY: TC_CHUNK elements per step (double-buffered
    a, b and output chunks), at least two steps.
    cores (the private mapping, tcdm.mapping per_source / per_core): every request source (MIMD core, GPU
    partition) has a private region of tcdm_bytes / cores bytes holding the tiles of its own T = threads /
    cores threads and their stacks. GEMM, MIMD: the T threads of a core take T neighbouring quads of one block
    row (TC_CB a multiple of T), so a core's tiles are four rows of A and 4T contiguous columns of B and C.
    GEMM, source_tile (the GPU's partitions): every source holds the shared-mapping tile of its own T threads
    (_gemm_block: TC_SBR = rows / 4 block rows of quads), and the sources take neighbouring row blocks of
    the tile (TC_RB = cores x its rows, TC_CB its quads): the A rows of a source are its own, the B columns
    are the same for every source. AXPY: TC_CHUNK_CORE = TC_CHUNK / cores elements per source and step.
    broadcast (private regions with DMA broadcast, double buffering): when the double-buffered B tile forces
    k chunks (TC_KB < n) but a full-k chunk fits with one B buffer, the GEMM uses TC_KB = n and TC_B_SINGLE
    = 1: the B columns stay resident over a column group (loaded once per group, after the compute of the
    group's last step), so each B tile crosses the external memory once, as in the shared scratchpad."""
    if cores:
        return _tcdm_tile_params_per_core(kind, n, threads, tcdm_bytes, cores, broadcast, source_tile)
    stacks = tcdm_stack_bytes(threads)
    if kind == 1:
        return shared_gemm_tile(n, threads, tcdm_bytes, taller)
    chunk = min(1024, n // 2)
    while chunk >= 4 * threads and (6 * chunk * 4 + stacks > tcdm_bytes or n % chunk):
        chunk //= 2
    if chunk < 4 * threads or n % chunk or chunk % (4 * threads):
        raise ValueError(f"axpy{n} chunks do not fit {threads} threads and a {tcdm_bytes}-byte scratchpad")
    return {"TC_CHUNK": chunk}


# Rows of an RVV scratchpad GEMM tile: two blocks of the pk5 schedule (the MIMD tile has two block rows).
RVV_TC_ROWS = 10


def rvv_tcdm_tile_params(kind, n, vector_elements, tcdm_bytes):
    """Compile-time tile parameters of tests/assumption1/tcdm_kernels_rvv.c (the RVV core on the scratchpad).
    The tile rule of tcdm_tile_params for one thread (one stack of TCDM_STACK_BYTES at the top of the TCDM).
    GEMM: TC_RB = RVV_TC_ROWS rows of A and C (the last row tile holds the n % TC_RB remaining rows), a column
    group of TC_CW = min(n, VLMAX at LMUL 4) = min(n, 4 * vector_elements) columns, and the largest power-of-two
    k chunk TC_KB (at least 8, up to n) whose double-buffered A, B and C tiles fit below the stack. AXPY:
    TC_CHUNK elements per step (double-buffered a, b and output chunks), at least two steps and a multiple
    of four LMUL-4 strips with at least eight strips (the axpy{n}a schedule)."""
    stacks = tcdm_stack_bytes(1)
    vlmax = 4 * vector_elements
    if kind == 1:
        rb, cw = RVV_TC_ROWS, min(n, vlmax)
        if n % cw:
            raise ValueError(f"gemm{n} on the RVV scratchpad needs the column group {cw} to divide N")
        def footprint(kb):
            return 4 * (2 * rb * kb + 2 * kb * cw + 2 * rb * cw) + stacks
        kb = n
        while kb > 8 and footprint(kb) > tcdm_bytes:
            kb //= 2
        if footprint(kb) > tcdm_bytes:
            raise ValueError(f"gemm{n} RVV tiles do not fit a {tcdm_bytes}-byte scratchpad")
        return {"TC_RB": rb, "TC_CW": cw, "TC_KB": kb}
    chunk = min(1024, n // 2)
    while chunk >= 8 * vlmax and (6 * chunk * 4 + stacks > tcdm_bytes or n % chunk):
        chunk //= 2
    if chunk < 8 * vlmax or n % chunk or chunk % (4 * vlmax):
        raise ValueError(f"axpy{n} RVV chunks of eight or more LMUL-4 strips do not fit a {tcdm_bytes}-byte scratchpad")
    return {"TC_CHUNK": chunk}


class ResidentDoesNotFit(ValueError):
    """The data set of a *tc kernel does not fit the TCDM (or a private region) in tcdm.kernel_mode resident."""


def tcdm_resident_layout(core, kind, n, threads, tcdm_bytes, cores=None, vector_elements=None):
    """Compile-time parameters of a *tc kernel in tcdm.kernel_mode resident (tcdm_kernels.c, tcdm_kernels_rvv.c
    TC_DMA_MODE 3): the tile parameters of the double-buffered kernel (tcdm_tile_params, rvv_tcdm_tile_params; the
    same steps and inner loops) and TC_RESIDENT_BYTES, the size of the resident layout, in which every tile of the
    steps has a buffer of its own with the tile layout's strides and padding: GEMM A panels per k chunk (the rows of
    the request source, TC_KB words plus the tile's pad word per row on the MIMD and GPU, unpadded on the RVV), B
    panels per column group (every k row of the source's columns), C panels per column group (the source's rows);
    AXPY the source's elements of every step of a, b and the outputs (every core reads alpha before the window). The
    layout, the stacks of the source's threads
    (tcdm_stack_bytes) and nothing else share the scratchpad (cores: tcdm.mapping per_source, the private region of
    each of the cores request sources). ResidentDoesNotFit names the sizes when they exceed it."""
    if core == "rvv":
        tile = rvv_tcdm_tile_params(kind, n, vector_elements, tcdm_bytes)
        t, region, label = 1, tcdm_bytes, "scratchpad"
    else:
        tile = tcdm_tile_params(kind, n, threads, tcdm_bytes, cores, source_tile=core == "gpu")
        t, region = (threads // cores, tcdm_bytes // cores) if cores else (threads, tcdm_bytes)
        label = f"private region of each of the {cores} request sources" if cores else "scratchpad"
    if kind == 1:
        nkc = n // tile["TC_KB"]
        if core == "rvv":
            inputs, outputs = 4 * (n * n + n * n), 4 * n * n
        else:
            rb, cb, kb = tile["TC_RB"], tile["TC_CB"], tile["TC_KB"]
            nrb, ncb = n // rb, n // (4 * cb)
            if cores:
                quads = t // tile.get("TC_SBR", 1)
                rows, brow = 4 * tile.get("TC_SBR", 1), 4 * quads
            else:
                rows, brow = rb, 4 * cb
            prows = nrb * rows
            inputs, outputs = 4 * (nkc * prows * (kb + 1) + ncb * n * brow), 4 * ncb * prows * brow
    elif kind == 5:
        span = tile["TC_CHUNK_CORE"] if cores else tile["TC_CHUNK"]
        words = n // tile["TC_CHUNK"] * span
        inputs, outputs = 4 * 2 * words, 4 * words
    else:
        raise ValueError(f"no resident layout for workload {kind}")
    stacks = tcdm_stack_bytes(t)
    if inputs + outputs + stacks > region:
        name = f"{'gemm' if kind == 1 else 'axpy'}{n}tc"
        raise ResidentDoesNotFit(
            f"{name} in tcdm.kernel_mode resident on {core} with {threads} threads: {inputs + outputs + stacks} B "
            f"({inputs} B of inputs and {outputs} B of outputs in the tile layout, {stacks} B of stacks for {t} "
            f"thread{'s' if t > 1 else ''}) exceed the {region}-byte {label}")
    return {**tile, "TC_RESIDENT_BYTES": inputs + outputs}


def _rvv_gemm_sched_header(d, n, tile):
    """rvv_gemm_tcs.h of the double-buffered RVV scratchpad GEMM with the full k chunk in directory d
    (gen_rvv_gemm_asm.sched_header, tcdm_kernels_rvv.c TC_RVV_SCHED)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_rvv_gemm_asm", ROOT / "tests/assumption1/gen_rvv_gemm_asm.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    (d / "rvv_gemm_tcs.h").write_text(generator.sched_header(n, tile["TC_KB"], tile["TC_CW"], tile["TC_RB"]))


def _rvv_gemm_tile_header(d, n, kb, cw, strides=None, name="rvv_gemm_tc.h"):
    """rvv_gemm_tc.h of an RVV scratchpad GEMM image (gen_rvv_gemm_asm.tile_header) in directory d: A rows kb
    words apart, B and C rows cw words (the tiles), or the given (A, B and C) row strides in words under
    another name (the cache-blocked kernels: the arrays in place)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_rvv_gemm_asm", ROOT / "tests/assumption1/gen_rvv_gemm_asm.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    (d / name).write_text(generator.tile_header(n, kb, *(strides or (kb, cw))))


# gemm{n}cb / axpy{n}cb: the cache-blocked kernels, the control of the scratchpad kernels on the cache
# organization (tests/assumption1/cache_blocked_kernels.c for the MIMD cluster and the GPU core,
# cache_blocked_kernels_rvv.c for the RVV core): the blocking, loop order and inner loops of the *tc kernel of the
# same core, N and thread count (mode double, shared mapping), on the arrays in place, with the data, oracle and
# warm-up convention of scaling.c. Valid on the cache organization only (tools/workflows/run_experiment.py).
CACHE_BLOCKED_CORES = ("mimd", "rvv", "gpu")
CACHE_BLOCKED_CASES = tuple(f"{kind}{n}cb" for kind, sizes in (("gemm", (32, 64, 128)), ("axpy", (1024, 4096, 16384)))
                            for n in sizes)
# gemm{n}cbk: the packed cache-side GEMM controls (tests/assumption1/cache_packed_kernels.c, cache_packed_kernels_rvv.c):
# the gemm{n}tc kernel of the same core, N and thread count with its tiles as packed buffers in external memory, filled
# by the threads with plain loads and stores (one buffer set); its inner loop is gemm{n}tc's, on the GPU the pk6 C loop
# of gemm{n}tcpk6. gemm{n}cbpk6 (GPU only): the in-place control gemm{n}cb with that pk6 loop. Same rules as the
# cache-blocked kernels (CACHE_BLOCKED_CORES, the cache organization only).
CACHE_PACKED_CASES = tuple(f"gemm{n}cb{v}" for v in ("k", "pk6") for n in (32, 64, 128))
# gemm{n}cbx{L}1 (GPU only): the in-place control gemm{n}cb with the SIMT loop of gemm{n}tcx{L}11 (gpu_gemm_tc.h of
# tests/assumption1/gen_gpu_gemm_asm.py for the arrays' strides, one 4-step group per loop iteration: the B offsets of
# rows of n words allow no more; L 1: the loads after the first eight FMAs of a step, 2: after every second FMA).
CACHE_SG_CASES = tuple(f"gemm{n}cbx{l}1" for l in "12" for n in (32, 64, 128))


# gemm{n}tcsg: the GPU's scratchpad GEMM with the SIMT software-pipelined loop (tests/assumption1/gen_gpu_gemm_asm.py,
# tcdm_kernels.c TC_GEMM_SG) and the lean step code (TC_SG_LEAN) on the tiles of the rule (shared_gemm_tile):
# the variant GPU_SG_VARIANT of the ablation cases gemm{n}tcx{L}{U}{T}[2] (L: 0 the pk6 C loop, 1 the SIMT loop with
# the loads after the first eight FMAs of a step, 2 after every second FMA; U: 4-step groups per loop iteration; T: 1
# the tile of the rule, 0 its plain tile without the taller shapes; a trailing 2: the lean step code). Every one has the data, FMAs
# and oracle of gemm{n}tcpk6 and its FMA order per accumulator, so the results are bit-identical. gemm{n}tcsg takes
# fewer groups per loop iteration where the tile's B offsets do not fit four (GEMM64 at N32: two).
GPU_SG_VARIANT = "2412"


def _gpu_gemm_tile_header(d, tile, n, unroll, spread=False, in_place=False, regmap="abi"):
    """gpu_gemm_tc.h of a GPU scratchpad GEMM image with the SIMT loop (gen_gpu_gemm_asm.block_header) in directory d,
    for the shared-mapping tile: A rows TC_KB + 1 words apart (the pad word), B and C rows of 4 * TC_CB words, the
    block's columns TC_CB words apart; the path from the C tile only where the tile has more than one k chunk."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_gpu_gemm_asm", ROOT / "tests/assumption1/gen_gpu_gemm_asm.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    kb, cw = tile["TC_KB"], 4 * tile["TC_CB"]
    if in_place:            # the arrays in place (gemm{n}cbx): A, B and C rows n words apart
        (d / "gpu_gemm_tc.h").write_text(generator.block_header(kb, n, n, tile["TC_CB"], n, unroll, n > kb, spread, regmap))
        return
    (d / "gpu_gemm_tc.h").write_text(generator.block_header(kb, kb + 1, cw, tile["TC_CB"], cw, unroll, n > kb, spread, regmap))


def _cache_blocked_image(d, core, kind, n, width, tcdm, flags, variant=None):
    """Source of a cache-blocked image; appends its blocking to flags and writes it to d/blocking.json. The
    blocking is that of the scratchpad kernel on the scratchpad tcdm describes (TCDM_DEFAULTS for omitted keys:
    64 KiB), from the same tile rule, so a change of the rule changes both kernels: MIMD and GPU tcdm_tile_params
    of the 4*width threads (shared mapping), RVV rvv_tcdm_tile_params of tcdm.vector_elements = VLEN / 32 with the pk5
    tile kernels generated for the strides of the arrays (rvv_gemm_cb.h).
    variant (GEMM only): "k" the packed control gemm{n}cbk with the scratchpad kernel's tile layout (RVV: its tile
    kernels, rvv_gemm_tc.h; GPU: the pk6 loop), "pk6" the GPU's in-place control with the pk6 loop; blocking.json
    then also records the variant, the inner loop and the words of the packed buffers."""
    import json
    tc = {**TCDM_DEFAULTS, **(tcdm or {})}
    if tc["mapping"] != "word_interleaved" or tc["dma_broadcast"]:
        raise ValueError("the cache-blocked kernels take the tiles of the shared scratchpad mapping")
    if core == "rvv":
        ve = tc.get("vector_elements")
        if type(ve) is not int or ve < 4 or ve & (ve - 1):
            raise ValueError("the RVV cache-blocked kernels need tcdm.vector_elements = VLEN / 32")
        tile = rvv_tcdm_tile_params(kind, n, ve, tc["capacity_bytes"])
        if variant == "k":
            _rvv_gemm_tile_header(d, n, tile["TC_KB"], tile["TC_CW"])
            packed = tile["TC_RB"] * tile["TC_KB"] + (tile["TC_KB"] + tile["TC_RB"]) * tile["TC_CW"]
        elif kind == 1:
            _rvv_gemm_tile_header(d, n, tile["TC_KB"], tile["TC_CW"], (n, n), "rvv_gemm_cb.h")
        source = "cache_packed_kernels_rvv.c" if variant == "k" else "cache_blocked_kernels_rvv.c"
    else:
        tile = tcdm_tile_params(kind, n, 4 * width, tc["capacity_bytes"])
        source = "cache_packed_kernels.c" if variant == "k" else "cache_blocked_kernels.c"
        if variant and variant.startswith("x"):
            _gpu_gemm_tile_header(d, tile, n, int(variant[2]), variant[1] == "2", in_place=True)
        if variant == "k":
            cw = 4 * tile["TC_CB"]
            packed = tile["TC_RB"] * (tile["TC_KB"] + 1) + (tile["TC_KB"] + tile["TC_RB"]) * cw
    flags += [f"-D{k}={v}" for k, v in tile.items()]
    record = {"tiles": tile, "scratchpad_bytes": tc["capacity_bytes"]}
    if variant and variant.startswith("x"):
        flags.append("-DTC_GEMM_SG=1")
        record.update(variant="in_place", inner_loop=f"simt_sg_{variant}")
    elif variant:
        pk6 = core == "gpu"
        if pk6:
            flags.append("-DTC_GEMM_PK6=1")
        record.update(variant={"k": "packed", "pk6": "in_place"}[variant],
                      inner_loop="pk6_c" if pk6 else "pk5_tiles" if core == "rvv" else "pipelined_asm",
                      **({"packed_buffer_words": packed} if variant == "k" else {}))
    (d / "blocking.json").write_text(json.dumps(record) + "\n")
    return ROOT / "tests/assumption1" / source


def _tcdm_tile_params_per_core(kind, n, threads, tcdm_bytes, cores, broadcast=False, source_tile=False):
    t, region = threads // cores, tcdm_bytes // cores
    if threads % cores or tcdm_bytes % cores:
        raise ValueError(f"{cores} per-core regions need the threads and the scratchpad divisible by {cores}")
    stacks = tcdm_stack_bytes(t)
    if kind == 1:
        if source_tile:
            # A source's block: the shared tile of its t threads; the sources stacked by block rows.
            rows, quads = _gemm_block(n, t)
            rb, cb, shape = cores * rows, quads, {"TC_SBR": rows // 4}
            if n % rb or n % (4 * cb):
                raise ValueError(f"gemm{n} with per-partition regions needs {t} threads per partition to tile N = "
                                 f"{n} (TC_RB {rb} = {cores} partitions x {rows} rows, TC_CB {cb})")
        else:
            # A core's block: t neighbouring quads of one block row of the shared tile.
            rb, cb = _gemm_block(n, threads)
            rows, quads, shape = 4, t, {}
            if n % rb or n % (4 * cb) or cb % t:
                raise ValueError(f"gemm{n} with per-core regions needs {threads} threads to tile N = {n} "
                                 f"(TC_RB {rb}, TC_CB {cb} a multiple of {t} threads per core)")
        cols = 4 * quads
        def footprint(kb, b_buffers=2):     # two buffers of the A rows (padded), kb x cols of B, rows x cols of C
            return 4 * (2 * rows * (kb + 1) + b_buffers * kb * cols + 2 * rows * cols) + stacks
        kb = n
        while kb > 4 and footprint(kb) > region:
            kb //= 2
        if footprint(kb) > region:
            raise ValueError(f"gemm{n} tiles do not fit a {region}-byte per-core region")
        if broadcast and kb < n and footprint(n, 1) <= region:
            return {"TC_RB": rb, "TC_CB": cb, "TC_KB": n, "TC_B_SINGLE": 1, **shape}
        return {"TC_RB": rb, "TC_CB": cb, "TC_KB": kb, **shape}
    chp = min(1024, n // 2) // cores
    while chp >= 4 * t and (6 * chp * 4 + stacks > region or n % (chp * cores)):
        chp //= 2
    if chp < 4 * t or n % (chp * cores) or chp % (4 * t):
        raise ValueError(f"axpy{n} chunks do not fit {t} threads and a {region}-byte per-core region")
    return {"TC_CHUNK": chp * cores, "TC_CHUNK_CORE": chp}


def compile_case(out, core, width, case, args, dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES, start=None, tcdm=None, warmup="none",
                 warmup_align=WARMUP_ALIGN, warm_dcache=False):
    # warmup: the measurement convention (WARMUP_MODES): "dummy" builds the two-pass image; warmup_align is the
    # block size of its warm-up objects (at least the span of one data-cache line in every bank).
    # start: another startup file than tests/assumption1/scaling_start.s.
    # warm_dcache: the image loads its data set into the data cache before every start marker (simulation.warm_dcache;
    # kernel_warmup.h KERNEL_WARM_SET): every array of data.h that the kernel reads or writes (GEMM, AXPY and the
    # probe read no c, REDUCE no b and c).
    # tcdm: {base, capacity_bytes, dma_base} of the scratchpad organization for the *tc cases (MIMD and GPU:
    # tests/assumption1/tcdm_kernels.c, the GPU with threads_per_core = threads per partition; RVV, with
    # vector_elements = VLEN / 32: tcdm_kernels_rvv.c; stacks of TCDM_STACK_BYTES in the TCDM: scaling_start_tcdm.S).
    _check_warmup_mode(warmup, core)
    d=out/"images"/f"{core}{width}-{case}"
    d.mkdir(parents=True)
    match=re.fullmatch(r"fma(\d+)(?:r(\d+))?",case)
    # gemm{n}tc / axpy{n}tc: the double-buffered TCDM + DMA kernels (MIMD, RVV and GPU, DSIDE=3), same data and
    # oracle. Suffix s / f / sf: the organization C inner loops (SSR, FREP, SSR + FREP; docs/ssr_frep.md; MIMD,
    # and s / sf on the GPU).
    # gemm{n}tcpk6: the GPU's scratchpad GEMM with the pk6 C loop of the GPU fair point in place of the
    # pipelined assembly loop (same tiles, DMA commands and barriers).
    tcdm_case=re.fullmatch(r"(gemm|axpy)(\d+)tc(s|f|sf|pk6|sgb|sgc|sg|x[012][124][01]2?)?",case)
    # gemm32b2/gemm32b4: the same GEMM32 job with manual row blocking (scaling.c GEMM_BLOCK_R).
    blocked=re.fullmatch(r"gemm32b([24])",case)
    # gemm{n}pk{v}: peak-performance GEMM variant v (scaling.c GEMM_PEAK): RVV pk1-pk5 and pk7 (pk5 with the A
    # values loaded two k steps ahead), GPU/Carillon pk1 and pk6.
    peak=re.fullmatch(r"gemm(\d+)pk(\d)",case)
    if peak and peak[2]=="7" and core!="rvv":
        raise ValueError(f"{case} is an RVV kernel")
    # gemm{n}cb / axpy{n}cb: the cache-blocked kernels (CACHE_BLOCKED_CASES; MIMD, RVV, GPU), same data and oracle;
    # gemm{n}cbk and gemm{n}cbpk6 (GPU): the packed control and the in-place pk6 control (CACHE_PACKED_CASES).
    cache_blocked=re.fullmatch(r"(gemm|axpy)(\d+)cb(k|pk6|x[12]1)?",case)
    if cache_blocked and cache_blocked[3] and (cache_blocked[1]!="gemm" or (cache_blocked[3]!="k" and core!="gpu")):
        raise ValueError(f"{case}: gemm{{n}}cbk is a GEMM kernel, gemm{{n}}cbpk6 a GPU one")
    # probe{n}r{1,4,8}: FMA probe (scaling.c WORKLOAD 6), PROBE_REPS rounds over 1, 4 or 8 accumulators;
    # RVV: vfmacc.vf on VL n (r8 does not fit its registers); GPU/Carillon: one column per thread (N = n).
    probe=re.fullmatch(r"probe(\d+)r([148])",case)
    sized=re.fullmatch(r"(gemm|reduce|gather|axpy)(\d+)",case)
    # axpy{n}t: the tuned AXPY (scaling.c AXPY_TUNED, 11-06), same data and oracle as axpy{n};
    # axpy{n}a: AXPY_TUNED 2, the RVV hand-scheduled inline-assembly AXPY (GPU/Carillon: as axpy{n}t).
    # axpy{n}b{1,2,4}: AXPY_TUNED 3, RVV only: the axpy{n}a schedule at LMUL 1/2/4 (11-07 rotation depth).
    axpy_tuned=re.fullmatch(r"axpy(\d+)([ta]|b[124])",case)
    # gemm{n}ssr / axpy{n}ssr: the SSR kernels of the GPU (scaling.c GEMM_SSR, AXPY_SSR; SSR=1 hardware),
    # the data and oracle of gemm{n}pk6 / axpy{n}.
    # gemm{n}ssrfrep / axpy{n}ssrfrep: the SSR kernels with frep.o in place of the inner loop (SSR=1, FREP=1).
    ssr_case=re.fullmatch(r"(gemm|axpy)(\d+)ssr(frep)?",case)
    if ssr_case and core!="gpu":
        raise ValueError(f"{case} is a GPU SSR kernel")
    # gemm{n}frep / axpy{n}frep: FREP-only GPU kernels (GPU with FREP=1; GEMM_FREP, AXPY_FREP), the data and
    # oracles of gemm{n}pk6 and axpy{n}t.
    frep=re.fullmatch(r"(gemm|axpy)(\d+)frep",case)
    if probe:
        kind,n,repeats=6,int(probe[1]),1
        # One column per thread on GPU/Carillon (TEST_THREADS below is 4*width).
        if core!="rvv" and 4*width!=n:
            raise ValueError(f"{case} on {core} needs {n} threads, not {4*width}")
    elif match:
        kind,n=0,int(match[1]);repeats=int(match[2] or 1)
    elif blocked:
        kind,n,repeats=1,32,1
    elif peak:
        kind,n,repeats=1,int(peak[1]),1
    elif cache_blocked:
        kind,n,repeats={"gemm":1,"axpy":5}[cache_blocked[1]],int(cache_blocked[2]),1
        if core not in CACHE_BLOCKED_CORES:
            raise ValueError(f"{case} is a {' or '.join(c.upper() for c in CACHE_BLOCKED_CORES)} cache-blocked kernel")
    elif sized:
        kind,n,repeats={"gemm":1,"reduce":2,"gather":4,"axpy":5}[sized[1]],int(sized[2]),1
    elif axpy_tuned:
        kind,n,repeats=5,int(axpy_tuned[1]),1
        if axpy_tuned[2].startswith("b") and core!="rvv":
            raise ValueError(f"{case} is an RVV-only kernel")
    elif ssr_case:
        kind,n,repeats={"gemm":1,"axpy":5}[ssr_case[1]],int(ssr_case[2]),1
    elif tcdm_case:
        kind,n,repeats={"gemm":1,"axpy":5}[tcdm_case[1]],int(tcdm_case[2]),1
        if (tcdm_case[3] in ("pk6","sg","sgb","sgc") or (tcdm_case[3] or "").startswith("x")) and (core!="gpu" or tcdm_case[1]!="gemm"):
            raise ValueError(f"{case} is a GPU scratchpad (DSIDE=3) GEMM kernel")
        if tcdm_case[3] in ("s","f","sf") and core not in ("mimd","gpu"):
            raise ValueError(f"{case} is a MIMD or GPU scratchpad (DSIDE=3) kernel")
        if tcdm_case[3]=="f" and core=="gpu":
            raise ValueError(f"{case}: the FREP-only loop uses frep.o with rd = 1, which the GPU's FREP does not have")
        if core not in ("mimd","rvv","gpu"):
            raise ValueError(f"{case} is a MIMD, RVV or GPU scratchpad (DSIDE=3) kernel")
    elif frep:
        kind,n,repeats={"gemm":1,"axpy":5}[frep[1]],int(frep[2]),1
        if core!="gpu":
            raise ValueError(f"{case} is a GPU FREP kernel")
    else:
        raise ValueError(f"Unknown FP32 case {case}")
    if kind==4:
        ai,bi,ci,perm,ref=gather_dataset(n)
    else:
        ai,bi,ci,ref=dataset(1 if kind==1 else 0,n)
    if kind==2: ref=[sum(ai)/4]
    # AXPY: output = 0.75*a + b with a = ai/4, b = bi/4, exact in FP32; c is not read.
    if kind==5: ref,ci=[(3*ai[i]+4*bi[i])/16 for i in range(n)],ci[:1]
    if kind==6: ref,ci=probe_reference(n,int(probe[2])),ci[:1]
    # REDUCE reads only a; keep the larger problems small (reduce8192 fits the legacy 64 KiB layout).
    if kind==2 and n>1024: bi,ci=bi[:1],ci[:1]
    lines=[f"#define WORKLOAD {kind}",f"#define DATA_N {len(ai)}",f"#define MATRIX_N {n}",f"#define OUTPUTS {len(ref)}"]
    for name,vals in (("a",ai),("b",bi),("c",ci)):
        lines.append(f"float {name}[{len(vals)}] __attribute__((aligned(16))) = {{"+",".join(f"{x/4:.2f}f" for x in vals)+"};")
    if kind==4:
        # Byte offsets, so no core needs an integer shift to form the address.
        lines.append(f"uint32_t off[{n}] __attribute__((aligned(16))) = {{"+",".join(str(4*x) for x in perm)+"};")
    if kind==5:
        # In the data region: a float literal would be loaded from .rodata, which the layouts keep beside the code.
        lines.append("float alpha[1] __attribute__((aligned(16))) = {0.75f};")
    lines.append(f"uint32_t expected[{len(ref)}]={{"+",".join(f"0x{bits(x):08x}U" for x in ref)+"};")
    lines.append(f"float output[{len(ref)}]={{"+",".join("12345.0f" for _ in ref)+"};")
    # The dummy data set: the arrays of data.h but the oracle, in this order.
    warm_record=None
    if warmup=="dummy":
        arrays=[("a",len(ai)),("b",len(bi)),("c",len(ci)),*([("off",n)] if kind==4 else []),
                *([("alpha",1)] if kind==5 else []),("output",len(ref))]
        warm_lines,warm_record=warmup_header(_scaling_dummy(arrays,kind,n),warmup_align)
        lines+=warm_lines
    if warm_dcache:
        if tcdm_case:
            raise ValueError(f"{case}: the scratchpad organization has no data cache to warm")
        lines+=warm_set_lines("\n".join(lines),{1:("c",),2:("b","c"),5:("c",),6:("c",)}.get(kind,()))
    (d/"data.h").write_text("\n".join(lines)+"\n")
    flags=["-DBASELINE_RVV",f"-DTEST_LMUL={width}"] if core=="rvv" else [f"-DTEST_THREADS={4*width}"]
    if repeats!=1: flags.append(f"-DTEST_REPEATS={repeats}")
    if blocked: flags.append(f"-DGEMM_BLOCK_R={blocked[1]}")
    if peak: flags.append(f"-DGEMM_PEAK={peak[2]}")
    # GEMM_FZERO (the pk6 C loop of the GPU and the MIMD cluster: gemm{n}pk6, and on the GPU gemm{n}cbk and
    # gemm{n}cbpk6): the first k step of a block adds its products to +0.0 instead of zeroed accumulators (the same
    # FMAs, bit-identical results). Carillon shares scaling.c and keeps the zeroed accumulators, as does the assembly
    # block of mimd_gemm_block.h (gemm{n}cb, the MIMD's gemm{n}cbk), which has no free FP register for the zero.
    if (core in ("gpu","mimd") and peak and peak[2]=="6") or (core=="gpu" and cache_blocked and cache_blocked[1]=="gemm"):
        flags.append("-DGEMM_FZERO=1")
    if axpy_tuned:
        flags+=({"t":["-DAXPY_TUNED"],"a":["-DAXPY_TUNED=2"]}.get(axpy_tuned[2]) or
                ["-DAXPY_TUNED=3",f"-DAXPY_LMUL={axpy_tuned[2][1]}"])
    if probe: flags+=[f"-DPROBE_R={probe[2]}",f"-DPROBE_REPS={PROBE_REPS}"]
    if ssr_case: flags+=["-DGEMM_SSR" if ssr_case[1]=="gemm" else "-DAXPY_SSR"]+(["-DSSR_FREP"] if ssr_case[3] else [])
    if frep: flags.append("-DGEMM_FREP" if frep[1]=="gemm" else "-DAXPY_FREP")
    source=ROOT/"tests/assumption1/scaling.c"
    if cache_blocked:
        source=_cache_blocked_image(d,core,kind,n,width,tcdm,flags,cache_blocked[3])
    if tcdm_case and core=="rvv":
        tc={**TCDM_DEFAULTS,**(tcdm or {})}
        if tc["kernel_mode"] not in TCDM_KERNEL_MODES:
            raise ValueError("tcdm.kernel_mode must be double, serial, single or resident")
        if tc["mapping"]!="word_interleaved" or tc["dma_broadcast"] or tc["threads_per_core"]!=1:
            raise ValueError("the RVV scratchpad kernels use the shared mapping with one thread")
        ve=tc.get("vector_elements")
        if type(ve) is not int or ve<4 or ve&(ve-1):
            raise ValueError("the RVV scratchpad kernels need tcdm.vector_elements = VLEN / 32")
        if tc["kernel_mode"]=="resident":
            tile=tcdm_resident_layout("rvv",kind,n,1,tc["capacity_bytes"],vector_elements=ve)
        else:
            tile=rvv_tcdm_tile_params(kind,n,ve,tc["capacity_bytes"])
        flags+=[f"-DTC_DMA_MODE={TCDM_KERNEL_MODES[tc['kernel_mode']]}",*[f"-D{k}={v}" for k,v in tile.items()],
                f"-DTCDM_BASE={tc['base']:#x}u",f"-DTCDM_BYTES={tc['capacity_bytes']}u",f"-DDMA_BASE={tc['dma_base']:#x}u",
                *tcdm_stack_flags()]
        if kind==1:
            _rvv_gemm_tile_header(d,n,tile["TC_KB"],tile["TC_CW"])
            if tc["kernel_mode"]=="double" and tile["TC_KB"]==n:
                # The scheduled kernel: the same tiles, steps and DMA commands in one assembly block.
                _rvv_gemm_sched_header(d,n,tile)
                flags.append("-DTC_RVV_SCHED=1")
        source=ROOT/"tests/assumption1/tcdm_kernels_rvv.c"
        start=ROOT/"tests/assumption1/scaling_start_tcdm.S"
    elif tcdm_case:
        tc={**TCDM_DEFAULTS,**(tcdm or {})}
        if tc["kernel_mode"] not in TCDM_KERNEL_MODES:
            raise ValueError("tcdm.kernel_mode must be double, serial, single or resident")
        threads_per_core = tc["threads_per_core"]
        if type(threads_per_core) is not int or threads_per_core < 1 or 4 * width % threads_per_core:
            raise ValueError("tcdm.threads_per_core must be positive and divide the hart count")
        flags += [f"-DTC_DMA_MODE={TCDM_KERNEL_MODES[tc['kernel_mode']]}", f"-DTC_THREADS_PER_CORE={threads_per_core}"]
        cores = None
        if tc["mapping"] in PRIVATE_TCDM_MAPPINGS:
            # One private region per request source (MIMD core, GPU partition) with the stacks of its threads.
            cores = 4 * width // threads_per_core
            region = tc["capacity_bytes"] // cores
            if cores & (cores - 1) or threads_per_core & (threads_per_core - 1) or region & (region - 1):
                raise ValueError("tcdm.mapping per_source needs power-of-two sources, threads per source and regions")
            if core == "gpu" and cores < 2:
                raise ValueError("the GPU's per-partition regions need two or more partitions (P >= 8)")
            flags += tcdm_region_flags(core, cores, threads_per_core, region)
            if tc["dma_broadcast"]:
                flags += ["-DTC_BCAST=1"]
        elif tc["mapping"] != "word_interleaved" or tc["dma_broadcast"]:
            raise ValueError("tcdm.mapping must be word_interleaved or per_source (dma_broadcast needs per_source)")
        # The SIMT loop variants (gemm{n}tcsg, gemm{n}tcx...): their variant digits, on the shared mapping.
        xv=(GPU_SG_VARIANT if tcdm_case[3] in ("sg","sgb","sgc") else
            tcdm_case[3][1:] if (tcdm_case[3] or "").startswith("x") else None)
        if xv and (cores or tc["kernel_mode"]=="resident"):
            raise ValueError(f"{case}: the SIMT loop variants take the shared mapping and a DMA kernel mode")
        if tc["kernel_mode"]=="resident":
            tile=tcdm_resident_layout(core,kind,n,4*width,tc["capacity_bytes"],cores)
        else:
            tile=tcdm_tile_params(kind,n,4*width,tc["capacity_bytes"],cores,
                                  tc["dma_broadcast"] and tc["kernel_mode"] == "double",source_tile=core=="gpu",
                                  taller=not xv or xv[2]=="1")
        flags+=[f"-D{k}={v}" for k,v in tile.items()]
        flags+=[f"-DTCDM_BASE={tc['base']:#x}u",f"-DTCDM_BYTES={tc['capacity_bytes']}u",f"-DDMA_BASE={tc['dma_base']:#x}u",
                *tcdm_stack_flags()]
        if core=="gpu":
            # One request source per partition (threads_per_core = its threads); command c is issued by the
            # partition's first thread (tcdm_kernels.c TC_GPU): organization B on the shared mapping, D on the
            # per-partition regions (with or without broadcast).
            flags+=["-DTC_GPU=1",*(["-DTC_GEMM_PK6=1"] if tcdm_case[3]=="pk6" or (xv and xv[0]=="0") else [])]
            if xv and xv[0] in "12":
                # gemm{n}tcsg: four 4-step groups per loop iteration where the tile's B offsets allow it, else two
                # or one (GEMM64 at N32: B rows of 64 words); the ablation cases take their own U or are rejected.
                for u in ((4,2,1) if tcdm_case[3] in ("sg","sgb","sgc") else (int(xv[1]),)):
                    try:
                        _gpu_gemm_tile_header(d,tile,n,u,xv[0]=="2",regmap={"sgb":"bank4","sgc":"bank4b"}.get(tcdm_case[3],"abi"))
                        break
                    except ValueError:
                        if u==1 or tcdm_case[3] not in ("sg","sgb","sgc"):
                            raise
                flags.append("-DTC_GEMM_SG=1")
                if xv[3:]=="2":
                    if tc["kernel_mode"]!="double":
                        raise ValueError(f"{case}: the lean step code belongs to double buffering")
                    flags.append("-DTC_SG_LEAN=1")
        if tcdm_case[3] in ("s","f","sf"):
            if tcdm_case[1]=="axpy" and tcdm_case[3]=="f":
                raise ValueError(f"{case}: AXPY has no FREP-only loop (no operand reuse)")
            flags+=[f"-DTC_ORG_C={ {'s':1,'f':2,'sf':3}[tcdm_case[3]] }"]
        source=ROOT/"tests/assumption1/tcdm_kernels.c"
        start=ROOT/"tests/assumption1/scaling_start_tcdm.S"
    script,data_start,stack_bottom=_layout(d,dmem_bytes,ROOT/"tests/link.ld",rodata_in_dmem=False, code_bytes=code_bytes)
    link_image(d,[args.prefix+"gcc","-march="+(RVV_MARCH if core=="rvv" else SCALAR_MARCH),"-mabi=ilp32f",
         "-O1","-ffp-contract=off","-fno-builtin","-fno-tree-vectorize","-fno-unroll-loops",
         "-ffreestanding","-nostdlib","-static","-fno-pic","-fno-pie","-no-pie",*REPRODUCIBLE_LINK,
         "-fstack-usage","-I",str(d),"-I",str(ROOT/"tests/dlpbench"),*flags,
         str(source),str(start or ROOT/"tests/assumption1/scaling_start.s"),
         "-Wl,-T,"+str(script),"-Wl,-Map,"+str(d/"program.map"),integer_runtime(d,args.prefix),"-o",str(d/"program.elf")],
        script,args.prefix,warm_record)
    run([args.prefix+"objdump","-h",str(d/"program.elf")],d/"sections.txt")
    if ".got" in (d/"sections.txt").read_text(): raise RuntimeError("Unexpected GOT")
    run([args.prefix+"objdump","-d",str(d/"program.elf")],d/"disassembly.txt")
    check_image_isa(d/"disassembly.txt",core)
    run([args.prefix+"nm","-n",str(d/"program.elf")],d/"symbols.txt")
    symbols=(d/"symbols.txt").read_text()
    bss_end=int(re.search(r"^([0-9a-f]+) \w __bss_end$",symbols,re.M)[1],16)
    if bss_end >= stack_bottom: raise _collision("Data/stack collision", warm_record)
    # Each GPU/Carillon thread has a 512 B stack below the stack top (scaling_start.s): above 32 threads
    # (N 64/128) the stacks reach below the reserved region, so the data must stay below all of them.
    threads=1 if core=="rvv" else 4*width
    if threads>32 and bss_end >= stack_bottom+STACK_REGION-512*threads:
        raise _collision(f"Data/stack collision: {threads} thread stacks reach the data", warm_record)
    # Stacks in the TCDM (the *tc kernels) or in external memory.
    stack=stack_bound(d,TCDM_STACK_BYTES if tcdm_case else THREAD_STACK_BYTES)
    if warm_dcache: check_warm_stack(d)
    if warm_record is not None: check_warmup_image(d,warm_record)
    _export(d, args.prefix, dmem_bytes, data_start, code_bytes)
    index=int(re.search(r"^([0-9a-f]+) [Dd] expected$",symbols,re.M)[1],16)//4+len(ref)-1
    words=(d/"main.hex").read_text().splitlines();words[index]=f"{int(words[index],16)^1:08x}"
    (d/"main_bad.hex").write_text("\n".join(words)+"\n")
    return d,len(ref),stack


def compile_softmax(out, core, w, n, prefix, legacy_max=False, standard_v=False, dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES,
                    start=None, warmup="none", warmup_align=WARMUP_ALIGN, warm_dcache=False):
    # warmup, warmup_align, warm_dcache: as compile_case (the softmax reads and writes every array of data.h).
    _check_warmup_mode(warmup, core)
    if warmup=="dummy" and legacy_max:
        raise ValueError("the legacy software maximum publishes its flags once: one-pass images only")
    d=out/'images'/f'{core}{w}-softmax{n}';d.mkdir(parents=True)
    values=inputs(n);refs=reference(values)
    warm_lines,warm_record=[],None
    if warmup=="dummy":
        warm_lines,warm_record=warmup_header(
            [("const float *","a",n,None),("float *","exps",n,None),("float *","output",n,None)],warmup_align)
    header=(f'#define DATA_N {n}\n#define OUTPUTS {n}\n'+
        f'float a[{n}] __attribute__((aligned(16)))={{'+','.join(f'{v:.8f}f' for v in values)+'};\n'+
        f'float exps[{n}], output[{n}];\nuint32_t expected[{n}]={{'+
        ','.join(f'0x{bits(v):08x}U' for v in refs)+'};\n'+''.join(line+'\n' for line in warm_lines))
    if warm_dcache:
        header+=''.join(line+'\n' for line in warm_set_lines(header))
    (d/'data.h').write_text(header)
    flags=['-DBASELINE_RVV',f'-DTEST_LMUL={w}'] if core=='rvv' else [f'-DTEST_THREADS={4*w}']
    if legacy_max:
        flags += ['-DSOFTMAX_LEGACY_MAX=1']
    if standard_v:
        if core != 'rvv':
            raise ValueError('The standard-V opcode map is RVV-only')
        flags += ['-DRVV_STANDARD_OPCODE_MAP=1']
    script,data_start,stack_bottom=_layout(d,dmem_bytes,ROOT/'tests/link.ld',rodata_in_dmem=False, code_bytes=code_bytes)
    link_image(d,[prefix+'gcc','-march='+(RVV_MARCH if core=='rvv' else SCALAR_MARCH),
         '-mabi=ilp32f','-O1','-ffp-contract=off','-fno-builtin','-fno-tree-vectorize','-fno-unroll-loops',
         '-ffreestanding','-nostdlib','-static','-fno-pic','-fno-pie','-no-pie',*REPRODUCIBLE_LINK,
         '-fstack-usage','-I',str(d),'-I',str(ROOT/'tests/dlpbench'),*flags,
         str(ROOT/'tests/assumption1/daily_softmax.c'),str(start or ROOT/'tests/assumption1/scaling_start.s'),
         '-Wl,-T,'+str(script),'-Wl,-Map,'+str(d/'program.map'),integer_runtime(d,prefix),'-o',str(d/'program.elf')],
        script,prefix,warm_record)
    run([prefix+'objdump','-h',str(d/'program.elf')],d/'sections.txt')
    if '.got' in (d/'sections.txt').read_text(): raise RuntimeError('Unexpected GOT')
    run([prefix+'objdump','-d',str(d/'program.elf')],d/'disassembly.txt')
    check_image_isa(d/'disassembly.txt',core)
    run([prefix+'nm','-n',str(d/'program.elf')],d/'symbols.txt')
    symbols=(d/'symbols.txt').read_text()
    if int(re.search(r'^([0-9a-f]+) \w __bss_end$',symbols,re.M)[1],16)>=stack_bottom:
        raise _collision('Data/stack collision', warm_record)
    stack=stack_bound(d,THREAD_STACK_BYTES)
    if warm_dcache: check_warm_stack(d)
    if warm_record is not None: check_warmup_image(d,warm_record)
    _export(d, prefix, dmem_bytes, data_start, code_bytes)
    # Corrupt the last oracle to twice its value: finite, so the error bound is what rejects it (a one-bit
    # perturbation could fall inside the tolerance, +Inf would only reach the non-finite guard).
    index=int(re.search(r'^([0-9a-f]+) [Dd] expected$',symbols,re.M)[1],16)//4+n-1
    words=(d/'main.hex').read_text().splitlines()
    words[index]=f"{softmax_negative_word(int(words[index],16),ROOT/'tests/assumption1/daily_softmax.c'):08x}"
    (d/'main_bad.hex').write_text('\n'.join(words)+'\n')
    return d, stack


# ---------------------------------------------------------------------------------------------------------
# Batch-1 kernels (tests/assumption1/batch1_kernels.c): GEMV, GEMVT, lower-triangular solve (TRSV), random
# forest inference, one k-means iteration, GELU and layer normalization. Inputs come from fixed-seed LCGs, so
# the data are independent of the Python version. Inputs are small dyadic values chosen so that every sum,
# product and comparison is exact in FP32 in any order: oracles are bit exact. The only rounded operations are
# single IEEE divisions, square roots and multiplications (computed here in binary64 and rounded once to
# binary32, which is the correctly rounded binary32 result because 53 >= 2*24+2) and, in GELU, the custom EXP
# instruction (the faithful FP32Exp), modelled bit for bit by exp_approx_bits().
B1_TREES, B1_DEPTH, B1_FEATURES = 16, 6, 16
B1_NODES, B1_LEAVES = (1 << B1_DEPTH) - 1, 1 << B1_DEPTH
B1_K, B1_D = 8, 4
# Per-worker k-means partial sums: B1_K*B1_D coordinate sums followed by B1_K counts.
B1_KM_PARTIALS = B1_K * B1_D + B1_K
GELU_COEFFICIENT, LAYERNORM_EPSILON = -1.702, 1e-5
BATCH1_SMALL = ("gemv64", "gemvt64", "trsv64", "rforest256", "kmeans1024", "gelu1024", "layernorm32x256")
BATCH1_LARGE = ("gemv256", "gemvt256", "trsv256", "rforest4096", "kmeans16384", "gelu16384", "layernorm256x256")
# Variant cases (at most one per kernel and core, each targeting the bottleneck its base case showed): name ->
# (base case, cores it is written for, compile-time switch). Same data, reference and checks as the base case.
#   gemv{n}s:    RVV GEMV with one row per vector element and strided column loads, no per-row reduction.
#   kmeans{n}b:  SPMD k-means with a branch-free first-minimum update (no SIMT divergence).
BATCH1_VARIANTS = {f"{base}{suffix}": (base, cores, switch)
                   for suffix, kernel, cores, switch in (("s", "gemv", ("rvv",), "GEMV_ROW_PER_ELEMENT"),
                                                         ("b", "kmeans", ("gpu", "carillon", "mimd"), "KM_BRANCHLESS"))
                   for base in BATCH1_SMALL + BATCH1_LARGE if re.fullmatch(kernel + r"\d+", base)}
BATCH1_CASES = BATCH1_SMALL + BATCH1_LARGE + tuple(BATCH1_VARIANTS)
BATCH1_WORKLOAD = {"gemv": 10, "gemvt": 11, "trsv": 12, "rforest": 13, "kmeans": 14, "gelu": 15, "layernorm": 16}


def batch1_case(case):
    """(kernel, sizes) of a batch-1 case name (a variant gives its base case's); ValueError for anything else."""
    if case in BATCH1_VARIANTS:
        case = BATCH1_VARIANTS[case][0]
    match = re.fullmatch(r"(gemvt|gemv|trsv|rforest|kmeans|gelu)(\d+)|layernorm(\d+)x(\d+)", case)
    if not match or case not in BATCH1_CASES:
        raise ValueError(f"Unknown batch-1 case {case}")
    if match[1]:
        return match[1], (int(match[2]),)
    return "layernorm", (int(match[3]), int(match[4]))


def f32(value):
    """Round a binary64 value to the nearest binary32 (ties to even)."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _lcg(seed):
    """Numerical Recipes style 31-bit LCG; yields the upper 23 bits of each state."""
    state = seed
    while True:
        state = (state * 1103515245 + 12345) % 2**31
        yield state >> 8


def _ints(rng, count, low, high):
    """count integers uniform in [low, high] (inclusive) from an _lcg stream."""
    return [low + next(rng) % (high - low + 1) for _ in range(count)]


# The custom EXP instruction (GPU/MIMD/Carillon fexp.approx.s, RVV vfexp.approx.v) computes the faithful
# FP32Exp of the hard-arith library (third_party/hard-arith/fp32_exp/fp32_exp.sv, behind
# rtl-common/fp/CommonFpExpApprox.sv). exp_approx_bits() ports it statement by statement with the RTL widths
# (unsigned values modulo 2^w, signed ones as w-bit two's complement); it is the same port as the C model
# tests/rtl/fp32_exp_model.h. exp_approx_flags() gives the instruction's exception flags (the C model's
# fp32_exp_flags). tools/checks/common/run_fp32_exp_checks.py compares the RTL (results and flags) with the C model
# on all 2^32 inputs and this model with the C model; tests/assumption1/test_batch1_kernels.py pins RTL results.
_EXP_TABLE_Q26 = (
    0x4000004, 0x40b2695, 0x4166c3a, 0x421d14b, 0x42d5620, 0x438fb12, 0x444c079, 0x450a6b0,
    0x45cae14, 0x468d6ff, 0x47521d1, 0x4818ee7, 0x48e1ea0, 0x49ad15f, 0x4a7a782, 0x4b4a16f,
    0x4c1bf87, 0x4cf0231, 0x4dc69d3, 0x4e9f6d2, 0x4f7a998, 0x505828d, 0x513821d, 0x521a8b3,
    0x52ff6bb, 0x53e6ca3, 0x54d0adb, 0x55bd1d3, 0x56ac1fc, 0x579dbca, 0x5891fb1, 0x5988e25,
    0x5a8279f, 0x5b7ec95, 0x5c7dd7f, 0x5d7fadb, 0x5e84522, 0x5f8bcd3, 0x609626c, 0x61a366c,
    0x62b3956, 0x63c6bab, 0x64dcdf1, 0x65f60ae, 0x6712466, 0x68319a4, 0x69540f2, 0x6a79adb,
    0x6ba27ec, 0x6cce8b4, 0x6dfddc2, 0x6f307a9, 0x70666fd, 0x719fc52, 0x72dc83d, 0x741cb58,
    0x756063d, 0x76a7986, 0x77f25d3, 0x7940bbf, 0x7a92bef, 0x7be8701, 0x7d41d9c, 0x7e9f067)
_EXP_COEFFICIENT_UP_MASK = 0x7e9d67157815e428
_EXP_COEFFICIENT_BIT5_MASK = 0x82f64e5e3b0d227c


def _signed(value, width):
    value &= (1 << width) - 1
    return value - (1 << width) if value >> (width - 1) else value


def exp_approx_bits(x_bits):
    """Bit-exact result of the custom EXP instruction (FP32Exp) for a binary32 bit pattern."""
    x_sign, x_expo, x_mant = x_bits >> 31 & 1, x_bits >> 23 & 0xff, x_bits & 0x7fffff
    x_sig = 1 << 23 | x_mant
    if not 102 <= x_expo < 134:
        # NaN -> canonical qNaN; |x| < 2^-25 -> 1.0; |x| >= 128 and infinities -> +Inf or +0.
        if x_expo == 0xff and x_mant:
            return 0x7fc00000
        if x_expo < 102:
            return 0x3f800000
        return 0 if x_sign else 0x7f800000
    # Argument reduction: n = round(|x| * 64/ln2) (approximate), q = floor(n/64), j = n mod 64.
    index_product = ((x_sig >> 6) << 1 | 1) * 0x5c55
    reduction_shift = (5 - (x_expo & 31)) & 31
    index_window = (index_product >> 19 & 0x7fff) >> reduction_shift
    n_abs = ((index_window >> 1) + (index_window & 1)) & 0x3fff
    n = _signed(-n_abs if x_sign else n_abs, 15)
    q, j = _signed(n >> 6, 9), n & 63
    # s = |x| - n_abs*ln2/64 in signed Q28, computed modulo 2^22 with the sign recovered from the guard bit.
    x_q29 = (x_sig << 12) >> reduction_shift
    ln2_product_q27 = (n_abs * 0x62e43) & 0xfffff
    s_low = ((x_q29 & 0x3fffff) + (n_abs >> 6) - (ln2_product_q27 << 2)) & 0x3fffff
    s_sign = (index_window & 1) & int(s_low >> 20 & 3 != 0)
    s = s_sign << 21 | s_low >> 1
    # polynomial = r + r^2/2 (one's-complement negations), Table[j] and Coeff[j].
    s_20_7 = s >> 7 & 0x3fff
    square_operand = ~s_20_7 & 0x3fff if s >> 21 & 1 else s_20_7
    linear_r_q28 = ~s & 0x3fffff if x_sign else s
    polynomial = _signed(((linear_r_q28 + ((square_operand * square_operand) >> 15)) & 0x3fffff) >> 1, 21)
    table_q26 = _EXP_TABLE_Q26[j] & ~int(x_sign and j == 63)
    up = _EXP_COEFFICIENT_UP_MASK >> j & 1
    epsilon = up << 1 | int(j != 4 and not up)
    coefficient = ((table_q26 >> 15 & 0xfff) << 6 | (_EXP_COEFFICIENT_BIT5_MASK >> j & 1) << 5
                   | ((table_q26 >> 9 & 31) + epsilon) & 31)
    # Table[j] + Coeff[j] * polynomial in Q24, normalization by at most one bit, truncation and packing.
    correction = _signed((coefficient * polynomial) >> 18, 21)
    exp_mant = ((table_q26 + correction) & 0x7ffffff) >> 2
    top = exp_mant >> 24 & 1
    result_expo = _signed(q if top else q - 1, 9)
    normal_mant = (exp_mant >> 1 if top else exp_mant) & 0x7fffff
    if result_expo > 127:
        return 0x7f800000
    if result_expo >= -126:
        return ((result_expo + 127) & 0xff) << 23 | normal_mant
    return (1 << 22 | normal_mant >> 1) >> ((-127 - result_expo) & 63)


EXP_NV, EXP_OF, EXP_UF, EXP_NX = 0x10, 0x04, 0x02, 0x01
# Directed inputs of the cores' EXP flag checks: one per class of the flag contract (a signaling NaN, an overflow,
# an underflow to +0, a subnormal result, an ordinary result) and the classes without flags.
EXP_FLAG_INPUTS = {"snan": 0x7fa00001, "overflow": 0x42c80000, "underflow": 0xc2dc0000, "subnormal": 0xc2b40000,
                   "ordinary": 0x3f800000, "qnan": 0xffc00000, "plus_inf": 0x7f800000, "minus_inf": 0xff800000,
                   "minus_zero": 0x80000000, "tiny": 0x30800000}


def exp_approx_flags(x_bits):
    """Exception flags (fflags bit order) of the custom EXP instruction for a binary32 bit pattern, the contract
    of rtl-common/fp/README.md ("FP32 exp exception flags"): NV for a signaling NaN; for a finite operand OF|NX
    when the result is +Inf and UF|NX when it is +0 or subnormal; nothing otherwise."""
    if x_bits >> 23 & 0xff == 0xff:
        return EXP_NV if x_bits & 0x7fffff and not x_bits & 0x400000 else 0
    result = exp_approx_bits(x_bits)
    if result == 0x7f800000:
        return EXP_OF | EXP_NX
    return EXP_UF | EXP_NX if result >> 23 == 0 else 0


def _float(value_bits):
    return struct.unpack("<f", struct.pack("<I", value_bits))[0]


def gemv_dataset(n):
    """A (n x n, row-major) and x with entries k/4, |k| <= 8: products are multiples of 1/16 below 4, so
    every partial sum (|.| <= 4n <= 1024) is exact in FP32."""
    rng = _lcg(20261109 + n)
    ai, xi = _ints(rng, n * n, -8, 8), _ints(rng, n, -8, 8)
    gemv = [sum(ai[i * n + j] * xi[j] for j in range(n)) / 16 for i in range(n)]
    gemvt = [sum(ai[i * n + j] * xi[i] for i in range(n)) / 16 for j in range(n)]
    return [v / 4 for v in ai], [v / 4 for v in xi], gemv, gemvt


def trsv_dataset(n):
    """Lower-triangular L x = b with the solution x fixed first: L[i][j] = k/4 (|k| <= 8) below the diagonal,
    nonzero k/4 on it, b = L x exactly. Every partial dot product is a multiple of 1/16 below 1024, and
    (b[i] - dot) is exactly L[i][i]*x[i], so forward substitution reproduces x bit for bit in any order.
    A zero component is the IEEE quotient (+0)/L[i][i] (an exact cancellation rounds to +0), i.e. -0 where
    the diagonal is negative. The unused upper triangle holds NaN, so a kernel that reads it cannot pass."""
    rng = _lcg(20261110 + n)
    xi = _ints(rng, n, -8, 8)
    li = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            li[i][j] = next(rng) % 17 - 8
        li[i][i] = (next(rng) % 8 + 1) * (1 if next(rng) % 2 else -1)
    bi = [sum(li[i][j] * xi[j] for j in range(i + 1)) for i in range(n)]
    lower = [li[i][j] / 4 if j <= i else math.nan for i in range(n) for j in range(n)]
    x = [math.copysign(0.0, li[i][i]) if xi[i] == 0 else xi[i] / 4 for i in range(n)]
    return lower, [v / 16 for v in bi], x


def rforest_dataset(samples):
    """16 complete trees of depth 6 (63 internal nodes in breadth-first order, children 2n+1/2n+2, 64 leaves),
    16 features. Features are k/16, thresholds odd multiples of 1/32 (never equal to a feature, so the
    comparison x > t has no ties), leaves k/64: the per-sample sum of 16 leaves is exact. Node features are
    stored as byte offsets (4f) so no core needs a shift to address the sample row."""
    rng = _lcg(20261111 + samples)
    xi = _ints(rng, samples * B1_FEATURES, -128, 127)
    feature = _ints(rng, B1_TREES * B1_NODES, 0, B1_FEATURES - 1)
    thr2 = [2 * k + 1 for k in _ints(rng, B1_TREES * B1_NODES, -100, 99)]  # threshold = thr2/32
    leaf = _ints(rng, B1_TREES * B1_LEAVES, -64, 64)
    ref = []
    for s in range(samples):
        total = 0
        for t in range(B1_TREES):
            node = 0
            for _ in range(B1_DEPTH):
                index = t * B1_NODES + node
                node = 2 * node + 1 + (2 * xi[s * B1_FEATURES + feature[index]] > thr2[index])
            total += leaf[t * B1_LEAVES + node - B1_NODES]
        ref.append(total / 64)
    return ([v / 16 for v in xi], [4 * f for f in feature], [v / 32 for v in thr2],
            [v / 64 for v in leaf], ref)


def kmeans_dataset(points):
    """One k-means iteration (K = 8, D = 4): points are k/4 around eight centres, the initial centroids are
    the centres moved by up to 1/2. Squared distances (multiples of 1/16 below 1024) and cluster sums
    (multiples of 1/4 below 2^17) are exact in any order. Labels take the first minimum (strict <, k
    ascending). New centroid = sum/count, one IEEE division; an empty cluster keeps its centroid (the data
    keep every cluster nonempty). Outputs: the labels (as integers) followed by the 32 new coordinates."""
    rng = _lcg(20261112 + points)
    centres = _ints(rng, B1_K * B1_D, -24, 24)
    xi = []
    for _ in range(points):
        k = next(rng) % B1_K
        xi += [max(-32, min(32, centres[k * B1_D + d] + next(rng) % 17 - 8)) for d in range(B1_D)]
    ci = [c + next(rng) % 5 - 2 for c in centres]
    labels, sums, counts = [], [0] * (B1_K * B1_D), [0] * B1_K
    for s in range(points):
        best, label = None, 0
        for k in range(B1_K):
            dist = sum((xi[s * B1_D + d] - ci[k * B1_D + d]) ** 2 for d in range(B1_D))
            if best is None or dist < best:
                best, label = dist, k
        labels.append(label)
        counts[label] += 1
        for d in range(B1_D):
            sums[label * B1_D + d] += xi[s * B1_D + d]
    if min(counts) == 0:
        raise AssertionError("k-means data must keep every cluster nonempty")
    new = [f32(sums[q] / 4 / counts[q // B1_D]) for q in range(B1_K * B1_D)]
    return [v / 4 for v in xi], [v / 4 for v in ci], labels, new


def gelu_dataset(n):
    """x = k/32 in [-4, 4]; y = x/(1 + EXP(-1.702x)) with each step rounded as the kernels do: t = fl(c*x)
    with c = fl(-1.702), e = the custom EXP of t (bit-exact model), d = fl(1 + e), y = fl(x/d)."""
    rng = _lcg(20261113 + n)
    xs = [k / 32 for k in _ints(rng, n, -128, 128)]
    c = f32(GELU_COEFFICIENT)
    ref = []
    for x in xs:
        e = _float(exp_approx_bits(bits(f32(c * x))))
        ref.append(f32(x / f32(1 + e)))
    return xs, ref


def gelu_exact(x):
    """Exact GELU in sigmoid form, x/(1 + exp(-1.702x)), in binary64 (error report against the FP32 kernel)."""
    return x / (1 + math.exp(GELU_COEFFICIENT * x))


def layernorm_dataset(rows, cols):
    """Rows x = m + d with m = k/4 and d made of cols/2 values k/4 (0 < |k| <= 16) and their negatives in
    shuffled order: the row sum is exactly cols*m, so mean = sum*(1/cols) = m and x - mean = d exactly, and
    sum(d^2) (multiples of 1/16 below 2^12) is exact. Then var = sum(d^2)*(1/cols), rstd = 1/sqrt(var+eps)
    (one IEEE square root and one division per row) and y = d*rstd are single roundings."""
    rng = _lcg(20261114 + rows * cols)
    xs, ref = [], []
    eps = f32(LAYERNORM_EPSILON)
    for _ in range(rows):
        m = next(rng) % 17 - 8
        half = [(next(rng) % 16 + 1) * (1 if next(rng) % 2 else -1) for _ in range(cols // 2)]
        d = half + [-v for v in half]
        for i in range(cols - 1, 0, -1):
            j = next(rng) % (i + 1)
            d[i], d[j] = d[j], d[i]
        var = sum(v * v for v in d) / 16 / cols
        rstd = f32(1 / f32(math.sqrt(f32(var + eps))))
        xs += [(m + v) / 4 for v in d]
        ref += [f32(v / 4 * rstd) for v in d]
    return xs, ref


def batch1_reference(case):
    """Expected output words of a batch-1 case (bit patterns; k-means labels as plain integers)."""
    kernel, sizes = batch1_case(case)
    n = sizes[0]
    if kernel in ("gemv", "gemvt"):
        values = gemv_dataset(n)[2 if kernel == "gemv" else 3]
    elif kernel == "trsv":
        values = trsv_dataset(n)[2]
    elif kernel == "rforest":
        values = rforest_dataset(n)[4]
    elif kernel == "kmeans":
        _, _, labels, new = kmeans_dataset(n)
        return labels + [bits(v) for v in new]
    elif kernel == "gelu":
        values = gelu_dataset(n)[1]
    else:
        values = layernorm_dataset(*sizes)[1]
    return [bits(v) for v in values]


def _c_floats(name, values, align=16):
    return (f"float {name}[{len(values)}] __attribute__((aligned({align}))) = {{"
            + ",".join('__builtin_nanf("")' if math.isnan(v) else float.hex(v) + "f" for v in values) + "};")


def _c_words(name, values, align=16):
    return f"uint32_t {name}[{len(values)}] __attribute__((aligned({align}))) = {{" + ",".join(
        str(v) for v in values) + "};"


# RVV LMUL per kernel: N/P (TEST_LMUL = width, 32 elements per instruction at N = 32) unless the kernel's live
# vector values do not fit: the random-forest traversal holds six vector groups plus the v0 mask (LMUL 4), the
# k-means assignment eight plus the mask (LMUL 2). Same LMUL at P4 and P8, so VL = P*LMUL there.
B1_RVV_LMUL = {"rforest": 4, "kmeans": 2}


def _batch1_dummy(kernel, n, threads, arrays):
    """Dummy arrays of a batch-1 image (name, words of data.h): the random forest's feature offsets as a
    table of their own (a generator copy, valid byte offsets into a sample row); every other array aliases
    the region. Node indices, labels and partial-sum slots are computed from comparisons, so they stay in
    range whatever the dummy values are."""
    out = []
    written = {"output", "psum", "km_total"}
    for name, words in arrays:
        if kernel == "rforest" and name == "feat":
            out.append(("const uint32_t *", "feat", words, rforest_dataset(n)[1]))
        else:
            out.append(("float *" if name in written else "const float *", name, words, None))
    return out


def compile_batch1(out, core, width, case, prefix, standard_v=False, dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES, start=None,
                   warmup="none", warmup_align=WARMUP_ALIGN, warm_dcache=False):
    """Image of a batch-1 case: data.h, compile (same flags as compile_case), layout and stack checks, export
    and the negative-control image (last expected word with bit 0 flipped). start optionally selects another
    startup file; warmup, warmup_align and warm_dcache as compile_case (every array of data.h is the kernel's).
    Returns (image, outputs, stack)."""
    _check_warmup_mode(warmup, core)
    kernel, sizes = batch1_case(case)
    n = sizes[0]
    d = out/"images"/f"{core}{width}-{case}"
    d.mkdir(parents=True)
    threads = 1 if core == "rvv" else 4 * width
    lines = [f"#define WORKLOAD {BATCH1_WORKLOAD[kernel]}"]
    consts = []
    if kernel in ("gemv", "gemvt"):
        a, x, _, _ = gemv_dataset(n)
        lines += [f"#define MATRIX_N {n}", _c_floats("a", a), _c_floats("x", x)]
    elif kernel == "trsv":
        lower, b, _ = trsv_dataset(n)
        lines += [f"#define MATRIX_N {n}", _c_floats("a", lower), _c_floats("b", b)]
    elif kernel == "rforest":
        x, feature, thr, leaf, _ = rforest_dataset(n)
        lines += [f"#define DATA_N {n}", f"#define RF_TREES {B1_TREES}", f"#define RF_DEPTH {B1_DEPTH}",
                  f"#define RF_FEATURES {B1_FEATURES}", f"#define RF_NODES {B1_NODES}", f"#define RF_LEAVES {B1_LEAVES}",
                  _c_floats("a", x), _c_words("feat", feature), _c_floats("thr", thr), _c_floats("leaf", leaf)]
    elif kernel == "kmeans":
        x, cent, _, _ = kmeans_dataset(n)
        slots = threads if core != "rvv" else 32
        lines += [f"#define DATA_N {n}", f"#define KM_K {B1_K}", f"#define KM_D {B1_D}",
                  f"#define KM_PARTIALS {B1_KM_PARTIALS}", _c_floats("a", x), _c_floats("cent", cent),
                  # Per-worker partial sums [q][worker] (RVV: one worker per element position, VL <= 32).
                  f"float psum[{B1_KM_PARTIALS * slots}] __attribute__((aligned(16)));",
                  f"float km_total[{B1_KM_PARTIALS}] __attribute__((aligned(16)));"]
        consts = [1.0]
    elif kernel == "gelu":
        x, _ = gelu_dataset(n)
        lines += [f"#define DATA_N {n}", _c_floats("a", x)]
        consts = [f32(GELU_COEFFICIENT), 1.0]
    else:
        rows, cols = sizes
        x, _ = layernorm_dataset(rows, cols)
        lines += [f"#define LN_ROWS {rows}", f"#define LN_COLS {cols}", _c_floats("a", x)]
        consts = [1 / cols, f32(LAYERNORM_EPSILON), 1.0]
    ref = batch1_reference(case)
    lines.insert(1, f"#define OUTPUTS {len(ref)}")
    if consts:
        # In the data region: a float literal would be loaded from .rodata, which both layouts keep beside the code.
        lines.append(_c_floats("kconst", consts))
    lines.append(f"uint32_t expected[{len(ref)}]={{" + ",".join(f"0x{w:08x}U" for w in ref) + "};")
    lines.append(f"float output[{len(ref)}] __attribute__((aligned(16)))={{" + ",".join("12345.0f" for _ in ref) + "};")
    lmul = B1_RVV_LMUL.get(kernel, width)
    warm_record = None
    if warmup == "dummy":
        arrays = [(m[1], int(m[2])) for m in re.finditer(r"^(?:float|uint32_t) (\w+)\[(\d+)\]", "\n".join(lines), re.M)
                  if m[1] != "expected"]
        warm_lines, warm_record = warmup_header(_batch1_dummy(kernel, n, threads, arrays), warmup_align)
        lines += warm_lines
    if warm_dcache:
        lines += warm_set_lines("\n".join(lines))
    (d/"data.h").write_text("\n".join(lines) + "\n")
    flags = ["-DBASELINE_RVV", f"-DTEST_LMUL={lmul}"] if core == "rvv" else [f"-DTEST_THREADS={threads}"]
    if case in BATCH1_VARIANTS:
        _, cores, switch = BATCH1_VARIANTS[case]
        if core not in cores:
            raise ValueError(f"{case} is written for {', '.join(cores)} only")
        flags.append(f"-D{switch}")
    if standard_v:
        if core != "rvv":
            raise ValueError("The standard-V opcode map is RVV-only")
        flags.append("-DRVV_STANDARD_OPCODE_MAP=1")
    script, data_start, stack_bottom = _layout(d, dmem_bytes, ROOT/"tests/link.ld", rodata_in_dmem=False, code_bytes=code_bytes)
    # Every thread has a 512 B stack below the stack top; more than 32 threads (GPU N64) reach lower.
    stack_bottom -= max(0, threads - 32) * 512
    link_image(d, [prefix+"gcc", "-march="+(RVV_MARCH if core == "rvv" else SCALAR_MARCH), "-mabi=ilp32f",
         "-O1", "-ffp-contract=off", "-fno-builtin", "-fno-tree-vectorize", "-fno-unroll-loops",
         "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-fno-pie", "-no-pie", *REPRODUCIBLE_LINK,
         "-fstack-usage", "-I", str(d), "-I", str(ROOT/"tests/dlpbench"), *flags,
         str(ROOT/"tests/assumption1/batch1_kernels.c"), str(start or ROOT/"tests/assumption1/scaling_start.s"),
         "-Wl,-T,"+str(script), "-Wl,-Map,"+str(d/"program.map"), integer_runtime(d, prefix), "-o", str(d/"program.elf")],
        script, prefix, warm_record)
    run([prefix+"objdump", "-h", str(d/"program.elf")], d/"sections.txt")
    if ".got" in (d/"sections.txt").read_text(): raise RuntimeError("Unexpected GOT")
    run([prefix+"objdump", "-d", str(d/"program.elf")], d/"disassembly.txt")
    check_image_isa(d/"disassembly.txt", core)
    run([prefix+"nm", "-n", str(d/"program.elf")], d/"symbols.txt")
    # No library helper (soft float, integer divide, memset/memcpy) and no constant pool: every constant of a
    # batch-1 kernel is an object of the data region, so its loads go to the data region like its arrays.
    if re.search(r"<(__\w+|memset|memcpy|memmove)>:", (d/"disassembly.txt").read_text()):
        raise RuntimeError("Library helper linked into a batch-1 image")
    if re.search(r"^ \.s?rodata\S*\s+0x[0-9a-f]+\s+0x(?!0+\b)[0-9a-f]+", (d/"program.map").read_text(), re.M):
        raise RuntimeError("Constant pool (.rodata) in a batch-1 image")
    symbols = (d/"symbols.txt").read_text()
    if int(re.search(r"^([0-9a-f]+) \w __bss_end$", symbols, re.M)[1], 16) >= stack_bottom:
        raise _collision("Data/stack collision", warm_record)
    stack = stack_bound(d, THREAD_STACK_BYTES)
    if warm_dcache: check_warm_stack(d)
    if warm_record is not None: check_warmup_image(d, warm_record)
    _export(d, prefix, dmem_bytes, data_start, code_bytes)
    index = int(re.search(r"^([0-9a-f]+) [Dd] expected$", symbols, re.M)[1], 16)//4 + len(ref) - 1
    words = (d/"main.hex").read_text().splitlines(); words[index] = f"{int(words[index], 16) ^ 1:08x}"
    (d/"main_bad.hex").write_text("\n".join(words) + "\n")
    return d, len(ref), stack


# ---------------------------------------------------------------------------------------------------------
# Desynchronized SPMD kernels (tests/assumption1/desync_kernels.c) for the D-side organization experiments:
# the threads' accesses are not in lockstep (contiguous unequal blocks, irregular CSR rows, per-thread
# pointer chains), so same-cycle stitching onto a wide port finds little to stitch. SPMD cores only (GPU,
# Carillon, MIMD); same data rules as the other kernels (small dyadic values, bit-exact oracles that do not
# depend on the partition). DSAXPY/DSGATHER reuse the data and references of axpy{n}/gather{n}, so each is
# the blocked, imbalanced counterpart of the thread-strided kernel of the same size.
#   dsaxpy{n}    blocked AXPY, unequal blocks     dsaxpy{n}e  the same with equal blocks (layout alone)
#   dsgather{n}  blocked gather, unequal blocks   dsspmv{n}   CSR SpMV, n rows of 1..15 nonzeros (mean 8)
#   dschase{n}   pointer chasing over n nodes, one chain of unequal length per thread
DESYNC_SMALL = ("dsaxpy1024", "dsaxpy1024e", "dsgather1024", "dsspmv512", "dschase1024")
DESYNC_LARGE = ("dsaxpy16384", "dsaxpy16384e", "dsgather16384", "dsspmv4096", "dschase16384")
DESYNC_CASES = DESYNC_SMALL + DESYNC_LARGE
DESYNC_WORKLOAD = {"dsaxpy": 20, "dsgather": 21, "dsspmv": 22, "dschase": 23}
DESYNC_CORES = ("gpu", "carillon", "mimd")
DS_SPMV_MAX_ROW = 15      # nonzeros per row uniform in 1..DS_SPMV_MAX_ROW
DS_ALPHA = 0.75           # DSAXPY scale, as axpy{n}


def desync_case(case):
    """(kernel, n, equal_blocks) of a desynchronized case name; ValueError for anything else."""
    match = re.fullmatch(r"(dsaxpy|dsgather|dsspmv|dschase)(\d+)(e?)", case)
    if not match or case not in DESYNC_CASES:
        raise ValueError(f"Unknown desynchronized case {case}")
    return match[1], int(match[2]), bool(match[3])


def desync_partition(n, threads, equal=False):
    """Block boundaries part[0..threads] of n items over threads contiguous blocks. Unequal blocks have
    weights threads + t (t = 0..threads-1), so the last thread's block is (2 - 1/threads) times the
    first one's; part[t] = floor(n * sum of the weights below t / sum of all weights). Equal blocks:
    part[t] = floor(n*t/threads). Every item belongs to exactly one block; a block may be empty only
    when n < threads (never for the registered cases)."""
    if equal:
        return [n * t // threads for t in range(threads + 1)]
    total = threads * (3 * threads - 1) // 2
    return [n * (t * (2 * threads + t - 1) // 2) // total for t in range(threads + 1)]


def dsspmv_dataset(n):
    """CSR matrix with n rows of 1..DS_SPMV_MAX_ROW nonzeros (fixed-seed LCG), column indices uniform in
    [0, n) as byte offsets, values and x entries k/4 with |k| <= 8: every product is a multiple of 1/16
    below 4 and every row sum below 60, so y = A x is exact in FP32 in any order."""
    rng = _lcg(20261115 + n)
    lengths = _ints(rng, n, 1, DS_SPMV_MAX_ROW)
    rowptr = [0]
    for length in lengths:
        rowptr.append(rowptr[-1] + length)
    nnz = rowptr[-1]
    col = _ints(rng, nnz, 0, n - 1)
    vi = _ints(rng, nnz, -8, 8)
    xi = _ints(rng, n, -8, 8)
    ref = [sum(vi[k] * xi[col[k]] for k in range(rowptr[r], rowptr[r + 1])) / 16 for r in range(n)]
    return rowptr, [4 * c for c in col], [v / 4 for v in vi], [v / 4 for v in xi], ref


def dschase_dataset(n, threads):
    """Pointer chains over n nodes: a fixed random permutation of the nodes (independent of threads) cut
    into threads chains by desync_partition (unequal lengths). next[node] is the byte offset of the
    chain's next node (the last node points to itself), head[t] the byte offset of chain t's first
    node, len[t] its length; val = a of dataset(0, n) (k/4, |k| <= 8), so the chain sums are exact.
    Output t is the sum of val over chain t."""
    ai = dataset(0, n)[0]
    perm, state = list(range(n)), 20261116
    for i in range(n - 1, 0, -1):
        state = (state * 1103515245 + 12345) % 2**31
        j = state % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    part = desync_partition(n, threads)
    nxt = [4 * node for node in range(n)]
    for t in range(threads):
        for i in range(part[t], part[t + 1] - 1):
            nxt[perm[i]] = 4 * perm[i + 1]
    head = [4 * perm[part[t]] for t in range(threads)]
    length = [part[t + 1] - part[t] for t in range(threads)]
    ref = [sum(ai[perm[i]] for i in range(part[t], part[t + 1])) / 4 for t in range(threads)]
    return nxt, [v / 4 for v in ai], head, length, ref


def desync_reference(case, threads):
    """Expected output words of a desynchronized case (bit patterns). threads matters for dschase alone
    (one output per thread); the other kernels' outputs do not depend on the partition."""
    kernel, n, _ = desync_case(case)
    if kernel == "dsaxpy":
        ai, bi = dataset(0, n)[:2]
        values = [(3 * x + 4 * y) / 16 for x, y in zip(ai, bi)]
    elif kernel == "dsgather":
        values = gather_dataset(n)[4]
    elif kernel == "dsspmv":
        values = dsspmv_dataset(n)[4]
    else:
        values = dschase_dataset(n, threads)[4]
    return [bits(v) for v in values]


def desync_work(case, threads):
    """Host model of the work assignment: per thread the number of data loads and stores the algorithm
    performs (markers, partition-table reads and loop overhead excluded), used to check that the whole
    output is produced exactly once and to compare with the simulator's access counters."""
    kernel, n, equal = desync_case(case)
    if kernel in ("dsaxpy", "dsgather"):
        part = desync_partition(n, threads, equal)
        per_item = 2 if kernel == "dsaxpy" else 4
        return [{"items": part[t + 1] - part[t], "loads": per_item * (part[t + 1] - part[t]),
                 "stores": part[t + 1] - part[t]} for t in range(threads)]
    if kernel == "dsspmv":
        rowptr = dsspmv_dataset(n)[0]
        out = []
        for t in range(threads):
            rows = range(t, n, threads)
            nnz = sum(rowptr[r + 1] - rowptr[r] for r in rows)
            out.append({"items": len(rows), "loads": 2 * len(rows) + 3 * nnz, "stores": len(rows)})
        return out
    length = dschase_dataset(n, threads)[3]
    return [{"items": length[t], "loads": 2 * length[t] + 2, "stores": 1} for t in range(threads)]


def _check_spmd_image(d, stack_bottom, threads, stack_bytes=THREAD_STACK_BYTES):
    """Common checks of a compiled SPMD image: no GOT, no library helper or constant pool, data below the
    thread stacks, the deepest call chain within the per-thread stack (stack_bytes: THREAD_STACK_BYTES in external
    memory, TCDM_STACK_BYTES in the TCDM). Returns the stack bound."""
    if ".got" in (d/"sections.txt").read_text(): raise RuntimeError("Unexpected GOT")
    if re.search(r"<(__\w+|memset|memcpy|memmove)>:", (d/"disassembly.txt").read_text()):
        raise RuntimeError("Library helper linked into an SPMD image")
    if re.search(r"^ \.s?rodata\S*\s+0x[0-9a-f]+\s+0x(?!0+\b)[0-9a-f]+", (d/"program.map").read_text(), re.M):
        raise RuntimeError("Constant pool (.rodata) in an SPMD image")
    symbols = (d/"symbols.txt").read_text()
    if int(re.search(r"^([0-9a-f]+) \w __bss_end$", symbols, re.M)[1], 16) >= stack_bottom - max(0, threads - 32) * 512:
        raise RuntimeError("Data/stack collision")
    return stack_bound(d, stack_bytes)


def desync_header(case, threads):
    """data.h of a desynchronized case for threads SPMD threads: WORKLOAD, OUTPUTS, the arrays, the
    partition or chain tables, expected[] and the sentinel-filled output[]."""
    kernel, n, equal = desync_case(case)
    lines = [f"#define WORKLOAD {DESYNC_WORKLOAD[kernel]}"]
    if kernel in ("dsaxpy", "dsgather"):
        part = desync_partition(n, threads, equal)
        if kernel == "dsaxpy":
            ai, bi = dataset(0, n)[:2]
            lines += [f"#define DATA_N {n}", _c_floats("a", [v / 4 for v in ai]), _c_floats("b", [v / 4 for v in bi]),
                      _c_floats("kconst", [DS_ALPHA])]
        else:
            ai, bi, ci, perm, _ = gather_dataset(n)
            lines += [f"#define DATA_N {n}", _c_floats("a", [v / 4 for v in ai]), _c_floats("b", [v / 4 for v in bi]),
                      _c_floats("c", [v / 4 for v in ci]), _c_words("off", [4 * p for p in perm])]
        lines.append(_c_words("part", part))
    elif kernel == "dsspmv":
        rowptr, col, val, x, _ = dsspmv_dataset(n)
        lines += [f"#define MATRIX_N {n}", f"#define NNZ {rowptr[-1]}", _c_words("rowptr", rowptr),
                  _c_words("col", col), _c_floats("val", val), _c_floats("x", x)]
    else:
        nxt, val, head, length, _ = dschase_dataset(n, threads)
        lines += [f"#define DATA_N {n}", _c_words("next", nxt), _c_floats("val", val), _c_words("head", head),
                  _c_words("len", length)]
    ref = desync_reference(case, threads)
    lines.insert(1, f"#define OUTPUTS {len(ref)}")
    lines.append(f"uint32_t expected[{len(ref)}]={{" + ",".join(f"0x{w:08x}U" for w in ref) + "};")
    lines.append(f"float output[{len(ref)}] __attribute__((aligned(16)))={{" + ",".join("12345.0f" for _ in ref) + "};")
    return "\n".join(lines) + "\n", len(ref)


def _desync_dummy(case, threads, arrays):
    """Dummy arrays of a desynchronized image (name, words of data.h): copies of the tables that steer the
    accesses (partition, gather offsets, CSR row pointers and columns, chain links, heads and lengths) from
    the same generators; the values alias the region."""
    kernel, n, equal = desync_case(case)
    tables = {}
    if kernel in ("dsaxpy", "dsgather"):
        tables["part"] = desync_partition(n, threads, equal)
        if kernel == "dsgather":
            tables["off"] = _dummy_offsets(n)
    elif kernel == "dsspmv":
        rowptr, col = dsspmv_dataset(n)[:2]
        tables.update(rowptr=rowptr, col=col)
    else:
        nxt, _, head, length, _ = dschase_dataset(n, threads)
        tables.update(next=nxt, head=head, len=length)
    return [("const uint32_t *", name, words, tables[name]) if name in tables else
            ("float *" if name == "output" else "const float *", name, words, None) for name, words in arrays]


def compile_desync(out, core, width, case, prefix, dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES, start=None, warmup="none",
                   warmup_align=WARMUP_ALIGN, warm_dcache=False):
    """Image of a desynchronized case (SPMD cores only, TEST_THREADS = 4*width): data.h, compile with the
    flags of compile_case, layout and stack checks, export and the negative-control image (last expected
    word with bit 0 flipped). start: another startup file; warmup, warmup_align and warm_dcache as compile_case
    (every array of data.h is the kernel's). Returns (image, outputs, stack)."""
    if core not in DESYNC_CORES:
        raise ValueError(f"{case} is an SPMD kernel written for {', '.join(DESYNC_CORES)} only")
    _check_warmup_mode(warmup, core)
    threads = 4 * width
    d = out/"images"/f"{core}{width}-{case}"
    d.mkdir(parents=True)
    header, outputs = desync_header(case, threads)
    warm_record = None
    if warmup == "dummy":
        arrays = [(m[1], int(m[2])) for m in re.finditer(r"^(?:float|uint32_t) (\w+)\[(\d+)\]", header, re.M)
                  if m[1] != "expected"]
        warm_lines, warm_record = warmup_header(_desync_dummy(case, threads, arrays), warmup_align)
        header += "\n".join(warm_lines) + "\n"
    if warm_dcache:
        header += "\n".join(warm_set_lines(header)) + "\n"
    (d/"data.h").write_text(header)
    script, data_start, stack_bottom = _layout(d, dmem_bytes, ROOT/"tests/link.ld", rodata_in_dmem=False, code_bytes=code_bytes)
    link_image(d, [prefix+"gcc", "-march="+SCALAR_MARCH, "-mabi=ilp32f",
         "-O1", "-ffp-contract=off", "-fno-builtin", "-fno-tree-vectorize", "-fno-unroll-loops",
         "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-fno-pie", "-no-pie", *REPRODUCIBLE_LINK,
         "-fstack-usage", "-I", str(d), "-I", str(ROOT/"tests/dlpbench"), f"-DTEST_THREADS={threads}",
         str(ROOT/"tests/assumption1/desync_kernels.c"), str(start or ROOT/"tests/assumption1/scaling_start.s"),
         "-Wl,-T,"+str(script), "-Wl,-Map,"+str(d/"program.map"), integer_runtime(d, prefix), "-o", str(d/"program.elf")],
        script, prefix, warm_record)
    run([prefix+"objdump", "-h", str(d/"program.elf")], d/"sections.txt")
    run([prefix+"objdump", "-d", str(d/"program.elf")], d/"disassembly.txt")
    check_image_isa(d/"disassembly.txt", core)
    run([prefix+"nm", "-n", str(d/"program.elf")], d/"symbols.txt")
    try:
        stack = _check_spmd_image(d, stack_bottom, threads)
    except RuntimeError as error:
        if warm_record is not None and "collision" in str(error):
            raise WarmupDoesNotFit(f"{error} (with the dummy data set of the warm-up pass)") from error
        raise
    if warm_dcache: check_warm_stack(d)
    if warm_record is not None: check_warmup_image(d, warm_record)
    _export(d, prefix, dmem_bytes, data_start, code_bytes)
    symbols = (d/"symbols.txt").read_text()
    index = int(re.search(r"^([0-9a-f]+) [Dd] expected$", symbols, re.M)[1], 16)//4 + outputs - 1
    words = (d/"main.hex").read_text().splitlines(); words[index] = f"{int(words[index], 16) ^ 1:08x}"
    (d/"main_bad.hex").write_text("\n".join(words) + "\n")
    return d, outputs, stack


LLVM_CASES = ("gemm32_llvm", "reduce1024_llvm", "softmax1024_llvm", "gather1024_llvm")
# Memory-organization study, step 3 (2026-11-04): problems larger than the 64 KB data cache (memory.dmem_bytes > 64 KiB).
LARGE_CASES = ("gemm64", "gemm128", "reduce65536", "softmax16384", "gather16384")
LARGE_LLVM_CASES = tuple(case + "_llvm" for case in LARGE_CASES)
# Framework sources keep -O1 without vectorization (as workloads/compiler/fp64_build.py); kernel
# sources follow with the compiler-only kernel flags of workloads/software_stack/build.py. Kernels
# keep the default FP contraction (FMA): exact for the dyadic GEMM/REDUCE data, within the softmax
# tolerance, and the arithmetic every core's FMA lanes provide.
LLVM_BASE = ["--target=riscv32-unknown-elf", "-mabi=ilp32f", "-ffreestanding", "-fno-builtin", "-fno-pic",
             "-fno-pie", "-fno-strict-aliasing", "-msmall-data-limit=0", "-mno-relax", "-fstack-usage"]
LLVM_FRAMEWORK = ["-O1", "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize", "-fno-unroll-loops"]
LLVM_KERNEL = ["-O2", "-fvectorize", "-fslp-vectorize", "-funroll-loops", "-ffp-contract=on"]
LLVM_OPENCL = ["-x", "cl", "-cl-std=CL1.2", "-Xclang", "-finclude-default-header"]
# RVV: exact VLEN (32 x P), LMUL N/P (one instruction covers N FP32 elements, as the hand kernels'
# TEST_LMUL), and EVL tail folding instead of VLMAX blocks with a scalar remainder.
LLVM_RVV_EVL = ["-mllvm", "-prefer-predicate-over-epilogue=predicate-dont-vectorize",
                "-mllvm", "-force-tail-folding-style=data-with-evl"]


def compile_llvm(out, core, n, p, case, prefix, clang, dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES, *, hardware_elements=None,
                 warmup="none", warm_dcache=False):
    """Compiler version of GEMM/REDUCE/SOFTMAX/GATHER (tests/assumption1/llvm), LLVM 20; size from the name.

    Same data, markers, in-program checks and negative controls as compile_case/compile_softmax. One pass, no
    data-cache warm-up: warmup must be "none" and warm_dcache false.
    """
    require_one_pass("the LLVM kernels", warmup)
    require_cold_cache("the LLVM kernels", warm_dcache)
    hw_n = p if hardware_elements is None else hardware_elements
    width = n // hw_n if core == "rvv" else n // 4
    d = out/"images"/f"{core}{width}-{case}"
    d.mkdir(parents=True)
    src = ROOT/"tests/assumption1/llvm"
    sized = re.fullmatch(r"(gemm|reduce|softmax|gather)(\d+)_llvm", case)
    if not sized:
        raise ValueError(f"Unknown compiler-version case {case}")
    kernel_name, size = sized[1], int(sized[2])
    if kernel_name == "softmax":
        workload, values = 3, inputs(size)
        arrays = {"a": values}
        expected = [bits(x) for x in reference(values)]
        extra = [f"float exps[{size}], output[{size}];"]
    elif kernel_name == "gather":
        workload = 4
        ai, bi, ci, perm, ref = gather_dataset(size)
        arrays = {"a": [x / 4 for x in ai], "b": [x / 4 for x in bi], "c": [x / 4 for x in ci]}
        expected = [bits(x) for x in ref]
        extra = [f"uint32_t off[{size}] __attribute__((aligned(16)))={{" + ",".join(str(4 * x) for x in perm) + "};",
                 f"float output[{size}];"]
    else:
        kind = 1 if kernel_name == "gemm" else 0
        ai, bi, _, ref = dataset(kind, size)
        workload = 1 if kind == 1 else 2
        if workload == 2:
            ref = [sum(ai) / 4]
        arrays = {"a": [x / 4 for x in ai], **({"b": [x / 4 for x in bi]} if workload == 1 else {})}
        expected = [bits(x) for x in ref]
        extra = [f"float output[{len(ref)}]={{" + ",".join("12345.0f" for _ in ref) + "};"]
    header = [f"#define WORKLOAD {workload}", f"#define DATA_N {len(arrays['a'])}", f"#define OUTPUTS {len(expected)}",
              *[f"extern float {k}[{len(v)}];" for k, v in arrays.items()],
              *([f"extern float exps[{size}];"] if workload == 3 else []),
              *([f"extern uint32_t off[{size}];"] if workload == 4 else []),
              f"extern float output[{len(expected)}];", f"extern uint32_t expected[{len(expected)}];"]
    (d/"data.h").write_text("\n".join(header) + "\n")
    definitions = ["#include <stdint.h>",
                   *[f"float {k}[{len(v)}] __attribute__((aligned(16)))={{" + ",".join(f"{x:.8f}f" for x in v) + "};"
                     for k, v in arrays.items()],
                   *extra, f"uint32_t expected[{len(expected)}]={{" + ",".join(f"0x{x:08x}U" for x in expected) + "};"]
    (d/"data.c").write_text("\n".join(definitions) + "\n")
    scalar = SCALAR_MARCH
    threads = ["-DBASELINE_RVV"] if core == "rvv" else [f"-DTEST_THREADS={n}"]
    framework = [*LLVM_BASE, f"-march={scalar}", *LLVM_FRAMEWORK, *threads, "-I", str(d), "-I", str(src)]
    if core == "rvv":
        vlen = 32 * hw_n
        kernel = [*LLVM_BASE, f"-march={scalar}_zve32f_zvl{vlen}b", *LLVM_KERNEL, f"-mrvv-vector-bits={vlen}",
                  "-mllvm", f"-riscv-v-register-bit-width-lmul={width}", *LLVM_RVV_EVL, "-I", str(src)]
        kernel_source = src/"kernels_rvv.c"
    else:
        kernel = [*LLVM_BASE, f"-march={scalar}", *LLVM_OPENCL, *LLVM_KERNEL, "-I", str(src)]
        kernel_source = src/"kernels.cl"
    if kernel_name == "gemm" and size != 32:
        kernel.append(f"-DGEMM_N={size}")
    script, data_start, stack_bottom = _layout(d, dmem_bytes, src/"link.ld", rodata_in_dmem=True, code_bytes=code_bytes)
    objects = []
    for name, source, flags in (("harness", src/"harness.c", framework), ("data", d/"data.c", framework),
                                ("kernels", kernel_source, kernel),
                                ("start", ROOT/"tests/assumption1/scaling_start.s", [*LLVM_BASE, f"-march={scalar}"])):
        run([clang, *flags, "-c", str(source), "-o", str(d/f"{name}.o")], d/f"{name}_compile.log")
        objects.append(str(d/f"{name}.o"))
    (d/"kernel_flags.txt").write_text(" ".join([clang, *kernel]) + "\n")
    run([prefix+"gcc", f"-march={scalar}", "-mabi=ilp32f", "-nostdlib", "-static", "-fno-pie", "-no-pie",
         *REPRODUCIBLE_LINK, "-Wl,--no-relax", "-Wl,-T,"+str(script),
         "-Wl,-Map,"+str(d/"program.map"), *objects, integer_runtime(d, prefix), "-o", str(d/"program.elf")], d/"link.log")
    run([prefix+"objdump", "-h", str(d/"program.elf")], d/"sections.txt")
    if ".got" in (d/"sections.txt").read_text(): raise RuntimeError("Unexpected GOT")
    run([prefix+"objdump", "-d", str(d/"program.elf")], d/"disassembly.txt")
    check_image_isa(d/"disassembly.txt", core)
    run([prefix+"nm", "-n", str(d/"program.elf")], d/"symbols.txt")
    symbols = (d/"symbols.txt").read_text()
    if int(re.search(r"^([0-9a-f]+) \w __bss_end$", symbols, re.M)[1], 16) >= stack_bottom:
        raise RuntimeError("Data/stack collision")
    if re.search(r"\b(memset|memcpy|__\w+sf\w*)\b", (d/"disassembly.txt").read_text()):
        raise RuntimeError("Library or soft-float call in a compiler-version image")
    stack = stack_bound(d, THREAD_STACK_BYTES)
    _export(d, prefix, dmem_bytes, data_start, code_bytes)
    index = int(re.search(r"^([0-9a-f]+) [Dd] expected$", symbols, re.M)[1], 16)//4 + len(expected) - 1
    words = (d/"main.hex").read_text().splitlines()
    words[index] = (f"{softmax_negative_word(int(words[index], 16), src/'harness.c'):08x}" if workload == 3
                    else f"{int(words[index], 16) ^ 1:08x}")
    (d/"main_bad.hex").write_text("\n".join(words) + "\n")
    return d, len(expected), stack


MAIN_MEMORY_PROBE = "mainmem"
MAIN_MEMORY_PROBE_EXPECTED = [0x00a00093, 0x5eed0013, 0xc0de0001, 0xc0de0002, 0x0b0da7a0, 0x70b0f00d]


def compile_main_memory_probe(out, core, width, prefix, dmem_bytes=LEGACY_DMEM, code_bytes=CODE_BYTES, *,
                              warmup="none", warm_dcache=False):
    """Image of tests/assumption1/main_memory_probe.c (case mainmem): loads of the code region and of a
    read-only constant beside the code, a store into the first word of the data region and into the top word
    of the main memory. (image, outputs, stack bound); main_bad.hex flips the last expected word. One pass, no
    data-cache warm-up: warmup must be "none" and warm_dcache false."""
    from workloads.runtime.common.layout import main_memory_map
    require_one_pass("the main-memory probe", warmup)
    require_cold_cache("the main-memory probe", warm_dcache)
    d = out/"images"/f"{core}{width}-{MAIN_MEMORY_PROBE}"
    d.mkdir(parents=True)
    m = main_memory_map(code_bytes, dmem_bytes)
    threads = 1 if core == "rvv" else 4*width
    script, data_start, stack_bottom = _layout(d, dmem_bytes, ROOT/"tests/link.ld", rodata_in_dmem=False,
                                               code_bytes=code_bytes)
    run([prefix+"gcc", "-march="+(RVV_MARCH if core == "rvv" else SCALAR_MARCH), "-mabi=ilp32f", "-O1",
         "-fno-builtin", "-ffreestanding", "-nostdlib", "-static", "-fno-pic", "-fno-pie", "-no-pie",
         *REPRODUCIBLE_LINK, "-fstack-usage", f"-DTEST_THREADS={threads}", f"-DDATA_BASE={m['data_base']:#x}u",
         f"-DMAIN_TOP={m['main_bytes']:#x}u", str(ROOT/"tests/assumption1/main_memory_probe.c"),
         str(ROOT/"tests/assumption1/scaling_start.s"), "-Wl,-T,"+str(script), "-Wl,-Map,"+str(d/"program.map"),
         "-o", str(d/"program.elf")], d/"compile.log")
    run([prefix+"objdump", "-h", str(d/"program.elf")], d/"sections.txt")
    run([prefix+"objdump", "-d", str(d/"program.elf")], d/"disassembly.txt")
    check_image_isa(d/"disassembly.txt", core)
    run([prefix+"nm", "-n", str(d/"program.elf")], d/"symbols.txt")
    symbols = (d/"symbols.txt").read_text()
    sym = lambda name: int(re.search(rf"^([0-9a-f]+) \w {name}$", symbols, re.M)[1], 16)
    if not sym("probe_code") < code_bytes or not sym("probe_rodata") < code_bytes:
        raise RuntimeError("The probe's code word and read-only constant must be in the code region")
    if sym("__bss_end") >= stack_bottom or data_start <= m["data_base"] and dmem_bytes != LEGACY_DMEM:
        raise RuntimeError("Probe data collide with the stacks or with its data-region word")
    stack = stack_bound(d, THREAD_STACK_BYTES)
    _export(d, prefix, dmem_bytes, data_start, code_bytes)
    index = sym("expected")//4 + len(MAIN_MEMORY_PROBE_EXPECTED) - 1
    words = (d/"main.hex").read_text().splitlines(); words[index] = f"{int(words[index], 16) ^ 1:08x}"
    (d/"main_bad.hex").write_text("\n".join(words) + "\n")
    return d, len(MAIN_MEMORY_PROBE_EXPECTED), stack


def link_main_memory_parameters():
    """Core-top parameters of the 128 KiB main memory of tests/link.ld and tests/link_tcdm.ld (64 KiB code
    region, 64 KiB data region at 0x10000; the instruction side covers the whole memory): the widths and the
    host word the check benches of compile_assembly images build their cores with."""
    from tools.lib.memory_config import capacity_parameters
    return capacity_parameters({"memory": {}})


def compile_assembly(directory, args, source, defines=(), start=None, link=None):
    """Build a non-PIC image of one main memory (main.hex); reject GOTs. start and link replace
    tests/assumption1/start.s and tests/link.ld (e.g. the scratchpad layout: rvv_tcdm_start.S, link_tcdm.ld)."""
    elf = directory / "program.elf"
    # -no-pie only controls linking. Linux GCC still passes -fpic to GAS for
    # assembly unless code generation is explicitly non-PIC/non-PIE as well.
    run([args.prefix + "gcc", "-march=" + RVV_MARCH, "-mabi=ilp32f",
         "-nostdlib", "-static", "-fno-pic", "-fno-pie", "-no-pie",
         *REPRODUCIBLE_LINK, *defines, str(source),
         str(start or ROOT / "tests/assumption1/start.s"),
         "-Wl,-T," + str(link or ROOT / "tests/link.ld"), "-o", str(elf)], directory / "compile.log")
    sections = directory / "sections.txt"
    run([args.prefix + "objdump", "-h", str(elf)], sections)
    # An explicit .option pic in a test can override compiler flags. Fail before
    # simulation instead of silently loading a zero-filled GOT from missing data.
    if re.search(r"^\s*\d+\s+\.got(?:\.\S+)?\s+(?!0{8}\b)[0-9a-fA-F]+\b",
                 sections.read_text(), re.MULTILINE):
        raise RuntimeError(f"Unexported GOT in assembly image: {sections}")
    run([args.prefix + "objdump", "-d", str(elf)], directory / "disassembly.txt")
    # The one image of the 128 KiB main memory of tests/link.ld and tests/link_tcdm.ld.
    main_image(elf, directory, args.prefix, 2 * LEGACY_DMEM)
    return elf
