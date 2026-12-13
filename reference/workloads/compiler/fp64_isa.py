"""Fail-closed *emitted-code* audit for the bounded FP64 qualification kernels.

This is NOT a full ISA decoder, a numeric proof, or a memory-safety proof.
The contract assumes the opt-in FP64/strict IEEE/V10 hardware configuration.
It deliberately accepts less than the RTL: ordinary scalar I/D, small S data
movement/conversion helpers, and the e32-index/e64 vector subset used by
DGEMM/DOT/SpMV. Additional workloads must explicitly extend/review this list.

Encoding references in this repository:
  RVV-RTL/frontend/RvvDecoder.sv (scalar OP is NOT M; reserved aliases rejected)
  GPU-RTL/front/GpuDecoder.sv and GpuFp64Decoder.sv
  MIMD-RTL/front/MimdDecoder.sv
  SIMD-RTL/front/CarillonDecoder.sv (no LBU/LHU, no integer DIV/REM)
  rtl-common/fp/CommonFp64Decode.sv (RV32 conversions, no FMV.X.D/FMV.D.X)

Register-pair cores (PAIR_CORES: gpu, mimd): the f registers are 32-bit words and an
FP64 value lives in an aligned even/odd pair (bits 31:0 in the even word). Their FP64
programs are built with the soft-float calling convention (ilp32, ELF float ABI 0) and
the 16 odd f registers reserved, so the audit rejects every odd f-register operand of
any FP instruction (and so every D instruction with an odd FP operand). RVV and Carillon
keep standard D (ilp32d).

The final ELF, not disassembler spellings or -march attributes, is authoritative.
All executable bytes are decoded, including unreachable code/padding. No dynamic
objects, unresolved symbols, relocations, compressed instructions, or unexpected
function definitions are permitted. The default function allowlist rejects
compiler runtime/soft-float helpers even if their implementations use legal I.
Vector vtype is propagated over the bounded direct control-flow graph; unknown
vtype at a vector operation fails closed. Calls invalidate the caller's vtype.
Canonical RET is interpreted under the ordinary call/return ABI, not a proof of
stack/return-address integrity. Static auditing cannot prove legal dynamic frm
values, effective addresses, VL, data-dependent control flow, or numerical
correctness; RTL execution still must.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re
import struct


CORES = ("rvv", "gpu", "carillon", "mimd")
RECOMMENDED_MARCH = {
    "rvv": "rv32ifdv_zicsr_zmmul",  # NOT G: G silently authorizes the M divisions and A.
    "gpu": "rv32ifd_zicsr_zmmul",
    "carillon": "rv32ifd_zicsr_zmmul",
    "mimd": "rv32ifd_zicsr_zmmul",
}
# FP64 in 32-bit register pairs (module docstring): ABI and ELF flags of every core's FP64 programs.
PAIR_CORES = ("gpu", "mimd")
ABI = {core: ("ilp32" if core in PAIR_CORES else "ilp32d") for core in CORES}
ELF_FLAGS = {core: (0 if core in PAIR_CORES else 4) for core in CORES}  # float ABI soft (0) or double (4)
PROFILE = "fp64-qualification-v1"
# This explicit opt-in is for the reviewed RV32I implementations in
# workloads/runtime/official/integer_helpers.c, not a libgcc/soft-float waiver.
# Default kernel auditing continues to reject every compiler arithmetic helper.
INTEGER_HELPERS = frozenset((
    "__mulsi3", "__muldi3", "__udivsi3", "__umodsi3", "__divsi3", "__modsi3",
    "__udivdi3", "__umoddi3", "__divdi3", "__moddi3", "__ashldi3",
    "__lshrdi3", "__ashrdi3",
))
FP64_CONVERSION_HELPERS = frozenset(("__floatdidf", "__floatundidf"))
_HELPER = re.compile(
    r"^(?:__|_?aeabi_|__gnu_|__riscv_).*(?:"
    r"(?:add|sub|mul|div|sqrt|neg|eq|ne|lt|le|gt|ge|unord|cmp)(?:sf|df|tf|xf)|"
    r"(?:fix|float|extend|trunc)|(?:div|mod|mul|ashl|ashr|lshr)(?:si|di|ti))"
)


class IsaAuditError(ValueError):
    """Final emitted program is outside the explicitly reviewed profile."""


def _fail(message):
    raise IsaAuditError(message)


def _core(core):
    if core not in CORES:
        _fail(f"Unknown core {core!r}")


def decode_instruction(word: int, core: str) -> str:
    """Return the canonical audited operation; reject every unlisted encoding.

    Passing this function alone does NOT validate vector vtype/register grouping,
    call targets, helper symbols, or ELF structure; use audit_elf for integration.
    """
    _core(core)
    if not isinstance(word, int) or not 0 <= word <= 0xFFFFFFFF:
        _fail("Instruction is not an unsigned 32-bit word")
    if word & 3 != 3:
        _fail("Compressed/short instruction is forbidden")
    if word & 0x1F == 0x1F:
        _fail("Instruction longer than 32 bits is forbidden")
    op, f3, f7 = word & 127, (word >> 12) & 7, word >> 25
    rs1, rs2, rd = (word >> 15) & 31, (word >> 20) & 31, (word >> 7) & 31
    rm = f3 in (0, 1, 2, 3, 4, 7)
    if op == 0x33:
        if f7 == 0:
            return ("add", "sll", "slt", "sltu", "xor", "srl", "or", "and")[f3]
        if f7 == 0x20 and f3 in (0, 5):
            return "sub" if f3 == 0 else "sra"
        if f7 == 1:
            if f3 < 4:
                return ("mul", "mulh", "mulhsu", "mulhu")[f3]
            _fail("Integer DIV/REM are absent on all targets (Zmmul only)")
    elif op == 0x13:
        if f3 in (0, 2, 3, 4, 6, 7):
            return {0: "addi", 2: "slti", 3: "sltiu", 4: "xori", 6: "ori", 7: "andi"}[f3]
        if f3 == 1 and f7 == 0:
            return "slli"
        if f3 == 5 and f7 in (0, 0x20):
            return "srli" if f7 == 0 else "srai"
    elif op == 3:
        loads = {0: "lb", 1: "lh", 2: "lw"}
        if core != "carillon":
            loads.update({4: "lbu", 5: "lhu"})
        if f3 in loads:
            return loads[f3]
    elif op == 0x23 and f3 in (0, 1, 2):
        return ("sb", "sh", "sw")[f3]
    elif op == 0x63 and f3 in (0, 1, 4, 5, 6, 7):
        return {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}[f3]
    elif op == 0x6F:
        return "jal"
    elif op == 0x67 and f3 == 0:
        return "jalr"
    elif op in (0x17, 0x37):
        return "auipc" if op == 0x17 else "lui"
    elif op == 0x73:
        if word == 0x00100073:
            # Startup terminal: GPU/Carillon halt; RVV breakpoint trap, not
            # a portable common-ISA halt instruction or general exception ABI.
            return "ebreak"
        if f3 in (1, 2, 3, 5, 6, 7):
            csr = word >> 20
            if csr == 0xF14 and f3 in (2, 3, 6, 7) and rs1 == 0:
                return "csr.mhartid.read"
            if csr in (1, 2, 3):
                return "csr." + {1: "fflags", 2: "frm", 3: "fcsr"}[csr]
        _fail("Unreviewed CSR/SYSTEM instruction (mhartid must be read-only)")
    elif op == 0x0F:
        # FENCE on every core (RVV: its pass boundary, RVV-RTL/README.md "FENCE"); FENCE.I only
        # on the cores with Zifencei (GPU, MIMD). Canonical fields, no permissive aliases.
        if rd == rs1 == 0 and word >> 28 == 0:
            if f3 == 0:
                return "fence"
            if core in ("gpu", "mimd") and f3 == 1 and word >> 20 == 0:
                return "fence.i"
    elif op in (7, 0x27):
        if f3 in (2, 3):
            return ("fl" if op == 7 else "fs") + ("w" if f3 == 2 else "d")
        if core == "rvv":
            # Unmasked, non-segmented, mew=0. No whole/mask/FOF transfers.
            if (word >> 29) == 0 and not (word & (1 << 28)) and word & (1 << 25):
                mop = (word >> 26) & 3
                if mop == 0 and rs2 == 0 and f3 in (6, 7):
                    if op == 7:
                        return "vle32.v" if f3 == 6 else "vle64.v"
                    if f3 == 7:
                        return "vse64.v"
                if op == 7 and mop == 1 and f3 == 6:
                    return "vluxei32.v"
    elif op in (0x43, 0x47, 0x4B, 0x4F):
        if (word >> 25) & 3 == 1 and rm:
            return {0x43: "fmadd.d", 0x47: "fmsub.d", 0x4B: "fnmsub.d", 0x4F: "fnmadd.d"}[op]
    elif op == 0x53:
        if f7 in (1, 5, 9, 13) and rm:
            return {1: "fadd.d", 5: "fsub.d", 9: "fmul.d", 13: "fdiv.d"}[f7]
        if f7 == 0x2D and rs2 == 0 and rm:
            return "fsqrt.d"
        if f7 == 0x11 and f3 < 3:
            return ("fsgnj.d", "fsgnjn.d", "fsgnjx.d")[f3]
        if f7 == 0x15 and f3 < 2:
            return ("fmin.d", "fmax.d")[f3]
        if f7 == 0x51 and f3 < 3:
            return ("fle.d", "flt.d", "feq.d")[f3]
        if f7 in (0x61, 0x69) and rs2 < 2 and rm:
            integer = "w" if rs2 == 0 else "wu"
            return f"fcvt.{integer}.d" if f7 == 0x61 else f"fcvt.d.{integer}"
        if f7 == 0x71 and rs2 == 0 and f3 == 1:
            return "fclass.d"
        if f7 == 0x21 and rs2 == 0 and rm:
            return "fcvt.d.s"
        if f7 == 0x20 and rs2 == 1 and rm:
            return "fcvt.s.d"
        # S helpers only: no permission to replace double arithmetic by S.
        if f7 == 0x70 and rs2 == 0 and f3 == 0:
            return "fmv.x.w"
        if f7 == 0x78 and rs2 == 0 and f3 == 0:
            return "fmv.w.x"
    elif op == 0x57 and core == "rvv":
        if f3 == 7:
            if word >> 31 == 0:
                vtype, name = (word >> 20) & 0x7FF, "vsetvli"
            elif word >> 30 == 3:
                vtype, name = (word >> 20) & 0x3FF, "vsetivli"
            else:
                _fail("Register-valued vsetvl is outside the static qualification profile")
            if vtype >> 8 == 0 and ((vtype >> 3) & 7) in (2, 3) and (vtype & 7) <= 3:
                return name
        if word & (1 << 25):
            f6 = word >> 26
            # Same common binary64 backend as FMA, used by official CBLAS
            # when preserving separate multiply/add rounding order.
            if f6 in (0x00, 0x24) and f3 in (1, 5):
                return ("vfadd" if f6 == 0x00 else "vfmul") + (".vv" if f3 == 1 else ".vf")
            if f6 == 0x2C and f3 in (1, 5):
                return "vfmacc.vv" if f3 == 1 else "vfmacc.vf"
            if f6 == 0x17 and rs2 == 0:
                if f3 == 3:
                    return "vmv.v.i"
                if f3 == 5:
                    return "vfmv.v.f"
            if f6 == 0x25 and f3 == 3:
                return "vsll.vi"
    _fail(f"Unlisted/reserved instruction 0x{word:08x} for {core}")


def fp_operands(word: int) -> tuple:
    """The f-register numbers a scalar FP instruction names as FP operands (destination and sources).

    Classified by opcode and funct7, not by mnemonic, so it also covers encodings that an extended
    decoder accepts. Integer operands of the conversions, moves and compares are not included;
    non-FP and vector instructions give an empty tuple.
    """
    op, f7 = word & 127, word >> 25
    rd, rs1, rs2, rs3 = (word >> 7) & 31, (word >> 15) & 31, (word >> 20) & 31, word >> 27
    vector_width = (word >> 12) & 7 not in (1, 2, 3, 4)   # FP load/store width field: scalar H/W/D/Q
    if op == 0x07:
        return () if vector_width else (rd,)
    if op == 0x27:
        return () if vector_width else (rs2,)
    if op in (0x43, 0x47, 0x4B, 0x4F):
        return (rd, rs1, rs2, rs3)
    if op != 0x53:
        return ()
    group = f7 >> 2
    if group in (0x1C, 0x14, 0x18):        # fmv.x.w/fclass, fle/flt/feq, fcvt.w[u].fmt: integer rd
        return (rs1, rs2) if group == 0x14 else (rs1,)
    if f7 in (0x78, 0x79) or group == 0x1A:  # fmv.w.x (fmv.d.x), fcvt.fmt.w[u]: integer rs1
        return (rd,)
    if group in (0x1E, 0x1F):              # the custom FP32 instructions: one FP source
        return (rd, rs1)
    if group in (0x0B, 0x08):              # fsqrt, fcvt between FP formats: rs2 is a sub-operation
        return (rd, rs1)
    return (rd, rs1, rs2)


def _signed(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _audit_flow(words, names, entry, indirect_sites=None, noreturn_addresses=()):
    """Bounded CFG/vtype check, not general indirect-jump program analysis."""
    indirect_sites = indirect_sites or {}
    successors = {}
    call_sites = set()
    for pc, word in words.items():
        op, rd = word & 127, (word >> 7) & 31
        edges = [pc + 4]
        if names[pc] == "ebreak":
            edges = []
        elif op == 0x63:
            imm = ((word >> 31) << 12) | (((word >> 7) & 1) << 11) | (((word >> 25) & 63) << 5) | (((word >> 8) & 15) << 1)
            edges.append(pc + _signed(imm, 13))
        elif op == 0x6F:
            imm = ((word >> 31) << 20) | (((word >> 12) & 255) << 12) | (((word >> 20) & 1) << 11) | (((word >> 21) & 1023) << 1)
            if rd not in (0, 1):
                _fail(f"Unreviewed JAL link register at 0x{pc:x}")
            edges = [pc + _signed(imm, 21)] + ([pc + 4] if rd == 1 else [])
            if rd == 1:
                call_sites.add(pc)
        elif op == 0x67:
            if word == 0x00008067:  # Canonical RET; caller successor handled below.
                edges = []
            else:
                prev = words.get(pc - 4, 0)
                if rd == 1 and (word >> 15) & 31 == 1 and prev & 0xFFF == 0x097:
                    target = (pc - 4 + _signed(prev & 0xFFFFF000, 32) + _signed(word >> 20, 12)) & ~1
                    edges = [target, pc + 4]
                elif rd == 1 and word >> 20 == 0 and pc in indirect_sites:
                    # Explicit source-reviewed callback contract. All possible
                    # targets are checked, but memory/pointer integrity is NOT
                    # proved here (just as RET assumes the ordinary call ABI).
                    edges = [*indirect_sites[pc], pc + 4]
                else:
                    _fail(f"Unresolved indirect JALR at 0x{pc:x}")
                call_sites.add(pc)
        targets = {target for target in edges if target != pc + 4}
        if pc in call_sites and targets and targets <= set(noreturn_addresses):
            edges = [target for target in edges if target != pc + 4]
        for target in edges:
            if target not in words:
                _fail(f"Control flow at 0x{pc:x} leaves audited code: 0x{target:x}")
        successors[pc] = edges
    # No external branch may enter the second half of a resolved AUIPC/JALR.
    for pc, edges in successors.items():
        for target in edges:
            if target in call_sites and target not in indirect_sites and words[target] & 127 == 0x67 and pc != target - 4:
                _fail("Branch enters JALR without its immediately preceding AUIPC")
    states = {entry: {None}}
    work = deque([entry])
    while work:
        pc = work.popleft()
        current = states[pc]
        if names[pc] in ("vsetvli", "vsetivli"):
            vtype = (words[pc] >> 20) & 255
            current = {(((vtype >> 3) & 7), 1 << (vtype & 7))}
        for target in successors[pc]:
            outgoing = {None} if pc in call_sites and target == pc + 4 else current
            old = states.setdefault(target, set())
            if not outgoing <= old:
                old.update(outgoing)
                work.append(target)
    for pc, name in names.items():
        if not name.startswith("v") or name in ("vsetvli", "vsetivli"):
            continue
        possible = states.get(pc, {None})
        if None in possible:
            _fail(f"Unknown/unreachable vector vtype at 0x{pc:x}")
        word = words[pc]
        rd, rs1, rs2 = (word >> 7) & 31, (word >> 15) & 31, (word >> 20) & 31
        for sew, lmul in possible:
            expected = 2 if name in ("vle32.v", "vsll.vi") else 3
            if name != "vmv.v.i" and sew != expected:
                _fail(f"{name} at 0x{pc:x} requires e{8 << expected}, got e{8 << sew}")
            groups = [(rd, lmul)]
            if name in ("vfmacc.vv", "vfmacc.vf", "vfadd.vv", "vfadd.vf", "vfmul.vv", "vfmul.vf", "vsll.vi"):
                groups.append((rs2, lmul))
            if name in ("vfmacc.vv", "vfadd.vv", "vfmul.vv"):
                groups.append((rs1, lmul))
            if name == "vluxei32.v":
                index_group = max(1, lmul // 2)
                groups.append((rs2, index_group))
                if set(range(rd, rd + lmul)) & set(range(rs2, rs2 + index_group)):
                    _fail(f"Unreviewed indexed-load source/destination overlap at 0x{pc:x}")
            if any(reg % size or reg + size > 32 for reg, size in groups):
                _fail(f"Misaligned/overflowing vector register group at 0x{pc:x}")
    return set(states)


def audit_elf(path, core: str, *, require_fp64: bool = True,
              allowed_functions=("_start", "main"), allowed_integer_helpers=(),
              allowed_indirect_calls=None, allowed_noreturn_functions=(),
              allowed_fp64_conversion_helpers=()) -> dict:
    """Audit the final linked, unstripped ELF; return JSON-serializable evidence.

    Call after link and before creating instruction/data images. IsaAuditError
    is fatal. The caller should save this record in its compiler manifest.
    allowed_functions names reviewed source functions, not arbitrary libraries.
    Integer compiler helpers additionally need the exact opt-in below; FP
    arithmetic/conversion helpers remain forbidden. No opt-in relaxes opcode,
    symbol, control-flow, or memory checks. The caller must preserve source
    provenance for the reviewed helper implementations.
    """
    _core(core)
    integer_helpers = set(allowed_integer_helpers)
    conversion_helpers = set(allowed_fp64_conversion_helpers)
    if not conversion_helpers <= FP64_CONVERSION_HELPERS or not conversion_helpers <= set(allowed_functions):
        _fail("FP64 conversion opt-in must name the reviewed hardware-conversion helpers")
    callbacks = allowed_indirect_calls or {}
    if (not isinstance(callbacks, dict) or any(
            not isinstance(caller, str) or not isinstance(targets, (list, tuple))
            or not targets or any(not isinstance(t, str) for t in targets)
            for caller, targets in callbacks.items())):
        _fail("Callback contract must map exact caller names to nonempty target-name lists")
    if not integer_helpers <= INTEGER_HELPERS or not integer_helpers <= set(allowed_functions):
        _fail("Integer-helper opt-in must name reviewed integer helpers in allowed_functions")
    data = Path(path).read_bytes()

    def span(offset, size):
        if offset < 0 or size < 0 or offset + size > len(data):
            _fail("Truncated/out-of-bounds ELF record")
        return data[offset:offset + size]

    if len(data) < 52 or data[:7] != b"\x7fELF\x01\x01\x01":
        _fail("Require ELF32 little-endian version 1")
    fields = struct.unpack("<HHIIIIIHHHHHH", span(16, 36))
    etype, machine, version, entry, _, shoff, flags, ehsize, _, _, shsize, shnum, shstr = fields
    if (etype, machine, version, ehsize, shsize) != (2, 243, 1, 52, 40):
        _fail("Require linked RISC-V ELF32 with standard header/section sizes")
    if flags != ELF_FLAGS[core]:
        _fail(f"Require {ABI[core]} ELF flags without RVC, RVE, TSO or unknown extensions")
    if not shnum or not 0 < shstr < shnum:
        _fail("Missing/extended ELF section table is outside the profile")
    sections = [struct.unpack("<IIIIIIIIII", span(shoff + 40*i, 40)) for i in range(shnum)]
    strings = sections[shstr]
    if strings[1] != 3:
        _fail("Invalid section-name string table")
    shnames = span(strings[4], strings[5])

    def string(table, offset):
        if not 0 <= offset < len(table) or b"\0" not in table[offset:]:
            _fail("Invalid ELF string offset/termination")
        try:
            return table[offset:table.index(0, offset)].decode("utf-8")
        except UnicodeDecodeError:
            _fail("Invalid ELF symbol/section name")

    words, names, function_names, function_ranges = {}, {}, set(), {}
    f_registers = set()
    symtables = 0
    for section in sections:
        name = string(shnames, section[0])
        _, kind, attrs, address, offset, size, link, _, align, entsize = section
        if kind in (4, 6, 9, 11) and size:
            _fail(f"Dynamic/relocatable ELF section {name} is forbidden")
        if attrs & 4:
            if name != ".text" or kind != 1 or attrs & 2 == 0 or address % 4 or size % 4 or align < 4:
                _fail("All executable code must be aligned PROGBITS .text copied to IMEM")
            raw = span(offset, size)
            for i in range(0, size, 4):
                pc = address + i
                if pc in words:
                    _fail("Overlapping executable sections")
                word = struct.unpack_from("<I", raw, i)[0]
                try:
                    names[pc] = decode_instruction(word, core)
                except IsaAuditError as error:
                    _fail(f".text+0x{i:x} / PC 0x{pc:x}: {error}")
                operands = fp_operands(word)
                if core in PAIR_CORES and any(r & 1 for r in operands):
                    _fail(f".text+0x{i:x} / PC 0x{pc:x}: odd f register in {names[pc]} 0x{word:08x}: "
                          f"{core} keeps FP64 values in even/odd register pairs and its FP64 programs "
                          "use the even f registers only")
                f_registers.update(operands)
                words[pc] = word
        if kind == 2:
            symtables += 1
            if entsize != 16 or size % 16 or not 0 <= link < shnum or sections[link][1] != 3:
                _fail("Malformed ELF symbol table")
            symstrings = span(sections[link][4], sections[link][5])
            for i in range(0, size, 16):
                sn, value, symbol_size, info, _, ndx = struct.unpack("<IIIBBH", span(offset+i, 16))
                symbol = string(symstrings, sn)
                if not symbol:
                    if info & 15 in (2, 10):
                        _fail("Anonymous function is outside the reviewed source allowlist")
                    continue
                if ndx == 0:
                    _fail(f"Unresolved symbol {symbol}")
                if _HELPER.search(symbol) and symbol not in integer_helpers | conversion_helpers:
                    _fail(f"Compiler/soft-float helper {symbol} is forbidden")
                if (info & 15 == 0 and 0 < ndx < shnum and sections[ndx][2] & 4
                        and (info >> 4 != 0 or symbol.startswith("__"))
                        and symbol not in allowed_functions):
                    _fail(f"Unexpected exported/helper code symbol {symbol}")
                if info & 15 in (2, 10):
                    if symbol not in allowed_functions or info & 15 == 10:
                        _fail(f"Unexpected function/helper {symbol}")
                    if not 0 < ndx < shnum or not sections[ndx][2] & 4:
                        _fail(f"Function {symbol} is not in executable code")
                    function_names.add(symbol)
                    function_ranges.setdefault(symbol, []).append((value, symbol_size))
    if symtables != 1 or "main" not in function_names:
        _fail("Require one unstripped symbol table with audited main function")
    if not words or entry not in words:
        _fail("ELF entry is outside audited code")
    indirect_sites = {}
    for caller, targets in callbacks.items():
        if len(function_ranges.get(caller, [])) != 1:
            _fail(f"Callback caller {caller} must resolve to one linked function")
        start, size = function_ranges[caller][0]
        if not size or start not in words:
            _fail(f"Callback caller {caller} has no bounded code range")
        addresses = []
        for target in targets:
            if len(function_ranges.get(target, [])) != 1:
                _fail(f"Callback target {target} must resolve to one linked function")
            address, _ = function_ranges[target][0]
            if address not in words:
                _fail(f"Callback target {target} is outside audited code")
            addresses.append(address)
        for pc in range(start, start + size, 4):
            word = words.get(pc, 0)
            if (word & 127 == 0x67 and (word >> 7) & 31 == 1
                    and not ((word >> 15) & 31 == 1 and words.get(pc - 4, 0) & 0xFFF == 0x097)):
                indirect_sites[pc] = addresses
    noreturn_addresses = set()
    for function in allowed_noreturn_functions:
        if len(function_ranges.get(function, [])) != 1:
            _fail(f"Nonreturning function {function} must resolve to one linked definition")
        noreturn_addresses.add(function_ranges[function][0][0])
    reachable = _audit_flow(words, names, entry, indirect_sites, noreturn_addresses)
    counts = dict(sorted(Counter(names.values()).items()))
    reachable_counts = Counter(names[pc] for pc in reachable)
    required = ("vfmacc.vv", "vfmacc.vf") if core == "rvv" else ("fmadd.d",)
    if require_fp64 and not any(reachable_counts.get(op, 0) for op in required):
        _fail("Qualification kernel lacks required actual FP64 FMA instruction")
    return {
        "status": "PASS", "profile": PROFILE, "core": core,
        "elf_sha256": hashlib.sha256(data).hexdigest(),
        "instruction_count": len(words), "instruction_counts": counts,
        "cfg_reachable_instruction_count": len(reachable),
        "functions": sorted(function_names), "entry": entry,
        "allowed_integer_helpers": sorted(integer_helpers),
        "allowed_fp64_conversion_helpers": sorted(conversion_helpers),
        "reviewed_noreturn_functions": sorted(allowed_noreturn_functions),
        "reviewed_callback_contract": callbacks,
        "indirect_call_sites": {hex(pc): [hex(t) for t in targets]
                                for pc, targets in indirect_sites.items()},
        "recommended_march": RECOMMENDED_MARCH[core],
        "abi": ABI[core],
        "f_registers": sorted(f_registers),
        "f_register_rule": ("even f registers only (FP64 in 32-bit register pairs)" if core in PAIR_CORES
                            else "any f register (standard D, FLEN 64)"),
        "decoder_scope": "Fail-closed emitted subset, NOT full ISA or numerical qualification",
        "required_configuration": "FP64 enabled, strict IEEE semantics; RVV ELEN64/vector FP64/V10 enabled",
        "limits": ["No runtime effective-address, VL, frm or numerical proof",
                   "FP32 arithmetic intentionally excluded; S loads/stores/moves and S-D conversions permitted",
                   "EBREAK is a research terminal/breakpoint, not a common trap ABI",
                   "Canonical RET assumes the ordinary call ABI; return-address integrity is not proven",
                   "Direct control flow by default; optional exact source-reviewed callback targets assume pointer integrity",
                   "Vector vtype/register-group checks are conservative"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("--core", choices=CORES, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_elf(args.elf, args.core), indent=2))


if __name__ == "__main__":
    main()
