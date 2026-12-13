"""ISA audit: does the linked program only contain instructions the SIMT core implements?

The compiler is told -march=rv32if_zicsr_zmmul, but that is a hint to the compiler, not a
check of the result: inline assembly, hand-written .S files and library code can contain
anything.  An instruction the core does not decode HALTS the threads that execute it (see
rtl/GPU-RTL/front/GpuDecoder.sv: dec.legal), which is hard to debug -- so we refuse to
build such a program and say which instruction, in which function.

The rules below mirror GpuDecoder.sv.  If you add an instruction to the RTL (lab5), add it here.
"""
from __future__ import annotations

import re

from .errors import BuildError

VERSION = "isa-1"

LINE = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)\s+(\S+)\s*(.*)$")
LABEL = re.compile(r"^[0-9a-f]+ <(.+)>:$")

SOFT_DIVISION = {"__divsi3", "__udivsi3", "__modsi3", "__umodsi3", "__divdi3", "__udivdi3", "__moddi3", "__umoddi3"}
SOFT_DOUBLE = {"__adddf3", "__subdf3", "__muldf3", "__divdf3", "__extendsfdf2", "__truncdfsf2", "__floatsidf",
               "__fixdfsi", "__ltdf2", "__gtdf2", "__eqdf2"}


def check(word: int) -> str | None:
    """None if the core executes this 32-bit instruction word, else the reason it does not."""
    opcode, f3, f7, rs2 = word & 0x7f, (word >> 12) & 7, word >> 25, (word >> 20) & 31
    rounding_ok = f3 <= 4 or f3 == 7
    if opcode == 0x33:                                   # OP
        if f7 == 1:
            return None if f3 < 4 else "integer divide/remainder: the core has a multiplier but no divider (Zmmul)"
        if f7 == 0 or (f7 == 0x20 and f3 in (0, 5)):
            return None
        return "unknown register-register operation (bit-manipulation extension?)"
    if opcode == 0x13:                                   # OP-IMM
        if f3 == 1:
            return None if f7 == 0 else "unknown shift"
        if f3 == 5:
            return None if f7 in (0, 0x20) else "unknown shift"
        return None
    if opcode == 0x03:
        return None if f3 in (0, 1, 2, 4, 5) else "unsupported load width"
    if opcode == 0x23:
        return None if f3 in (0, 1, 2) else "unsupported store width"
    if opcode == 0x63:
        return None if f3 not in (2, 3) else "unknown branch"
    if opcode in (0x6f, 0x37, 0x17, 0x0f):
        return None
    if opcode == 0x67:
        return None if f3 == 0 else "unknown jump"
    if opcode == 0x0b:                                   # custom-0: barrier
        return None if word == 0x0000000b else "custom-0 is only the barrier instruction"
    if opcode == 0x5b:                                   # custom-2: user hardware operators (rtl/ops)
        return None if f3 == 0 else "user operators use funct3 = 0"
    if opcode == 0x73:                                   # SYSTEM
        if f3 == 0:
            return None if word in (0x00000073, 0x00100073) else "privileged instruction"
        csr = word >> 20
        if f3 != 4 and (csr == 0xf14 or 1 <= csr <= 3):
            return None
        return f"CSR 0x{csr:03x}: only mhartid and fflags/frm/fcsr exist"
    if opcode == 0x07:
        return None if f3 == 2 else "FLD: the core has no double-precision extension"
    if opcode == 0x27:
        return None if f3 == 2 else "FSD: the core has no double-precision extension"
    if opcode in (0x43, 0x47, 0x4b, 0x4f):               # fused multiply-add family
        return None if (f7 & 3) == 0 and rounding_ok else "double-precision or malformed fused multiply-add"
    if opcode == 0x53:                                   # OP-FP
        if f7 in (0x00, 0x04, 0x08, 0x0c):
            return None if rounding_ok else "reserved rounding mode"
        if f7 == 0x2c:
            return None if rs2 == 0 and rounding_ok else "malformed fsqrt.s"
        if f7 == 0x7a:
            return None if f3 == 0 else "malformed exp instruction"
        if f7 in (0x7b, 0x7c):
            return None if f3 == 0 and rs2 == 0 else "malformed reduction instruction"
        if f7 == 0x14:
            return None if f3 <= 1 else "malformed fmin/fmax"
        if f7 in (0x10, 0x50):
            return None if f3 <= 2 else "malformed sign-injection/compare"
        if f7 == 0x70:
            return None if rs2 == 0 and f3 <= 1 else "malformed fmv.x.w/fclass.s"
        if f7 == 0x78:
            return None if rs2 == 0 and f3 == 0 else "malformed fmv.w.x"
        if f7 in (0x60, 0x68):
            return None if rs2 <= 1 and rounding_ok else "64-bit integer conversion (RV64 only)"
        if f7 & 1:
            return "double-precision instruction: the core has single precision only"
        return "unknown floating-point operation"
    return "unknown opcode"


def audit(disassembly: str) -> list[str]:
    """Check `objdump -d -M no-aliases` output.  Returns notes; raises BuildError on the first
    few instructions the core cannot execute."""
    function, problems, functions = "?", [], set()
    for line in disassembly.splitlines():
        label = LABEL.match(line)
        if label:
            function = label.group(1)
            functions.add(function)
            continue
        match = LINE.match(line)
        if not match:
            continue
        address, raw, mnemonic, operands = match.groups()
        if len(raw) != 8:
            reason = "compressed (16-bit) instruction: the core has no C extension"
        else:
            reason = check(int(raw, 16))
        if reason:
            problems.append(f"  0x{address} in {function}(): {mnemonic} {operands}".rstrip() + f"\n      -> {reason}")
    if problems:
        shown = "\n".join(problems[:8]) + (f"\n  ... and {len(problems) - 8} more" if len(problems) > 8 else "")
        raise BuildError("ISA audit: the program contains instructions the SIMT core cannot execute\n" + shown)
    notes = []
    division = sorted(functions & SOFT_DIVISION)
    if division:
        notes.append(f"note: software division ({', '.join(division)}) is linked in: the core has no divider, so "
                     f"'/' and '%' on variables are a library loop whose length depends on the operands "
                     f"(threads of a warp diverge).  Prefer shifts, masks and loop counters in kernels.")
    double = sorted(functions & SOFT_DOUBLE)
    if double:
        notes.append(f"warning: software double arithmetic ({', '.join(double[:4])}...) is linked in: the core has "
                     f"single precision only.  Look for double variables or missing 'f' suffixes.")
    return notes
