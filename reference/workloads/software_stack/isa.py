"""Narrow mixed-FP extension of the frozen FP64 audit, in an isolated module.

No waiver for unknown opcodes, vector spills, soft FP, callbacks or CFG checks.
Encodings reviewed against the three existing scalar FP decoders.
"""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("_software_stack_fp_isa",ROOT/"workloads/compiler/fp64_isa.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
original_decode=module.decode_instruction


def decode_instruction(word,core):
    try:
        return original_decode(word,core)
    except module.IsaAuditError:
        op=word&127;f7=word>>25;f3=(word>>12)&7;rs2=(word>>20)&31
        if op==0x53:
            if f7 in (0,4,8) and f3 in (0,1,2,3,4,7):
                return {0:"fadd.s",4:"fsub.s",8:"fmul.s"}[f7]
            if f7==0x10 and f3<3:return ("fsgnj.s","fsgnjn.s","fsgnjx.s")[f3]
            if f7==0x50 and f3<3:return ("fle.s","flt.s","feq.s")[f3]
            if f7 in (0x60,0x68) and rs2<2 and f3 in (0,1,2,3,4,7):
                integer="w" if rs2==0 else "wu"
                return f"fcvt.{integer}.s" if f7==0x60 else f"fcvt.s.{integer}"
        raise


module.decode_instruction=decode_instruction
audit_elf=module.audit_elf
IsaAuditError=module.IsaAuditError
