"""Bounded FP64 qualification kernels: C/RVV intrinsics -> RV32D ELF.

These are DGEMM, DOT and sparse-matvec kernels, not complete HPL/HPCG ports.
Inputs are small exact dyadic rationals, permitting independent bitwise oracles.
No FP32 substitution, soft-float arithmetic library, or host-side execution.

Compilers (COMPILER): RVV and Carillon go through LLVM (clang, tools.clang) with the
ilp32d ABI. The GPU and MIMD cores keep FP64 values in aligned even/odd pairs of 32-bit f
registers (fp64_isa.PAIR_CORES), so their programs, the runtime objects included, are built
with GCC (the riscv_prefix toolchain) for the ilp32 ABI with the 16 odd f registers reserved
(PAIR_FLAGS): under ilp32d GCC still passes a second double argument in fa1 (f11), ilp32
passes doubles in integer registers. The ISA audit rejects every odd f register of these
images.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.lib import experiment_config
from tools.lib.fp_resources import rvv_fp64_lmul
from tools.lib.kernel_images import check_image_isa
from workloads.compiler.fp64_isa import audit_elf, ABI, PAIR_CORES, RECOMMENDED_MARCH
from workloads.compiler.fp64_memory import audit_memory_sections
from workloads.runtime.common.layout import resolve_layout, write_linker, write_config, checked
from tools.lib.kernel_images import REPRODUCIBLE_LINK, require_cold_cache

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "workloads/runtime"
COMMON_RUNTIME = RUNTIME / "common"
CASES = ("dgemm16", "ddot256", "dspmv32")
CORES = ("rvv", "gpu", "carillon", "mimd")
# The compiler of each core's FP64 programs (module docstring).
COMPILER = {core: ("gcc" if core in PAIR_CORES else "clang") for core in CORES}
# GCC options of the register-pair cores: every odd f register is reserved (never allocated).
PAIR_FLAGS = tuple(f"-ffixed-f{r}" for r in range(1, 32, 2))
# Reviewed source functions, not permission to link libgcc/soft-float libraries.
RUNTIME_FUNCTIONS = ("_start", "main", "bench_thread_id", "bench_bootstrap",
                     "bench_barrier", "bench_roi_begin", "bench_roi_end",
                     "bench_alloc", "bench_arena_seal", "bench_memcpy", "bench_memset", "bench_memmove",
                     "memcpy", "memset", "memmove", "bench_stack_top_for", "bench_guard_ok", "bench_finish")


def dataset(name):
    def dyadic(n, salt):
        return [Fraction((i * 7 + salt) % 17 - 8, 16) for i in range(n)]
    if name == "dgemm16":
        a, b = dyadic(256, 3), dyadic(256, 9)
        result = [sum((a[r*16+k]*b[k*16+c] for k in range(16)), Fraction())
                  for r in range(16) for c in range(16)]
        return {"input_a": a, "input_b": b}, {}, result, 4096
    if name == "ddot256":
        a, b = dyadic(256, 3), dyadic(256, 9)
        return {"input_a": a, "input_b": b}, {}, [sum((x*y for x,y in zip(a,b)), Fraction())], 256
    if name == "dspmv32":
        # Five entries per row in ELL storage; indexed x accesses exercise the
        # same sparse dependency graph on all three targets.
        a, x = dyadic(160, 3), dyadic(32, 9)
        cols = [(r + k*7) % 32 for k in range(5) for r in range(32)]
        result = [sum((a[k*32+r]*x[cols[k*32+r]] for k in range(5)), Fraction()) for r in range(32)]
        return {"input_a": a, "input_b": x}, {"columns": cols}, result, 160
    raise ValueError(f"Unknown FP64 kernel {name}")


def words64(values):
    return [word for value in values for word in struct.unpack("<II", struct.pack("<d", float(value)))]


# Measurement convention of the kernel programs (tools/lib/kernel_images.py WARMUP_MODES): "none" is the
# one-pass program; "dummy" runs the kernel twice from one call site, first on a dummy data set between scratch
# markers, then on the real data set between the measurement markers. These kernels are small, so the dummy
# problem is the problem itself on other arrays. The dummy arrays, the scratch markers and the pass table are
# objects of warmup_align bytes (or a multiple; at least the span of a data-cache line, default and minimum
# WARMUP_ALIGN) in the .warmup section, which the program's link script places after the real data, with a pad
# that keeps the block phase of the .bss that follows. Before the start
# marker of a pass the threads meet at the runtime's barrier (generations 1 and 3; the barrier inside the
# kernel takes 2 and 4); the RVV program reads the dummy output back with scalar loads instead.
WARMUP_MODES = ("dummy", "none")
WARMUP_ALIGN = 256


def emit_program(name, core, tasks, physical_lanes, *, hardware_elements=None, warmup="none",
                 warmup_align=WARMUP_ALIGN, bss_order=("output", "partial")):
    # Thread programs do not depend on P; RVV derives LMUL from hardware VLEN.
    if warmup not in WARMUP_MODES:
        raise ValueError(f"warmup must be one of {WARMUP_MODES}")
    if type(warmup_align) is not int or warmup_align < WARMUP_ALIGN or warmup_align & (warmup_align - 1):
        raise ValueError(f"warmup_align must be a power of two of at least {WARMUP_ALIGN} bytes")
    if warmup == "dummy" and core == "carillon":
        raise ValueError("warmup dummy is implemented for rvv, gpu and mimd; carillon programs are one-pass")
    if core not in CORES or physical_lanes not in (4,8,16) or (core != "rvv" and tasks not in (8,16,32)) or tasks < physical_lanes:
        raise ValueError("Require P4/P8/P16, tasks >= P, and threaded tasks in {8,16,32}")
    arrays, integers, expected, fmas = dataset(name)
    vector = core == "rvv"
    lmul = rvv_fp64_lmul(tasks, physical_lanes, hardware_elements=hardware_elements) if vector else None  # thread programs need no LMUL
    threads = 1 if vector else tasks
    lines = ["#include <stdint.h>", "#include <stddef.h>", '#include "benchmark_runtime.h"']
    if vector:
        lines += ["#include <riscv_vector.h>", f"typedef vfloat64m{lmul}_t V;",
                  f"#define SET __riscv_vsetvl_e64m{lmul}",
                  f"#define LOAD __riscv_vle64_v_f64m{lmul}",
                  f"#define STORE __riscv_vse64_v_f64m{lmul}",
                  f"#define SPLAT __riscv_vfmv_v_f_f64m{lmul}",
                  f"#define FMA __riscv_vfmacc_vv_f64m{lmul}",
                  f"#define FMA_SCALAR __riscv_vfmacc_vf_f64m{lmul}"]
    for key, values in arrays.items():
        lines.append(f"double {key}[{len(values)}] __attribute__((aligned(8))) = {{" +
                     ",".join(float(x).hex() for x in values) + "};")
    for key, values in integers.items():
        lines.append(f"unsigned {key}[{len(values)}] = {{" + ",".join(map(str,values)) + "};")
    lines += [f"volatile unsigned expected[{2*len(expected)}] = {{" +
              ",".join(f"0x{x:08x}u" for x in words64(expected)) + "};",
              f"double output[{len(expected)}] __attribute__((aligned(8)));",
              f"double partial[{tasks}] __attribute__((aligned(8)));",
              "static inline double fma64(double a,double b,double c) {",
              '  __asm__ volatile("fmadd.d %0,%1,%2,%3" : "=f"(c) : "f"(a),"f"(b),"f"(c)); return c; }']
    two_pass = warmup == "dummy"
    if two_pass:
        # The kernel's arrays as parameters with the names of the global arrays (they shadow them).
        fields = [("const double *", key) for key in arrays] + [("const unsigned *", key) for key in integers]
        # The uninitialized arrays in the .bss order of the one-pass program (bss_order, from build_workload):
        # clang creates them at their first reference, which is here the definition of the (non-static, so not
        # deferred) pass table; build_workload checks the resulting layout (for GCC too).
        if sorted(bss_order) != ["output", "partial"]:
            raise ValueError("bss_order names output and partial")
        fields += [("double *", key) for key in bss_order]
        members = [f"  double {key}[{len(values)}];" for key, values in arrays.items()]
        members += [f"  unsigned {key}[{len(values)}];" for key, values in integers.items()]
        members += [f"  double output[{len(expected)}];", f"  double partial[{tasks}];"]
        inits = [f"  .{key} = {{" + ",".join(float(x).hex() for x in values) + "}," for key, values in arrays.items()]
        inits += [f"  .{key} = {{" + ",".join(map(str, values)) + "}," for key, values in integers.items()]
        lines += [f"#define KERNEL_WARMUP_ALIGN {warmup_align}",
                  "static struct {", *members,
                  "} __attribute__((aligned(KERNEL_WARMUP_ALIGN))) kernel_dummy __attribute__((section(\".warmup\"))) = {",
                  *inits, "};",
                  f"static volatile struct {{ uint32_t start[{threads}], end[{threads}]; }}",
                  "  __attribute__((aligned(KERNEL_WARMUP_ALIGN))) kernel_scratch_markers __attribute__((section(\".warmup\")));",
                  "typedef struct {",
                  "  volatile uint32_t *start, *end;",
                  *[f"  {ctype}{key};" for ctype, key in fields],
                  "} __attribute__((aligned(KERNEL_WARMUP_ALIGN))) kernel_pass_t;",
                  "volatile kernel_pass_t kernel_passes[2] __attribute__((section(\".warmup\"))) = {",
                  "  {kernel_scratch_markers.start, kernel_scratch_markers.end, "
                  + ", ".join(f"kernel_dummy.{key}" for _, key in fields) + "},",
                  "  {measurement_start, measurement_end, " + ", ".join(key for _, key in fields) + "}};",
                  "static __attribute__((noinline)) unsigned kernel(unsigned tid, unsigned generation, "
                  + ", ".join(f"{ctype}{key}" for ctype, key in fields) + ") {"]
    else:
        lines += ["int main(unsigned tid) {",
                  f"  if(tid >= {threads}) return 1;",
                  "  bench_roi_begin(tid);", '  __asm__ volatile("" ::: "memory");']
    if name == "dgemm16":
        if vector:
            lines += ["  for(unsigned r=0;r<16;r++) for(unsigned c=0;c<16;) {",
                      "    size_t vl=SET(16-c); V acc=SPLAT(0.0,vl);",
                      "    for(unsigned k=0;k<16;k++) acc=FMA_SCALAR(acc,input_a[r*16+k],LOAD(input_b+k*16+c,vl),vl);",
                      "    STORE(output+r*16+c,acc,vl); c+=vl; }"]
        else:
            lines += [f"  for(unsigned i=tid;i<256;i+={tasks}) {{ double acc=0.0;",
                      "    for(unsigned k=0;k<16;k++) acc=fma64(input_a[(i/16)*16+k],input_b[k*16+i%16],acc);",
                      "    output[i]=acc; }"]
    elif name == "ddot256":
        if vector:
            lines += [f"  size_t vl=SET({tasks}); V acc=SPLAT(0.0,vl);",
                      "  for(unsigned i=0;i<256;i+=vl) acc=FMA(acc,LOAD(input_a+i,vl),LOAD(input_b+i,vl),vl);",
                      "  STORE(partial,acc,vl);",
                      "  double sum=partial[0]; for(unsigned i=1;i<vl;i++) sum+=partial[i]; output[0]=sum;"]
        else:
            lines += [f"  double acc=0.0; for(unsigned i=tid;i<256;i+={tasks}) acc=fma64(input_a[i],input_b[i],acc);",
                      "  partial[tid]=acc;"]
    else:
        if vector:
            lines += ["  for(unsigned r=0;r<32;) { size_t vl=SET(32-r); V acc=SPLAT(0.0,vl);",
                      "    for(unsigned k=0;k<5;k++) {",
                      f"      vuint32m{lmul//2}_t idx=__riscv_vle32_v_u32m{lmul//2}(columns+k*32+r,vl);",
                      f"      idx=__riscv_vsll_vx_u32m{lmul//2}(idx,3,vl);",
                      f"      V x=__riscv_vluxei32_v_f64m{lmul}(input_b,idx,vl);",
                      "      acc=FMA(acc,LOAD(input_a+k*32+r,vl),x,vl); }",
                      "    STORE(output+r,acc,vl);r+=vl; }"]
        else:
            lines += [f"  for(unsigned r=tid;r<32;r+={tasks}) {{ double acc=0.0;",
                      "    for(unsigned k=0;k<5;k++) acc=fma64(input_a[k*32+r],input_b[columns[k*32+r]],acc);",
                      "    output[r]=acc; }"]
    lines += ['  __asm__ volatile("" ::: "memory");',
              f"  if(bench_barrier(tid,{'generation' if two_pass else 1})) return 0x40010001u;"]
    if name == "ddot256" and not vector:
        lines += ["  if(tid==0) {double sum=partial[0];",
                  f"    for(unsigned i=1;i<{tasks};i++) sum+=partial[i];output[0]=sum;}}"]
    if two_pass:
        # One call site for both passes; the record of a pass is read before its start marker (the table
        # is volatile) and passed in registers.
        # The pass boundary of tests/assumption1/kernel_warmup.h: RVV FENCE, SPMD the barrier.
        quiesce = (['    __asm__ volatile("fence" ::: "memory");'] if vector else
                   ["    if(bench_barrier(tid,2*pass+1)) return 0x40010001u;"])
        lines += ["  return 0;", "}",
                  "int main(unsigned tid) {",
                  f"  if(tid >= {threads}) return 1;",
                  "  for(unsigned pass=0;pass<2;pass++) {",
                  "    volatile uint32_t *const start=kernel_passes[pass].start, *const end=kernel_passes[pass].end;",
                  *[f"    {ctype}const set_{key}=kernel_passes[pass].{key};" for ctype, key in fields],
                  *quiesce,
                  "    start[tid]=1;", '    __asm__ volatile("" ::: "memory");',
                  "    const unsigned status=kernel(tid,2*pass+2," + ",".join(f"set_{key}" for _, key in fields) + ");",
                  "    if(status) return status;",
                  '    __asm__ volatile("" ::: "memory");',
                  "    end[tid]=1;", "  }", "  if(tid!=0) return 1;"]
    else:
        lines += ["  bench_roi_end(tid);", "  if(tid!=0) return 1;"]
    lines += [
              "  volatile unsigned *words=(volatile unsigned*)output;",
              f"  for(unsigned i=0;i<{2*len(expected)};i++) if(words[i]!=expected[i]) return 0x40000000u|(i+1);",
              "  return 1;", "}"]
    return "\n".join(lines)+"\n", words64(expected), fmas


def run(command, path):
    command = list(map(str, command))
    with path.open("w") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    return command


def build_workload(out, core, tasks, physical_lanes, name, prefix, *, clang, layout=None,
                   hardware_elements=None, warmup="none", warmup_align=WARMUP_ALIGN, warm_dcache=False):
    """prefix and clang: the configured RISC-V toolchain prefix and Clang (tools.riscv_prefix, tools.clang); the
    core's COMPILER selects which of them compiles the program."""
    # warm_dcache must be false: the FP64 programs do not load their data set into the data cache.
    require_cold_cache("the FP64 programs", warm_dcache)
    if warmup != "dummy":
        source, expected, fmas = emit_program(name, core, tasks, physical_lanes, hardware_elements=hardware_elements,
                                              warmup=warmup)
        return build_program(out, core, tasks, physical_lanes, name, source, expected, fmas, prefix, clang=clang,
                             layout=layout, hardware_elements=hardware_elements)
    # The two-pass program has the kernel in a function of its own (one call site for both passes). Its real data
    # must keep the layout of the one-pass program: built next to it as a reference, which also gives the .bss
    # order of output and partial, and compared.
    twin = Path(out)/"warmup_twin"
    twin_image = build_program(twin, core, tasks, physical_lanes, name,
                               *emit_program(name, core, tasks, physical_lanes, hardware_elements=hardware_elements),
                               prefix, clang=clang, layout=layout, hardware_elements=hardware_elements)[0]
    at = {name_: int(address, 16) for address, name_ in
          re.findall(r"^([0-9a-f]+) [Bb] (output|partial)$", (twin_image/"symbols.txt").read_text(), re.M)}
    source, expected, fmas = emit_program(name, core, tasks, physical_lanes, hardware_elements=hardware_elements,
                                          warmup=warmup, warmup_align=warmup_align,
                                          bss_order=tuple(sorted(at, key=at.get)))
    result = build_program(out, core, tasks, physical_lanes, name, source, expected, fmas, prefix, clang=clang,
                           layout=layout, hardware_elements=hardware_elements, reviewed_functions=("kernel",),
                           warmup_align=warmup_align)
    check_twin_layout(twin_image, result[0], warmup_align)
    import shutil
    shutil.rmtree(twin)
    return result


def check_twin_layout(one, two, align):
    """The real data of a two-pass program at the addresses (initialized) and .bss offsets (uninitialized) of the
    one-pass program, .bss moved by whole blocks of align bytes; writes warmup.json into the two-pass image."""
    def objects(image):
        rows = re.findall(r"^([0-9a-f]+) ([BbDdGgSs]) (\S+)$", (Path(image)/"symbols.txt").read_text(), re.M)
        return {name: (int(address, 16), kind) for address, kind, name in rows}
    a, b = objects(one), objects(two)
    shift = b["__bss_start"][0] - a["__bss_start"][0]
    moved = [name for name, (address, kind) in a.items()
             if not name.startswith(("__", "$")) and (name not in b or b[name][0] != address + (shift if kind in "BbSs" else 0))]
    if moved or shift <= 0 or shift % align:
        raise ValueError(f"two-pass FP64 program does not keep the one-pass data layout (moved: {moved}, .bss shift "
                         f"{shift}): {two}")
    (Path(two)/"warmup.json").write_text(json.dumps({"warmup": "dummy", "align_bytes": align,
                                                     "bss_shift_bytes": shift}, indent=2)+"\n")


def build_program(out, core, tasks, physical_lanes, name, source, expected, fmas,
                  prefix, *, clang, layout=None, reviewed_functions=(), hardware_elements=None,
                  scope="Kernel qualification, not full HPL/HPCG or framework lowering", warmup_align=None):
    """Build a reviewed bare-metal source with the same audited ABI as kernels.

    Additional sources still undergo emitted-ISA checking; this is not a
    general-purpose libc/OS toolchain or a complete RVV conformance claim.
    """
    threads = 1 if core == "rvv" else tasks
    layout = resolve_layout(code_bytes=65536, data_bytes=65536, threads=threads) if layout is None else checked(layout)
    if any(not 65536 <= layout[key] <= 1048576 for key in ("code_bytes", "data_bytes")):
        raise ValueError("Qualified RTL image capacities are 64 KiB through 1 MiB")
    if layout["threads"] != threads:
        raise ValueError("Runtime participants differ from architectural threads")
    d=Path(out)/"images"/f"{core}-p{physical_lanes}-n{tasks}-{name}"
    d.mkdir(parents=True,exist_ok=False)
    (d/"program.c").write_text(source)
    write_linker(d/"link.ld", layout)
    if warmup_align is not None:
        # A two-pass program: its .warmup blocks after the real data (tools/lib/kernel_images.py).
        from tools.lib.kernel_images import warmup_link_script
        (d/"link.ld").write_text(warmup_link_script((d/"link.ld").read_text().replace(
            "*(.rodata*) *(.srodata*) *(.data*) *(.sdata*)", "*(.rodata*) *(.srodata*)\n    *(.data*) *(.sdata*)"),
            warmup_align, 64))
    write_config(d/"runtime_config.h", layout)
    (d/"memory_layout.json").write_text(json.dumps(layout, indent=2)+"\n")
    isa, abi = RECOMMENDED_MARCH[core], ABI[core]
    common=["-march="+isa,"-mabi="+abi,"-O1","-ffp-contract=off","-fno-fast-math","-fno-builtin",
            "-fno-unroll-loops","-ffreestanding","-fno-pic","-fno-pie","-fno-strict-aliasing",
            "-msmall-data-limit=0","-mno-relax","-I",str(COMMON_RUNTIME),"-include",str(d/"runtime_config.h")]
    if COMPILER[core] == "gcc":
        # GCC -O1 does not vectorize; the flags say so explicitly. The program, startup and runtime objects
        # all reserve the odd f registers (the runtime uses no FP register; startup.S is assembly).
        # The program gets -fno-toplevel-reorder: its globals in source order, so the real data of a two-pass
        # program keep the addresses of the one-pass program (GCC otherwise orders them by their references;
        # check_twin_layout). The runtime object is the same in both programs and keeps the default.
        compiler=prefix+"gcc"
        flags=[*common,"-fno-tree-vectorize","-fno-tree-slp-vectorize",*PAIR_FLAGS]
        program=[*flags,"-fno-toplevel-reorder"]
        commands=[run([compiler,*program,"-S",d/"program.c","-o",d/"program.s"],d/"assembly.log"),
                  run([compiler,*program,"-fstack-usage","-c",d/"program.c","-o",d/"program.o"],d/"compile.log")]
    else:
        compiler=clang
        flags=["--target=riscv32-unknown-elf",*common,"-fno-vectorize","-fno-slp-vectorize"]
        commands=[run([compiler,*flags,"-S","-emit-llvm",d/"program.c","-o",d/"target.ll"],d/"llvm.log"),
                  run([compiler,*flags,"-fstack-usage","-c",d/"target.ll","-o",d/"program.o"],d/"compile.log")]
    for stem, suffix in (("startup","S"), ("benchmark_runtime","c")):
        commands.append(run([compiler,*flags,"-fstack-usage","-c",COMMON_RUNTIME/f"{stem}.{suffix}",
                             "-o",d/f"{stem}.o"],d/f"{stem}_compile.log"))
    commands.append(run([prefix+"gcc","-march="+isa,"-mabi="+abi,"-nostdlib","-static",
                         "-fno-pie","-no-pie",*REPRODUCIBLE_LINK,"-Wl,--no-relax",
                         "-Wl,--no-check-sections",
                         "-Wl,-T,"+str(d/"link.ld"),d/"startup.o",d/"benchmark_runtime.o",d/"program.o",
                         "-o",d/"program.elf"],d/"link.log"))
    # A convergence-driven solver has no fixed FMA count before execution;
    # None still requires real target FP64 arithmetic, but is not a fake count.
    requires_arithmetic = fmas is None or fmas > 0
    isa_audit = audit_elf(d/"program.elf", core, require_fp64=requires_arithmetic,
                         allowed_functions=(*RUNTIME_FUNCTIONS, *reviewed_functions))
    (d/"isa_audit.json").write_text(json.dumps(isa_audit, indent=2)+"\n")
    memory_audit = audit_memory_sections(d/"program.elf", layout)
    (d/"memory_audit.json").write_text(json.dumps(memory_audit, indent=2)+"\n")
    for tool,args,name_ in (("objdump",["-d"],"disassembly.txt"),("nm",["-n"],"symbols.txt"),("objdump",["-h"],"sections.txt")):
        run([prefix+tool,*args,d/"program.elf"],d/name_)
    dis=(d/"disassembly.txt").read_text()
    check_image_isa(dis, core)
    if any(op in dis for op in ("__adddf3","__muldf3","__divdf3","__fixdfsi")):
        raise ValueError("Soft-float arithmetic is forbidden")
    if requires_arithmetic and not ("vfmacc" in dis if core=="rvv" else "fmadd.d" in dis):
        raise ValueError("Missing actual target FP64 arithmetic")
    symbols=(d/"symbols.txt").read_text()
    bss=re.search(r"^([0-9a-f]+) \w __bss_end$",symbols,re.M)
    if not bss or int(bss[1],16)>layout["stack_bottom"]: raise ValueError("Data/stack overlap")
    stack_rows=[line.split("\t") for p in d.glob("*.su") for line in p.read_text().splitlines()]
    if not stack_rows or any(len(r)<3 or r[2]!="static" for r in stack_rows): raise ValueError("No static stack proof")
    stack=sum(int(r[1]) for r in stack_rows)
    if stack>layout["stack_bytes"]-layout["guard_bytes"]:
        raise ValueError("Conservative static stack sum exceeds usable per-thread stack")
    # The one image of the main memory: every loaded section at its address (code region and data region).
    run([prefix+"objcopy","-O","binary",d/"program.elf",d/"main.bin"],d/"main_objcopy.log")
    run([sys.executable,RUNTIME/"bin2words.py",d/"main.bin",d/"main.hex",hex(layout["main_bytes"])],d/"main_image.log")
    words=(d/"main.hex").read_text().splitlines()
    if expected:
        expected_address=int(re.search(r"^([0-9a-f]+) [Dd] expected$",symbols,re.M)[1],16)
        index=expected_address//4+len(expected)-1
        words[index]=f"{int(words[index],16)^1:08x}"
    (d/"main_bad.hex").write_text("\n".join(words)+"\n")
    record={"core":core,"kernel":name,"tasks":tasks,"physical_lanes":physical_lanes,
            "dtype":"binary64","abi":abi,"compiler":COMPILER[core],
            "compiler_version":subprocess.run([compiler,"--version"],capture_output=True,text=True,
                                              check=True).stdout.splitlines()[0],
            "f_register_rule":isa_audit["f_register_rule"],"rvv_e64_lmul":rvv_fp64_lmul(tasks,physical_lanes, hardware_elements=hardware_elements) if core=="rvv" else None,
            "expected_words":expected,"necessary_fmas":fmas,"stack_bound_bytes":stack,"commands":commands,
            "memory_layout":layout,"isa_audit":isa_audit,"memory_audit":memory_audit,
            "stack_bound_method":"Sum of all static C function frames (conservative, nonrecursive source profile); guard checked at finish",
            "scope":scope, "reviewed_functions":list(reviewed_functions),
            "runtime_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (COMMON_RUNTIME/"layout.py",COMMON_RUNTIME/"startup.S",
                                        COMMON_RUNTIME/"benchmark_runtime.c",COMMON_RUNTIME/"benchmark_runtime.h",RUNTIME/"bin2words.py")},
            "compiler_source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (Path(__file__),Path(__file__).with_name("fp64_isa.py"),
                                                Path(__file__).with_name("fp64_memory.py"))},
            "source_sha256":hashlib.sha256(source.encode()).hexdigest(),
            "artifact_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}}
    if hardware_elements is not None and hardware_elements != physical_lanes:
        record["rvv_hardware_n"] = hardware_elements
    (d/"compiler_manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    return d,len(expected),stack


def validate_result(image, actual):
    record=json.loads((Path(image)/"compiler_manifest.json").read_text())
    for name,digest in record["artifact_sha256"].items():
        if hashlib.sha256((Path(image)/name).read_bytes()).hexdigest()!=digest: raise ValueError("Changed FP64 image: "+name)
    if actual!=record["expected_words"]: raise ValueError("FP64 exact rational host oracle mismatch")
    return {"bit_exact_host_oracle":"PASS","precision":"binary64","necessary_fmas":record["necessary_fmas"]}


def validate_runtime_dump(image, dump, *, expected_status=1):
    """Check all participants and stack guards, not only thread0's tohost."""
    image = Path(image)
    record = json.loads((image/"compiler_manifest.json").read_text())
    layout = record["memory_layout"]
    words = [int(word, 16) for word in Path(dump).read_text().splitlines()]
    if len(words)*4 != layout["main_bytes"]:
        raise ValueError("Runtime dump capacity differs from compiled layout")
    symbols = (image/"symbols.txt").read_text()

    def read_symbol(name, count=1):
        match = re.search(r"^([0-9a-f]+) \w " + re.escape(name) + "$", symbols, re.M)
        if not match or int(match[1],16)%4:
            raise ValueError("Missing/unaligned runtime symbol: "+name)
        start = int(match[1],16)//4
        values = words[start:start+count]
        if len(values) != count:
            raise ValueError("Runtime symbol outside the main memory: "+name)
        return values

    threads = layout["threads"]
    if read_symbol("bench_participants") != [threads]:
        raise ValueError("Runtime participant metadata mismatch")
    for field in ("measurement_start", "measurement_end", "bench_finished"):
        if read_symbol(field, threads) != [1]*threads:
            raise ValueError("Incomplete runtime participants: "+field)
    statuses = read_symbol("bench_status", threads)
    aggregate = next((status for status in statuses if status != 1), 1)
    if aggregate != expected_status or any(status == 0 for status in statuses):
        raise ValueError("Runtime per-thread status mismatch")
    checks = []
    for tid in range(threads):
        top = layout["stack_top"]-tid*layout["stack_bytes"]
        bottom = top-layout["stack_bytes"]
        guard = words[bottom//4:(bottom+layout["guard_bytes"])//4]
        if guard != [layout["guard_pattern"]]*(layout["guard_bytes"]//4):
            raise ValueError(f"Runtime stack guard damaged for thread {tid}")
        used = words[(bottom+layout["guard_bytes"])//4:top//4]
        first = next((i for i, value in enumerate(used) if value != layout["guard_pattern"]), len(used))
        checks.append({"thread":tid, "guard_status":"PASS",
                       "observed_written_high_water_bytes":4*(len(used)-first)})
    return {"status":"PASS", "participants":threads, "thread_status":statuses,
            "barrier_generations":read_symbol("bench_barrier_generation",threads), "stacks":checks,
            "high_water_scope":"Observed changed canaries only, not a formal stack-use bound"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--core",choices=CORES,required=True)
    p.add_argument("--workload",choices=CASES,required=True)
    p.add_argument("--tasks",type=int,default=8)
    p.add_argument("--physical-lanes",type=int,default=8)
    p.add_argument("--prefix",default=experiment_config.tool("riscv_prefix",experiment_config.PATH))
    p.add_argument("--clang",default=experiment_config.tool("clang",experiment_config.PATH))
    p.add_argument("--code-bytes",type=int,default=65536)
    p.add_argument("--data-bytes",type=int,default=65536)
    p.add_argument("--stack-bytes",type=int,default=1024)
    p.add_argument("--heap-bytes",type=int,default=4096)
    p.add_argument("--guard-bytes",type=int,default=64)
    p.add_argument("--warmup",choices=WARMUP_MODES,default="none",
                   help="measurement convention of the program (the experiment flow's default is dummy)")
    p.add_argument("--warmup-align",type=int,default=WARMUP_ALIGN)
    a=p.parse_args()
    layout=resolve_layout(code_bytes=a.code_bytes,data_bytes=a.data_bytes,
                          threads=1 if a.core=="rvv" else a.tasks,stack_bytes=a.stack_bytes,
                          heap_bytes=a.heap_bytes,guard_bytes=a.guard_bytes)
    print(build_workload(a.out_dir,a.core,a.tasks,a.physical_lanes,a.workload,a.prefix,clang=a.clang,layout=layout,
                         warmup=a.warmup,warmup_align=a.warmup_align)[0])

if __name__=="__main__":main()
