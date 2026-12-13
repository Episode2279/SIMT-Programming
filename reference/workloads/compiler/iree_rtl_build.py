"""Link actual IREE static kernels to a bounded single-hart RTL adapter.

Only the two fixed graphs exported by iree_verify are supported. This module
does not reimplement their arithmetic and does not claim a generic VM runtime.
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
from workloads.compiler.iree_verify import audit_mnemonics, disassembly_mnemonics
from workloads.compiler.iree_graph_contract import validate_graph
from tools.lib.kernel_images import REPRODUCIBLE_LINK

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "workloads/runtime"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def execute(command, log):
    command = list(map(str, command))
    with Path(log).open("w") as stream:
        subprocess.run(command, check=True, cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, timeout=120)
    return command


def float_array(name, values):
    return f"float {name}[{len(values)}] __attribute__((aligned(64))) = {{" + ",".join(
        float(v).hex() + "f" for v in values) + "};\n"


def generate_wrapper(case, query, arrays, expected):
    n = len(expected)
    header = '#include <stdint.h>\n#include "kernel.h"\n#include "static_dispatch.h"\n'
    header += "".join(float_array(name, values) for name, values in arrays.items())
    header += f"uint32_t expected[{n}] = {{" + ",".join(f"0x{x:08x}U" for x in expected) + "};\n"
    header += f"float output[{n}] __attribute__((aligned(64))) = {{ [0 ... {n-1}] = __builtin_nanf(\"\") }};\n"
    header += "volatile uint32_t measurement_start[1], measurement_end[1], dispatch_done[2];\n"
    if case == "gemm32":
        calls = f'''    void *bindings[] = {{input0, input1, output}};
    const size_t lengths[] = {{sizeof(input0), sizeof(input1), sizeof(output)}};
    int status = dlp_iree_dispatch({query}, "main$async_dispatch_0_matmul_32x32x32_f32", 3, bindings, lengths);
    if (status) return 0x20000001;
    dispatch_done[0] = 1;
'''
    elif case == "tiny_mlp":
        header += 'float intermediate[64] __attribute__((aligned(64)));\n'
        calls = f'''    void *bindings0[] = {{input0, weight0, intermediate}};
    const size_t lengths0[] = {{sizeof(input0), sizeof(weight0), sizeof(intermediate)}};
    int status = dlp_iree_dispatch({query}, "main$async_dispatch_0_matmul_4x16x8_f32", 3, bindings0, lengths0);
    if (status) return 0x20000001;
    dispatch_done[0] = 1;
    void *bindings1[] = {{intermediate, output}};
    const size_t lengths1[] = {{sizeof(intermediate), sizeof(output)}};
    status = dlp_iree_dispatch({query}, "main$async_dispatch_1_matmul_4x4x16_f32", 2, bindings1, lengths1);
    if (status) return 0x20000002;
    dispatch_done[1] = 1;
'''
    else:
        raise ValueError("Unsupported graph adapter")
    return header + '''
extern uint32_t __stack_bottom[];
int main(void) {
    measurement_start[0] = 1;
''' + calls + f'''
    measurement_end[0] = 1;
    for (unsigned i = 0; i < 16; ++i)
        if (__stack_bottom[i] != 0xa5a5a5a5U) return 0x20000003;
    for (unsigned i = 0; i < {n}; ++i) {{
        union {{ float f; uint32_t u; }} actual, reference;
        actual.f = output[i]; reference.u = expected[i];
        if ((actual.u & 0x7f800000U) == 0x7f800000U ||
            (reference.u & 0x7f800000U) == 0x7f800000U) return 0x40000000U | (i+1);
        float difference = actual.f - reference.f;
        if (difference < 0) difference = -difference;
        float magnitude = reference.f;
        if (magnitude < 0) magnitude = -magnitude;
        if (difference > 2e-5f + 2e-5f * magnitude) return 0x40000000U | (i+1);
    }}
    return 1;
}}
'''


def build_image(frontend, core, case, seed, out, *, prefix, clang):
    """prefix and clang: the configured RISC-V toolchain prefix and Clang (tools.riscv_prefix, tools.clang)."""
    import numpy as np
    import torch
    frontend, out = Path(frontend), Path(out)
    if core not in ("rvv", "gpu", "carillon") or case not in ("gemm32", "tiny_mlp"):
        raise ValueError("Unsupported RTL target or graph")
    summary = json.loads((frontend / "results.json").read_text())
    if summary["status"] != "PASS":
        raise ValueError("Require qualified upstream export/codegen")
    sources = [Path(__file__), ROOT / "workloads/compiler/iree_graph_contract.py",
               RUNTIME / "iree_startup.s", RUNTIME / "iree_link.ld",
               RUNTIME / "bin2words.py", RUNTIME / "iree/static_dispatch.c",
               *sorted((RUNTIME / "iree").rglob("*.h"))]
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    for name, digest in summary["artifact_sha256"].items():
        if sha(frontend / name) != digest:
            raise ValueError(f"Changed compiler artifact: {name}")
    target = "rv32-vector" if core == "rvv" else "rv32-scalar"
    compiled = frontend / case / target
    data = np.load(frontend / case / f"trial-{seed}.npz", allow_pickle=False)
    exported = torch.export.load(frontend / case / "model.pt2")
    contract = validate_graph(case, exported, data)
    arrays = {k: data[k].reshape(-1).tolist() for k in data.files if k.startswith("input")}
    inputs = tuple(torch.from_numpy(data[f"input{i}"]) for i in range(len(arrays)))
    # Re-evaluate the saved PyTorch graph/parameters, not the target expected[].
    with torch.no_grad():
        expected_float = exported.module()(*inputs).numpy()
    if not np.array_equal(expected_float, data["expected"]):
        raise ValueError("Saved inputs/reference do not match exported model")
    if case == "tiny_mlp":
        weight = exported.state_dict["0.weight"]
        if tuple(weight.shape) != (16, 8):
            raise ValueError("MLP first-weight shape differs from adapter contract")
        arrays["weight0"] = weight.detach().numpy().reshape(-1).tolist()
    expected = expected_float.reshape(-1).view(np.uint32).tolist()
    out.mkdir(parents=True, exist_ok=False)
    for name in ("kernel.o", "kernel.h"):
        shutil.copy2(compiled / name, out / name)
    header = (out / "kernel.h").read_text()
    query_match = re.search(r"^([A-Za-z0-9_$]+_library_query)\(", header, re.MULTILINE)
    if not query_match:
        raise ValueError("Static-library query declaration missing")
    (out / "program.c").write_text(generate_wrapper(case, query_match[1], arrays, expected))
    save(out / "expected_words.json", expected)
    flags = ["--target=riscv32-unknown-elf", "-march=rv32if_zicsr_zmmul", "-mabi=ilp32f", "-O1",
             "-ffreestanding", "-fno-builtin", "-fno-vectorize", "-fno-slp-vectorize",
             "-ffp-contract=off", "-fno-fast-math", "-fno-pic", "-fno-pie", "-mno-relax",
             "-msmall-data-limit=0", "-ffunction-sections", "-fdata-sections", "-fstack-usage",
             "-I", out, "-I", RUNTIME / "iree", "-I", RUNTIME / "iree/include"]
    commands = [execute([clang, *flags, "-c", out / "program.c", "-o", out / "program.o"], out / "compile.log")]
    commands.append(execute([clang, *flags, "-c", RUNTIME / "iree/static_dispatch.c",
                             "-o", out / "static_dispatch.o"], out / "dispatch-compile.log"))
    isa = "rv32if_zicsr_zmmul_zve32f_zvl256b" if core == "rvv" else "rv32if_zicsr_zmmul"
    commands.append(execute([prefix+"gcc", "-march="+isa, "-mabi=ilp32f", "-nostdlib",
                            "-static", "-fno-pie", "-no-pie", "-Wl,--gc-sections", "-Wl,--no-relax",
                            *REPRODUCIBLE_LINK, "-Wl,-T,"+str(RUNTIME / "iree_link.ld"),
                            "-Wl,-Map,"+str(out / "program.map"), RUNTIME / "iree_startup.s",
                            out / "program.o", out / "static_dispatch.o", out / "kernel.o",
                            "-o", out / "program.elf"], out / "link.log"))
    for tool, options, log in (("objdump", ["-d", "-M", "no-aliases"], "disassembly.txt"),
                               ("objdump", ["-h"], "sections.txt"), ("nm", ["-n"], "symbols.txt")):
        execute([prefix+tool, *options, out / "program.elf"], out / log)
    symbols = {name: int(address, 16) for address, _, name in re.findall(
        r"^([0-9a-fA-F]+) (\w) (\S+)$", (out / "symbols.txt").read_text(), re.MULTILINE)}
    if symbols["__data_start"] != 0x100 or symbols["__bss_end"] >= symbols["__stack_bottom"]:
        raise ValueError("Invalid Harvard data/stack layout")
    if ".got" in (out / "sections.txt").read_text():
        raise ValueError("Unexpected bare-metal GOT")
    assembly = (out / "disassembly.txt").read_text()
    check_image_isa(assembly, core)
    mnemonics = disassembly_mnemonics(assembly)
    audit = audit_mnemonics(mnemonics, target)
    if audit["forbidden_mnemonics"]:
        raise ValueError(f"Linked executable violates ISA policy: {audit}")
    # The shared software ABI targets the implemented common subset. Carillon's
    # current decoder has LB/LH/LW but no unsigned narrow loads; the adapter
    # deliberately implements those reads as LB/LH + mask on all three cores.
    if set(mnemonics) & {"lbu", "lhu"}:
        raise ValueError("Unsigned narrow load outside common RTL subset; use LB/LH + mask")
    if re.search(r"^\s*[0-9a-fA-F]+:.*\.(?:word|[248]byte)\b", assembly, re.MULTILINE):
        raise ValueError("Undecoded instructions in linked image")
    # The one image of the 128 KiB main memory of iree_link.ld (code region at 0, data region at 0x10000).
    execute([prefix+"objcopy", "-O", "binary", out / "program.elf", out / "main.bin"],
            out / "main-objcopy.log")
    execute([sys.executable, RUNTIME / "bin2words.py", out / "main.bin", out / "main.hex", "0x20000"],
            out / "main-image.log")
    words = (out / "main.hex").read_text().splitlines()
    words[symbols["expected"]//4 + len(expected)-1] = "49742400"  # 1,000,000.0f
    (out / "main_bad.hex").write_text("\n".join(words)+"\n")
    if any(sha(ROOT / p) != digest for p, digest in source_hashes.items()):
        raise ValueError("Adapter sources changed during image build")
    record = {"schema_version": 1, "case": case, "core": core, "seed": seed,
              "target": target, "active_harts": [0], "parallel_mapping": False,
              "graph_contract": contract,
              "frontend": str(frontend), "frontend_manifest_sha256": sha(frontend / "results.json"),
              "kernel_object_sha256": sha(out / "kernel.o"), "commands": commands,
              "output_address": symbols["output"], "output_count": len(expected),
              "marker_start_address": symbols["measurement_start"],
              "marker_end_address": symbols["measurement_end"], "marker_threads": 1,
              "dispatch_done_address": symbols["dispatch_done"],
              "dispatch_count": 1 if case == "gemm32" else 2,
              "negative_tohost": 0x40000000 | len(expected), "atol": 2e-5, "rtol": 2e-5,
              "data_end": symbols["__bss_end"], "stack_bottom": symbols["__stack_bottom"],
              "stack_top": symbols["__stack_top"], "stack_reserved_bytes": 4096,
              "isa_audit": audit, "source_sha256": source_hashes,
              "artifact_sha256": {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}}
    save(out / "image.json", record)
    return record
