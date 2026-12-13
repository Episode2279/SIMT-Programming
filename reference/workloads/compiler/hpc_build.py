"""Audited reduced HPL/HPCG algorithms, separate from exact dyadic kernels.

Only the final target memory dump is accepted as a numerical result.  Inputs,
generated programs, image artifacts and algorithm contracts are fingerprinted;
host residual recomputation does not substitute for executing the target solve.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import re
import struct

from tools.lib.kernel_images import require_cold_cache, require_one_pass
from workloads.compiler.fp64_build import build_program

CASES = ("hpl32", "hpcg8")
MODULES = {"hpl32": "workloads.hpc.hpl_small", "hpcg8": "workloads.hpc.hpcg_small"}
SCOPE = "Single-node reduced algorithm-complete research workload; not an official HPL/HPCG benchmark score"


def algorithm(name):
    if name not in MODULES:
        raise ValueError("Unknown HPC algorithm: " + name)
    return importlib.import_module(MODULES[name])


def build_workload(out, core, tasks, physical_lanes, name, prefix, *, clang, layout=None, hardware_elements=None,
                   warmup="none", warm_dcache=False):
    # Whole programs with their own runtime phases: one pass (warmup none), no data-cache warm-up.
    require_one_pass("the HPC programs", warmup)
    require_cold_cache("the HPC programs", warm_dcache)
    module = algorithm(name)
    source, metadata = module.emit_program(core, tasks, physical_lanes, hardware_elements=hardware_elements)
    image, _, stack = build_program(out, core, tasks, physical_lanes, name, source,
        metadata["expected_words"], metadata["necessary_fmas"], prefix, clang=clang, layout=layout,
        hardware_elements=hardware_elements,
        reviewed_functions=module.REVIEWED_FUNCTIONS, scope=SCOPE)
    metadata.update(scope=SCOPE, algorithm_source_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                    adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if hardware_elements is not None and hardware_elements != physical_lanes:
        metadata["rvv_hardware_n"] = hardware_elements
    contract = image / "algorithm.json"
    contract.write_text(json.dumps(metadata, indent=2)+"\n")
    manifest_path = image / "compiler_manifest.json"
    record = json.loads(manifest_path.read_text())
    record["artifact_sha256"][contract.name] = hashlib.sha256(contract.read_bytes()).hexdigest()
    record["result_validation"] = "independent original-system residual and algorithm progress checks"
    manifest_path.write_text(json.dumps(record, indent=2)+"\n")
    return image, metadata["output_elements"] * 2, stack


def verify_image(image):
    image = Path(image)
    record = json.loads((image/"compiler_manifest.json").read_text())
    for name, expected in record["artifact_sha256"].items():
        if hashlib.sha256((image/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed HPC image: " + name)
    metadata = json.loads((image/"algorithm.json").read_text())
    module = algorithm(record["kernel"])
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != metadata["algorithm_source_sha256"]:
        raise ValueError("Algorithm checker differs from compiled HPC source")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != metadata["adapter_source_sha256"]:
        raise ValueError("HPC adapter differs from compiled contract")
    source, _ = module.emit_program(record["core"], record["tasks"], record["physical_lanes"], hardware_elements=record.get("rvv_hardware_n"))
    if hashlib.sha256(source.encode()).hexdigest() != record["source_sha256"]:
        raise ValueError("HPC generator/templates differ from compiled source")
    return record, metadata, module


def validate_result(image, dump):
    record, metadata, module = verify_image(image)
    words = [int(word, 16) for word in Path(dump).read_text().splitlines()]
    if len(words)*4 != record["memory_layout"]["main_bytes"]:
        raise ValueError("HPC dump has wrong capacity")
    symbols = (Path(image)/"symbols.txt").read_text()

    def read_symbol(name, count=1, kind="u32"):
        if kind not in ("u32", "f64") or type(count) is not int or count < 0:
            raise ValueError("Invalid HPC symbol read")
        match = re.search(r"^([0-9a-f]+) [BbDdRr] " + re.escape(name) + r"$", symbols, re.M)
        if not match or int(match[1],16) % (8 if kind == "f64" else 4):
            raise ValueError("Missing/unaligned HPC symbol: " + name)
        start, size = int(match[1],16)//4, count*(2 if kind == "f64" else 1)
        values = words[start:start+size]
        if len(values) != size:
            raise ValueError("HPC symbol outside memory: " + name)
        return list(struct.unpack("<"+"d"*count, struct.pack("<"+"I"*size, *values))) if kind == "f64" else values

    values = read_symbol(metadata.get("output_symbol", "output"), metadata["output_elements"]*2)
    result = module.validate_output(values, metadata)
    result["algorithm_observation"] = module.validate_observation(read_symbol, metadata)
    result["scope"] = SCOPE
    return result
