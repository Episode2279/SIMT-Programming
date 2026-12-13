"""Run independently built IREE memory images on strictly verified RTL models.

This bring-up deliberately executes one logical task on hart 0; it does not
claim architecture-specific parallel lowering or provide a performance baseline.
No RTL compilation, synthesis, or commercial EDA invocation is performed here; model_build only
forms the model build that workloads/compiler/iree_parallel_run.py (prepare_model) runs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace

from tools.lib import experiment_config, model_identity
from tools.lib.harness_inputs import freeze_harness
from tools.lib.kernel_images import link_main_memory_parameters
from tools.synthesis.stage_sources import stage_sources
from tools.workflows.run_experiment import (
    ROOT, digest, execute, memory_line_bytes, plan, save, tool_path, validate,
)
from tools.lib.sim_results import parse_log, same_kernel_measurement

HARNESS = ROOT / "workloads/runtime/external_sim.cpp"


def validate_iree_configuration(config):
    """Keep unqualified direct GPU D-side models out of the separate IREE toolchain."""
    validate(config)
    if config.get("core_overrides", {}).get("gpu", {}).get("DSIDE", 0) == 2:
        raise ValueError("IREE GPU DSIDE=2 is not qualified; use GPU DSIDE=0 for IREE")


def _source_signature(manifest):
    return [(source["repository_path"], source["original_sha256"],
             source["staged_sha256"]) for source in manifest["sources"]]


def validate_metadata(metadata):
    """Reject truncated, overlapping, or ambiguous 64-KiB memory regions."""
    required = ("output_address", "output_count", "marker_start_address",
                "marker_end_address", "marker_threads", "negative_tohost")
    for key in required:
        if type(metadata.get(key)) is not int:
            raise ValueError(f"Image metadata requires integer {key}")
    if metadata.get("schema_version", 1) != 1:
        raise ValueError("Unsupported IREE image metadata schema")
    if metadata["marker_threads"] != 1:
        raise ValueError("IREE bring-up supports one active logical task only")
    count = metadata["output_count"]
    if not 1 <= count <= 16384:
        raise ValueError("Invalid output_count")
    regions = []

    def add_region(key, words):
        start = metadata[key]
        end = start + words * 4
        if start < 0 or start % 4 or end > 65536:
            raise ValueError(f"Invalid or out-of-memory {key}")
        if any(start < previous_end and previous_start < end
               for previous_start, previous_end in regions):
            raise ValueError("Output, marker, completion, or stack regions overlap")
        regions.append((start, end))

    for key, words in (("output_address", count), ("marker_start_address", 1),
                       ("marker_end_address", 1)):
        add_region(key, words)
    for keys in (("dispatch_done_address", "dispatch_count"),
                 ("stack_bottom", "stack_top")):
        if any(key in metadata for key in keys):
            if not all(type(metadata.get(key)) is int for key in keys):
                raise ValueError(f"Optional metadata requires integer pair {keys}")
    if "dispatch_done_address" in metadata:
        if not 1 <= metadata["dispatch_count"] <= 16384:
            raise ValueError("Invalid dispatch_count")
        add_region("dispatch_done_address", metadata["dispatch_count"])
    if "stack_bottom" in metadata:
        stack_bytes = metadata["stack_top"] - metadata["stack_bottom"]
        if stack_bytes < 64 or stack_bytes % 4:
            raise ValueError("Stack must contain an aligned 64-byte guard")
        add_region("stack_bottom", stack_bytes // 4)
    if not 1 < metadata["negative_tohost"] <= 0xffffffff:
        raise ValueError("Negative control requires a non-success tohost value")
    atol, rtol = metadata.get("atol", 2e-5), metadata.get("rtol", 2e-5)
    if (type(atol) not in (int, float) or type(rtol) not in (int, float) or
            not math.isfinite(atol) or not math.isfinite(rtol) or
            not 0 <= atol or not 0 <= rtol < 1):
        raise ValueError("Invalid numerical tolerance")
    return metadata


def output_words(dump, address, count):
    words = [int(word, 16) for word in Path(dump).read_text().splitlines()]
    if any(not 0 <= word <= 0xffffffff for word in words):
        raise ValueError("Invalid 32-bit memory dump word")
    result = words[address // 4:address // 4 + count]
    if len(result) != count:
        raise ValueError("Truncated output memory")
    return result


def check_runtime_state(dump, metadata):
    """Check optional completion words and stack guard; estimate written extent.

    Sentinel scanning is an observation, not a formal stack bound: an SP
    adjustment without a write, a write matching the sentinel, or an access
    outside the reserved stack can be invisible to this test.
    """
    checks = {}
    if "dispatch_done_address" in metadata:
        done = output_words(dump, metadata["dispatch_done_address"], metadata["dispatch_count"])
        if done != [1] * metadata["dispatch_count"]:
            raise ValueError(f"Incomplete IREE dispatch markers: {done}")
        checks["dispatch_completion"] = {
            "status": "PASS", "count": len(done), "values": done}
    if "stack_bottom" in metadata:
        size = metadata["stack_top"] - metadata["stack_bottom"]
        words = output_words(dump, metadata["stack_bottom"], size // 4)
        if words[:16] != [0xa5a5a5a5] * 16:
            raise ValueError("Stack bottom 64-byte sentinel guard was overwritten")
        first_changed = next((i for i, word in enumerate(words) if word != 0xa5a5a5a5), len(words))
        checks["stack"] = {
            "guard_status": "PASS", "guard_bytes": 64,
            "sentinel_word": "0xa5a5a5a5", "reserved_bytes": size,
            "observed_written_high_water_bytes": (len(words) - first_changed) * 4,
            "measurement": "Final-memory sentinel scan; not a formal peak-SP or stack-safety proof",
        }
    return checks


def compare_words(actual, expected, *, atol=2e-5, rtol=2e-5):
    """Compare all FP32 outputs against a separately computed model reference."""
    if not actual or len(actual) != len(expected):
        raise ValueError("Output/reference count differs or is empty")
    errors = []
    for i, (word, ref) in enumerate(zip(actual, expected)):
        if any(type(value) is not int or not 0 <= value <= 0xffffffff
               for value in (word, ref)):
            raise ValueError("Reference/output must contain uint32 bit patterns")
        value, reference = (struct.unpack("<f", struct.pack("<I", x))[0]
                            for x in (word, ref))
        if not math.isfinite(value) or not math.isfinite(reference):
            raise ValueError(f"Nonfinite output/reference at element {i}")
        error = abs(value - reference)
        if error > atol + rtol * abs(reference):
            raise ValueError(f"Independent oracle mismatch at element {i}: "
                             f"actual={value}, expected={reference}")
        errors.append(error)
    return {"status": "PASS", "elements": len(actual),
            "max_abs_error": max(errors), "atol": atol, "rtol": rtol,
            "bit_exact": actual == expected}


def model_build(core, config, directory, staged, filelist):
    """The Verilator build of the IREE native model staged in directory, and its build identity.

    Every IREE flow forms its model with this one command: prepare_model runs it, and a reuse forms it again
    for its own directory and compares the identities (tools/lib/model_identity.py), so what a model records
    and what a reuse compares are the same value. The harness and its local includes are frozen into the
    directory, so the identity names exactly what was compiled. The profile is not an input: the RVV task
    count is a software choice, and N8/16/32 share one hardware binary."""
    top, params = staged["design"]["top"], staged["design"]["core_parameters"]
    macro = {"rvv": "RVV", "gpu": "GPU_PARTITIONED", "carillon": "CARILLON"}[core]
    p = config["physical_lanes"]
    fetch = {"rvv": 1, "gpu": p // 4, "carillon": p}[core]
    harness, _ = freeze_harness(HARNESS, directory / "harness", ROOT)
    files = [directory / "rtl" / name for name in Path(filelist).read_text().splitlines()]
    obj = directory / "obj"
    command = [tool_path(config["tools"]["verilator"]), "-Wno-fatal", "-Werror-UNOPTFLAT",
               "-Werror-LATCH", "--assert", "--unroll-count", "1024", "--output-groups", "0",
               "--output-split", "20000", "--top-module", top, *files,
               *[f"-G{k}={v}" for k, v in {**params, **link_main_memory_parameters()}.items()], "--cc", "--exe",
               harness, "--build", "-j", min(2, config["simulation"]["build_jobs"]), "--Mdir", obj,
               "-CFLAGS", f"-O2 -DCORE_{macro} -DMEM_LINE_BYTES={memory_line_bytes(config)} -DFETCH_WORDS={fetch} "]
    identity = model_identity.build_identity(
        command, directory, ROOT, inputs={"design": staged["design"], "staged_sources": _source_signature(staged)})
    return SimpleNamespace(command=command, identity=identity, obj=obj, binary=obj / ("V" + top))


def reuse_model(core, config, directory, staged, filelist, model_from):
    """The binary of the IREE model recorded in model_from (prepare_model) whose build identity equals that of
    the model staged in directory; otherwise ValueError (model_identity.require_reusable)."""
    build = model_build(core, config, directory, staged, filelist)
    return model_identity.require_reusable(model_from, build.identity, build.binary.relative_to(directory)).resolve()


def _image_snapshot(image, metadata):
    paths = ("main.hex", "main_bad.hex", "expected_words.json")
    snapshot = {name: digest(image / name) for name in paths}
    if (image / "image.json").is_file():
        snapshot["image.json"] = digest(image / "image.json")
    for name, expected in metadata.get("artifact_sha256", {}).items():
        path = (image / name).resolve()
        if not path.is_relative_to(image.resolve()) or digest(path) != expected:
            raise ValueError(f"Image artifact hash mismatch: {name}")
        snapshot[name] = expected
    return snapshot


def run_image(core, image, out, model_from, config, *,
              metadata=None, expected_words=None, max_cycles=5_000_000):
    """Run positive/negative images and save independent numeric/provenance checks.

    config: an experiment.json (its workloads_first_round experiment), a frozen run copy, or a view.

    ``image/image.json`` supplies addresses, element count, and checker failure
    code. ``expected_words.json`` is the independent PyTorch FP32 reference, not
    extracted from the RTL result. The image builder owns this contract.
    """
    image, out = Path(image).resolve(), Path(out).resolve()
    if type(max_cycles) is not int or not 1 <= max_cycles <= 10_000_000:
        raise ValueError("max_cycles must be in [1, 10000000]")
    if metadata is None:
        metadata = json.loads((image / "image.json").read_text())
    elif isinstance(metadata, (str, Path)):
        metadata = json.loads(Path(metadata).read_text())
    metadata = validate_metadata(dict(metadata))
    if expected_words is None:
        expected_words = json.loads((image / "expected_words.json").read_text())
    expected_words = list(expected_words)
    if len(expected_words) != metadata["output_count"]:
        raise ValueError("Independent reference count differs from image metadata")
    # Check reference validity before a potentially expensive simulation.
    compare_words(expected_words, expected_words,
                  atol=metadata.get("atol", 2e-5), rtol=metadata.get("rtol", 2e-5))
    c = experiment_config.view(config, "archived_workloads_first_round") if isinstance(config, (str, Path)) else config
    validate_iree_configuration(c)
    rows = [row for row in plan(c) if row["core"] == core]
    if len(rows) != 1:
        raise ValueError("Choose exactly one configured task count for this core")
    row = rows[0]
    snapshot = _image_snapshot(image, metadata)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "image_metadata.json", metadata)
    save(out / "experiment.json", c)
    profile = out / "profile.json"
    save(profile, row["profile"])
    staged_paths = stage_sources(core, out / "rtl", profile)
    staged = json.loads(staged_paths["manifest"].read_text())
    if staged["design"]["core_parameters"]["MEM_LINE_BYTES"] != memory_line_bytes(c):
        raise ValueError("Staged memory width differs from configuration")
    model_from = Path(model_from).resolve()
    binary = reuse_model(core, c, out, staged, staged_paths["filelist"], model_from)
    binary_sha256 = digest(binary)
    # The run's record of the model it used; the retained model's own record holds its build identity.
    save(out / "model.json", {
        "binary": str(binary), "binary_sha256": binary_sha256,
        "source_manifest_sha256": digest(staged_paths["manifest"]),
        "profile_sha256": digest(profile), "model_from": str(model_from),
        "retained_model_manifest_sha256": digest(model_from / "model.json"),
    })
    command = [binary, f"+MARK_START={metadata['marker_start_address']:x}",
               f"+MARK_END={metadata['marker_end_address']:x}",
               "+MARK_THREADS=1", f"+MAX_CYCLES={max_cycles}"]
    timeout = c["simulation"]["timeout_seconds"]
    dump, negative_dump = out / "output.hex", out / "negative-output.hex"
    execute([*command, f"+MEM={image/'main.hex'}", f"+DUMP_MEM={dump}"],
            out / "positive.log", timeout)
    good = parse_log(out / "positive.log")
    if good["status"] != "PASS" or good["tohost"] != 1:
        raise ValueError(f"Target check failed: {out}")
    actual = output_words(dump, metadata["output_address"], metadata["output_count"])
    oracle = compare_words(actual, expected_words,
                           atol=metadata.get("atol", 2e-5),
                           rtol=metadata.get("rtol", 2e-5))
    runtime_checks = check_runtime_state(dump, metadata)
    execute([*command, f"+MEM={image/'main_bad.hex'}",
             f"+DUMP_MEM={negative_dump}"], out / "negative.log", timeout, expected=1)
    bad = parse_log(out / "negative.log")
    if (bad["status"] != "FAIL" or bad["tohost"] != metadata["negative_tohost"] or
            not same_kernel_measurement(good["measurement"], bad["measurement"]) or
            output_words(negative_dump, metadata["output_address"],
                         metadata["output_count"]) != actual):
        raise ValueError(f"Negative control failed or changed kernel execution: {out}")
    negative_runtime_checks = check_runtime_state(negative_dump, metadata)
    if _image_snapshot(image, metadata) != snapshot:
        raise ValueError("Input image changed during simulation")
    if digest(binary) != binary_sha256:
        raise ValueError("Native model binary changed during simulation")
    result = {"status": "PASS", "core": core, "case": metadata.get("case"),
              "physical_lanes": c["physical_lanes"], "resident_tasks": row["tasks"],
              "active_logical_tasks": 1,
              "mapping": ("vector" if core == "rvv" else "scalar") + " IREE dispatch on hart 0 only",
              "scope": "functional compiler/ABI/RTL bring-up, not a parallel performance comparison",
              "cycles": good["cycles"], **good["measurement"], "oracle": oracle,
              "runtime_checks": runtime_checks,
              "negative_control": {"status": "PASS", "tohost": bad["tohost"],
                                   "same_output_and_kernel_measurement": True,
                                   "runtime_checks": negative_runtime_checks},
              "input_artifact_sha256": snapshot, "output_sha256": digest(dump),
              "model_manifest_sha256": digest(out / "model.json")}
    save(out / "actual_words.json", actual)
    save(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", required=True, choices=("rvv", "gpu", "carillon"))
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-from", required=True, type=Path,
                        help="a model directory prepared by workloads/compiler/iree_parallel_run.py")
    parser.add_argument("--config", type=Path, default=experiment_config.PATH,
                        help="experiment.json (its workloads_first_round experiment), or a frozen run copy")
    parser.add_argument("--max-cycles", type=int, default=5_000_000)
    args = parser.parse_args()
    print(json.dumps(run_image(args.core, args.image, args.out, args.model_from,
                              args.config, max_cycles=args.max_cycles), indent=2))


if __name__ == "__main__":
    main()
