"""Strict native-model preparation and parallel IREE RTL execution.

Model compilation is Verilator-only.  This module neither changes RTL nor uses
EDA licenses.  All participants must publish start/end and completion markers;
the reported ROI spans the first start through the last participant's end.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

from tools.lib import experiment_config, model_identity
from tools.synthesis.stage_sources import stage_sources
from tools.workflows.run_experiment import (
    digest, execute, memory_line_bytes, plan, save,
)
from tools.lib.sim_results import parse_log, same_kernel_measurement
from workloads.compiler.iree_rtl_run import (
    _image_snapshot, _source_signature, compare_words, model_build,
    output_words, reuse_model, validate_iree_configuration,
)


def configuration(tasks, base):
    """Return one immutable P8 task-count configuration; do not alter baseline."""
    if type(tasks) is not int or tasks not in (8, 16, 32):
        raise ValueError("Parallel qualification requires N8, N16, or N32")
    c = experiment_config.view(base, "archived_workloads_first_round") if isinstance(base, (str, Path)) else copy.deepcopy(base)
    c["task_counts"] = [tasks]
    c["simulation"]["build_jobs"] = min(2, c["simulation"]["build_jobs"])
    validate_iree_configuration(c)
    if c["physical_lanes"] != 8:
        raise ValueError("This parallel qualification contract fixes P8")
    return c


def prepare_model(core, out, config, *, model_from=None):
    """Build only a native model, or reuse an identical one (model_from).

    The model's build identity (iree_rtl_run.model_build: RTL, parameters, frozen harness with its includes,
    C flags, tools) is recorded with it and is what a reuse compares in full. RVV task count is a software
    choice: N8/16/32 may reuse one hardware binary despite different descriptive profiles.
    """
    c = experiment_config.view(config, "archived_workloads_first_round") if isinstance(config, (str, Path)) else copy.deepcopy(config)
    validate_iree_configuration(c)
    rows = [row for row in plan(c) if row["core"] == core]
    if len(rows) != 1:
        raise ValueError("Select exactly one task count for model preparation")
    row, out = rows[0], Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    profile = out / "profile.json"
    save(profile, row["profile"])
    save(out / "experiment.json", c)
    paths = stage_sources(core, out / "rtl", profile)
    staged = json.loads(paths["manifest"].read_text())
    if staged["design"]["core_parameters"]["MEM_LINE_BYTES"] != memory_line_bytes(c):
        raise ValueError("Staged LSU width differs from configuration")
    build = model_build(core, c, out, staged, paths["filelist"])
    if model_from is not None:
        model_from = Path(model_from).resolve()
        retained = model_identity.require_reusable(model_from, build.identity, build.binary.relative_to(out))
        build.obj.mkdir()
        build.binary.symlink_to(retained.resolve())
        build_source = {"mode": "verified identical selected-core hardware reuse",
                        "model_from": str(model_from),
                        "retained_model_manifest_sha256": digest(model_from / "model.json")}
    else:
        execute(build.command, out / "build.log", c["simulation"]["timeout_seconds"])
        build_source = {"mode": "fresh Verilator native model", "model_from": None,
                        "build_command": [str(arg) for arg in build.command]}
    save(out / "model.json", {"build_identity": build.identity, "binary_sha256": digest(build.binary),
                              "source_manifest_sha256": digest(paths["manifest"]),
                              "profile_sha256": digest(profile), **build_source})
    # Re-stage to a distinct directory to detect repository source changes during compile.
    final = stage_sources(core, out / "rtl_final_check", profile)
    final_staged = json.loads(final["manifest"].read_text())
    if final_staged["design"] != staged["design"] or _source_signature(final_staged) != _source_signature(staged):
        raise ValueError("RTL or parameters changed during model preparation")
    return {"status": "PASS", "core": core, "tasks": row["tasks"],
            "path": str(out), "binary_sha256": digest(build.binary), **build_source}


def validate_metadata(metadata):
    """Validate bounded, disjoint all-participant measurement/checking regions."""
    required = ("output_address", "output_count", "marker_start_address", "marker_end_address",
                "marker_threads", "negative_tohost", "dispatch_done_address", "dispatch_count",
                "dispatch_done_count", "completed_address", "stack_top", "stack_bottom",
                "stack_stride", "stack_threads", "guard_bytes")
    for key in required:
        if type(metadata.get(key)) is not int:
            raise ValueError(f"Parallel metadata requires integer {key}")
    if metadata.get("schema_version", 1) != 1:
        raise ValueError("Unsupported parallel image metadata schema")
    threads, count = metadata["marker_threads"], metadata["output_count"]
    if not 1 <= threads <= 32 or not 1 <= count <= 16384:
        raise ValueError("Invalid marker thread or output count")
    done_count = metadata["dispatch_count"] * threads
    if not 1 <= metadata["dispatch_count"] <= 64 or metadata["dispatch_done_count"] != done_count:
        raise ValueError("Dispatch completion count must equal dispatch_count * marker_threads")
    expected = metadata.get("expected_completed")
    if (not isinstance(expected, list) or len(expected) != done_count or
            any(type(value) is not int or not 0 <= value <= 0xffffffff for value in expected)):
        raise ValueError("expected_completed requires one uint32 task count per dispatch and participant")
    if any(not any(expected[d * threads:(d + 1) * threads]) for d in range(metadata["dispatch_count"])):
        raise ValueError("Every dispatch must perform nonzero work")
    if metadata["stack_threads"] != threads or metadata["guard_bytes"] != 64:
        raise ValueError("Each participant requires a private stack with a 64-byte guard")
    stride = metadata["stack_stride"]
    if stride <= 64 or stride % 16 or metadata["stack_top"] % 16:
        raise ValueError("Private stack stride and top must be 16-byte aligned")
    if metadata["stack_top"] - metadata["stack_bottom"] != threads * stride:
        raise ValueError("Private stack extent differs from stack_threads * stack_stride")
    regions = []
    for key, words in (("output_address", count), ("marker_start_address", threads),
                       ("marker_end_address", threads), ("dispatch_done_address", done_count),
                       ("completed_address", done_count), ("stack_bottom", threads * stride // 4)):
        start, end = metadata[key], metadata[key] + 4 * words
        if start < 0 or start % 4 or end > 65536:
            raise ValueError(f"Invalid or out-of-memory {key}")
        if any(start < old_end and old_start < end for old_start, old_end in regions):
            raise ValueError("Output, markers, completion counters, or private stacks overlap")
        regions.append((start, end))
    if not 1 < metadata["negative_tohost"] <= 0xffffffff:
        raise ValueError("Negative control requires a non-success tohost value")
    atol, rtol = metadata.get("atol", 2e-5), metadata.get("rtol", 2e-5)
    if (type(atol) not in (int, float) or type(rtol) not in (int, float) or
            not math.isfinite(atol) or not math.isfinite(rtol) or not 0 <= atol or not 0 <= rtol < 1):
        raise ValueError("Invalid numerical tolerance")
    return metadata


def check_runtime_state(dump, metadata):
    """Check every participant, dispatch, task count, and private stack guard."""
    threads = metadata["marker_threads"]
    checks = {}
    for key in ("marker_start_address", "marker_end_address"):
        values = output_words(dump, metadata[key], threads)
        if values != [1] * threads:
            raise ValueError(f"Incomplete per-thread markers at {key}: {values}")
        checks[key] = {"status": "PASS", "values": values}
    done = output_words(dump, metadata["dispatch_done_address"], metadata["dispatch_done_count"])
    if done != [1] * metadata["dispatch_done_count"]:
        raise ValueError(f"Incomplete per-thread dispatch completion: {done}")
    checks["dispatch_completion"] = {"status": "PASS", "count": len(done), "values": done}
    completed = output_words(dump, metadata["completed_address"], len(metadata["expected_completed"]))
    if completed != metadata["expected_completed"]:
        raise ValueError(f"Missing, duplicated, or incorrectly assigned workgroup count: {completed}")
    checks["workgroup_completion"] = {"status": "PASS", "values": completed,
                                      "total": sum(completed),
                                      "scope": "Per-dispatch static task counts; output oracle independently checks values"}
    stacks = []
    for tid in range(metadata["stack_threads"]):
        size = metadata["stack_stride"]
        bottom = metadata["stack_top"] - (tid + 1) * size
        words = output_words(dump, bottom, size // 4)
        if words[:16] != [0xa5a5a5a5] * 16:
            raise ValueError(f"Private stack {tid} bottom 64-byte sentinel guard was overwritten")
        first_changed = next((i for i, word in enumerate(words) if word != 0xa5a5a5a5), len(words))
        stacks.append({"thread": tid, "bottom": bottom, "reserved_bytes": size,
                       "guard_status": "PASS", "guard_bytes": 64,
                       "observed_written_high_water_bytes": (len(words) - first_changed) * 4})
    checks["stacks"] = {"status": "PASS", "threads": stacks,
                        "sentinel_word": "0xa5a5a5a5",
                        "measurement": "Final-memory sentinel scan; not a formal peak-SP or stack-safety proof"}
    return checks


def run_image(core, image, out, model_from, config, *,
              metadata=None, expected_words=None, max_cycles=10_000_000):
    """Run a parallel image with full-output oracle and intentional negative check."""
    image, out, model_from = Path(image).resolve(), Path(out).resolve(), Path(model_from).resolve()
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
    compare_words(expected_words, expected_words,
                  atol=metadata.get("atol", 2e-5), rtol=metadata.get("rtol", 2e-5))
    c = experiment_config.view(config, "archived_workloads_first_round") if isinstance(config, (str, Path)) else copy.deepcopy(config)
    validate_iree_configuration(c)
    rows = [row for row in plan(c) if row["core"] == core]
    if len(rows) != 1:
        raise ValueError("Choose exactly one configured task count for this core")
    row = rows[0]
    expected_threads = 1 if core == "rvv" else row["tasks"]
    if metadata["marker_threads"] != expected_threads:
        raise ValueError("Image participant count differs from selected hardware configuration")
    if metadata.get("core", core) != core or metadata.get("tasks", row["tasks"]) != row["tasks"]:
        raise ValueError("Image architecture or task-count contract differs from configuration")
    snapshot = _image_snapshot(image, metadata)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "image_metadata.json", metadata)
    save(out / "experiment.json", c)
    profile = out / "profile.json"
    save(profile, row["profile"])
    paths = stage_sources(core, out / "rtl", profile)
    staged = json.loads(paths["manifest"].read_text())
    if staged["design"]["core_parameters"]["MEM_LINE_BYTES"] != memory_line_bytes(c):
        raise ValueError("Staged memory width differs from configuration")
    binary = reuse_model(core, c, out, staged, paths["filelist"], model_from)
    binary_sha256 = digest(binary)
    # The run's record of the model it used; the retained model's own record holds its build identity.
    save(out / "model.json", {"binary": str(binary), "binary_sha256": binary_sha256,
         "source_manifest_sha256": digest(paths["manifest"]), "profile_sha256": digest(profile),
         "model_from": str(model_from), "retained_model_manifest_sha256": digest(model_from / "model.json")})
    command = [binary, f"+MARK_START={metadata['marker_start_address']:x}",
               f"+MARK_END={metadata['marker_end_address']:x}",
               f"+MARK_THREADS={expected_threads}", f"+MAX_CYCLES={max_cycles}"]
    timeout = c["simulation"]["timeout_seconds"]
    dump, negative_dump = out / "output.hex", out / "negative-output.hex"
    execute([*command, f"+MEM={image/'main.hex'}", f"+DUMP_MEM={dump}"],
            out / "positive.log", timeout)
    good = parse_log(out / "positive.log")
    if good["status"] != "PASS" or good["tohost"] != 1:
        raise ValueError(f"Target check failed: {out}")
    actual = output_words(dump, metadata["output_address"], metadata["output_count"])
    oracle = compare_words(actual, expected_words,
                           atol=metadata.get("atol", 2e-5), rtol=metadata.get("rtol", 2e-5))
    runtime_checks = check_runtime_state(dump, metadata)
    execute([*command, f"+MEM={image/'main_bad.hex'}", f"+DUMP_MEM={negative_dump}"],
            out / "negative.log", timeout, expected=1)
    bad = parse_log(out / "negative.log")
    if (bad["status"] != "FAIL" or bad["tohost"] != metadata["negative_tohost"] or
            not same_kernel_measurement(good["measurement"], bad["measurement"]) or
            output_words(negative_dump, metadata["output_address"], metadata["output_count"]) != actual):
        raise ValueError(f"Negative control failed or changed kernel execution: {out}")
    negative_runtime = check_runtime_state(negative_dump, metadata)
    if _image_snapshot(image, metadata) != snapshot or digest(binary) != binary_sha256:
        raise ValueError("Image or native model changed during simulation")
    result = {"status": "PASS", "core": core, "case": metadata.get("case"),
              "physical_lanes": c["physical_lanes"], "resident_tasks": row["tasks"],
              "active_harts": expected_threads,
              "mapping": metadata.get("mapping", "static cyclic workgroups"),
              "measurement_scope": "First participant start to last participant end; graph barriers included",
              "cycles": good["cycles"], **good["measurement"], "oracle": oracle,
              "runtime_checks": runtime_checks,
              "negative_control": {"status": "PASS", "tohost": bad["tohost"],
                                   "same_output_and_kernel_measurement": True,
                                   "runtime_checks": negative_runtime},
              "input_artifact_sha256": snapshot, "output_sha256": digest(dump),
              "model_manifest_sha256": digest(out / "model.json")}
    save(out / "actual_words.json", actual)
    save(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", required=True, choices=("rvv", "gpu", "carillon"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=experiment_config.PATH,
                        help="experiment.json (its workloads_first_round experiment), or a frozen run copy")
    parser.add_argument("--tasks", type=int, choices=(8, 16, 32), required=True)
    parser.add_argument("--model-from", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_model(args.core, args.out, configuration(args.tasks, args.config),
                                   model_from=args.model_from), indent=2))


if __name__ == "__main__":
    main()
