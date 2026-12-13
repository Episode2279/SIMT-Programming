"""Validated workload registry; never imports torch or runs tools.

The definitions are a value the caller passes: the workload_definitions of the configuration it runs
(experiment_config.experiment attaches those of the selected workloads, so a frozen run copy carries
them). This module never reads a configuration file.
"""
from __future__ import annotations

import copy
import math
import re

FIELDS = {"schema_version", "name", "kind", "op", "shape", "dtype", "seed",
          "tolerance", "description", "source"}
DATA_LIMIT = 0xffc0 - 32 * 512 - 4096


def validate_manifest(spec):
    if not isinstance(spec, dict) or set(spec) != FIELDS:
        raise ValueError("Unexpected/missing workload manifest fields")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ValueError("Workload schema_version must be 1")
    if not isinstance(spec["name"], str) or not re.fullmatch(r"[a-z][a-z0-9_]*", spec["name"]):
        raise ValueError("Invalid workload name")
    if spec["dtype"] != "float32":
        raise ValueError("First-round workloads require float32")
    pair = (spec["kind"], spec["op"])
    if pair == ("pytorch", "matmul"):
        keys = {"m", "k", "n"}
    elif pair == ("hpc", "jacobi2d"):
        keys = {"n", "steps"}
    else:
        raise ValueError("Unsupported workload kind/operator")
    s = spec["shape"]
    if not isinstance(s, dict) or set(s) != keys or any(type(x) is not int or x < 1 for x in s.values()):
        raise ValueError("Invalid workload shape")
    if spec["op"] == "matmul":
        words = s["m"] * s["k"] + s["k"] * s["n"] + 2 * s["m"] * s["n"]
    else:
        if s["n"] < 3 or s["steps"] > 1024:
            raise ValueError("Jacobi requires n>=3 and 1..1024 steps")
        words = 4 * s["n"] ** 2
    if words * 4 > DATA_LIMIT:
        raise ValueError("Workload data exceeds the 64KiB DMEM and reserved stack budget")
    if type(spec["seed"]) is not int or spec["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    tol = spec["tolerance"]
    if not isinstance(tol, dict) or set(tol) != {"atol", "rtol"}:
        raise ValueError("Expected atol and rtol")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in tol.values()):
        raise ValueError("Tolerances must be finite nonnegative numbers")
    if tol["rtol"] >= 1:
        raise ValueError("rtol must be less than one")
    if not isinstance(spec["description"], str) or not spec["description"]:
        raise ValueError("description must be nonempty")
    if (not isinstance(spec["source"], dict) or not spec["source"] or
            any(not isinstance(k, str) or not isinstance(v, str) or not v
                for k, v in spec["source"].items())):
        raise ValueError("source must contain nonempty textual provenance")
    return spec


def load_manifest(name, definitions):
    """The validated definition of one registered workload from the given definitions (a copy)."""
    if not isinstance(definitions, dict) or name not in definitions:
        raise ValueError(f"Unknown registered workload: {name}")
    spec = validate_manifest(copy.deepcopy(definitions[name]))
    if spec["name"] != name:
        raise ValueError("Workload definition name/key mismatch")
    return spec
