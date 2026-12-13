"""One shared load-issue policy for all three cores; no EDA is invoked."""
from __future__ import annotations

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))


import copy

LOAD_POLICIES = {"BLOCKING": 0, "NON_BLOCKING": 1}


def canonical_load_policy(value):
    if not isinstance(value, str):
        raise ValueError("load_policy must be BLOCKING or NON_BLOCKING")
    name = value.upper()
    if name == "NONE_BLOCKING":
        name = "NON_BLOCKING"
    if name not in LOAD_POLICIES:
        raise ValueError(f"Unknown load_policy: {value!r}")
    return name


def load_policy_params(profile):
    """Reject per-core policy choices; legacy profiles retain their parameters.

    Legacy files have no explicit load_policy and are not retroactively renamed
    or rewritten. New aligned experiments must specify the shared field. The
    updated RTL defaults to BLOCKING in every core; reproducing historical
    mixed-native behavior requires the historical source/model snapshot.
    """
    if any("LOAD_POLICY" in item.get("core_params", {})
           for item in profile.get("designs", {}).values()):
        raise ValueError("Set LOAD_POLICY once via the shared load_policy field, not per-core parameters")
    if "load_policy" not in profile:
        return {}
    return {"LOAD_POLICY": LOAD_POLICIES[canonical_load_policy(profile["load_policy"])]}


def with_load_policy(profile, mode):
    result = copy.deepcopy(profile)
    result["load_policy"] = canonical_load_policy(mode)
    load_policy_params(result)
    return result
