"""The single experiment configuration (experiment.json) and its views.

experiment.json is the only configuration input of the project: hardware
defaults, named experiments (comparison experiments, which state only their
choices and whose rows tools/lib/fair_point.py resolves, and archived ones,
each a partial override of the defaults; null removes a key), official
HPL/HPCG software settings, software-stack tuning, workload definitions,
unit-check and SRAM settings, and where run records go. Every workflow runs
the selected experiment: --experiment, else the file's active 'experiment'.
Fixed core parameters derive from P (base_profile.py).
Each workflow reads a view with the shape it validates, so a run directory's
frozen copy of a view stays self-contained.

The configuration flows from the entry point: every reader below takes the
file explicitly. Only an entry point names the repository's file (PATH), as
the default of its --config option (add_selection); library code never falls
back to it (tests/assumption1/test_config_flow.py).
"""
import copy
import hashlib
import json
from pathlib import Path

from tools.lib import base_profile as profiles
from tools.lib import fair_point

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "experiment.json"
SECTIONS = {"schema_version", "description", "experiment", "defaults", "experiments",
            "official_hpc", "software_stack", "workload_definitions", "checks",
            "sram", "recording"}


def load(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        raise ValueError("experiment.json must have schema_version 2")
    if set(data) != SECTIONS:
        raise ValueError("experiment.json sections differ: missing " + ", ".join(sorted(SECTIONS - set(data)))
                         + "; unknown " + ", ".join(sorted(set(data) - SECTIONS)))
    if data["experiment"] not in data["experiments"]:
        raise ValueError(f"Unknown active experiment: {data['experiment']}")
    if isinstance(data["software_stack"], dict) and "clang" in data["software_stack"]:
        raise ValueError("software_stack.clang is retired: the compiler is tools.clang (defaults.tools.clang)")
    return data


def merge(base, override):
    """Deep merge; a None value removes the key, lists replace."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


# Top-level sections whose entries the selected workloads use; they travel with the experiment, so that a
# frozen copy of the view carries them: the definitions of its registered workloads (keyed by the selected
# names). The compiler of every workload is a tool (tools.clang), so it travels in the view's tools.
ATTACHED = ("workload_definitions",)


def experiment(name, path):
    """Configuration of one named experiment of the file at path (name None: the active one).

    An entry with an "organization" is a comparison experiment: it states only its choices
    (fair_point.check_choices), and its view resolves into one configuration per run row
    (fair_point.rows). Every other entry is an archived experiment, a complete override of the defaults."""
    data = load(path)
    name = name or data["experiment"]
    if name not in data["experiments"]:
        raise ValueError(f"Unknown experiment {name}; choose from {sorted(data['experiments'])}")
    entry = data["experiments"][name]
    if "organization" in entry:
        fair_point.check_choices(name, entry)
    override = {k: v for k, v in entry.items() if k != "description"}
    value = {"schema_version": 1, **merge(data["defaults"], override)}
    owned = sorted(set(value) & set(ATTACHED))
    if owned:
        raise ValueError(f"Experiment {name}: {', '.join(owned)} are top-level sections; select workloads by name")
    selected = selected_workloads(value)
    definitions = {case: copy.deepcopy(data["workload_definitions"][case])
                   for case in selected if case in data["workload_definitions"]}
    if definitions:
        value["workload_definitions"] = definitions
    return value


def selected_workloads(value):
    """The workload names a view selects: its workloads list, or the lists of a comparison view's per-core object."""
    selected = value.get("workloads", [])
    if isinstance(selected, dict):
        return [case for cases in selected.values() if isinstance(cases, list) for case in cases]
    return selected if isinstance(selected, list) else []


def restrict_attached(value):
    """value with the attached sections (ATTACHED) of exactly its own workloads: a comparison row selects some of the
    workloads its experiment attached them for."""
    selected = selected_workloads(value)
    definitions = {case: item for case, item in value.pop("workload_definitions", {}).items() if case in selected}
    if definitions:
        value["workload_definitions"] = definitions
    return value


def view(path, name=None):
    """experiment(name) of a schema-2 file, or a frozen single-experiment copy as is."""
    value = json.loads(Path(path).read_text())
    return experiment(name, path) if isinstance(value, dict) and value.get("schema_version") == 2 else value


def base_profile(physical_lanes):
    """Hardware core-parameter profile of a physical lane count (P8 or P16)."""
    return profiles.base_profile(physical_lanes)


def digest(value):
    """SHA-256 of a JSON value in canonical form (key order and spacing ignored)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def section(name, path):
    return copy.deepcopy(load(path)[name])


def official_rtl(path, name=None):
    """Official HPL/HPCG RTL settings on the selected experiment's hardware.

    Capacities, runtime and simulation limits are the experiment's own, so the
    same experiment means the same hardware in every workflow.
    """
    value = section("official_hpc", path)
    hardware = experiment(name, path)
    missing = [f"memory.{key}" for key in ("code_bytes", "data_bytes") if key not in hardware["memory"]]
    missing += [] if "runtime" in hardware else ["runtime"]
    if missing:
        raise ValueError(f"Official HPL/HPCG RTL runs need an experiment with {', '.join(missing)} "
                         f"(e.g. archived_hpc); experiment {name or load(path)['experiment']} has none")
    return {"schema_version": 1, "hardware": hardware,
            **{k: value[k] for k in ("source_cache", "libcxx_cache", "allocator", "benchmarks")},
            # The compiler and tuning of the software stack built on this hardware (workloads/software_stack).
            "software_stack": section("software_stack", path),
            "memory": {key: hardware["memory"][key] for key in ("code_bytes", "data_bytes")},
            "runtime": hardware["runtime"], "simulation": hardware["simulation"]}


def recording(path):
    """Where the runs of the configuration at path are recorded: its recording section. A frozen
    single-experiment copy has none; it is rerun in a repository, whose experiment.json (PATH) says."""
    value = json.loads(Path(path).read_text())
    return section("recording", path if isinstance(value, dict) and value.get("schema_version") == 2 else PATH)


def resolve_tool(value):
    """A configured tool value as the command to run: a value with a '/' is a path relative to the repository
    (resolved), a bare name is looked up on PATH when it runs."""
    return str((ROOT / value).resolve()) if "/" in value else value


def tool(name, path, experiment_name=None):
    """The configured tool `name` (verilator, riscv_prefix, yosys, opensta, liberty, spike, riscv_tests, clang) of the selected experiment of
    the file at path, or of a frozen single-experiment copy, resolved by resolve_tool. Code names no tool
    installation of its own (tests/assumption1/test_config_flow.py)."""
    tools = view(path, experiment_name).get("tools")
    if not isinstance(tools, dict) or name not in tools:
        raise ValueError(f"{path} configures no tools.{name}")
    return resolve_tool(tools[name])


def verilator_include(verilator):
    """The include directory of the Verilator installation whose executable is verilator (<root>/bin/verilator)."""
    return Path(verilator).parent.parent / "share/verilator/include"


def official_native(path):
    value = section("official_hpc", path)
    native = dict(value["native"])
    return {"schema_version": 1, "source_cache": value["source_cache"],
            "output_root": native.pop("output_root"), "native": native}


def add_selection(parser):
    """The --config/--experiment pair every workflow entry point accepts."""
    parser.add_argument("--config", type=Path, default=PATH,
                        help="experiment.json, or a frozen run copy (default: %(default)s)")
    parser.add_argument("--experiment",
                        help="experiment of --config to run (default: the file's active 'experiment')")


def update_tuning(cores, metadata, path):
    """Write tuning selected by a scan back into the configuration file (pipeline only)."""
    target = Path(path)
    data = load(target)
    data["software_stack"]["tuning"].update(metadata, cores=cores)
    target.write_text(json.dumps(data, indent=2) + "\n")
