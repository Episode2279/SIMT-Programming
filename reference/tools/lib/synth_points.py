#!/usr/bin/env python3
"""Synthesis points: the synthesis rows of the experiments of experiment.json.

A synthesis point is one row of an experiment's synthesis plan (tools/workflows/run_experiment.py plan(view,
synthesis=True): one row per distinct design of a core), named <experiment>/<row> by the experiment and the row's
name (run_experiment.row_name: core, P, N and the named deviations). Its configuration and profile are those of the
experiment's simulated rows (a comparison experiment's rows are resolved by tools/lib/fair_point.py; the data
capacity and every other choice are the experiment's), without the measurement instrumentation. This module keeps no
hardware point of its own: a configuration that no experiment has becomes an experiment (or a row of one) before it
is synthesized.

points() lists the distinct synthesis runs of several experiments once each: the first experiment (in the file's
order) with a design names its point, and the point lists the other experiment rows with the same synthesis
profile and settings (same_design).

Usage:
  python3 tools/lib/synth_points.py list [--experiment NAME ...]     (default: every comparison experiment)
  python3 tools/lib/synth_points.py experiment EXPERIMENT/ROW > row.json
  python3 tools/lib/synth_points.py profile EXPERIMENT/ROW > profile.json
  python3 tools/workflows/run_experiment.py --config row.json synth
(run_experiment.py synth --experiment EXPERIMENT synthesizes every synthesis row of one experiment.)
"""
from __future__ import annotations

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from tools.lib import experiment_config


@dataclass(frozen=True)
class Point:
    experiment: str
    row: str                            # run_experiment.row_name of the synthesis row
    core: str
    physical_lanes: int
    tasks: int
    same_design: tuple[str, ...] = ()   # labels of the other experiment rows with this synthesis run

    @property
    def label(self) -> str:
        return f"{self.experiment}/{self.row}"

    @property
    def design(self) -> str:
        """Design name of tools/synthesis/run_yosys_synth.py."""
        return self.core


def comparison_experiments(config_path) -> list[str]:
    """The comparison experiments of the file at config_path, in the file's order."""
    return [name for name, entry in experiment_config.load(config_path)["experiments"].items()
            if "organization" in entry]


_PLANS: dict[tuple, list] = {}


def synthesis_rows(name, config_path) -> list[dict]:
    """The synthesis plan rows of one experiment (run_experiment.plan with synthesis=True), each a copy of its own.
    A plan is resolved once per state of the file (path, size and modification time)."""
    from tools.workflows import run_experiment
    path = Path(config_path).resolve()
    state = path.stat()
    key = (name, str(path), state.st_size, state.st_mtime_ns)
    if key not in _PLANS:
        _PLANS[key] = run_experiment.plan(run_experiment.validate(experiment_config.experiment(name, path)), True)
    return copy.deepcopy(_PLANS[key])


def _point(name, row, same=()) -> Point:
    from tools.workflows import run_experiment
    return Point(name, run_experiment.row_name(row), row["core"], row["physical_lanes"], row["tasks"], tuple(same))


def _signature(row) -> str:
    """What one synthesis run takes: the row's synthesis profile, synthesis settings and macro options (the latter
    follow rf.storage: run_experiment.synth_macro_options)."""
    from tools.workflows import run_experiment
    return json.dumps([row["profile"], row["config"]["synthesis"], run_experiment.synth_macro_options(row["config"])],
                      sort_keys=True)


def points(config_path, experiments=None) -> list[Point]:
    """The distinct synthesis runs of the named experiments (default: every comparison experiment), each once."""
    owners: dict[str, list] = {}
    for name in experiments or comparison_experiments(config_path):
        for row in synthesis_rows(name, config_path):
            owners.setdefault(_signature(row), []).append((name, row))
    return [_point(*rows[0], [_point(*other).label for other in rows[1:]]) for rows in owners.values()]


def _row(point: Point, config_path) -> dict:
    from tools.workflows import run_experiment
    rows = [row for row in synthesis_rows(point.experiment, config_path) if run_experiment.row_name(row) == point.row]
    if len(rows) != 1:
        raise ValueError(f"Experiment {point.experiment} has no synthesis row {point.row}")
    return rows[0]


def parse(label: str, config_path) -> Point:
    """The point of a label <experiment>/<row> of the file at config_path (ValueError for an unknown one)."""
    name, separator, row_name = label.strip().partition("/")
    if not separator or not name or not row_name:
        raise ValueError(f"Synthesis point {label!r}: <experiment>/<row>, for example comparison/gpu-p8-n32")
    probe = Point(name, row_name, "", 0, 0)
    return _point(name, _row(probe, config_path))


def experiment(point: Point, config_path) -> dict:
    """The validated configuration of a point: its experiment row's (run_experiment.py --config accepts its JSON)."""
    return _row(point, config_path)["config"]


def profile(point: Point, config_path) -> dict:
    """Resolved synthesis profile of a point (measurement instrumentation off)."""
    return _row(point, config_path)["profile"]


def design_record(point: Point, resolved: dict) -> dict:
    """Top, filelist and parameters of the point's design in a resolved profile."""
    from tools.workflows import run_experiment
    return resolved["mimd"] if point.core == "mimd" else resolved["designs"][run_experiment.KEY[point.core]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesis points (see the module docstring).")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="the distinct synthesis runs of the experiments")
    listing.add_argument("--experiment", action="append",
                         help="an experiment whose synthesis rows to list (repeatable; default: every comparison "
                              "experiment)")
    listing.add_argument("--config", type=Path, default=experiment_config.PATH,
                         help="experiment.json (default: %(default)s)")
    for name, text in (("experiment", "the point's configuration as JSON (run_experiment.py --config)"),
                       ("profile", "the point's resolved synthesis profile as JSON (run_yosys_synth.py --profile)")):
        item = sub.add_parser(name, help=text)
        item.add_argument("label", help="<experiment>/<row>")
        item.add_argument("--config", type=Path, default=experiment_config.PATH,
                          help="experiment.json (default: %(default)s)")
    args = parser.parse_args()
    try:
        if args.command == "list":
            for point in points(args.config, args.experiment):
                print(point.label + (f"  (also {', '.join(point.same_design)})" if point.same_design else ""))
            return 0
        point = parse(args.label, args.config)
        value = experiment(point, args.config) if args.command == "experiment" else profile(point, args.config)
        print(json.dumps(value, indent=2))
        return 0
    except ValueError as error:
        print(f"[synth-points] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
