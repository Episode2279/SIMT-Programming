"""Build identity of a native simulation model: one value computed from every input of its build.

A workflow builds a model with one command (Verilator --build). The identity is that command with each
input file replaced by its digest (a C/C++ source with the digests of its quoted local includes), the
identity of the build tools (version and executable digest) and of the C++ build environment, plus any
further inputs the caller names (the staged source manifest). model.json stores it as build_identity, and
a requested reuse compares the stored identity in full and the binary's digest (require_reusable). What a
model records and what a reuse compares are therefore the same value; an input added to the command is
covered without touching the reuse check (tests/assumption1/test_model_identity.py).

Only the output directory (--Mdir) and the parallel job count (-j) are not inputs: a run directory's
own files are named relative to it, so the same staged inputs give the same identity in every run.

The tools of a build that runs as several commands (the RISC-V image of a case: compiler driver, binutils,
the image converter) are identified the same way: recording_tools() collects the executable of every
subprocess the block starts, from the interpreter's "subprocess.Popen" audit event that every subprocess
function raises, and tools() gives their identities. A command a builder adds is recorded without a list to
extend (tests/assumption1/test_result_records.py).
"""
import contextlib
import contextvars
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tools.lib.harness_inputs import local_includes

SCHEMA = 1
# Arguments whose value is where the build writes, or how many jobs it uses; neither changes the model.
OUTPUT_OPTIONS = {"--Mdir"}
JOB_OPTIONS = {"-j"}
# The environment that the generated makefiles and the C++ compiler read.
BUILD_ENVIRONMENT = ("CXX", "CC", "CXXFLAGS", "CPPFLAGS", "CFLAGS", "LDFLAGS", "VERILATOR_ROOT", "SYSTEMC_INCLUDE",
                     "SYSTEMC_LIBDIR", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "MAKEFLAGS",
                     "OBJCACHE")
C_SOURCES = {".c", ".cc", ".cpp", ".h", ".hh", ".hpp"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tool(executable):
    """Identity of one build tool: its --version output and the digest of the resolved executable."""
    resolved = shutil.which(str(executable))
    if resolved is None:
        raise ValueError(f"Missing build tool: {executable}")
    version = subprocess.run([resolved, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    return {"name": Path(executable).name, "version": version, "sha256": digest(resolved)}


_RECORDING = contextvars.ContextVar("model_identity_recording", default=None)


def _audit(event, args):
    """Audit hook: the executable (argv[0]) of every subprocess started while a recording is open."""
    if event != "subprocess.Popen":
        return
    executables = _RECORDING.get()
    if executables is not None:
        executable, argv = args[0], args[1]
        if executable is None:
            executable = argv if isinstance(argv, (str, bytes, os.PathLike)) else argv[0]
        executables.add(os.fsdecode(executable))


sys.addaudithook(_audit)


@contextlib.contextmanager
def recording_tools():
    """Collect the executables of every subprocess started in the block (a set of argv[0] values)."""
    executables = set()
    token = _RECORDING.set(executables)
    try:
        yield executables
    finally:
        _RECORDING.reset(token)


def tools(executables):
    """The identities (tool) of a set of executables, sorted by name and digest, one per distinct identity."""
    unique = {json.dumps(tool(executable), sort_keys=True) for executable in executables}
    return sorted((json.loads(item) for item in unique), key=lambda item: (item["name"], item["sha256"]))


def _name(path, run_dir, root):
    path = Path(path).resolve()
    for base, label in ((run_dir, "run"), (root, "repository")):
        if path.is_relative_to(base):
            return f"{label}:{path.relative_to(base)}"
    return f"absolute:{path}"


def _includes(path, run_dir, root):
    """Digests of the quoted local includes of a C/C++ source, transitively (harness_inputs.local_includes)."""
    return dict(sorted((_name(dependency, run_dir, root), digest(dependency)) for dependency in local_includes(path)))


def _argument(value, run_dir, root):
    text = str(value)
    if not isinstance(value, Path) and not os.path.isabs(text):
        return text
    path = Path(text)
    if path.is_dir():
        raise ValueError(f"A build input must be a file, not a directory: {path}")
    if not path.is_file():
        raise ValueError(f"Missing build input: {path}")
    item = {"file": _name(path, run_dir, root), "sha256": digest(path)}
    if path.suffix in C_SOURCES:
        item["includes"] = _includes(path, run_dir, root)
    return item


def build_identity(command, run_dir, root, *, inputs=None):
    """The identity of the model that command builds into run_dir (root: the repository).

    inputs: further named build inputs that the command does not list (for example the staged source
    manifest, which also covers files the RTL includes)."""
    run_dir, root = Path(run_dir).resolve(), Path(root).resolve()
    command = [str(x) if not isinstance(x, Path) else x for x in command]
    arguments, index = [], 1
    while index < len(command):
        option = command[index]
        if option in OUTPUT_OPTIONS | JOB_OPTIONS:
            arguments.append(option)
            if option in OUTPUT_OPTIONS:
                arguments.append(_name(command[index + 1], run_dir, root))
            index += 2
            continue
        arguments.append(_argument(option, run_dir, root))
        index += 1
    cxx = os.environ.get("CXX") or "g++"
    return {"schema": SCHEMA,
            "tools": {"build": tool(command[0]), "c++": tool(cxx)},
            "environment": {name: os.environ[name] for name in BUILD_ENVIRONMENT if name in os.environ},
            "command": arguments,
            "inputs": json.loads(json.dumps(inputs or {}, sort_keys=True))}


def differences(stored, current):
    """Which parts of two identities differ (for the error message)."""
    if not isinstance(stored, dict):
        return ["the whole identity"]
    keys = sorted(set(stored) | set(current))
    out = [key for key in keys if key not in ("command", "inputs") and stored.get(key) != current.get(key)]
    for key in ("command", "inputs"):
        old, new = stored.get(key), current.get(key)
        if old == new:
            continue
        if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
            out += [f"{key}[{i}] {json.dumps(a)[:120]} -> {json.dumps(b)[:120]}"
                    for i, (a, b) in enumerate(zip(old, new)) if a != b]
        elif isinstance(old, dict) and isinstance(new, dict):
            out += [f"{key}.{name}" for name in sorted(set(old) | set(new)) if old.get(name) != new.get(name)]
        else:
            out.append(key)
    return out


def require_reusable(model_dir, identity, binary):
    """The binary of a recorded model when its stored build identity equals identity and the binary is
    unchanged; otherwise ValueError. A model.json without a build identity is never reusable."""
    model_dir = Path(model_dir)
    record = json.loads((model_dir / "model.json").read_text())
    stored = record.get("build_identity")
    if stored is None:
        raise ValueError(f"{model_dir}/model.json records no build identity: rebuild the model (no reuse)")
    if stored != identity:
        raise ValueError(f"Requested model reuse of {model_dir}: the build inputs differ: "
                         + "; ".join(differences(stored, identity)))
    binary = model_dir / binary
    if not binary.is_file():
        raise ValueError(f"Requested model reuse of {model_dir}: its binary was not kept "
                         "(simulation.keep_model was false when it was built)")
    if digest(binary) != record.get("binary_sha256"):
        raise ValueError(f"Requested model reuse of {model_dir}: the binary differs from the recorded one")
    return binary
