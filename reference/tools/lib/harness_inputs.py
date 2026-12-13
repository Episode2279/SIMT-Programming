"""Freeze a simulation harness and its repository-local quoted includes."""
import hashlib
from pathlib import Path
import re

QUOTED_INCLUDE = re.compile(rb'^\s*#\s*include\s*"([^"\r\n]+)"', re.M)


def local_includes(source):
    """The quoted includes of a C/C++ source that exist next to the including file, transitively, as resolved
    paths (the source itself excluded). Generated model and toolchain headers do not exist there: the native
    build supplies them, and they belong to the build tools' identity."""
    source = Path(source).resolve()
    pending, found = [source], []
    while pending:
        current = pending.pop()
        for name in QUOTED_INCLUDE.findall(current.read_bytes()):
            dependency = (current.parent / name.decode()).resolve()
            if dependency.is_file() and dependency != source and dependency not in found:
                found.append(dependency)
                pending.append(dependency)
    return found


def freeze_harness(harness, destination, root):
    """Return the frozen entry point and hashes of its local include dependencies.

    Every frozen file must lie inside root; relative paths are preserved so that nested includes resolve
    in the frozen copy as in the repository.
    """
    root, harness, destination = Path(root).resolve(), Path(harness).resolve(), Path(destination)
    hashes = {}
    for path in [harness, *local_includes(harness)]:
        relative = path.relative_to(root)
        data = path.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if path != harness:
            hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    return destination / harness.relative_to(root), dict(sorted(hashes.items()))
