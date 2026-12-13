"""Static Python dependency closure for relocatable research-tool snapshots.

No module is imported or executed. Callers must explicitly seed programs launched
as subprocesses or loaded through dynamically constructed module names.
"""
from __future__ import annotations

import ast
from pathlib import Path


def tool_source_paths(root, seeds):
    """Return seeds plus their local tool imports and package initializers.

Both absolute and repository-relative seeds are accepted. Non-Python inputs are
retained unchanged, so callers can expand an existing RTL/profile source set.
"""
    root = Path(root)
    paths = {Path(path) if Path(path).is_absolute() else root / path for path in seeds}
    pending = list(paths)
    visited = set()

    def include(path):
        if path not in paths:
            paths.add(path)
            pending.append(path)

    def module_source(name):
        if name != "tools" and not name.startswith("tools."):
            return None
        base = root.joinpath(*name.split("."))
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate
        return None

    while pending:
        source = pending.pop()
        if source in visited or source.suffix != ".py":
            continue
        visited.add(source)
        relative = source.relative_to(root)
        if relative.parts[0] == "tools":
            parent = source.parent
            while parent != root:
                initializer = parent / "__init__.py"
                if initializer.is_file():
                    include(initializer)
                parent = parent.parent
        tree = ast.parse(source.read_text(), filename=str(source))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    package = list(relative.parent.parts)
                    package = package[:len(package) - node.level + 1]
                    module = ".".join([*package, *filter(None, (node.module or "").split("."))])
                else:
                    module = node.module or ""
                names = [module, *(module + "." + alias.name for alias in node.names
                                   if alias.name != "*")]
            for name in names:
                dependency = module_source(name)
                if dependency is not None:
                    include(dependency)
    return paths
