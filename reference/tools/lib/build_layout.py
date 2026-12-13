"""Dated result directories and success-only navigation links; no pruning."""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4
from zoneinfo import ZoneInfo


def new_run_directory(root, action, when=None):
    if action not in ('sim', 'synth'):
        raise ValueError('Expected sim or synth')
    when = when or datetime.now(timezone.utc)
    if when.tzinfo is None:
        raise ValueError('Timestamp must include a timezone')
    day = when.astimezone(ZoneInfo('Asia/Tokyo')).date().isoformat()
    base = root / ('build/sim' if action == 'sim' else 'build/synth/open') / day
    base.mkdir(parents=True, exist_ok=True)
    stamp = when.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return Path(tempfile.mkdtemp(prefix=f'experiment-{action}-{stamp}-', dir=base))


def update_link(link, target):
    """Replace only a navigation symlink; never overwrite a real file/directory."""
    if not target.exists():
        raise ValueError(f'Missing navigation target: {target}')
    link.parent.mkdir(parents=True, exist_ok=True)
    if (link.exists() or link.is_symlink()) and not link.is_symlink():
        raise ValueError(f'Navigation path is not a symlink: {link}')
    temporary = link.with_name('.' + link.name + '-' + uuid4().hex)
    try:
        temporary.symlink_to(os.path.relpath(target, link.parent), target_is_directory=target.is_dir())
        temporary.replace(link)
    finally:
        if temporary.is_symlink():
            temporary.unlink()


def publish_success(root, run, action):
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest.get('status') != 'PASS' or manifest.get('action') != action:
        raise ValueError('Only completed successful runs may update latest links')
    if action == 'sim':
        if not (run / 'cycles.csv').is_file():
            raise ValueError('Simulation summary missing')
        update_link(root / 'build/latest/sim', run)
    elif action == 'synth':
        # RVV may have one N point while other cores have multiple hardware N points.
        # Link the whole batch, rather than silently selecting one N point.
        for core in {row['core'] for row in manifest['results']}:
            if core not in {'rvv', 'gpu', 'carillon', 'mimd'}:
                raise ValueError('Unknown architecture in manifest')
            update_link(root / 'build/latest/synth' / core, run)
    else:
        raise ValueError('Expected sim or synth')
