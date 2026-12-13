"""Atomic JSON publication and ownership of a worker's Linux process tree."""
import ctypes
import json
import os
from pathlib import Path
import signal
import time


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def process_identity(pid):
    """Linux PID identity, including creation tick to reject PID reuse."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "ppid": int(fields[1]),
                "start_ticks": int(fields[19]), "state": fields[0]}
    except (OSError, ValueError, IndexError):
        return None


def matches(identity):
    current = process_identity(identity["pid"])
    return current is not None and current["start_ticks"] == identity["start_ticks"]


def live(identity):
    current = process_identity(identity["pid"])
    return (current is not None and current["start_ticks"] == identity["start_ticks"]
            and current["state"] != "Z")


class Descendants:
    """Track only this worker's process tree, including newly adopted orphans."""
    def __init__(self):
        self.pid = os.getpid()
        self.owned = {}
        # Child scripts and simulators may create their own sessions; process
        # groups are therefore insufficient. Adopt their orphaned descendants.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Cannot enable child subreaper")

    def scan(self):
        identities = {}
        for path in Path("/proc").iterdir():
            if path.name.isdigit():
                item = process_identity(int(path.name))
                if item is not None:
                    identities[item["pid"]] = item
        parents = {self.pid} | {pid for pid, item in self.owned.items() if matches(item)}
        while True:
            added = {pid for pid, item in identities.items()
                     if pid != self.pid and item["ppid"] in parents and pid not in parents}
            if not added:
                break
            for pid in added:
                self.owned[pid] = identities[pid]
            parents |= added
        return [item for item in self.owned.values() if live(item)]

    def send(self, signum):
        for item in reversed(self.scan()):
            pid = item["pid"]
            if pid > 1 and pid != self.pid and live(item):
                try:
                    os.kill(pid, signum)
                except ProcessLookupError:
                    pass

    def cleanup(self, grace=2.0):
        deadline = time.monotonic() + grace
        while self.scan() and time.monotonic() < deadline:
            self.send(signal.SIGTERM)
            time.sleep(0.05)
        deadline = time.monotonic() + 2.0
        while self.scan() and time.monotonic() < deadline:
            self.send(signal.SIGKILL)
            time.sleep(0.05)
        return self.scan()
