# SPDX-License-Identifier: Apache-2.0
"""cli.process_manager — spawn, track, and reap agent-service processes.

Real AReaL uses ``areal/infra/utils/proc.py`` for this. We implement the
core subset: subprocess.Popen, JSON state file per service, log file per
component, SIGTERM→SIGKILL grace period.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

logger = logging.getLogger("cli.process_manager")


# ── State file location ─────────────────────────────────────────────

def _state_dir(service: str) -> Path:
    """``~/.areal/<service>/`` — matches real AReaL's directory layout."""
    p = Path.home() / ".areal" / service
    p.mkdir(parents=True, exist_ok=True)
    return p


def _state_file(service: str) -> Path:
    return _state_dir(service) / "state.json"


def _log_file(service: str, component: str) -> Path:
    return _state_dir(service) / f"{component}.log"


# ── Component record ────────────────────────────────────────────────

@dataclass
class Component:
    name: str               # "gateway" | "router" | "data_proxy-0" | "worker-0" | "guard"
    cmd: list[str]          # command line to spawn
    url: str | None         # HTTP URL once it's ready (filled in after spawn)
    pid: int | None = None
    log_path: str | None = None
    spawned_at: float = 0.0
    env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {**asdict(self), "spawned_at": self.spawned_at}


@dataclass
class ServiceState:
    """Top-level state for a service (e.g. agent / inf / training)."""
    service: str
    components: list[Component] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "service": self.service,
            "started_at": self.started_at,
            "components": [c.to_dict() for c in self.components],
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ServiceState":
        comps = [Component(**c) for c in d.get("components", [])]
        return cls(
            service=d["service"],
            components=comps,
            started_at=d.get("started_at", 0.0),
            extra=d.get("extra", {}),
        )


# ── Process manager ──────────────────────────────────────────────────

class ProcessManager:
    """Manages a set of components for one service.

    - Spawns each component as a subprocess.Popen, with its own log file
    - Tracks state in ``~/.areal/<service>/state.json``
    - ``wait_ready()`` polls each component's /health until OK or timeout
    - ``stop()`` sends SIGTERM, then SIGKILL after grace_period_s
    """

    GRACE_PERIOD_S: float = 5.0
    READY_TIMEOUT_S: float = 30.0
    READY_POLL_S: float = 0.25

    def __init__(self, service: str):
        self.service = service
        self.state_path = _state_file(service)
        self.state = self._load_or_init()
        self._processes: dict[str, subprocess.Popen] = {}

    def _load_or_init(self) -> ServiceState:
        if self.state_path.exists():
            try:
                return ServiceState.from_dict(json.loads(self.state_path.read_text()))
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Corrupt state file %s: %s — starting fresh", self.state_path, e)
        return ServiceState(service=self.service)

    def _save(self) -> None:
        self.state_path.write_text(json.dumps(self.state.to_dict(), indent=2))

    def add_component(self, comp: Component) -> None:
        self.state.components.append(comp)
        self._save()

    def spawn_all(self) -> None:
        """Spawn all components. Streams each one's stdout/stderr to its own log."""
        for comp in self.state.components:
            if comp.pid is not None:
                logger.info("Component %s already running (pid=%d)", comp.name, comp.pid)
                continue
            log_path = _log_file(self.service, comp.name)
            comp.log_path = str(log_path)
            comp.spawned_at = time.time()
            env = os.environ.copy()
            env.update(comp.env)

            with open(log_path, "ab") as logf:
                proc = subprocess.Popen(
                    comp.cmd,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=env.get("AREAL_CWD", os.getcwd()),
                    # New process group so SIGTERM to the group reaches all children.
                    preexec_fn=os.setsid if os.name == "posix" else None,
                )
            comp.pid = proc.pid
            self._processes[comp.name] = proc
            logger.info("Spawned %s: pid=%d log=%s", comp.name, proc.pid, log_path)
        self._save()

    def wait_ready(self, timeout_s: float | None = None) -> dict[str, bool]:
        """Poll /health on each component with a URL. Returns a name→ok map."""
        import urllib.request
        import urllib.error

        timeout_s = timeout_s or self.READY_TIMEOUT_S
        deadline = time.time() + timeout_s
        results: dict[str, bool] = {}
        pending = [c for c in self.state.components if c.url]

        while pending and time.time() < deadline:
            still_pending = []
            for c in pending:
                if c.name in results and results[c.name]:
                    continue
                try:
                    req = urllib.request.Request(c.url + "/health", method="GET")
                    with urllib.request.urlopen(req, timeout=1.0) as r:
                        if r.status == 200:
                            results[c.name] = True
                        else:
                            still_pending.append(c)
                except (urllib.error.URLError, ConnectionError, OSError):
                    still_pending.append(c)
            pending = still_pending
            if pending:
                time.sleep(self.READY_POLL_S)

        for c in self.state.components:
            if c.url and c.name not in results:
                results[c.name] = False
        return results

    def status(self) -> list[dict[str, Any]]:
        """Return a per-component status snapshot."""
        out = []
        for c in self.state.components:
            proc = self._processes.get(c.name)
            alive = (proc is not None) and (proc.poll() is None)
            out.append({
                "name": c.name,
                "pid": c.pid,
                "alive": alive,
                "url": c.url,
                "log": c.log_path,
                "uptime_s": time.time() - c.spawned_at if c.spawned_at else 0.0,
            })
        return out

    def stop(self, grace_s: float | None = None) -> dict[str, bool]:
        """Send SIGTERM to all components, then SIGKILL stragglers.

        Works correctly even when called from a different process than the
        one that spawned the components — we look up the actual PIDs from
        ``state.json`` (which persists across processes) and use OS-level
        ``kill`` rather than relying on the in-process ``Popen`` handles.

        Returns a name→exited_cleanly map so callers can report which
        components needed SIGKILL.
        """
        grace_s = grace_s if grace_s is not None else self.GRACE_PERIOD_S
        deadline = time.time() + grace_s
        results: dict[str, bool] = {}

        # Build a list of (name, pid) from BOTH the live Popen handles
        # (if this process spawned them) and the persisted state.json
        # (so a stop from a different process still works).
        targets: list[tuple[str, int]] = []
        for c in self.state.components:
            if c.pid is None:
                continue
            # If we have a live Popen for it, prefer that (more accurate
            # for grace-period accounting). Otherwise use the persisted pid.
            proc = self._processes.get(c.name)
            if proc is not None and proc.pid is not None and proc.poll() is None:
                targets.append((c.name, proc.pid))
            elif self._pid_alive(c.pid):
                # Persisted pid is still alive but we don't have a Popen
                # handle for it (e.g. stop from a different process).
                targets.append((c.name, c.pid))

        if not targets:
            return results

        # Phase 1: send SIGTERM to each component's process group
        for name, pid in targets:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                else:
                    os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                results[name] = True
            except PermissionError:
                logger.warning("No permission to SIGTERM %s (pid=%d)", name, pid)

        # Phase 2: poll each target for actual exit
        for name, pid in targets:
            if name in results:
                continue
            exited = self._wait_for_exit(pid, deadline - time.time())
            results[name] = exited

        # Phase 3: SIGKILL anything still alive
        for name, pid in targets:
            if results.get(name):
                continue
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                else:
                    os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                results[name] = True
            else:
                # Give SIGKILL a moment to take effect
                self._wait_for_exit(pid, 2.0)
                results[name] = not self._pid_alive(pid)

        # Phase 4: also drain the in-process Popen handles (avoid zombies)
        for name, proc in list(self._processes.items()):
            try:
                proc.wait(timeout=0.5)
            except (subprocess.TimeoutExpired, OSError):
                pass

        # Mark all as stopped in state.json regardless
        for c in self.state.components:
            c.pid = None
        self._save()
        return results

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        """Check if a pid is still running (no signals sent)."""
        if pid is None or pid <= 0:
            return False
        try:
            os.kill(pid, 0)  # signal 0 = check existence, don't actually send
            return True
        except ProcessLookupError:
            return False  # no such process
        except PermissionError:
            return True   # process exists but we can't signal it
        except OSError:
            return False

    @staticmethod
    def _wait_for_exit(pid: int, timeout_s: float) -> bool:
        """Poll a pid until it exits or the timeout elapses. Returns True if exited."""
        if timeout_s <= 0:
            return not ProcessManager._pid_alive(pid)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if not ProcessManager._pid_alive(pid):
                return True
            time.sleep(0.1)
        return not ProcessManager._pid_alive(pid)

    def logs(self, component: str, follow: bool = False, lines: int = 100):
        """Read the last N lines of a component's log. With follow=True, tail.

        Yields strings regardless of mode so the caller can iterate either way.
        """
        c = next((c for c in self.state.components if c.name == component), None)
        if c is None or not c.log_path or not Path(c.log_path).exists():
            yield ""
            return
        if follow:
            # Tail-f
            p = Path(c.log_path)
            with p.open("r") as f:
                # Read existing tail
                existing = f.read()
                tail_lines = existing.splitlines()[-lines:]
                yield "\n".join(tail_lines)
                # Then poll for new
                while True:
                    chunk = f.read()
                    if chunk:
                        yield chunk
                    else:
                        time.sleep(0.2)
        else:
            text = Path(c.log_path).read_text(errors="replace")
            tail = "\n".join(text.splitlines()[-lines:])
            yield tail
