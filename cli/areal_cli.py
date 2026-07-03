# SPDX-License-Identifier: Apache-2.0
"""cli.areal_cli — `areal agent {run, ps, status, stop, logs}` implementation.

Mirrors the surface of real AReaL's CLI (the ``areal`` command). In the
real repo, ``areal agent run --service default --num-pairs 4`` spawns
1 router + 1 gateway + N (data_proxy, worker) pairs. We do the same.

Subcommands
-----------
- ``run``     — register components, spawn them, wait for /health, save state
- ``ps``      — show component process table
- ``status``  — same as ps but with --watch for polling
- ``stop``    — SIGTERM all components, then SIGKILL stragglers
- ``logs``    — print last N lines of a component's log; ``-f`` to follow
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

# Make `python -m cli.areal_cli` and `python cli/areal_cli.py` both work.
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from cli.process_manager import ProcessManager, Component, ServiceState  # noqa: E402

logger = logging.getLogger("cli.areal_cli")


# ── Helpers to build component specs ─────────────────────────────────

def _component(name: str, port: int, module_path: str, factory_callable: str | None = None) -> Component:
    """Build a Component that runs ``python -m <module_path> [--factory <callable>]``."""
    cmd = [sys.executable, "-m", module_path, "--port", str(port)]
    if factory_callable:
        cmd.extend(["--factory", factory_callable])
    return Component(
        name=name,
        cmd=cmd,
        url=f"http://localhost:{port}",
        env={"AREAL_PAIR_NAME": name},
    )


# ── Subcommands ──────────────────────────────────────────────────────

def cmd_run(args: argparse.Namespace) -> int:
    """Spawn a full agent service: 1 router + 1 gateway + N (data_proxy, worker) pairs."""
    service = args.service
    num_pairs = args.num_pairs
    router_port = args.router_port
    gateway_port = args.gateway_port
    data_proxy_base = args.data_proxy_port
    worker_base = args.worker_port

    pm = ProcessManager(service=service)

    # If state already has components and they are running, refuse to overwrite
    if pm.state.components and any(c.pid for c in pm.state.components):
        print(f"Service {service!r} is already running. Use `areal agent stop --service {service}` first.")
        return 1

    # Reset
    pm.state = ServiceState(service=service)
    pm._save()

    # Router first
    pm.add_component(_component("router", router_port, "cli.run_router"))

    # Gateway
    pm.add_component(_component(
        "gateway", gateway_port, "cli.run_gateway",
        factory_callable=f"router_url=http://localhost:{router_port}",
    ))

    # Pairs. We stride ports by 2 per pair so data_proxy-N and worker-N+1
    # don't collide (the default base values may be adjacent).
    for i in range(num_pairs):
        dp_port = data_proxy_base + i * 2
        wk_port = worker_base + i * 2
        pm.add_component(Component(
            name=f"data_proxy-{i}",
            cmd=[sys.executable, "-m", "cli.run_data_proxy", "--port", str(dp_port),
                 "--factory", f"router_heartbeat_url=http://localhost:{router_port}"],
            url=f"http://localhost:{dp_port}",
            env={
                "AREAL_PAIR_NAME": f"pair-{i}",
                "AREAL_PORT": str(dp_port),
                "AREAL_ROUTER_URL": f"http://localhost:{router_port}",
                "AREAL_WORKER_URL": f"http://localhost:{wk_port}",
            },
        ))
        pm.add_component(Component(
            name=f"worker-{i}",
            cmd=[sys.executable, "-m", "cli.run_worker", "--port", str(wk_port),
                 "--factory", f"data_proxy_url=http://localhost:{dp_port}"],
            url=f"http://localhost:{wk_port}",
            env={
                "AREAL_PAIR_NAME": f"pair-{i}",
                "AREAL_DATA_PROXY_URL": f"http://localhost:{dp_port}",
            },
        ))

    print(f"Spawning {len(pm.state.components)} components for service {service!r}...")
    pm.spawn_all()
    print("Waiting for components to be ready...")
    ready = pm.wait_ready(timeout_s=args.ready_timeout)
    all_ok = all(ready.values())
    for name, ok in ready.items():
        marker = "✓" if ok else "✗"
        print(f"  {marker} {name}")
    if not all_ok:
        print("Some components failed to start. Check `areal agent logs --service {service} -c <name>`.")
    else:
        print(f"\nService {service!r} ready. Gateway: http://localhost:{gateway_port}")
        print(f"OpenAI bridge: POST http://localhost:{gateway_port}/v1/chat/completions")
        print(f"State: ~/.areal/{service}/state.json")
    return 0 if all_ok else 1


def cmd_ps(args: argparse.Namespace) -> int:
    pm = ProcessManager(service=args.service)
    if not pm.state.components:
        print(f"No service {args.service!r} found.")
        return 1
    print(f"{'NAME':<20} {'PID':<8} {'ALIVE':<6} {'URL':<32} {'UPTIME':<10}")
    print("-" * 80)
    for s in pm.status():
        uptime = f"{s['uptime_s']:.1f}s" if s['alive'] else "—"
        print(f"{s['name']:<20} {str(s['pid'] or '-'):<8} {str(s['alive']):<6} {s['url'] or '-':<32} {uptime:<10}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    if args.watch:
        try:
            while True:
                # Clear screen (ANSI)
                print("\033[2J\033[H", end="")
                cmd_ps(args)
                time.sleep(args.watch_interval)
        except KeyboardInterrupt:
            return 0
    return cmd_ps(args)


def cmd_stop(args: argparse.Namespace) -> int:
    pm = ProcessManager(service=args.service)
    if not pm.state.components:
        print(f"No service {args.service!r} found.")
        return 1
    # Capture original PIDs before stop() clears them, so we can verify
    # no stragglers after.
    orig_pids = {c.name: c.pid for c in pm.state.components if c.pid is not None}
    print(f"Stopping {len(pm.state.components)} components of service {args.service!r} (grace={args.grace_period}s)...")
    results = pm.stop(grace_s=args.grace_period)
    # Report which components needed SIGKILL vs which exited gracefully
    grace_clean = [n for n, ok in results.items() if ok]
    sigkilled = [n for n, ok in results.items() if not ok]
    if grace_clean:
        print(f"  ✓ {len(grace_clean)} exited gracefully: {', '.join(grace_clean)}")
    if sigkilled:
        print(f"  ⚠ {len(sigkilled)} needed SIGKILL: {', '.join(sigkilled)}")
    # Verify no stragglers (defensive) — check the original PIDs we captured
    import time as _t
    _t.sleep(0.5)
    stragglers = [
        name for name, pid in orig_pids.items()
        if pid is not None and pm._pid_alive(pid)
    ]
    if stragglers:
        print(f"  ✗ STILL ALIVE after stop: {stragglers}")
        print("    Run: pkill -9 -f 'cli\\.run_' to clean up.")
        return 1
    print("Done.")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    pm = ProcessManager(service=args.service)
    if args.follow:
        try:
            for chunk in pm.logs(args.component, follow=True, lines=args.lines):
                sys.stdout.write(chunk)
                sys.stdout.flush()
        except KeyboardInterrupt:
            return 0
    else:
        for chunk in pm.logs(args.component, follow=False, lines=args.lines):
            sys.stdout.write(chunk)
            sys.stdout.flush()
    return 0


# ── Argparse ────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="areal agent",
        description="AReaL 2.0 agent-service manager (hybrid prototype)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Spawn the agent service")
    p_run.add_argument("--service", default="default", help="Service name (state dir: ~/.areal/<service>/)")
    p_run.add_argument("--num-pairs", type=int, default=1, help="Number of (data_proxy, worker) pairs")
    p_run.add_argument("--router-port", type=int, default=8090)
    p_run.add_argument("--gateway-port", type=int, default=8080)
    p_run.add_argument("--data-proxy-port", type=int, default=8082)
    p_run.add_argument("--worker-port", type=int, default=8083)
    p_run.add_argument("--ready-timeout", type=float, default=20.0, help="Seconds to wait for /health")
    p_run.set_defaults(func=cmd_run)

    p_ps = sub.add_parser("ps", help="List components of a service")
    p_ps.add_argument("--service", default="default")
    p_ps.set_defaults(func=cmd_ps)

    p_status = sub.add_parser("status", help="Alias for ps, supports --watch")
    p_status.add_argument("--service", default="default")
    p_status.add_argument("--watch", action="store_true", help="Poll forever")
    p_status.add_argument("--watch-interval", type=float, default=1.0)
    p_status.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Stop the agent service")
    p_stop.add_argument("--service", default="default")
    p_stop.add_argument("--grace-period", type=float, default=5.0)
    p_stop.set_defaults(func=cmd_stop)

    p_logs = sub.add_parser("logs", help="Show component logs")
    p_logs.add_argument("--service", default="default")
    p_logs.add_argument("-c", "--component", required=True, help="Component name (router, gateway, data_proxy-0, worker-0, ...)")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow log output")
    p_logs.add_argument("--lines", type=int, default=100)
    p_logs.set_defaults(func=cmd_logs)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
