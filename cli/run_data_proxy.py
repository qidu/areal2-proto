# SPDX-License-Identifier: Apache-2.0
"""cli.run_data_proxy — entry point: ``python -m cli.run_data_proxy --port 8082``.

The data_proxy service runs in its own process. The --factory argument
can pass ``router_heartbeat_url=http://...`` so the data_proxy heartbeats
its active-session count to the router (for load-aware routing).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import uvicorn  # noqa: E402
from agent_service.data_proxy_service import app, init_service  # noqa: E402


def _parse_factory(spec: str | None) -> dict:
    """Parse a ``key=value`` factory spec into a kwargs dict."""
    if not spec:
        return {}
    out = {}
    for pair in spec.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--factory", default="",
                   help="key=value pairs, e.g. router_heartbeat_url=http://localhost:8090")
    args = p.parse_args()
    factory_kwargs = _parse_factory(args.factory)
    init_service(**factory_kwargs)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
