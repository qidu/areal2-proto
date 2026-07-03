# SPDX-License-Identifier: Apache-2.0
"""cli.run_gateway — entry point: ``python -m cli.run_gateway --port 8080``.

The gateway runs in 4-tier mode when ``--factory router_url=http://...``
is provided; in monolith mode (no factory) it uses an in-process DataProxy.

In this hybrid prototype, the gateway is a thin shell: the 4-tier mode
just adds HTTP calls into the router. The driver registration (for the
OpenAI bridge) is done out-of-band in the demo script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import uvicorn  # noqa: E402
from agent_service.gateway import app, init_gateway  # noqa: E402
from data_proxy.data_proxy import DataProxy  # noqa: E402
from areal_compat.protocol_types import backend_info  # noqa: E402


def _parse_factory(spec: str | None) -> dict:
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
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--factory", default="",
                   help="key=value pairs, e.g. router_url=http://localhost:8090")
    args = p.parse_args()
    factory_kwargs = _parse_factory(args.factory)
    router_url = factory_kwargs.get("router_url")

    if router_url:
        # 4-tier mode
        init_gateway(router_url=router_url, areal_compat_info=backend_info())
    else:
        # Monolith mode
        dp = DataProxy()
        init_gateway(dp=dp, areal_compat_info=backend_info())

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
