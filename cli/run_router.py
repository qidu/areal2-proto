# SPDX-License-Identifier: Apache-2.0
"""cli.run_router — entry point: ``python -m cli.run_router --port 8090``.

The CLI's component commands spawn this as a subprocess. It just
imports the router app and runs uvicorn on the requested port.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make sure the package root is on sys.path
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import uvicorn  # noqa: E402
from agent_service.router import app  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--host", default="0.0.0.0")
    args = p.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
