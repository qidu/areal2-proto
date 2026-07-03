# SPDX-License-Identifier: Apache-2.0
"""Agent Service Data Proxy — separate FastAPI process owning session state.

In the 4-tier topology, the data_proxy is the **session owner**: it holds
the TrajectoryBuffer for each session_key, captures step signals from the
worker, applies governance on export, and emits metrics.

This is the same DataProxy class the monolith used, but exposed over HTTP
so it can run on its own node. The router pins sessions to a specific
data_proxy (sticky/affinity), so session state is decoupled from any
single gateway or worker.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data_proxy.data_proxy import DataProxy, GovernanceRule

logger = logging.getLogger("agent_service.data_proxy_service")

app = FastAPI(title="AReaL Data Proxy Service")

# Single DataProxy instance per process (each data_proxy process owns its
# own set of sessions).
_dp: DataProxy | None = None
_router_heartbeat_url: str | None = None


def init_service(
    dp: DataProxy | None = None,
    router_heartbeat_url: str | None = None,
) -> DataProxy:
    """Initialise the service. Called once at startup."""
    global _dp, _router_heartbeat_url
    _dp = dp or DataProxy()
    _router_heartbeat_url = router_heartbeat_url
    return _dp


def _require_dp() -> DataProxy:
    if _dp is None:
        raise HTTPException(503, "data_proxy not initialised")
    return _dp


# ── Pydantic request/response models ─────────────────────────────────

class CreateSessionReq(BaseModel):
    session_key: str
    metadata: dict = Field(default_factory=dict)


class StartRunReq(BaseModel):
    session_key: str
    run_id: str


class CaptureStepReq(BaseModel):
    step_index: int
    token_logp: float = 0.0
    token_ids: list[int] = Field(default_factory=list)
    reward: float = 0.0
    is_terminal: bool = False
    tool_name: str | None = None
    tool_args: dict | None = None
    tool_result: str | None = None
    metadata: dict = Field(default_factory=dict)
    # session_key + run_id carried separately so the URL doesn't need them
    session_key: str
    run_id: str


class SetRewardReq(BaseModel):
    session_key: str
    run_id: str
    reward: float
    step_index: int | None = None


class ExportReq(BaseModel):
    session_key: str
    remove: bool = True


# ── Endpoints ─────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    dp = _require_dp()
    return {"status": "ok", "metrics": dp.get_metrics()}


@app.post("/sessions/create")
async def create_session(req: CreateSessionReq) -> dict:
    dp = _require_dp()
    buf = dp.create_session(req.session_key, metadata=req.metadata)
    return {"ok": True, "session_key": buf.session_key}


@app.post("/sessions/start_run")
async def start_run(req: StartRunReq) -> dict:
    dp = _require_dp()
    dp.start_run(req.session_key, req.run_id)
    return {"ok": True}


@app.post("/steps/capture")
async def capture_step(req: CaptureStepReq) -> dict:
    dp = _require_dp()
    from areal_core.protocol import StepSignal
    sig = StepSignal(
        step_index=req.step_index,
        token_logp=req.token_logp,
        token_ids=req.token_ids,
        reward=req.reward,
        is_terminal=req.is_terminal,
        tool_name=req.tool_name,
        tool_args=req.tool_args,
        tool_result=req.tool_result,
        session_key=req.session_key,
        run_id=req.run_id,
        metadata=req.metadata,
    )
    ok = dp.capture_step(sig)
    return {"ok": ok}


@app.post("/rewards/set")
async def set_reward(req: SetRewardReq) -> dict:
    dp = _require_dp()
    ok = dp.set_reward(req.session_key, req.run_id, req.reward, req.step_index)
    if not ok:
        raise HTTPException(404, f"session not found: {req.session_key}")
    return {"ok": True}


@app.post("/sessions/export")
async def export_session(req: ExportReq) -> dict:
    dp = _require_dp()
    traj = dp.export_session(req.session_key, remove=req.remove)
    if traj is None:
        raise HTTPException(404, f"session not found: {req.session_key}")
    return {"ok": True, "trajectory": traj}


@app.get("/metrics")
async def metrics() -> dict:
    dp = _require_dp()
    return dp.get_metrics()


# ── Heartbeat to router (for load-aware routing) ────────────────────

async def _heartbeat_loop() -> None:
    """Periodically report active_sessions to the router."""
    if not _router_heartbeat_url:
        return
    while True:
        try:
            dp = _require_dp()
            m = dp.get_metrics()
            active = m.get("active_sessions", 0)
            pair_name = os.environ.get("AREAL_PAIR_NAME", "default")
            url = f"{_router_heartbeat_url.rstrip('/')}/heartbeat/{pair_name}"
            async with httpx.AsyncClient(timeout=2.0) as client:
                await client.post(url, params={"active_sessions": active})
        except Exception as e:
            logger.debug("Heartbeat failed: %s", e)
        await asyncio.sleep(5.0)


@app.on_event("startup")
async def on_startup() -> None:
    if _dp is None:
        init_service()
    if _router_heartbeat_url:
        asyncio.create_task(_heartbeat_loop())
    # Self-register with the router so it knows we exist. Retry a few
    # times because the router might still be starting up.
    router_url = os.environ.get("AREAL_ROUTER_URL")
    if router_url:
        async def _register_with_retry() -> None:
            pair_name = os.environ.get("AREAL_PAIR_NAME", "default")
            worker_url = os.environ.get("AREAL_WORKER_URL", "")
            our_port = os.environ.get("AREAL_PORT", "8082")
            payload = {
                "pair_name": pair_name,
                "data_proxy_url": f"http://localhost:{our_port}",
                "worker_url": worker_url,
            }
            for attempt in range(15):
                try:
                    async with httpx.AsyncClient(timeout=2.0) as client:
                        r = await client.post(
                            f"{router_url.rstrip('/')}/pairs/register",
                            json=payload,
                        )
                        r.raise_for_status()
                        logger.info("Registered pair %s with router at %s (attempt %d)",
                                    pair_name, router_url, attempt + 1)
                        return
                except Exception as e:
                    if attempt < 14:
                        await asyncio.sleep(0.5)
                    else:
                        logger.warning("Failed to register with router after 15 attempts: %s", e)
        asyncio.create_task(_register_with_retry())


# ── Main entry point ─────────────────────────────────────────────────

def run_service(host: str = "0.0.0.0", port: int = 8082) -> None:
    """Run the data_proxy service. ``init_service`` should be called first."""
    if _dp is None:
        init_service()
    uvicorn.run(app, host=host, port=port, log_level="info")
