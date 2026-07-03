# SPDX-License-Identifier: Apache-2.0
"""Agent Service Gateway — HTTP/WebSocket entry point.

**Topology modes:**

- **Monolith** (default, single process): gateway + data_proxy + worker all
  in-process. Backwards-compatible with the original prototype. Used when
  no ``router_url`` is configured at init.
- **4-tier** (scale-out): gateway → router → data_proxy + worker pair over
  HTTP. Activated by calling ``init_gateway(router_url=...)``.

The gateway is **session-affinity-agnostic**: it just calls
``POST {router_url}/route`` with a session_key and follows the response.
The router decides which (data_proxy, worker) pair handles the request.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Header, Depends

from areal_compat import (
    RequestFrame, ResponseFrame, EventFrame, StepSignal,
    RunStatus, FRAME, RequestMethod,
    HAS_REAL_AREAL, BACKEND,
)
from data_proxy.data_proxy import DataProxy

logger = logging.getLogger("agent_gateway")

app = FastAPI(title="AReaL Agent Gateway v2.0")

# In-process state (used in monolith mode)
_active_gateway: dict[str, Any] = {}


def init_gateway(
    dp: DataProxy | None = None,
    admin_key: str = "areal-admin-key",
    router_url: str | None = None,
    areal_compat_info: dict | None = None,
) -> None:
    """Initialise the gateway.

    - ``dp``                  : data proxy instance (monolith mode)
    - ``router_url``          : URL of the router service (4-tier mode). If
                                set, the gateway routes via HTTP. If None,
                                uses the in-process ``dp``.
    - ``areal_compat_info``   : backend info dict (for /debug endpoint)
    """
    _active_gateway["data_proxy"] = dp
    _active_gateway["admin_key"] = admin_key
    _active_gateway["router_url"] = router_url
    _active_gateway["areal_compat_info"] = areal_compat_info or {
        "backend": BACKEND, "has_real_areal": HAS_REAL_AREAL,
    }


def verify_api_key(x_api_key: str = Header(...)) -> str:
    if not x_api_key:
        raise HTTPException(401, "Missing API key")
    return x_api_key


# ── HTTP routing helpers (4-tier mode) ────────────────────────────────

async def _route_via_router(session_key: str, hint: str | None = None) -> dict:
    """Ask the router which (data_proxy, worker) pair to use."""
    router_url = _active_gateway.get("router_url")
    if not router_url:
        raise HTTPException(503, "no router configured (monolith mode — use in-process dp)")
    async with httpx.AsyncClient(timeout=5.0) as client:
        r = await client.post(
            f"{router_url.rstrip('/')}/route",
            json={"session_key": session_key, "strategy_hint": hint},
        )
        r.raise_for_status()
        return r.json()


async def _proxy_to_data_proxy(dp_url: str, path: str, body: dict) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(f"{dp_url.rstrip('/')}{path}", json=body)
        if r.status_code == 404:
            raise HTTPException(404, f"session not found at data_proxy")
        r.raise_for_status()
        return r.json()


async def _proxy_to_worker(worker_url: str, body: dict) -> dict:
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{worker_url.rstrip('/')}/run", json=body)
        r.raise_for_status()
        return r.json()


# ── Legacy HTTP endpoints (monolith mode) ────────────────────────────

@app.post("/start_run")
async def start_run(
    session_key: str,
    x_api_key: str = Depends(verify_api_key),
    metadata: dict | None = None,
):
    if _active_gateway.get("router_url"):
        # 4-tier mode
        route = await _route_via_router(session_key, hint="sticky")
        run_id = str(uuid.uuid4())
        await _proxy_to_data_proxy(route["data_proxy_url"], "/sessions/create",
                                    {"session_key": session_key, "metadata": metadata or {}})
        await _proxy_to_data_proxy(route["data_proxy_url"], "/sessions/start_run",
                                    {"session_key": session_key, "run_id": run_id})
        return {
            "run_id": run_id,
            "session_key": session_key,
            "status": RunStatus.RUNNING.value,
            "data_proxy": route["data_proxy_url"],
            "worker": route["worker_url"],
        }
    # Monolith mode
    dp: DataProxy = _active_gateway["data_proxy"]
    run_id = str(uuid.uuid4())
    dp.create_session(session_key, metadata=metadata or {})
    dp.start_run(session_key, run_id)
    return {"run_id": run_id, "session_key": session_key, "status": RunStatus.RUNNING.value}


@app.post("/set_reward")
async def set_reward(
    session_key: str,
    run_id: str,
    reward: float,
    step_index: int | None = None,
    x_api_key: str = Depends(verify_api_key),
):
    if _active_gateway.get("router_url"):
        route = await _route_via_router(session_key, hint="sticky")
        return await _proxy_to_data_proxy(route["data_proxy_url"], "/rewards/set",
                                            {"session_key": session_key, "run_id": run_id,
                                             "reward": reward, "step_index": step_index})
    dp: DataProxy = _active_gateway["data_proxy"]
    ok = dp.set_reward(session_key, run_id, reward, step_index)
    if not ok:
        raise HTTPException(404, f"Session not found: {session_key}")
    return {"ok": True, "reward": reward}


@app.post("/export_trajectory")
async def export_trajectory(
    session_key: str,
    x_api_key: str = Depends(verify_api_key),
    remove: bool = True,
):
    if _active_gateway.get("router_url"):
        route = await _route_via_router(session_key, hint="sticky")
        return await _proxy_to_data_proxy(route["data_proxy_url"], "/sessions/export",
                                            {"session_key": session_key, "remove": remove})
    dp: DataProxy = _active_gateway["data_proxy"]
    traj = dp.export_session(session_key, remove=remove)
    if traj is None:
        raise HTTPException(404, f"Session not found: {session_key}")
    return {"ok": True, "trajectory": traj}


@app.get("/metrics")
async def get_metrics(x_api_key: str = Depends(verify_api_key)):
    dp: DataProxy = _active_gateway["data_proxy"]
    return dp.get_metrics()


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "mode": "4-tier" if _active_gateway.get("router_url") else "monolith",
        "areal_compat": _active_gateway.get("areal_compat_info", {}),
    }


@app.get("/debug")
async def debug():
    """Diagnostic endpoint exposing backend, topology, and active sessions."""
    info = dict(_active_gateway.get("areal_compat_info", {}))
    info["mode"] = "4-tier" if _active_gateway.get("router_url") else "monolith"
    info["router_url"] = _active_gateway.get("router_url")
    return info


# ── WebSocket endpoint (single-process mode for streaming) ──────────

@app.websocket("/ws/{session_key}")
async def ws_agent(websocket: WebSocket, session_key: str):
    """OpenClaw-compatible WebSocket. Works in monolith mode for streaming."""
    await websocket.accept()
    if _active_gateway.get("router_url"):
        # 4-tier: WebSocket is supported but each frame is bridged to HTTP
        route = await _route_via_router(session_key, hint="sticky")
        dp_url = route["data_proxy_url"]
        worker_url = route["worker_url"]
        run_id: str | None = None
        step_index = 0
        try:
            while True:
                frame = await websocket.receive_json()
                req_type = frame.get("type")
                if req_type == FRAME.REQ.value:
                    method = frame.get("method", "start_run")
                    if method == RequestMethod.START_RUN.value:
                        run_id = str(uuid.uuid4())
                        step_index = 0
                        await _proxy_to_data_proxy(dp_url, "/sessions/create",
                                                    {"session_key": session_key,
                                                     "metadata": frame.get("params", {}).get("metadata", {})})
                        await _proxy_to_data_proxy(dp_url, "/sessions/start_run",
                                                    {"session_key": session_key, "run_id": run_id})
                        await websocket.send_json(ResponseFrame(
                            id=frame.get("id", str(uuid.uuid4())), ok=True,
                            payload={"run_id": run_id, "status": RunStatus.ACCEPTED.value},
                        ).to_dict())
                    elif method == RequestMethod.SET_REWARD.value:
                        reward = frame.get("params", {}).get("reward", 0.0)
                        await _proxy_to_data_proxy(dp_url, "/rewards/set",
                                                    {"session_key": session_key, "run_id": run_id or "",
                                                     "reward": reward, "step_index": step_index - 1})
                        await websocket.send_json(EventFrame(
                            event="reward_ack",
                            payload={"reward": reward, "step_index": step_index - 1},
                        ).to_dict())
                elif req_type == "step":
                    body = dict(frame)
                    body["session_key"] = session_key
                    body["run_id"] = run_id or ""
                    await _proxy_to_data_proxy(dp_url, "/steps/capture", body)
                    step_index += 1
        except WebSocketDisconnect:
            return
        return

    # Monolith mode
    dp: DataProxy = _active_gateway["data_proxy"]
    run_id = None
    step_index = 0
    try:
        while True:
            frame = await websocket.receive_json()
            req_type = frame.get("type")
            if req_type == FRAME.REQ.value:
                req = RequestFrame(
                    id=frame.get("id", str(uuid.uuid4())),
                    method=RequestMethod(frame.get("method", "start_run")),
                    params=frame.get("params", {}),
                )
                if req.method == RequestMethod.START_RUN:
                    run_id = str(uuid.uuid4())
                    step_index = 0
                    dp.create_session(session_key, metadata=req.params.get("metadata", {}))
                    dp.start_run(session_key, run_id)
                    await websocket.send_json(ResponseFrame(
                        id=req.id, ok=True,
                        payload={"run_id": run_id, "status": RunStatus.ACCEPTED.value},
                    ).to_dict())
                elif req.method == RequestMethod.SET_REWARD:
                    reward = req.params.get("reward", 0.0)
                    dp.set_reward(session_key, run_id or "", reward, step_index - 1)
                    await websocket.send_json(EventFrame(
                        event="reward_ack",
                        payload={"reward": reward, "step_index": step_index - 1},
                    ).to_dict())
            elif req_type == "step":
                step = StepSignal(
                    step_index=step_index,
                    token_logp=frame.get("token_logp", 0.0),
                    token_ids=frame.get("token_ids", []),
                    session_key=session_key,
                    run_id=run_id or "",
                    tool_name=frame.get("tool_name"),
                    tool_args=frame.get("tool_args"),
                    tool_result=frame.get("tool_result"),
                    reward=frame.get("reward", 0.0),
                    is_terminal=frame.get("is_terminal", False),
                    metadata=frame.get("metadata", {}),
                )
                dp.capture_step(step)
                step_index += 1
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_key)
    except Exception as e:
        logger.error("WebSocket error: %s", e, exc_info=True)
        await websocket.send_json(ResponseFrame(
            id=str(uuid.uuid4()), ok=False,
            payload={"error": str(e), "status": RunStatus.FAILED.value},
        ).to_dict())


# ── OpenAI bridge endpoints (mounted directly here too) ──────────────
#
# This makes the gateway OpenAI-shaped on the outside — clients can
# POST to /v1/chat/completions instead of /start_run and get an
# OpenAI-format response back. The bridge lives in bridge.py; we
# import and mount here.

from agent_service.bridge import (  # noqa: E402
    chat_completions, responses, list_models, set_driver, set_data_proxy,
    StepEvent,
)


@app.post("/v1/chat/completions")
async def v1_chat_completions(request: dict):
    return await chat_completions(request)


@app.post("/v1/responses")
async def v1_responses(request: dict):
    return await responses(request)


@app.get("/v1/models")
async def v1_models():
    return await list_models()


# ── Default agent registration (so the bridge has something to call) ─

_default_driver = None


def register_default_driver(driver) -> None:
    """Register a default driver for the OpenAI bridge.

    The driver is an async callable:
        async def driver(message, history, tools, session_key, run_id, metadata, on_step) -> result

    When the gateway runs in 4-tier mode, the driver should call the
    worker service over HTTP. When in monolith mode, the driver can
    run agents in-process.
    """
    global _default_driver
    _default_driver = driver
    set_driver(driver)


def run_gateway(
    host: str = "0.0.0.0",
    port: int = 8080,
    data_proxy: DataProxy | None = None,
    admin_key: str = "areal-admin-key",
    router_url: str | None = None,
):
    if data_proxy or router_url:
        init_gateway(data_proxy, admin_key, router_url=router_url)
    uvicorn.run(app, host=host, port=port, log_level="info")
