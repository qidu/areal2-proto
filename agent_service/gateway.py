# SPDX-License-Identifier: Apache-2.0
"""Agent Service Gateway — HTTP/WebSocket entry point.

Receives req frames, validates auth, routes via DataProxy,
and streams event frames back to the client. OpenClaw-compatible.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Header, Depends
from areal_core.protocol import (
    RequestFrame, ResponseFrame, EventFrame,
    RunStatus, FrameType, RequestMethod, StepSignal,
)
from data_proxy.data_proxy import DataProxy

logger = logging.getLogger("agent_gateway")

app = FastAPI(title="AReaL Agent Gateway v2.0")

_active_gateway: dict[str, Any] = {}


def init_gateway(dp: DataProxy, admin_key: str = "areal-admin-key") -> None:
    _active_gateway["data_proxy"] = dp
    _active_gateway["admin_key"] = admin_key


def verify_api_key(x_api_key: str = Header(...)) -> str:
    if not x_api_key:
        raise HTTPException(401, "Missing API key")
    return x_api_key


@app.post("/start_run")
async def start_run(
    session_key: str,
    x_api_key: str = Depends(verify_api_key),
    metadata: dict | None = None,
):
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
    return {"status": "ok"}


@app.websocket("/ws/{session_key}")
async def ws_agent(websocket: WebSocket, session_key: str):
    await websocket.accept()
    dp: DataProxy = _active_gateway["data_proxy"]
    run_id: str | None = None
    step_index = 0

    try:
        while True:
            frame = await websocket.receive_json()
            req_type = frame.get("type")

            if req_type == FrameType.REQ.value:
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
                elif req.method == RequestMethod.EXPORT_TRAJ:
                    traj = dp.export_session(session_key, remove=True)
                    await websocket.send_json(EventFrame(
                        event="trajectory_exported",
                        payload={"trajectory": traj or {}},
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


def run_gateway(
    host: str = "0.0.0.0",
    port: int = 8080,
    data_proxy: DataProxy | None = None,
    admin_key: str = "areal-admin-key",
):
    if data_proxy:
        init_gateway(data_proxy, admin_key)
    uvicorn.run(app, host=host, port=port, log_level="info")
