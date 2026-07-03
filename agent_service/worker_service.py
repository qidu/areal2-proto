# SPDX-License-Identifier: Apache-2.0
"""Agent Service Worker — separate FastAPI process that runs agents.

In the 4-tier topology, the worker is the **agent runner**: it receives
a run request (with prompt, history, tools), executes the agent loop,
yields step events back to the data_proxy via HTTP, and returns the
final result.

The worker is stateless w.r.t. session data — it forwards every step to
its paired data_proxy for capture. This is what makes workers horizontally
scalable: any worker can run any session.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from areal_compat.routing import extract_areal_inference

logger = logging.getLogger("agent_service.worker_service")

app = FastAPI(title="AReaL Worker Service")

# Default agent to run. Real AReaL loads the agent by class path; we
# support a default and let the gateway override via /agents/register.
_default_agent_factory: Any = None
_agents: dict[str, Any] = {}  # name → callable
_paired_data_proxy_url: str | None = None


def init_service(
    default_agent: Any = None,
    paired_data_proxy_url: str | None = None,
) -> None:
    """Initialise the worker service."""
    global _default_agent_factory, _paired_data_proxy_url
    _default_agent_factory = default_agent
    _paired_data_proxy_url = paired_data_proxy_url
    if default_agent is not None:
        _agents["default"] = default_agent


# ── Request/response models ─────────────────────────────────────────

class RunRequest(BaseModel):
    session_key: str
    run_id: str
    message: str
    history: list[dict] = Field(default_factory=list)
    tools: list[dict] = Field(default_factory=list)
    agent_name: str = "default"
    metadata: dict = Field(default_factory=dict)
    timeout_s: float = 600.0


class RunResponse(BaseModel):
    run_id: str
    content: str
    tool_calls: list[dict] = Field(default_factory=list)
    finish_reason: str = "stop"
    token_count: int = 0
    steps_captured: int = 0


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "agents_registered": list(_agents.keys()),
        "paired_data_proxy": _paired_data_proxy_url,
    }


@app.post("/agents/register")
async def register_agent(name: str) -> dict:
    """Register an agent factory by name. The factory must be importable
    by the worker process; in this prototype the gateway passes a Python
    callable via the in-process helper, but the HTTP surface mirrors
    real AReaL's agent registration."""
    # Real AReaL would do: importlib.import_module(class_path)
    # In the prototype, we register factories that were passed in-process
    # via init_service. The HTTP path is a stub for the future.
    if name not in _agents:
        raise HTTPException(404, f"agent {name!r} not registered in this process")
    return {"ok": True, "name": name}


@app.get("/agents")
async def list_agents() -> dict:
    return {"agents": list(_agents.keys())}


# ── Self-evolution routing helper ────────────────────────────────────
#
# Real AReaL's central integration primitive (paper Pillar I→II→III):
# the caller passes ``inf_base_url``, ``session_api_key``, ``inf_model`` in
# the request metadata. The agent service forwards these to the worker,
# which uses them to route the LLM call through the caller's own
# inference endpoint (e.g. the SGLang server backing the agent's model).
#
# The agent service itself never talks to the training side — it just
# forwards these fields. This is the *seam* between agent execution and
# training-time inference.

def extract_areal_inference(metadata: dict | None) -> dict | None:
    """Pull the ``areal_inference`` routing dict out of session metadata.

    Returns None if any of the three required fields is missing.
    """
    if not metadata:
        return None
    inf = metadata.get("areal_inference")
    if not isinstance(inf, dict):
        return None
    required = ("inf_base_url", "session_api_key", "inf_model")
    if not all(k in inf for k in required):
        return None
    return {
        "inf_base_url": inf["inf_base_url"],
        "session_api_key": inf["session_api_key"],
        "inf_model": inf["inf_model"],
    }


@app.post("/run", response_model=RunResponse)
async def run(req: RunRequest) -> RunResponse:
    """Run an agent loop and capture steps into the data_proxy."""
    agent = _agents.get(req.agent_name) or _default_agent_factory
    if agent is None:
        raise HTTPException(503, f"agent {req.agent_name!r} not registered")

    # Self-evolution routing: if the caller passed areal_inference, the
    # worker's LLM calls should flow through the caller's own inference
    # endpoint (e.g. the SGLang server backing the agent's model). We
    # extract and surface this for the driver to use.
    areal_inference = extract_areal_inference(req.metadata)
    if areal_inference:
        logger.info(
            "AReaL inference routing: model=%s base_url=%s (key=%s...)",
            areal_inference["inf_model"],
            areal_inference["inf_base_url"],
            areal_inference["session_api_key"][:8],
        )
        # Make sure the metadata the driver sees still has the routing
        # dict under the canonical key.
        req.metadata["areal_inference"] = areal_inference

    steps_captured = 0
    captured_content: list[str] = []
    final_tool_calls: list[dict] = []

    async def emit_step(step: dict) -> None:
        """Forward each step to the data_proxy via HTTP."""
        nonlocal steps_captured
        steps_captured += 1
        if step.get("content"):
            captured_content.append(step["content"])

        if _paired_data_proxy_url is None:
            return

        payload = {
            "step_index": step.get("step_index", 0),
            "token_logp": step.get("token_logp", 0.0),
            "token_ids": step.get("token_ids", []),
            "reward": step.get("reward", 0.0),
            "is_terminal": step.get("is_terminal", False),
            "tool_name": step.get("tool_name"),
            "tool_args": step.get("tool_args"),
            "tool_result": step.get("tool_result"),
            "metadata": step.get("metadata", {}),
            "session_key": req.session_key,
            "run_id": req.run_id,
        }
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(
                    f"{_paired_data_proxy_url.rstrip('/')}/steps/capture",
                    json=payload,
                )
        except Exception as e:
            logger.warning("Step forward failed: %s", e)

    try:
        result = await asyncio.wait_for(
            agent.run(
                message=req.message,
                history=req.history,
                tools=req.tools,
                metadata=req.metadata,
                on_step=emit_step,
            ),
            timeout=req.timeout_s,
        )
    except asyncio.TimeoutError:
        raise HTTPException(504, f"agent run timed out after {req.timeout_s}s")
    except Exception as e:
        logger.exception("Agent run failed")
        raise HTTPException(500, f"agent run failed: {e}")

    return RunResponse(
        run_id=req.run_id,
        content=result.get("content", "".join(captured_content)),
        tool_calls=result.get("tool_calls", final_tool_calls),
        finish_reason=result.get("finish_reason", "stop"),
        token_count=result.get("token_count", 0),
        steps_captured=steps_captured,
    )


# ── Entry point ─────────────────────────────────────────────────────

def run_service(host: str = "0.0.0.0", port: int = 8083) -> None:
    uvicorn.run(app, host=host, port=port, log_level="info")
