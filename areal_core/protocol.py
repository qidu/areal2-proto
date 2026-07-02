# SPDX-License-Identifier: Apache-2.0
"""Pillar I: Standardized Agent Trajectory Data Protocol.

Implements step-granularity RL learning signals across heterogeneous
agent paradigms (OpenClaw, OpenAI Agents, Claude SDK, Qwen Agent, etc.).

Frame types
-----------
``req``  — client → gateway  (start run, set reward, export)
``res``  — gateway → client  (acknowledgement)
``event`` — gateway → client  (streaming: delta, tool_call, run_end)
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger("areal_core.protocol")


# ── Enums ────────────────────────────────────

class FrameType(str, Enum):
    REQ   = "req"
    RES   = "res"
    EVENT = "event"


class RequestMethod(str, Enum):
    START_RUN   = "start_run"
    SET_REWARD  = "set_reward"
    EXPORT_TRAJ = "export_trajectory"
    HEARTBEAT   = "heartbeat"


class RunStatus(str, Enum):
    ACCEPTED = "accepted"
    RUNNING  = "running"
    COMPLETE = "complete"
    FAILED   = "failed"


class QueueMode(str, Enum):
    COLLECT  = "collect"
    FOLLOWUP = "followup"


# ── Frame Dataclasses ─────────────────────────

@dataclass
class RequestFrame:
    """Client → Gateway request frame.

    Robust to incoming wire format: ``method`` may be either an enum
    member or a raw string (real OpenClaw clients send strings).
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    method: RequestMethod = RequestMethod.START_RUN
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.method, str):
            try:
                self.method = RequestMethod(self.method)
            except ValueError:
                # Unknown method — fall back to default with a warning
                logger.warning("Unknown RequestMethod: %r", self.method)
                self.method = RequestMethod.START_RUN

    @property
    def session_key(self) -> str:
        return self.params.get("session_key", "")

    @property
    def message(self) -> str:
        return self.params.get("message", "")

    def to_dict(self) -> dict:
        return {
            "type": FrameType.REQ.value,
            "id": self.id,
            "method": self.method.value if isinstance(self.method, FrameType) or hasattr(self.method, 'value') else str(self.method),
            "params": self.params,
        }


@dataclass
class ResponseFrame:
    """Gateway → Client response frame."""
    id: str
    ok: bool
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.payload.get("run_id", "")

    @property
    def status(self) -> RunStatus:
        return RunStatus(self.payload.get("status", RunStatus.ACCEPTED.value))

    def to_dict(self) -> dict:
        return {
            "type": FrameType.RES.value,
            "id": self.id,
            "ok": self.ok,
            "payload": self.payload,
        }


@dataclass
class EventFrame:
    """Gateway → Client streaming event."""
    event: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "type": FrameType.EVENT.value,
            "event": self.event,
            "payload": self.payload,
        }


# ── Step-granularity Trajectory Protocol ─────

@dataclass
class StepSignal:
    """Single-step RL signal carried inside an event payload.

    Fields
    ------
    step_index  : int       — position in trajectory (0 = first)
    token_logp  : float     — log probability of the generated token(s)
    token_ids   : list[int] — generated token IDs
    reward      : float     — reward received at this step (0 if not terminal)
    is_terminal : bool      — True if episode ended
    tool_name   : str|None  — name of tool called, if any
    tool_args   : dict|None — tool arguments
    tool_result : str|None  — tool output (captured for training)
    session_key : str       — session this step belongs to
    run_id      : str       — run this step belongs to
    metadata    : dict      — free-form (model, temperature, etc.)
    """
    step_index: int
    token_logp: float = 0.0
    token_ids: list[int] = field(default_factory=list)
    reward: float = 0.0
    is_terminal: bool = False
    tool_name: str | None = None
    tool_args: dict | None = None
    tool_result: str | None = None
    session_key: str = ""
    run_id: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index,
            "token_logp": self.token_logp,
            "token_ids": self.token_ids,
            "reward": self.reward,
            "is_terminal": self.is_terminal,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result": self.tool_result,
            "session_key": self.session_key,
            "run_id": self.run_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StepSignal":
        return cls(
            step_index=d["step_index"],
            token_logp=d.get("token_logp", 0.0),
            token_ids=d.get("token_ids", []),
            reward=d.get("reward", 0.0),
            is_terminal=d.get("is_terminal", False),
            tool_name=d.get("tool_name"),
            tool_args=d.get("tool_args"),
            tool_result=d.get("tool_result"),
            session_key=d.get("session_key", ""),
            run_id=d.get("run_id", ""),
            metadata=d.get("metadata", {}),
        )
