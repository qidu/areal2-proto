# SPDX-License-Identifier: Apache-2.0
"""Pillar II: Enterprise-Grade Data Proxy.

Converts real production workloads into governed learning substrates:
  - Multi-tenant session management (isolation per customer/task)
  - Step-granularity trajectory capture with token logprobs
  - Governed data export: anonymization, PII redaction, consent filtering
  - Data quality gates: min/max turns, toxicity filters, reward validation
  - Trajectory replay buffer with configurable retention
  - Offline / online dual mode
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from areal_core.protocol import StepSignal

logger = logging.getLogger("data_proxy")


@dataclass
class TrajectoryBuffer:
    """In-memory buffer for a single session's trajectory."""
    session_key: str
    steps: list[StepSignal] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def add_step(self, step: StepSignal) -> None:
        self.steps.append(step)
        if step.reward != 0.0:
            self.rewards.append(step.reward)

    def is_complete(self) -> bool:
        return any(s.is_terminal for s in self.steps)

    def to_export_dict(self) -> dict:
        return {
            "session_key": self.session_key,
            "steps": [s.to_dict() for s in self.steps],
            "rewards": self.rewards,
            "created_at": self.created_at,
            "duration_s": time.time() - self.created_at,
            "metadata": self.metadata,
        }

    def compute_advantages(self, gamma: float = 1.0) -> list[float]:
        """Discounted cumulative reward, normalized."""
        advantages = []
        running = 0.0
        for step in reversed(self.steps):
            running = step.reward + gamma * running
            advantages.insert(0, running)
        if advantages:
            mean = sum(advantages) / len(advantages)
            std = (sum((a - mean) ** 2 for a in advantages) / len(advantages)) ** 0.5 + 1e-8
            advantages = [(a - mean) / std for a in advantages]
        return advantages


@dataclass
class GovernanceRule:
    """Single governance rule for data filtering."""
    name: str
    enabled: bool = True
    params: dict = field(default_factory=dict)


class DataProxy:
    """Core data-proxy service for AReaL 2.0.

    Responsibilities:
      1. Session lifecycle  — create, route, close sessions
      2. Step capture       — buffer each step's token logprobs + reward
      3. Governance         — apply quality / consent / PII rules before export
      4. Export             — flush trajectories to training pipeline
      5. Metrics            — emit trajectory statistics for evolution control
    """

    def __init__(
        self,
        online_mode: bool = True,
        session_ttl_s: int = 3600,
        max_steps_per_session: int = 256,
        max_buffered_sessions: int = 100_000,
        governance_rules: list[GovernanceRule] | None = None,
    ):
        self.online_mode = online_mode
        self.session_ttl_s = session_ttl_s
        self.max_steps = max_steps_per_session
        self.max_buffered = max_buffered_sessions

        # Active sessions: session_key → TrajectoryBuffer
        self._sessions: dict[str, TrajectoryBuffer] = {}
        # Session → run tracking
        self._session_runs: dict[str, str] = {}
        # Governance rules
        self._rules = governance_rules or []

        # Metrics for evolution control
        self._metrics: dict[str, Any] = defaultdict(list)
        self._cleanup_task: asyncio.Task | None = None

    # ── Lifecycle ──────────────────────────────

    async def start(self) -> None:
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("DataProxy started (online=%s)", self.online_mode)

    async def stop(self) -> None:
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        logger.info("DataProxy stopped")

    def create_session(self, session_key: str, metadata: dict | None = None) -> TrajectoryBuffer:
        """Create or resume a session buffer."""
        if session_key in self._sessions:
            return self._sessions[session_key]
        if len(self._sessions) >= self.max_buffered:
            oldest = min(self._sessions, key=lambda k: self._sessions[k].created_at)
            del self._sessions[oldest]
        buf = TrajectoryBuffer(session_key=session_key, metadata=metadata or {})
        self._sessions[session_key] = buf
        logger.debug("Session created: %s", session_key)
        return buf

    def start_run(self, session_key: str, run_id: str) -> None:
        self._session_runs[session_key] = run_id
        if session_key not in self._sessions:
            self.create_session(session_key)

    def capture_step(self, step: StepSignal) -> bool:
        """Capture a step into the session buffer. Returns True if ok."""
        buf = self._sessions.get(step.session_key)
        if buf is None:
            logger.warning("Step for unknown session: %s", step.session_key)
            return False
        if len(buf.steps) >= self.max_steps:
            logger.warning("Session %s exceeded max steps", step.session_key)
            return False
        buf.add_step(step)
        return True

    def set_reward(self, session_key: str, run_id: str, reward: float, step_index: int | None = None) -> bool:
        """Record a reward signal. Updates last step if step_index is None."""
        buf = self._sessions.get(session_key)
        if buf is None:
            return False
        if step_index is not None and 0 <= step_index < len(buf.steps):
            buf.steps[step_index].reward = reward
        elif buf.steps:
            buf.steps[-1].reward = reward
        buf.rewards.append(reward)
        self._metrics["rewards"].append(reward)
        return True

    def export_session(self, session_key: str, remove: bool = True) -> dict | None:
        """Apply governance rules and export a session trajectory."""
        buf = self._sessions.get(session_key)
        if buf is None:
            return None
        traj = self._apply_governance(buf)
        if remove:
            self._sessions.pop(session_key, None)
            self._session_runs.pop(session_key, None)
        self._emit_metrics(traj)
        return traj

    def get_metrics(self) -> dict[str, Any]:
        """Return current trajectory statistics for evolution control."""
        rewards = self._metrics.get("rewards", [])
        sessions = len(self._sessions)
        complete = sum(1 for b in self._sessions.values() if b.is_complete())
        mean_r = sum(rewards) / len(rewards) if rewards else 0.0
        std_r = (
            (sum(r * r for r in rewards) / len(rewards) - mean_r ** 2) ** 0.5
            if len(rewards) > 1 else 0.0
        )
        return {
            "active_sessions": sessions,
            "complete_sessions": complete,
            "total_rewards": len(rewards),
            "mean_reward": mean_r,
            "reward_std": std_r,
            "buffer_size": sum(len(b.steps) for b in self._sessions.values()),
        }

    # ── Governance ──────────────────────────────────

    def _apply_governance(self, buf: TrajectoryBuffer) -> dict:
        traj = buf.to_export_dict()
        for rule in self._rules:
            if rule.enabled:
                traj = self._apply_rule(rule, traj)
        return traj

    def _apply_rule(self, rule: GovernanceRule, traj: dict) -> dict:
        name = rule.name
        if name == "min_steps" and len(traj["steps"]) < rule.params.get("min", 1):
            traj["_rejected"] = True
            traj["_rejection_reason"] = f"min_steps: {len(traj['steps'])} < {rule.params.get('min')}"
        elif name == "max_steps" and len(traj["steps"]) > rule.params.get("max", 1000):
            traj["steps"] = traj["steps"][: rule.params.get("max", 1000)]
        elif name == "consent_filter":
            if not traj["metadata"].get("consent_given", True):
                traj["_rejected"] = True
                traj["_rejection_reason"] = "consent not given"
        elif name == "pII_redact":
            traj = self._redact_pii(traj, rule.params)
        elif name == "reward_range":
            r_min = rule.params.get("reward_min", -1.0)
            r_max = rule.params.get("reward_max", 1.0)
            traj["steps"] = [
                s for s in traj["steps"]
                if r_min <= s.get("reward", 0) <= r_max or s.get("reward", 0) == 0
            ]
        return traj

    def _redact_pii(self, traj: dict, params: dict) -> dict:
        sensitive = params.get("fields", ["tool_args", "tool_result"])
        email_pat = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
        phone_pat = re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b")
        for step in traj.get("steps", []):
            for field in sensitive:
                if field in step and step[field]:
                    step[field] = phone_pat.sub("[PHONE]", email_pat.sub("[EMAIL]", str(step[field])))
        return traj

    def _emit_metrics(self, traj: dict) -> None:
        self._metrics["trajectory_lengths"].append(len(traj.get("steps", [])))
        self._metrics["export_count"] = self._metrics.get("export_count", 0) + 1
        if traj.get("_rejected"):
            self._metrics["rejected_count"] = self._metrics.get("rejected_count", 0) + 1

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            now = time.time()
            expired = [
                k for k, v in self._sessions.items()
                if now - v.created_at > self.session_ttl_s
            ]
            for k in expired:
                self.export_session(k, remove=True)
            if expired:
                logger.info("Cleaned up %d expired sessions", len(expired))
