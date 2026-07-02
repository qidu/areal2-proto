# SPDX-License-Identifier: Apache-2.0
"""Pillar III: Unified Agent Evolution Control Plane.

Automatically decides, based on trajectory statistics:
  (a) WHEN to trigger policy weight updates (GRPO/PPO/DAPO steps)
  (b) WHEN to evolve the in-context harness (system prompt, tools, few-shot)

Design: rule-based + ML-based hybrid
  - Phase 1: rule-based triggers (threshold, cadence, staleness)
  - Phase 2: ML-based policy quality scorer (future: learned reward predictor)
  - Phase 3: A/B harness evolution experiments
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger("evolution_control")


class TriggerType(str, Enum):
    CADENCE         = "cadence"
    REWARD_THRESH   = "reward_threshold"
    GRADIENT_STALE  = "gradient_stale"
    QUALITY_SCORE   = "quality_score"
    MANUAL          = "manual"


class EvolutionAction(str, Enum):
    TRAIN_STEP      = "train_step"
    WEIGHT_UPDATE   = "weight_update"
    HARNESS_UPDATE  = "harness_update"
    A_B_EXPERIMENT  = "a_b_experiment"
    MONITOR         = "monitor"


@dataclass
class TriggerConfig:
    name: str
    enabled: bool = True
    trigger_type: TriggerType = TriggerType.CADENCE
    interval_s: float = 300.0
    min_trajectories: int = 64
    reward_target: float = 0.9
    reward_window: int = 128
    staleness_threshold: float = 0.5
    quality_threshold: float = 0.85
    quality_window: int = 64
    harness_update_interval_s: float = 3600.0
    harness_min_trajectories: int = 256


@dataclass
class EvolutionDecision:
    action: EvolutionAction
    trigger: TriggerType
    trigger_name: str
    confidence: float
    params: dict[str, Any] = field(default_factory=dict)
    reasoning: str = ""


class AgentEvolutionControlPlane:
    """Unified control plane for agent self-evolution.

    Monitors trajectory statistics and decides when/how to evolve:
      1. Policy weights (via training service)
      2. In-context harness (system prompt, tools, few-shot)
    """

    def __init__(
        self,
        triggers: list[TriggerConfig] | None = None,
        poll_interval_s: float = 30.0,
        min_confidence: float = 0.5,
    ):
        self.triggers = {t.name: t for t in (triggers or self._default_triggers())}
        self.poll_interval = poll_interval_s
        self.min_confidence = min_confidence

        self._last_train_ts = 0.0
        self._last_harness_update_ts = 0.0
        self._gradients_stale_since: float | None = None
        self._cumulative_reward: list[float] = []
        self._quality_scores: list[float] = []
        self._running = False
        self._task: asyncio.Task | None = None
        self._subscribers: list[callable] = []
        self._current_harness_version: int = 0

    @staticmethod
    def _default_triggers() -> list[TriggerConfig]:
        return [
            TriggerConfig(name="cadence_train", trigger_type=TriggerType.CADENCE,
                          interval_s=60.0, min_trajectories=8),
            TriggerConfig(name="reward_above_threshold", trigger_type=TriggerType.REWARD_THRESH,
                          reward_target=0.9, reward_window=32),
            TriggerConfig(name="gradient_stale", trigger_type=TriggerType.GRADIENT_STALE,
                          staleness_threshold=0.5),
            TriggerConfig(name="harness_evolve", trigger_type=TriggerType.CADENCE,
                          harness_update_interval_s=1800.0, harness_min_trajectories=64),
        ]

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._control_loop())
        logger.info("EvolutionControlPlane started")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def subscribe(self, callback: callable) -> None:
        self._subscribers.append(callback)

    def ingest_metrics(self, metrics: dict[str, Any]) -> None:
        if "mean_reward" in metrics:
            self._cumulative_reward.append(metrics["mean_reward"])
            if len(self._cumulative_reward) > 1000:
                self._cumulative_reward = self._cumulative_reward[-1000:]
        if "quality_score" in metrics:
            self._quality_scores.append(metrics["quality_score"])

    def record_training_done(self, step: int, loss: float) -> None:
        self._last_train_ts = time.time()
        self._gradients_stale_since = None
        logger.info("Training step %d done, loss=%.4f", step, loss)

    def record_gradient_staleness(self, staleness: float) -> None:
        if staleness > 0.0 and self._gradients_stale_since is None:
            self._gradients_stale_since = time.time()
        elif staleness == 0.0:
            self._gradients_stale_since = None

    async def trigger_manual(self, action: EvolutionAction, params: dict | None = None) -> EvolutionDecision:
        decision = EvolutionDecision(
            action=action,
            trigger=TriggerType.MANUAL,
            trigger_name="manual",
            confidence=1.0,
            params=params or {},
            reasoning="Manually triggered",
        )
        await self._emit(decision)
        return decision

    async def _control_loop(self) -> None:
        while self._running:
            try:
                decision = await self._evaluate()
                if decision and decision.confidence >= self.min_confidence:
                    await self._emit(decision)
            except Exception as e:
                logger.error("Control loop error: %s", e, exc_info=True)
            await asyncio.sleep(self.poll_interval)

    async def _evaluate(self) -> EvolutionDecision | None:
        candidates = []
        for name, cfg in self.triggers.items():
            if cfg.enabled:
                d = await self._evaluate_trigger(cfg)
                if d:
                    candidates.append(d)
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.confidence)

    async def _evaluate_trigger(self, cfg: TriggerConfig) -> EvolutionDecision | None:
        now = time.time()

        if cfg.trigger_type == TriggerType.CADENCE:
            if cfg.name == "cadence_train":
                if now - self._last_train_ts < cfg.interval_s:
                    return None
                if len(self._cumulative_reward) < cfg.min_trajectories:
                    return None
                return EvolutionDecision(
                    action=EvolutionAction.TRAIN_STEP,
                    trigger=TriggerType.CADENCE,
                    trigger_name=cfg.name,
                    confidence=0.8,
                    params={"interval_s": cfg.interval_s},
                    reasoning=f"Cadence: {cfg.interval_s}s elapsed, {len(self._cumulative_reward)} samples",
                )
            elif cfg.name == "harness_evolve":
                if now - self._last_harness_update_ts < cfg.harness_update_interval_s:
                    return None
                if len(self._cumulative_reward) < cfg.harness_min_trajectories:
                    return None
                return EvolutionDecision(
                    action=EvolutionAction.HARNESS_UPDATE,
                    trigger=TriggerType.CADENCE,
                    trigger_name=cfg.name,
                    confidence=0.7,
                    params={"harness_version": self._current_harness_version + 1},
                    reasoning="Harness evolve: cadence + enough samples",
                )

        elif cfg.trigger_type == TriggerType.REWARD_THRESH:
            if len(self._cumulative_reward) < cfg.reward_window:
                return None
            window = self._cumulative_reward[-cfg.reward_window:]
            mean = sum(window) / len(window)
            if mean >= cfg.reward_target:
                return EvolutionDecision(
                    action=EvolutionAction.TRAIN_STEP,
                    trigger=TriggerType.REWARD_THRESH,
                    trigger_name=cfg.name,
                    confidence=min(1.0, (mean - cfg.reward_target + 0.1) * 5),
                    params={"reward_target": cfg.reward_target, "observed_mean": mean},
                    reasoning=f"Reward: mean={mean:.3f} >= {cfg.reward_target}",
                )

        elif cfg.trigger_type == TriggerType.GRADIENT_STALE:
            if self._gradients_stale_since is None:
                return None
            stale_dur = now - self._gradients_stale_since
            staleness = min(1.0, stale_dur / 300.0)
            if staleness >= cfg.staleness_threshold:
                return EvolutionDecision(
                    action=EvolutionAction.WEIGHT_UPDATE,
                    trigger=TriggerType.GRADIENT_STALE,
                    trigger_name=cfg.name,
                    confidence=staleness,
                    params={"staleness": staleness, "duration_s": stale_dur},
                    reasoning=f"Stale: {staleness:.2f} >= {cfg.staleness_threshold}",
                )

        return None

    async def _emit(self, decision: EvolutionDecision) -> None:
        logger.info("Evolution: action=%s trigger=%s confidence=%.2f reason=%s",
                    decision.action.value, decision.trigger.value,
                    decision.confidence, decision.reasoning)
        for sub in self._subscribers:
            try:
                if asyncio.iscoroutinefunction(sub):
                    await sub(decision)
                else:
                    sub(decision)
            except Exception as e:
                logger.error("Subscriber error: %s", e)


# ── Harness Evolution ─────────────────────────

class HarnessEvolver:
    """Manages in-context harness evolution (system prompt, tools, few-shot).

    The harness is the agent's "context" — the system prompt, tool definitions,
    and few-shot examples. This module manages:
      - Harness versions (snapshots of the context)
      - A/B experiments (test harness variants against baseline)
    """

    def __init__(self):
        self._versions: list[dict] = []
        self._active_ab_experiments: dict[str, dict] = {}

    def snapshot(self, name: str, system_prompt: str, tools: list[dict], few_shot: list[dict]) -> int:
        """Save a harness version. Returns version number."""
        version = len(self._versions)
        self._versions.append({
            "version": version,
            "name": name,
            "system_prompt": system_prompt,
            "tools": tools,
            "few_shot": few_shot,
        })
        return version

    def get_version(self, version: int) -> dict | None:
        return self._versions[version] if 0 <= version < len(self._versions) else None

    def start_ab_experiment(
        self,
        experiment_id: str,
        control_version: int,
        treatment_version: int,
        traffic_split: float = 0.5,
    ) -> None:
        """Start an A/B experiment between two harness versions."""
        self._active_ab_experiments[experiment_id] = {
            "control_version": control_version,
            "treatment_version": treatment_version,
            "traffic_split": traffic_split,
            "control_metrics": [],
            "treatment_metrics": [],
            "started_at": time.time(),
        }

    def record_ab_result(self, experiment_id: str, version: int, reward: float) -> None:
        """Record a result for an A/B experiment arm."""
        exp = self._active_ab_experiments.get(experiment_id)
        if exp is None:
            return
        if version == exp["control_version"]:
            exp["control_metrics"].append(reward)
        elif version == exp["treatment_version"]:
            exp["treatment_metrics"].append(reward)

    def conclude_ab_experiment(self, experiment_id: str, confidence: float = 0.95) -> dict | None:
        """Conclude an A/B experiment and return results with statistical significance.

        Uses Welch's t-test approximation to compute if the difference is
        statistically significant at the given confidence level.
        """
        exp = self._active_ab_experiments.pop(experiment_id, None)
        if exp is None:
            return None
        ctrl = exp["control_metrics"]
        treat = exp["treatment_metrics"]
        ctrl_mean = self._mean(ctrl)
        treat_mean = self._mean(treat)
        ctrl_var = self._variance(ctrl, ctrl_mean)
        treat_var = self._variance(treat, treat_mean)

        # Welch's t-test statistic (very simplified — no z-table lookup)
        n_c, n_t = max(len(ctrl), 1), max(len(treat), 1)
        se = ((ctrl_var / n_c) + (treat_var / n_t)) ** 0.5 + 1e-8
        t_stat = (treat_mean - ctrl_mean) / se
        # Approximation: |t| > 1.96 ≈ p < 0.05 (two-tailed)
        significant = abs(t_stat) >= 1.96 and n_c >= 10 and n_t >= 10

        # Effect size (Cohen's d)
        pooled_std = (
            ((ctrl_var * (n_c - 1) + treat_var * (n_t - 1)) /
             max(n_c + n_t - 2, 1)) ** 0.5 + 1e-8
        )
        cohens_d = (treat_mean - ctrl_mean) / pooled_std

        return {
            "experiment_id": experiment_id,
            "control_mean": ctrl_mean,
            "treatment_mean": treat_mean,
            "control_n": len(ctrl),
            "treatment_n": len(treat),
            "control_variance": ctrl_var,
            "treatment_variance": treat_var,
            "t_statistic": t_stat,
            "cohens_d": cohens_d,
            "winner": "treatment" if treat_mean > ctrl_mean else "control",
            "statistically_significant": significant,
            "duration_s": time.time() - exp["started_at"],
        }

    @staticmethod
    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    @staticmethod
    def _variance(xs: list[float], mean: float) -> float:
        if len(xs) < 2:
            return 0.0
        return sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
