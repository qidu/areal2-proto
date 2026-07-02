# SPDX-License-Identifier: Apache-2.0
"""Reward Function Registry — pluggable reward functions for RL fine-tuning.

The paper's Pillar II relies on a diverse set of reward signals:
  - Outcome-based (e.g., task success)
  - Process-based (e.g., partial credit for correct steps)
  - LLM-as-judge (e.g., GPT-4 scoring)
  - Tool-specific (e.g., code-execution success)

This registry lets you plug any reward function in via a name.
Real AReaL provides a richer set in `areal/reward/` (gsm8k, geometry3k, etc.).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("reward_registry")


@dataclass
class RewardSpec:
    """Specification for a reward function."""
    name: str
    fn: Callable[..., Any]
    is_async: bool = False
    is_per_step: bool = False  # if True, called per-step; else per-trajectory
    default_params: dict = field(default_factory=dict)


class RewardRegistry:
    """Pluggable reward function registry.

    Rewards can be:
      - synchronous: ``fn(trajectory, **params) -> float``
      - asynchronous: ``async fn(trajectory, **params) -> float``
      - per-step: ``fn(step, **params) -> float``
    """

    def __init__(self):
        self._specs: dict[str, RewardSpec] = {}
        self._call_counts: dict[str, int] = {}

    def register(self, spec: RewardSpec) -> None:
        if spec.name in self._specs:
            logger.warning("Overwriting reward: %s", spec.name)
        self._specs[spec.name] = spec
        logger.info("Registered reward: %s", spec.name)

    def register_spec(self, spec: RewardSpec) -> None:
        """Register a RewardSpec object."""
        self.register(spec)

    def register_fn(
        self,
        name: str,
        fn: Callable | None = None,
        is_async: bool = False,
        is_per_step: bool = False,
        spec: RewardSpec | None = None,
    ) -> None:
        """Register by name + function, or by pre-built RewardSpec.

        Two calling patterns:
          reg.register_fn("name", fn, is_async=True)
          reg.register_fn(spec=RewardSpec(name=..., fn=...))
          reg.register_fn(spec=make_gsm8k_reward())  # if name == spec.name
        """
        if spec is not None:
            self.register(spec)
            return
        if fn is None:
            raise TypeError("register_fn requires either fn=... or spec=...")
        self.register(RewardSpec(name=name, fn=fn, is_async=is_async,
                                 is_per_step=is_per_step))

    def get(self, name: str) -> RewardSpec | None:
        return self._specs.get(name)

    async def compute(
        self,
        name: str,
        trajectory: Any,
        **params: Any,
    ) -> float:
        """Compute a reward for a trajectory (or step)."""
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"Unknown reward: {name}")

        merged = {**spec.default_params, **params}
        self._call_counts[name] = self._call_counts.get(name, 0) + 1

        if spec.is_async:
            return await spec.fn(trajectory, **merged)
        else:
            # Run sync functions in a thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: spec.fn(trajectory, **merged))

    def stats(self) -> dict:
        return {"registered": list(self._specs.keys()),
                "call_counts": dict(self._call_counts)}


# ── Built-in Rewards ──────────────────────────

def make_gsm8k_reward() -> RewardSpec:
    """Math reasoning reward: extract numeric answer and compare to ground truth."""
    import re

    def score(trajectory: dict, ground_truth: float | None = None, **_) -> float:
        if ground_truth is None:
            ground_truth = trajectory.get("metadata", {}).get("ground_truth")

        # Pull the last assistant turn
        final = trajectory.get("final_message", "")
        if not final:
            steps = trajectory.get("steps", [])
            if steps:
                # Use last assistant content
                final = steps[-1].get("content", "")

        # Extract numbers (very basic)
        nums = re.findall(r"-?\d+\.?\d*", final)
        if not nums or ground_truth is None:
            return 0.0

        try:
            predicted = float(nums[-1])
            return 1.0 if abs(predicted - ground_truth) < 1e-3 else 0.0
        except (ValueError, TypeError):
            return 0.0

    return RewardSpec(name="gsm8k", fn=score, is_async=False)


def make_code_execution_reward() -> RewardSpec:
    """Code execution reward: 1 if the agent's code passes all tests, 0 otherwise."""

    async def score(trajectory: dict, test_cases: list = None, **_) -> float:
        code = trajectory.get("final_code", "")
        if not code or not test_cases:
            return 0.0
        # Stub: in real impl, would execute code + test in sandbox
        return 1.0 if "def " in code and "return" in code else 0.0

    return RewardSpec(name="code_exec", fn=score, is_async=True)


def make_length_penalty_reward() -> RewardSpec:
    """Reward that mildly penalizes excessive length (encourages conciseness)."""
    def score(trajectory: dict, target_length: int = 512, penalty: float = 0.001, **_) -> float:
        n_tokens = sum(len(s.get("token_ids", [])) for s in trajectory.get("steps", []))
        if n_tokens == 0:
            return 0.0
        over = max(0, n_tokens - target_length)
        return max(0.0, 1.0 - penalty * over)
    return RewardSpec(name="length_penalty", fn=score)


def make_tool_use_reward() -> RewardSpec:
    """Reward for using the right tool (process-based reward)."""

    def score(trajectory: dict, expected_tool: str | None = None, **_) -> float:
        steps = trajectory.get("steps", [])
        for step in steps:
            tool = step.get("tool_name")
            if expected_tool and tool == expected_tool:
                return 1.0
        return 0.0 if expected_tool else 0.5  # half-credit if no expectation
    return RewardSpec(name="tool_use", fn=score)
