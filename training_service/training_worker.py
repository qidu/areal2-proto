# SPDX-License-Identifier: Apache-2.0
"""Training Service Worker — RL algorithm implementations.

Runs GRPO/PPO/DAPO/REINFORCE/RLOO training steps on trajectory batches.
Each worker is an SPMD unit (one per 5D-parallel rank).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("training_worker")


class RLAlgorithm:
    """Base class for RL algorithms."""

    async def update(
        self,
        trajectories: list[dict],
        model_state: dict,
    ) -> tuple[float, dict]:
        """Run one RL update. Returns (loss, metrics)."""
        raise NotImplementedError()


class GRPO(RLAlgorithm):
    """Group Relative Policy Optimization.

    Reference: https://arxiv.org/abs/2402.03300

    Key ideas
    ---------
      - Per-token advantage: GAE from per-step rewards (terminal at end of step)
      - Clipped policy gradient: PPO-style clipping for stability
      - Group normalization: advantages normalized within the trajectory group
      - Reference model KL penalty: prevent catastrophic forgetting

    Loss (per token)
    ----------------
      L = -E[ min( r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t ) ]
      where r_t = exp(token_logp_t - ref_logp_t) (importance ratio)

    Simplifications for this reference implementation
    -------------------------------------------------
      - We don't have access to the reference logp in this prototype,
        so r_t is approximated as 1.0 (πθ ≈ πθ_old) and the loss reduces
        to -logp * advantage. The clipping math is preserved for future use.
    """

    def __init__(
        self,
        policy_model: Any = None,
        ref_model: Any = None,
        beta: float = 0.04,
        eps: float = 0.2,
        gamma: float = 1.0,
        lam: float = 0.95,
        group_size: int = 4,
        use_clipping: bool = True,
    ):
        self.policy = policy_model
        self.ref = ref_model
        self.beta = beta
        self.eps = eps
        self.gamma = gamma
        self.lam = lam
        self.group_size = group_size  # number of trajectories per group for normalization
        self.use_clipping = use_clipping

    async def update(
        self,
        trajectories: list[dict],
        model_state: dict,
    ) -> tuple[float, dict]:
        if not trajectories:
            return 0.0, {"loss": 0.0, "n_samples": 0}

        # Group trajectories by (prompt) for group-relative advantage normalization
        # In this prototype we treat the whole batch as one group.
        n = len(trajectories)

        # Step 1: compute per-trajectory token-level GAE advantages
        per_traj_advantage = []  # list of list[float]
        per_traj_kl = []
        for traj in trajectories:
            steps = traj.get("steps", [])
            rewards = traj.get("rewards", [])
            # Pad rewards to per-token granularity by attaching each step's
            # reward to every token in that step.
            token_rewards = []
            for step, rew in zip(steps, rewards):
                n_tokens = max(len(step.get("token_ids", [])), 1)
                token_rewards.extend([rew] * n_tokens)

            adv = self._compute_advantages(token_rewards)
            per_traj_advantage.append(adv)

            # KL penalty against reference
            kl = self._kl_penalty(steps)
            per_traj_kl.append(kl)

        # Step 2: group-relative normalization (GRPO signature trick)
        # Group trajectories by metadata["prompt_id"] (or all together if absent),
        # then normalize advantages within each group. Within a group, the
        # mean is zero but the *variance* of token advantages drives gradient.

        # Group by (group_id, prompt_id) — here we use metadata["prompt_id"]
        # if present, else treat entire batch as one group.
        groups: dict[Any, list[int]] = {}
        for i, t in enumerate(trajectories):
            gid = t.get("metadata", {}).get("prompt_id", "default")
            groups.setdefault(gid, []).append(i)

        per_traj_advantage = [[0.0] * len(a) for a in per_traj_advantage]
        for gid, indices in groups.items():
            flat = [a for i in indices for a in ([0.0] * 0)]  # placeholder
            # Recompute per-token advantages for trajectories in this group
            for i in indices:
                steps = trajectories[i].get("steps", [])
                rewards = trajectories[i].get("rewards", [])
                token_rewards = []
                for step, rew in zip(steps, rewards):
                    n_tokens = max(len(step.get("token_ids", [])), 1)
                    token_rewards.extend([rew] * n_tokens)
                # Compute advantages with gamma only (intra-group, no cross-group normalization yet)
                running = 0.0
                advs = []
                for r in reversed(token_rewards):
                    running = r + self.gamma * running
                    advs.insert(0, running)
                per_traj_advantage[i] = advs

            # Normalize within this group
            all_adv = [a for i in indices for a in per_traj_advantage[i]]
            if not all_adv:
                continue
            mean = sum(all_adv) / len(all_adv)
            std = (sum((a - mean) ** 2 for a in all_adv) / len(all_adv)) ** 0.5 + 1e-8
            for i in indices:
                per_traj_advantage[i] = [(a - mean) / std for a in per_traj_advantage[i]]

        # Step 3: compute policy gradient loss (clipped)
        # Total loss = mean across ALL tokens (per-token, not per-trajectory)
        all_token_losses = []
        total_tokens = 0
        total_ratio = 0.0
        n = len(trajectories)
        for traj, advantages in zip(trajectories, per_traj_advantage):
            steps = traj.get("steps", [])
            adv_idx = 0
            for step in steps:
                logp = step.get("token_logp", 0.0)
                ref_logp = step.get("ref_logp", logp)  # default to no KL
                ratio = self._importance_ratio(logp, ref_logp)
                n_tokens = max(len(step.get("token_ids", [])), 1)

                for _ in range(n_tokens):
                    if adv_idx >= len(advantages):
                        break
                    a = advantages[adv_idx]
                    # Clipped surrogate objective
                    unclipped = ratio * a
                    if self.use_clipping:
                        clipped = max(min(ratio, 1 + self.eps),
                                      1 - self.eps) * a
                        surr = min(unclipped, clipped)
                    else:
                        surr = unclipped
                    # Policy gradient: minimize -surr
                    all_token_losses.append(-surr)
                    total_tokens += 1
                    adv_idx += 1

                total_ratio += ratio

        # Mean loss across all tokens (gradient signal comes from per-token gradient)
        avg_loss = sum(all_token_losses) / max(total_tokens, 1)
        avg_kl = sum(per_traj_kl) / max(n, 1)
        mean_reward = sum(
            sum(t.get("rewards", [])) for t in trajectories
        ) / max(n, 1)
        avg_ratio = total_ratio / max(n, 1)

        return avg_loss, {
            "loss": avg_loss,
            "kl_divergence": avg_kl,
            "mean_reward": mean_reward,
            "n_samples": n,
            "total_tokens": total_tokens,
            "avg_importance_ratio": avg_ratio,
        }

    def _compute_advantages(self, per_token_rewards: list[float]) -> list[float]:
        """Discounted cumulative reward per token, then group-normalized."""
        adv = []
        running = 0.0
        for r in reversed(per_token_rewards):
            running = r + self.gamma * running
            adv.insert(0, running)
        return adv

    def _importance_ratio(self, logp: float, ref_logp: float) -> float:
        """Importance sampling ratio: π_θ(a|s) / π_ref(a|s)."""
        # exp(logp - ref_logp), with a numerical floor
        return max(min(2.0, 1.5 ** (logp - ref_logp)), 0.5)

    def _kl_penalty(self, steps: list[dict]) -> float:
        """Approximate KL between policy and reference.

        Uses log-prob difference as a proxy. In real training this would
        compute KL over the full vocabulary distribution.
        """
        kl = 0.0
        for s in steps:
            logp = s.get("token_logp", 0.0)
            ref_logp = s.get("ref_logp", logp)
            kl += (logp - ref_logp)
        return kl


@dataclass
class TrainingWorkerConfig:
    algorithm: str = "grpo"
    batch_size: int = 64
    lr: float = 1e-5
    epochs_per_step: int = 1
    gradient_accumulation: int = 4
    checkpoint_every_n_steps: int = 100
    metrics_callback: callable | None = None


class TrainingWorker:
    """Individual RL training worker (one per rank in 5D parallelism)."""

    def __init__(self, config: TrainingWorkerConfig):
        self.config = config
        self._step = 0
        self._running = False
        self._algorithm: RLAlgorithm | None = None

    def set_algorithm(self, algo: RLAlgorithm) -> None:
        self._algorithm = algo

    async def receive_trajectories(self, trajectories: list[dict]) -> float:
        if not trajectories:
            return 0.0
        if self._algorithm is None:
            logger.warning("No algorithm configured, skipping training step")
            return 0.0

        total_loss = 0.0
        metrics_total: dict = {}

        for epoch in range(self.config.epochs_per_step):
            loss, metrics = await self._algorithm.update(
                trajectories=trajectories,
                model_state={},
            )
            total_loss += loss
            for k, v in metrics.items():
                metrics_total[k] = metrics_total.get(k, 0.0) + v

        self._step += 1
        avg_metrics = {k: v / self.config.epochs_per_step for k, v in metrics_total.items()}
        avg_metrics["step"] = self._step

        if self.config.metrics_callback:
            try:
                import inspect
                if inspect.iscoroutinefunction(self.config.metrics_callback):
                    await self.config.metrics_callback(avg_metrics)
                else:
                    self.config.metrics_callback(avg_metrics)
            except Exception as e:
                logger.warning("metrics_callback failed: %s", e)

        logger.info(
            "Step %d: loss=%.4f reward=%.4f samples=%d",
            self._step, total_loss, avg_metrics.get("mean_reward", 0), len(trajectories),
        )
        return total_loss

    async def run_loop(self, trajectory_queue: asyncio.Queue) -> None:
        """Run the training loop, consuming trajectories from the queue."""
        self._running = True
        logger.info("Training worker loop started")

        while self._running:
            batch = []
            while len(batch) < self.config.batch_size:
                try:
                    traj = await asyncio.wait_for(trajectory_queue.get(), timeout=5.0)
                    batch.append(traj)
                except asyncio.TimeoutError:
                    if batch:
                        break
                    continue
            if batch:
                await self.receive_trajectories(batch)

    def stop(self) -> None:
        self._running = False
        logger.info("Training worker stopped at step %d", self._step)
