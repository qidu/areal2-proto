# SPDX-License-Identifier: Apache-2.0
"""Integration Demo: AReaL 2.0 — All Three Pillars.

Demonstrates the complete self-evolution loop:
  Pillar I: Standardized trajectory protocol (step-level token logprobs)
  Pillar II: Data proxy with governance
  Pillar III: Evolution control plane

Usage:
  python examples/integration_demo.py
"""

from __future__ import annotations

import asyncio
import logging
import random
import time

from data_proxy.data_proxy import DataProxy, GovernanceRule
from evolution_control.evolution_control import (
    AgentEvolutionControlPlane, TriggerConfig,
    EvolutionAction, TriggerType, EvolutionDecision,
)
from weight_update.sync import WeightUpdateService
from inference_service.server import InferenceServer, MockInferenceEngine
from areal_core.protocol import StepSignal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("demo")


async def evolution_subscriber(decision: EvolutionDecision):
    logger.info("Evolution decision: %s (confidence=%.2f) — %s",
                decision.action.value, decision.confidence, decision.reasoning)
    if decision.action == EvolutionAction.TRAIN_STEP:
        logger.info("  → Would trigger training step")
    elif decision.action == EvolutionAction.HARNESS_UPDATE:
        logger.info("  → Would update in-context harness to version %s",
                    decision.params.get("harness_version"))
    elif decision.action == EvolutionAction.WEIGHT_UPDATE:
        logger.info("  → Would publish weight update")


async def main():
    logger.info("=" * 60)
    logger.info("AReaL 2.0 — Integration Demo")
    logger.info("=" * 60)

    # ── Pillar II: DataProxy ─────────────────────────
    dp = DataProxy(
        online_mode=True,
        session_ttl_s=3600,
        governance_rules=[
            GovernanceRule(name="min_steps", params={"min": 2}),
            GovernanceRule(name="max_steps", params={"max": 256}),
            GovernanceRule(name="pII_redact", params={"fields": ["tool_args", "tool_result"]}),
        ],
    )
    await dp.start()

    # ── Pillar III: Evolution Control Plane ──────────
    cp = AgentEvolutionControlPlane(
        triggers=[
            TriggerConfig(name="cadence_train", trigger_type=TriggerType.CADENCE,
                          interval_s=5.0, min_trajectories=4),
            TriggerConfig(name="reward_above_threshold", trigger_type=TriggerType.REWARD_THRESH,
                          reward_target=0.7, reward_window=4),
        ],
        poll_interval_s=2.0,
        min_confidence=0.5,
    )
    cp.subscribe(evolution_subscriber)
    await cp.start()

    # ── Weight Update + Inference ─────────────────────
    wus = WeightUpdateService(rollout_strategy="immediate")
    engine = MockInferenceEngine(model_name="Qwen/Qwen2-7B-Instruct")
    wus.register_load_callback(lambda rid, snap: engine.load_weights(snap.version))
    wus.register_replica("replica-0")

    # ── Simulate Agent Sessions ────────────────────────
    logger.info("\n--- Simulating 8 agent sessions ---")
    for i in range(8):
        sk = f"session-{i:03d}"
        rid = f"run-{i:03d}"
        dp.create_session(sk, metadata={"user_id": f"user_{i % 3}"})

        for si in range(5):
            is_terminal = si == 4
            reward = random.uniform(0.8, 1.0) if is_terminal else 0.0
            step = StepSignal(
                step_index=si,
                token_logp=random.uniform(-2.0, -0.1),
                token_ids=[random.randint(100, 50000) for _ in range(10)],
                reward=reward,
                is_terminal=is_terminal,
                tool_name="search" if si == 2 else None,
                tool_args={"query": "test"} if si == 2 else None,
                tool_result="Search result" if si == 2 else None,
                session_key=sk,
                run_id=rid,
                metadata={"model": "Qwen2-7B"},
            )
            dp.capture_step(step)

        # Feed metrics to control plane
        cp.ingest_metrics(dp.get_metrics())
        logger.info("Session %s: %d steps, mean_reward=%.3f",
                    sk, len(dp._sessions[sk].steps),
                    sum(dp._sessions[sk].rewards) / max(len(dp._sessions[sk].rewards), 1))
        await asyncio.sleep(0.3)

    # ── Simulate Training & Weight Update ──────────────
    logger.info("\n--- Simulating training step + weight publish ---")
    weight_bytes = b"mock_weight_data_v1" * 1000
    snap = await wus.publish_weights(version=1, step=100, weight_bytes=weight_bytes,
                                      metadata={"algorithm": "GRPO"})
    await wus.rollout(target_version=1)
    cp.record_training_done(step=100, loss=0.234)
    cp.record_gradient_staleness(0.0)

    # ── Export trajectories ────────────────────────────
    logger.info("\n--- Exporting sample trajectories ---")
    for sk in ["session-000", "session-001"]:
        traj = dp.export_session(sk, remove=True)
        if traj:
            logger.info("Exported session %s: %d steps (rejected=%s)",
                        sk, len(traj["steps"]), traj.get("_rejected", False))

    # ── Final State ───────────────────────────────────
    logger.info("\n--- Final State ---")
    logger.info("DataProxy metrics: %s", dp.get_metrics())
    logger.info("WeightUpdate: version=%d replicas=%s",
                wus.get_current_version(), wus.get_replica_status())

    # ── Shutdown ──────────────────────────────────────
    await cp.stop()
    await dp.stop()

    logger.info("\nDemo complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
