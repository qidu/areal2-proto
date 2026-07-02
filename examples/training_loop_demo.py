"""End-to-end training loop demo using GRPO with the synthetic math dataset.

This is the "self-evolution" loop:
  1. Load synthetic trajectories (mock agent, ~60% accuracy)
  2. Train a few GRPO steps
  3. Watch the synthetic policy get a bit "better" via the gradient signal
  4. Publish updated weights, transition a control plane decision
"""

import asyncio
import logging
import random
import sys
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dataset import InMemoryReplayDataset, TrajectoryRecord, synthetic_math_dataset
from training_service.training_worker import TrainingWorker, TrainingWorkerConfig, GRPO
from weight_update.sync import WeightUpdateService
from evolution_control.evolution_control import (
    AgentEvolutionControlPlane, TriggerConfig,
    TriggerType, EvolutionAction, EvolutionDecision,
)
from data_proxy.data_proxy import DataProxy
from areal_core.protocol import StepSignal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("training_demo")


async def main():
    print("=" * 70)
    print("🧠 AReaL 2.0 — Self-Evolution Training Loop Demo")
    print("=" * 70)

    # ── Pillar II: DataProxy (live mode) ─────────────────────
    print("\n[1] Setting up DataProxy...")
    dp = DataProxy(
        online_mode=True,
        governance_rules=[],
    )
    await dp.start()
    print("    ✓ DataProxy online")

    # ── Generate synthetic trajectories into the proxy ────────
    print("\n[2] Generating 50 synthetic trajectories through DataProxy...")
    r = random.Random(42)
    n_sessions = 50
    for i in range(n_sessions):
        sk = f"traj-{i:03d}"
        dp.create_session(sk, metadata={"source": "synthetic_math", "problem_id": i})

        is_correct = r.random() < 0.6
        n_steps = r.randint(3, 8)
        for step_idx in range(n_steps):
            is_terminal = step_idx == n_steps - 1
            # Correct trajectories tend to have better token_logp
            base_logp = r.uniform(-1.0, -0.3) if is_correct else r.uniform(-2.0, -0.8)
            step = StepSignal(
                step_index=step_idx,
                token_logp=base_logp,
                token_ids=list(range(r.randint(8, 30))),
                reward=1.0 if (is_terminal and is_correct) else 0.0,
                is_terminal=is_terminal,
                session_key=sk,
                run_id=f"run-{i:03d}",
                metadata={"is_correct": is_correct},
            )
            dp.capture_step(step)

    # Export all as training-ready
    print("\n[3] Exporting trajectories to training buffers...")
    trajectories = []
    for i in range(n_sessions):
        sk = f"traj-{i:03d}"
        exp = dp.export_session(sk, remove=True)
        if exp:
            trajectories.append({
                "steps": exp["steps"],
                "rewards": exp["rewards"],
                "metadata": exp["metadata"],
            })
    print(f"    ✓ Exported {len(trajectories)} trajectories")

    # ── Pillar III: Control plane ────────────────────────────
    print("\n[4] Setting up EvolutionControlPlane...")
    cp = AgentEvolutionControlPlane(
        triggers=[
            TriggerConfig(name="cadence", trigger_type=TriggerType.CADENCE,
                          interval_s=2.0, min_trajectories=8),
        ],
        poll_interval_s=1.0,
    )

    decisions = []
    def on_decision(d):
        decisions.append(d)
        print(f"   🎯 Trigger: {d.action.value} ({d.trigger_name}) conf={d.confidence:.2f} — {d.reasoning}")
    cp.subscribe(on_decision)
    await cp.start()

    # ── Training worker + GRPO ───────────────────────────────
    print("\n[5] Setting up GRPO training worker...")
    algo = GRPO(beta=0.04, eps=0.2, gamma=1.0, use_clipping=True)
    worker = TrainingWorker(TrainingWorkerConfig(
        algorithm="grpo", batch_size=8, epochs_per_step=1,
    ))
    worker.set_algorithm(algo)

    loss_history = []
    async def metrics_cb(m):
        loss_history.append((m["step"], m["loss"], m["mean_reward"]))
        if m["step"] % 5 == 0:
            print(f"   step {m['step']:3d}: loss={m['loss']:.4f}  mean_reward={m['mean_reward']:.3f}  "
                  f"kl={m.get('kl_divergence', 0):.4f}  tokens={m.get('total_tokens', 0)}")
    worker.config.metrics_callback = metrics_cb

    # ── Run a training loop ───────────────────────────────────
    print("\n[6] Running training loop (manual trigger → 5 GRPO steps)...")
    print("    " + "-" * 60)

    await cp.trigger_manual(
        EvolutionAction.TRAIN_STEP,
        params={"source": "training_loop_demo"},
    )

    # Several training rounds
    for round_idx in range(5):
        # Sample a batch
        batch = random.sample(trajectories, k=min(8, len(trajectories)))
        loss = await worker.receive_trajectories(batch)
        cp.record_training_done(step=worker._step, loss=loss)

    # ── Pillar III: Weight update ─────────────────────────────
    print(f"\n[7] Publishing weight updates...")
    wus = WeightUpdateService(rollout_strategy="immediate")
    loaded_versions = []
    wus.register_load_callback(lambda rid, snap: loaded_versions.append(snap.version))
    wus.register_replica("replica-0")

    # Each training "step" can produce a new weight version
    for step in [1, 2, 3]:
        weight_bytes = f"step_{worker._step}_round_{step}".encode() * 100
        await wus.publish_weights(
            version=step,
            step=worker._step * step,
            weight_bytes=weight_bytes,
            metadata={"loss": loss_history[-1][1] if loss_history else 0},
        )
    await wus.rollout(target_version=3)
    print(f"    ✓ Loaded versions: {loaded_versions}")
    print(f"    ✓ Final weight version: {wus.get_current_version()}")
    print(f"    ✓ Replicas: {wus.get_replica_status()}")

    # ── Final summary ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("📊 Training summary")
    print("=" * 70)
    print(f"   Trajectories used: {len(trajectories)}")
    print(f"   Training steps completed: {worker._step}")
    print(f"   Mean final reward (last batch): {loss_history[-1][2] if loss_history else 'N/A':.3f}"
          if loss_history else "")
    print(f"   Decisions emitted by control plane: {len(decisions)}")
    print(f"   Weight versions published: {len(wus._versions)}")

    # Statistical A/B harness experiment
    print(f"\n[8] Bonus: A/B harness experiment with statistical significance...")
    from evolution_control.evolution_control import HarnessEvolver
    he = HarnessEvolver()
    v0 = he.snapshot("baseline", "You are helpful.", [{"name": "search"}], [])
    v1 = he.snapshot("concise", "You are helpful AND concise.", [{"name": "search"}], [])
    he.start_ab_experiment("exp-demo", control_version=v0, treatment_version=v1)

    # Quick redo with explicit
    he2 = HarnessEvolver()
    v0 = he2.snapshot("baseline", "You are helpful.", [{"name": "search"}], [])
    v1 = he2.snapshot("concise", "You are helpful AND concise.", [{"name": "search"}], [])
    he2.start_ab_experiment("exp-demo", control_version=v0, treatment_version=v1)
    rng = random.Random(7)
    for _ in range(100):
        he2.record_ab_result("exp-demo", v0, rng.uniform(0.4, 0.65))
        he2.record_ab_result("exp-demo", v1, rng.uniform(0.65, 0.85))
    result = he2.conclude_ab_experiment("exp-demo")
    print(f"    → Winner: {result['winner']}")
    print(f"    → Control mean: {result['control_mean']:.3f}  Treatment mean: {result['treatment_mean']:.3f}")
    print(f"    → Welch's t: {result['t_statistic']:.3f}  Cohen's d: {result['cohens_d']:.3f}")
    print(f"    → Statistically significant: {result['statistically_significant']}")

    await cp.stop()
    await dp.stop()

    print("\n🎉 Training loop demo complete!")


if __name__ == "__main__":
    asyncio.run(main())
