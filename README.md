# AReaL 2.0 — Self-Evolving Agentic RL System (Prototype)

> **Next-Generation Agentic Reinforcement Learning Systems Enable Self-Evolving Agents**
> arXiv: [2607.01120](https://arxiv.org/abs/2607.01120)

This is a prototype implementation of the three pillars described in the paper, instantiating the agent-oriented online RL loop for self-evolving agents — building on AReaL 2.0 (`areal/v2/` from https://github.com/areal-project/AReaL).

## The Three Pillars

### Pillar I — Standardized Agent Trajectory Data Protocol
`areal_core/protocol.py`

Step-granularity RL learning signals (`token_logp`, reward, tool calls) across **any** agent paradigm (OpenClaw, OpenAI Agents, Claude SDK, Qwen Agent, ...):

```
req (client→gateway) → res / event (gateway→client)
StepSignal { step_index, token_logp, reward, tool_name, tool_args, tool_result, ... }
```

### Pillar II — Enterprise-Grade Data Proxy
`data_proxy/data_proxy.py`

Converts real production workloads into governed learning substrates:
- Multi-tenant session management
- Step-granularity trajectory capture
- Governance rules: PII redaction, consent filtering, reward range, min/max steps
- Trajectory export with advantage computation (returns ready-to-train data)
- Online (live capture) and offline (replay) modes

### Pillar III — Unified Agent Evolution Control Plane
`evolution_control/evolution_control.py`

Automatically decides **when** to update policy weights or evolve the in-context harness:
- **Rule-based triggers**: cadence, reward threshold, gradient staleness, quality score
- **Harness evolution**: system prompt, tool schema, few-shot examples
- **A/B experiments**: compare harness variants against baseline
- Subscribers: TrainingWorker, WeightUpdateService, InferenceService

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                  Pillar III: Control Plane                  │
│   (EvolutionControlPlane — decides WHEN to evolve)          │
└──────────┬──────────────┬─────────────────┬────────────────┘
           │              │                 │
           ▼              ▼                 ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐
│ Pillar II        │ │ Weight       │ │ Inference         │
│ DataProxy        │ │ UpdateSvc    │ │ Service           │
│ (trajectories)   │ │ (weights)    │ │ (serve + reload)  │
└────────┬─────────┘ └──────┬───────┘ └────────┬──────────┘
         │                 │                  │
         ▼                 ▼                  ▼
┌────────────────────────────────────────────────────────────┐
│           Pillar I: Agent Service Gateway                   │
│   (WebSocket/REST — OpenClaw-compatible protocol)          │
│   Gateway ─ Router ─→ DataProxy ─ Worker (agent)          │
└────────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
# Install minimal dependencies
pip install fastapi uvicorn websockets pydantic

# Run the end-to-end integration demo (no servers needed)
python examples/integration_demo.py

# Start the agent gateway in one terminal
python -c "
import asyncio
from data_proxy.data_proxy import DataProxy
from agent_service.gateway import run_gateway
dp = DataProxy()
asyncio.run(dp.start())
run_gateway(data_proxy=dp, port=8080)
"

# Connect an OpenClaw-style agent in another terminal
python examples/openclaw_integration.py
```

## File Structure

```
areal2_proto/
├── areal_core/                   # Pillar I: Protocol
│   ├── __init__.py
│   └── protocol.py               # StepSignal, Frame types (req/res/event)
├── data_proxy/                   # Pillar II: Data Proxy
│   ├── __init__.py
│   └── data_proxy.py             # Governance + TrajectoryBuffer
├── evolution_control/            # Pillar III: Control Plane
│   ├── __init__.py
│   └── evolution_control.py      # 4 triggers + HarnessEvolver (Welch's t)
├── agent_service/                # Pillar I: Gateway + Worker
│   ├── __init__.py
│   ├── gateway.py                # FastAPI HTTP/WebSocket
│   └── worker.py                 # Agent executor + step capture
├── training_service/             # RL algorithms
│   ├── __init__.py
│   └── training_worker.py        # GRPO (clipped, importance ratio, GAE)
├── weight_update/                # Policy weight sync
│   ├── __init__.py
│   └── sync.py                   # Content-addressed + staged rollout
├── inference_service/            # Model serving
│   ├── __init__.py
│   └── server.py                 # OpenAI-compatible chat completions
├── dataset/                      # Replay datasets (offline mode)
│   ├── __init__.py
│   └── replay.py                 # InMemory + Jsonl + synthetic_math_dataset
├── reward/                       # Pluggable rewards
│   ├── __init__.py
│   └── reward_registry.py        # gsm8k, tool_use, length_penalty, code_exec
├── examples/
│   ├── integration_demo.py       # End-to-end (no servers)
│   ├── openclaw_integration.py   # OpenClaw-compatible WebSocket client
│   └── training_loop_demo.py     # Full training loop with statistical A/B
├── pyproject.toml
└── README.md
```

## Key Design Decisions

1. **Paradigm-agnostic** — The protocol (`protocol.py`) works with any agent SDK. Only requirement: the agent yields step events with `token_logp`.

2. **Content-addressed weights** — `WeightUpdateService` uses SHA256 checksums to identify weight versions — no step-number coupling.

3. **Staged weight rollout** — Zero-downtime updates by updating replicas one-at-a-time with a brief stabilization pause.

4. **Governance by default** — Every trajectory passes through the governance layer before export — PII redaction, consent check, reward validation.

5. **Hybrid trigger system** — Rule-based triggers fire fast for latency-critical decisions; ML-based quality scoring handles strategic evolution.

6. **Offline / online dual mode** — `DataProxy.online_mode=True` for live capture; `False` for replaying recorded trajectories from logs.

## What This Prototype Demonstrates vs. Production

| Feature                | Prototype                              | Production (real AReaL 2.0)                        |
|------------------------|----------------------------------------|------------------------------------------------------|
| Trajectory protocol    | Step-level JSON dataclass              | Distributed RPC (`areal.infra.rpc.rtensor.RTensor`)  |
| RL algorithms          | GRPO reference impl                    | GRPO/PPO/DAPO/REINFORCE/RLOO/LitePPO/DR-GRPO/GSPO   |
| Inference              | Mock stub                              | SGLang / vLLM / Megatron                              |
| Distributed training   | Single-process                         | FSDP2 / Megatron 5D parallel                         |
| Storage                | In-memory dict                         | RocksDB / shared NFS                                  |
| Governance             | Rule-based                             | ML-based quality scorer + learned redaction          |
| Online mode            | Mock timers                            | Real client SDKs (OpenAI, Claude, OpenClaw, ...)     |

## References

- Paper: https://arxiv.org/abs/2607.01120 (Yan et al., 2026)
- Repo: https://github.com/areal-project/AReaL
- Original AReaL paper: https://arxiv.org/pdf/2505.24298 (Mei et al., 2025)
