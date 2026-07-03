# AReaL 2.0 — Self-Evolving Agentic RL System (Hybrid Prototype)

> **Next-Generation Agentic Reinforcement Learning Systems Enable Self-Evolving Agents**
> arXiv: [2607.01120](https://arxiv.org/abs/2607.01120)
> Reference: [areal-project/AReaL](https://github.com/areal-project/AReaL)
> Original AReaL paper: [arXiv:2505.24298](https://arxiv.org/pdf/2505.24298) (Mei et al., 2025)

A CPU-runnable, end-to-end prototype of the **AReaL 2.0** architecture
implementing the three pillars from the paper — agent-oriented online
RL for self-evolving agents. The prototype ships with a **hybrid path**
that runs the full 4-tier microservice topology on a laptop; the
protocol types are adapter-loaded so real AReaL is preferred when
installed, local types are used otherwise.

## The Three Pillars

### Pillar I — Standardized Agent Trajectory Data Protocol
`areal_core/protocol.py`

Step-granularity RL learning signals (`token_logp`, reward, tool
calls) across **any** agent paradigm (OpenClaw, OpenAI Agents, Claude
SDK, Qwen Agent, ...):

```
req (client→gateway) → res / event (gateway→client)
StepSignal {
  step_index, token_logp, reward,
  tool_name, tool_args, tool_result,
  session_key, run_id, metadata
}
```

Wire format is robust to incoming strings: `__post_init__` coerces
`method="start_run"` (str) into a `RequestMethod` enum, and unknown
methods fall back to `START_RUN` with a warning rather than crashing
— the failure mode of real OpenAI-compatible clients.

### Pillar II — Enterprise-Grade Data Proxy
`data_proxy/data_proxy.py`

Converts real production workloads into governed learning substrates:

- **Multi-tenant session management** — `session_key` → `TrajectoryBuffer`
- **Step-granularity trajectory capture** — `capture_step(StepSignal)`
- **Governance rules** — `min_steps`, `max_steps`, `consent_filter`,
  `pII_redact` (email + phone), `reward_range` (filter out-of-range)
- **Trajectory export** with **advantage computation** — discounted
  cumulative reward, normalized
- **Online (live capture) and offline (replay) modes**
- **Online metrics emission** for the evolution control plane

In the 4-tier topology, the data proxy is its own process
(`agent_service/data_proxy_service.py`) and **owns session state** —
no single gateway or worker holds it. The router pins sessions to
data_proxy instances via the `hash` routing strategy.

### Pillar III — Unified Agent Evolution Control Plane
`evolution_control/evolution_control.py`

Automatically decides **when** to update policy weights or evolve the
in-context harness:

- **Rule-based triggers**: cadence, reward threshold, gradient
  staleness, quality score
- **Harness evolution**: system prompt, tool schema, few-shot examples
- **A/B experiments**: compare harness variants against baseline
- **Subscribers**: `TrainingWorker`, `WeightUpdateService`,
  `InferenceService` — receive `EvolutionDecision` events

The `HarnessEvolver` runs A/B experiments with **Welch's t-test** +
**Cohen's d** effect size for statistical significance.

## Architecture (cross-pillar data flow)

```
┌─────────────────────────────────────────────────────────────────┐
│                  Pillar III: Control Plane                       │
│   AgentEvolutionControlPlane — decides WHEN to evolve            │
│   (cadence / reward / gradient-stale / quality triggers)         │
└──────────┬──────────────┬─────────────────┬─────────────────────┘
           │              │                 │
           ▼              ▼                 ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐
│ Pillar II        │ │ Weight       │ │ Inference        │
│ DataProxy        │ │ UpdateSvc    │ │ Service          │
│ (trajectories +  │ │ (SHA256-     │ │ (mock in proto;  │
│  governance)     │ │  addressed   │ │  SGLang/vLLM in  │
│                  │ │  versions)   │ │  production)     │
└────────┬─────────┘ └──────┬───────┘ └────────┬─────────┘
         │                 │                   │
         ▼                 ▼                   ▼
┌─────────────────────────────────────────────────────────────────┐
│              Pillar I: Agent Service Gateway                    │
│   OpenClaw-compatible WebSocket/REST protocol                   │
│   Gateway ─ Router ─→ DataProxy ─ Worker (agent runner)         │
│   + OpenAI Chat Completions + OpenResponses bridges             │
└─────────────────────────────────────────────────────────────────┘
```

**Online / offline dual mode.** `DataProxy.online_mode=True` for live
capture from any agent paradigm; `online_mode=False` for replaying
recorded trajectories from logs (the `ReplayDataset` abstraction
handles this side).

## The 4-tier agent service topology

```
                        client
                          │
                          ▼
   ┌────────┐  HTTP  ┌────────┐  HTTP  ┌────────┐
   │gateway │───────▶│ router │───────▶│data_pro│
   │ +bridge│        │ (strat)│        │(session│
   └────────┘        └────────┘        │ state) │
                                       └────┬───┘
                                            │ HTTP
                                            ▼
                                       ┌────────┐
                                       │ worker │
                                       └────────┘
```

The `gateway` is OpenAI-shaped on the outside — any OpenAI SDK client
(OpenClaw, OpenAI Agents, Claude SDK in OpenAI mode, Qwen Agent) can
drive an AReaL-hosted agent by POSTing to `/v1/chat/completions` or
`/v1/responses` without modification.

The `router` selects which (data_proxy, worker) pair handles each
request, with strategies:

- `single` — for development (one pair)
- `round_robin` — cycles through pairs
- `hash` — sticky: same `session_key` → same pair (the affinity pin
  that decouples session lifetime from any single node)
- `load_aware` — picks the pair with the fewest active sessions

In **monolith mode** (the default for single-process use), all four
tiers run in one Python process and talk via in-process function
calls. The same code paths handle both modes.

### Self-evolution routing (paper Pillar I→II→III integration)

The paper's central integration primitive: a caller passes three
fields in the request metadata, and the agent service forwards them
through the chain so the worker's LLM calls flow through the
caller's own inference endpoint (e.g. an SGLang server backing the
agent's model):

```json
{
  "metadata": {
    "areal_inference": {
      "inf_base_url": "http://sglang:30000",
      "session_api_key": "sk-sess-...",
      "inf_model": "Qwen2-7B-Instruct"
    }
  }
}
```

The agent service itself **never talks to the training side** — it
just forwards these fields. The single source of truth for the
contract is `areal_compat.routing`:
- `extract_areal_inference(metadata)` — pulls the dict out
- `build_areal_inference(base_url, key, model)` — builds it
- `AREAL_INFERENCE_FIELDS` — the field name tuple

## Key Design Decisions

1. **Paradigm-agnostic** — The protocol (`protocol.py`) works with
   any agent SDK. Only requirement: the agent yields step events
   with `token_logp`.

2. **Content-addressed weights** — `WeightUpdateService` uses SHA256
   checksums to identify weight versions — no step-number coupling.
   Identical weights across two training runs get the same digest.

3. **Staged weight rollout** — Zero-downtime updates by updating
   replicas one-at-a-time with a brief stabilization pause. Rollback
   to a previous digest is a single op.

4. **Governance by default** — Every trajectory passes through the
   governance layer before export — PII redaction, consent check,
   reward validation. Rejected trajectories are tagged with
   `_rejected=True` + a `_rejection_reason` string, not silently
   dropped.

5. **Hybrid trigger system** — Rule-based triggers (cadence, reward
   threshold, gradient staleness) fire fast for latency-critical
   decisions; ML-based quality scoring handles strategic evolution.
   Subscribers can be sync or async (`inspect.iscoroutinefunction`
   branch).

6. **Offline / online dual mode** — `DataProxy.online_mode=True` for
   live capture; `online_mode=False` for replaying recorded
   trajectories from logs. Same code path applies governance either
   way.

## What this prototype demonstrates vs. production

| Feature | Prototype | Production (real AReaL 2.0) |
|---|---|---|
| **Trajectory protocol** | Step-level JSON dataclass | Distributed RPC (`areal.infra.rpc.rtensor.RTensor`) |
| **RL algorithms** | GRPO reference impl (1/9 variants) | GRPO/PPO/DAPO/REINFORCE/RLOO/LitePPO/DR-GRPO/GSPO/KPop/IcePop |
| **Inference** | Mock stub | SGLang / vLLM / Megatron |
| **Distributed training** | Single-process | FSDP2 / Megatron 5D parallel |
| **Storage** | In-memory dict | RocksDB / shared NFS |
| **Governance** | Rule-based | ML-based quality scorer + learned redaction |
| **Online mode** | Mock timers | Real client SDKs (OpenAI, Claude, OpenClaw, ...) |
| **Agent service topology** | 4-tier (gateway / router / data_proxy / worker) | 4-tier (same) |
| **OpenAI bridge** | `/v1/chat/completions` + `/v1/responses` | Same |
| **CLI** | `areal {run,ps,status,stop,logs}` | `areal {agent,inf,training} ...` (real AReaL has `agent`/`inf`/`training` sub-namespaces; prototype flattens to one) |

## Hybrid path

The `areal_compat/` package is an **adapter layer** that prefers real
AReaL when importable, falls back to local types when not. The
prototype runs end-to-end on a laptop with no real AReaL installed —
and the moment you `pip install areal-project` (or add the upstream
repo to `PYTHONPATH`), the adapter switches over.

```python
from areal_compat import (
    RequestFrame, ResponseFrame, EventFrame, StepSignal,
    RunStatus, RequestMethod, FRAME,
    HAS_REAL_AREAL, BACKEND,            # introspection
    extract_areal_inference,            # Pillar I→II→III seam
)

if HAS_REAL_AREAL:
    # You got the real upstream AReaL types
    ...
else:
    # You got the local CPU-runnable fallback
    ...
```

Resolution order (cached at import time):

1. `areal.v2.protocol` — AReaL 2.0 newest naming
2. `areal.api.protocol` — API-surface types
3. `areal.protocol` — original AReaL 1.x
4. `areal.types` — top-level types module
5. `areal_core.protocol` (local) — CPU-runnable fallback (always works)

See [`HYBRID.md`](./HYBRID.md) for the full adapter architecture and
migration path.

## Quick start

### Install

```bash
# Requirements: Python 3.11+, fastapi, uvicorn, pydantic, httpx
pip install -e .
```

### Run the monolith (single process, no setup)

```bash
python3 examples/integration_demo.py
```

Exercises all three pillars end-to-end on a fake workload. No
services, no subprocesses, no ports — just one process.

```bash
# Or start the gateway in one terminal and connect an OpenClaw-style
# agent in another:
python -c "
import asyncio
from data_proxy.data_proxy import DataProxy
from agent_service.gateway import run_gateway
dp = DataProxy()
asyncio.run(dp.start())
run_gateway(data_proxy=dp, port=8080)
"
python examples/openclaw_integration.py
```

### Run the 4-tier topology

> **The CLI invocation is `./areal <subcommand>`, not `./areal agent <subcommand>`.** Despite the help text reading `areal agent ...` (inherited from real AReaL's `areal` command design), the prototype's binary takes the subcommand directly.

```bash
# Spawn: 1 router + 1 gateway + 2 (data_proxy, worker) pairs
# (this command BLOCKS — drive it from another shell)
./areal run --service demo --num-pairs 2

# In another shell, with the service still running:

# Inspect
./areal ps --service demo

# Hit the OpenAI bridge
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"areal-agent","messages":[{"role":"user","content":"hi"}]}'

# Tail a component's logs (Ctrl-C to exit follow mode)
./areal logs --service demo -c gateway -f

# Stop everything (sends SIGTERM, then SIGKILL stragglers after --grace-period)
./areal stop --service demo
```

State lives in `~/.areal/<service>/`:
- `state.json` — component manifest with PIDs
- `<component>.log` — per-component stdout/stderr

#### All `./areal` subcommands

| Command | What it does | Key flags |
|---|---|---|
| `./areal run` | Spawn the topology, block until ready, then keep running | `--service`, `--num-pairs`, `--router-port`, `--gateway-port`, `--data-proxy-port`, `--worker-port`, `--ready-timeout` |
| `./areal ps` | List components of a service (one-shot table) | `--service` |
| `./areal status` | Same as `ps`, but with `--watch` for live polling | `--service`, `--watch`, `--watch-interval` |
| `./areal stop` | SIGTERM all components, then SIGKILL stragglers | `--service`, `--grace-period` (default 5.0s) |
| `./areal logs` | Print last N lines of a component's log; `-f` to follow | `--service`, `-c <name>`, `-f`, `--lines` (default 100) |

Component names: `router`, `gateway`, `data_proxy-0`, `data_proxy-1`, ..., `worker-0`, `worker-1` (matching the `ps` output).

### Run the smoke tests

```bash
python3 tests/test_hybrid_smoke.py
```

85 adversarial tests across 15 groups, runs in ~16s, exits 0.

## Status

| Phase | Status |
|---|---|
| Pillar I (protocol types + step-granularity trajectories) | ✅ |
| Pillar II (data proxy + governance + multi-tenant sessions) | ✅ |
| Pillar III (evolution control plane + harness A/B) | ✅ ahead of upstream |
| 4-tier agent service topology (gateway / router / data_proxy / worker) | ✅ at parity |
| OpenAI Chat Completions + OpenResponses bridge | ✅ at parity |
| `areal` CLI (`run` / `ps` / `status --watch` / `stop` / `logs`) | ✅ at parity |
| Self-evolution routing fields (`inf_base_url` / `session_api_key` / `inf_model`) | ✅ at parity |
| GRPO algorithm | ✅ 1/9 variants |
| Training service 4-tier (5D parallel partitioning) | 🔴 monolith |
| NCCL `awex` / FSDP / Megatron / SGLang weight transport | 🔴 |
| `areal inf` and `areal training` CLI subcommands | 🔴 |
| Slurm / Ray launchers | 🔴 |
| Hydra-style `cli_args.py` (3274 L in real AReaL) | 🔴 |
| 85-test adversarial smoke suite | ✅ |

See [`COMPARISON2.md`](./COMPARISON2.md) for the full severity-tagged
gap analysis and [`HYBRID.md`](./HYBRID.md) for the adapter-layer
architecture.

## What the prototype is ahead on

- **`AgentEvolutionControlPlane`** — the paper's Pillar III, not in
  upstream code yet
- **`HarnessEvolver` + statistical A/B** — Welch's t-test + Cohen's d
  on harness experiments, not in upstream
- **Governance pipeline** — PII redaction, consent filter, min/max
  steps, reward range, in the data proxy. Upstream has none of this
- **`RewardRegistry` plug-in pattern** — registry + spec objects,
  not in upstream
- **`ReplayDataset` abstraction** — replay datasets with synthetic
  generators, not in upstream
- **85-test adversarial smoke suite** — runs in <20s, catches the
  class of bug the paper-to-prototype skill warns about

## What the prototype is behind on (severity 🔴 high)

- **5D parallel partitioning** for the training service
- **NCCL `awex` peer-to-peer weight transport**
- **FSDP / Megatron / SGLang adapter skeletons** for weight update
- **LoRA path** in weight update
- **Training service 4-tier split** (still monolith)
- **Slurm / Ray launchers** for distributed deployment
- **`areal inf` and `areal training` CLI subcommands**
- **Hydra-style `cli_args.py`** (3274 L in real AReaL)

These are the items where the hybrid approach (run locally, plug
into real AReaL later) buys you less. The right move is to
**delegate to real AReaL** for the training/weight-update/cluster
infrastructure and keep the prototype's value on the **agent-service
side** + **Pillar III** + **governance** + **tests**.

## File Structure

```
areal2_proto/
├── areal_compat/                 # Hybrid path: real AReaL ↔ local adapter
│   ├── __init__.py               # Stable public API
│   ├── protocol_types.py         # Frame types probe + fallback
│   └── routing.py                # Self-evolution routing seam
│
├── areal_core/                   # Pillar I: Protocol
│   └── protocol.py               # StepSignal, Frame types (req/res/event)
│
├── data_proxy/                   # Pillar II: Data Proxy
│   └── data_proxy.py             # Governance + TrajectoryBuffer + DataProxy
│
├── evolution_control/            # Pillar III: Control Plane
│   └── evolution_control.py      # 4 triggers + HarnessEvolver (Welch's t)
│
├── agent_service/                # 4-tier agent service
│   ├── gateway.py                # FastAPI HTTP/WebSocket
│   ├── router.py                 # 4 routing strategies
│   ├── data_proxy_service.py     # data_proxy as FastAPI
│   ├── worker_service.py         # worker as FastAPI
│   ├── worker.py                 # In-process agent executor + step capture
│   └── bridge.py                 # OpenAI / OpenResponses bridges
│
├── training_service/             # RL algorithms
│   └── training_worker.py        # GRPO (clipped, importance ratio, GAE)
│
├── weight_update/                # Policy weight sync
│   └── sync.py                   # Content-addressed + staged rollout
│
├── inference_service/            # Model serving
│   └── server.py                 # OpenAI-compatible chat completions (mock)
│
├── dataset/                      # Replay datasets (offline mode)
│   └── replay.py                 # InMemory + Jsonl + synthetic_math_dataset
│
├── reward/                       # Pluggable rewards
│   └── reward_registry.py        # gsm8k, tool_use, length_penalty, code_exec
│
├── cli/                          # `./areal ...` CLI (5 subcommands)
│   ├── areal_cli.py              # argparse subcommands
│   ├── process_manager.py        # subprocess lifecycle + state files
│   ├── run_router.py             # entry point: router process
│   ├── run_gateway.py            # entry point: gateway process
│   ├── run_data_proxy.py         # entry point: data_proxy process
│   ├── run_worker.py             # entry point: worker process
│   └── __main__.py               # `python -m cli ...` entry
│
├── areal                         # top-level `areal` script
│
├── examples/                     # Runnable demos
│   ├── integration_demo.py       # Monolith: all 3 pillars, one process
│   ├── openclaw_integration.py   # OpenClaw-compatible WebSocket client
│   ├── training_loop_demo.py     # Full training loop with statistical A/B
│   └── hybrid_demo.py            # 4-tier topology end-to-end
│
├── tests/                        # Adversarial smoke suite (85 tests)
│   └── test_hybrid_smoke.py
│
├── COMPARISON-1.md               # Original audit + hybrid-path section
├── COMPARISON-2.md               # Fresh re-audit (severity-tagged)
├── HYBRID.md                     # Adapter architecture explainer
├── README.md                     # This file
└── pyproject.toml
```

## Dependencies

```
fastapi >= 0.115
uvicorn[standard] >= 0.30
pydantic >= 2.0
httpx (transitive via uvicorn[standard])
```

No GPU. No PyTorch. No real AReaL. Runs on any laptop.

## License

Apache-2.0. See file headers.

## References

- Paper: [arXiv:2607.01120](https://arxiv.org/abs/2607.01120) (Yan et al., 2026)
- Repo: [github.com/areal-project/AReaL](https://github.com/areal-project/AReaL)
- Original AReaL paper: [arXiv:2505.24298](https://arxiv.org/pdf/2505.24298) (Mei et al., 2025)
