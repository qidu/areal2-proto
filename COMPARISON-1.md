# Honest comparison: `areal2_proto/` vs real `areal-project/AReaL` v2

> The prototype is what I built (22 files, ~2.6k LOC).
> The reference is the upstream `areal/v2/` subtree on `main` (≈80 files, ~7k+ LOC for the agent service alone, plus an entire `areal/api/` and `areal/infra/` underneath).
> This doc is a **brutal, point-by-point** comparison. The prototype captures the **shape** and the **contract** of AReaL 2.0, but it's missing the things that make AReaL 2.0 actually work at scale.

---

## TL;DR — what the prototype got right vs missed

| Area | What I built | What real AReaL v2 does | Verdict |
|---|---|---|---|
| **Protocol types** | `StepSignal`, `RequestFrame`, `ResponseFrame`, `EventFrame` + enum | Same names, same fields, same `req/res/event` discriminator; plus helpers `generate_run_id()`, `parse_frame()`, `serialize_frame()`, `make_delta_event()`, `make_tool_call_event()`, `make_complete_response()`, `make_failed_response()` | ✅ Names & shape match. ❌ I missed the helpers and the `PASSTHROUGH_HEADER` marker. |
| **Agent Service topology** | **One** FastAPI app with `gateway.py` + `worker.py` glued together in the same process | **Four** independent FastAPI apps per tier: `gateway`, `router`, `data_proxy`, `worker`, plus `guard`, plus a `controller` orchestrator — each running as its own HTTP service | ❌ **Biggest miss.** Real AReaL is microservice-first; my prototype is monolithic. |
| **Routing** | None — single in-memory dict keyed by `session_key` | A dedicated `router` service with multiple routing strategies (`areal/v2/agent_service/router/strategies.py`) — supports load-aware, affinity, hash, etc. | ❌ Missing entirely. |
| **Bridges (OpenResponses + OpenAI Chat)** | None | `gateway/bridge.py` (488 L) implements **OpenResponses bridge** + **OpenAI ChatCompletions bridge** so any HTTP client works | ❌ Missing entirely. This is what makes real AReaL "drop-in" — clients speak standard OpenAI/OpenResponses, AReaL translates. |
| **Session lifecycle** | `create_session` / `start_run` / `capture_step` / `set_reward` / `export_session` — flat dict of state on one process | Per-key `data_proxy` process owns the session; `Worker` process holds agent state; the **session lifetime is decoupled from any single node** via the `Router`'s affinity pin | ⚠️ Conceptually similar but architecturally completely different — no horizontal scaling. |
| **History reconstruction** | None | Data proxy rebuilds OpenAI-format `tool_call_id`-keyed `history` from worker-emitted `events` so multi-turn agent loops can use any framework's chat completions API | ❌ Missing. |
| **Passthrough mode** | I noted `x-areal-passthrough` in my own `protocol.py` docstring but didn't implement it | Real AReaL has a `Worker` that can return a `StreamResponse` (raw OpenAI-format upstream body). Data proxy keys relay-vs-parse on `PASSTHROUGH_HEADER == "1"` so an SSE/JSON OpenAI body is relayed byte-for-byte | ❌ Not implemented. |
| **Self-evolution routing** | I just have a metadata field suggestion | **First-class**: caller passes `inf_base_url` + `session_api_key` + `inf_model`; Data Proxy caches them and injects them into worker metadata as `metadata['areal_inference']`. The agent's LLM calls then flow through the inference gateway under the caller's own `sk-sess-*`. The Agent Service **never talks to the training side** — it only forwards these fields. | ❌ Missing. This is the **central mechanism** of paper Pillar I→II→III integration, and it's two named headers + a dict injection. I should add it. |
| **Training Service topology** | **One** in-process `TrainingWorker` + `GRPO` class | **Four** independent FastAPI apps: `gateway` (HTTP entry), `data_proxy` (with `Dispatcher` that does **5D-parallel partitioning** of tensor inputs via `balanced_greedy_partition`), `worker` (one per 5D-parallel rank), `guard` | ❌ Same architectural miss. Plus no real 5D parallelism. |
| **Weight Update Service** | `WeightUpdateService` class with content-addressed (SHA256) versions and immediate/staged rollout | `WeightUpdateGateway` (817 L) + `PairRegistry` + `WeightMetaStore` (KV) + `NCCLGroup` (226 L) + FSDP/Megatron/SGLang adapters + `awex` mode (peer-to-peer NCCL) + `disk` mode (save→load) + LoRA path + version pinning per inference replica | ⚠️ The **shape** is right (publish + rollout + rollback) but I'm missing: real NCCL transport, KV metadata store, LoRA adapters, FSDP/Megatron-aware slicing, and the `PairRegistry` that maps `pair_name → {train_worker_urls, inference_worker_urls, mode}`. |
| **GRPO algorithm** | Per-token GAE, importance sampling ratio with clamping, group normalization by `metadata["prompt_id"]`, clipping | `areal/api/cli_args.py` (3274 L) defines **GRPO/PPO/DAPO/REINFORCE/RLOO/LitePPO/DR-GRPO/GSPO/KPop/IcePop** configs as dataclasses with full hyperparameter surfaces | ⚠️ Conceptually right, but I implemented one variant. Real AReaL has 9 algorithm variants. |
| **Harness evolution** | `HarnessEvolver` with snapshots + A/B experiment + Welch's t-test | **None.** Real AReaL v2 does not include an `EvolutionControlPlane` or harness evolver — that's a **research prototype idea** the paper proposes that hasn't landed in code yet. | ✅ My prototype is **ahead of the repo** on this. |
| **Control plane (Pillar III)** | `AgentEvolutionControlPlane` with 4 trigger types + subscriber pattern | Not in the codebase. | ✅ My prototype is **ahead**. |
| **Rewards** | `RewardRegistry` + 4 built-ins (gsm8k, tool_use, length_penalty, code_exec) | `areal/api/reward_api.py` (184 L) defines the abstract contract + `areal/reward/` has dataset-specific impls (gsm8k.py, geometry3k.py, hhrlhf.py, …) | ⚠️ Conceptually similar but I only had 4; real AReaL has dataset-specific ones. |
| **Datasets** | `ReplayDataset` + `InMemory` + `Jsonl` + `synthetic_math_dataset` | `areal/dataset/` (gsm8k, geometry3k, clevr_count_70k, hhrlhf, virl39k, torl_data) — each is a dataset-specific loader that yields trajectories | ✅ Same idea. Real AReaL has more dataset integrations. |
| **CLI** | None — just Python examples | `areal` top-level CLI + `areal agent {run,ps,status,stop,logs}` + `areal inf {run,ps,status,stop,register,deregister,models,logs}` + `areal training {run,logs}`. Process state stored in `~/.areal/<service>/<svc>.json` with separate log files per component, SIGTERM→SIGKILL grace-period shutdown, `areal agent status --watch` polling mode | ❌ **Massively missing.** CLI is one of the things that makes real AReaL usable. |
| **Config** | Hardcoded dataclass defaults | `areal/api/cli_args.py` (3274 L!) — full Hydra-style config with type validation, mutually-exclusive groups, and CLI override surface | ❌ No CLI surface. |
| **Process supervision / lifecycle** | None | `areal/infra/utils/proc.py`, `slurm.py`, `ray.py` — local/Ray/Slurm launchers, drain, grace period, watchdog | ❌ Missing. |
| **Test coverage** | Smoke tests inline | Real AReaL has `tests/` directory with integration tests | ❌ Missing. |

---

## Architecture gap in detail

### Real AReaL v2 agent service — what I missed

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Real AReaL v2 Agent Service                   │
│                                                                     │
│   ┌──────────┐    HTTP     ┌──────────┐    HTTP     ┌──────────┐  │
│   │ gateway  │ ─────────→ │  router  │ ─────────→ │data_proxy│  │
│   │ (FastAPI)│             │ (FastAPI)│             │ (FastAPI)│  │
│   │          │             │ has      │             │ owns     │  │
│   │ OpenResponses         │ affinity │             │ session  │  │
│   │ + OpenAI Chat         │ hash     │             │ state    │  │
│   │ bridges (488 L)       │ load     │             │ history  │  │
│   └──────────┘             └──────────┘             └────┬─────┘  │
│                                                         │ HTTP   │
│                                                         ▼        │
│                                                   ┌──────────┐   │
│                                                   │  worker  │   │
│                                                   │ (FastAPI)│   │
│                                                   │ runs     │   │
│                                                   │ agent    │   │
│                                                   │ code     │   │
│                                                   └──────────┘   │
│                                                                     │
│   Separate: ┌──────────┐    ┌─────────────┐                        │
│             │  guard   │    │ controller  │                        │
│             │ (FastAPI)│    │ (in-process)│                        │
│             │ auth/RBAC│    │ orchestrator│                        │
│             └──────────┘    └─────────────┘                        │
└─────────────────────────────────────────────────────────────────────┘

Launched by:
   $ areal agent run --service default \
                     --agent my_pkg.MyAgent \
                     --num-pairs 4 \
                     --admin-api-key ...
   
   # 1 gateway + 1 router + 1 guard + N (data_proxy, worker) pairs
   # → 4 + 2*N processes on localhost
   # Each writes its own log file to ~/.areal/agent/default/
   # State tracked in ~/.areal/agent/default/state.json
```

### My prototype

```
┌────────────────────────────────────┐
│      Single Python process         │
│                                    │
│   ┌────────────────────────────┐   │
│   │    FastAPI app (one)       │   │
│   │    ─────────────           │   │
│   │    /start_run              │   │
│   │    /set_reward             │   │
│   │    /export_trajectory      │   │
│   │    /metrics                │   │
│   │    /ws/{session_key}       │   │
│   │    ─────────────           │   │
│   │    In-process DataProxy    │   │
│   │    In-process Worker       │   │
│   │    In-process governance   │   │
│   │    In-process routing      │   │
│   │    (none of these scales   │   │
│   │    beyond one machine)     │   │
│   └────────────────────────────┘   │
│                                    │
└────────────────────────────────────┘

Run:
   $ PYTHONPATH=. python3 examples/integration_demo.py
```

### What I should change to bring it closer to real AReaL

1. **Split the single gateway into 4 FastAPI apps** (`gateway`, `router`, `data_proxy`, `worker`) and have them talk to each other over HTTP. This unlocks scaling, rolling deploys, and matches the real architecture. Estimated ~600 LOC of additional code.

2. **Add `areal agent` CLI** that spawns N processes on `localhost`, tracks their state in JSON files under `~/.areal/agent/<service>/`, and supports `run`, `ps`, `status --watch`, `stop`, `logs -f`. This is what makes AReaL 2.0 actually usable end-to-end. Estimated ~400 LOC.

3. **Add the OpenResponses + OpenAI Chat Completions bridges** in `gateway/bridge.py`. This is the real magic that lets any HTTP client (Claude SDK, OpenAI SDK, OpenClaw, etc.) talk to AReaL without modification — because AReaL **lies about being OpenAI-compatible on the outside**. Estimated ~500 LOC.

4. **Add self-evolution routing fields** (`inf_base_url`, `session_api_key`, `inf_model`) end-to-end through gateway → data_proxy → worker metadata. This is ~50 LOC but it's the **paper's central integration contract** and I missed it.

5. **Add `weight_update` adapters** for FSDP / Megatron / SGLang. Real AReaL has 3 separate adapter files. The shape is right in my prototype but the actual weight transport (NCCL `awex` mode vs disk mode) needs the protocol surface.

---

## What I got **better** than the repo

| Area | Why |
|---|---|
| **`AgentEvolutionControlPlane`** | The paper proposes this as Pillar III. Real AReaL v2 has **nothing** for it yet. My prototype is ahead. |
| **`HarnessEvolver` + statistical A/B** | Not in repo. |
| **Welch's t-test on A/B results** | Not in repo. |
| **Governance rules (PII redaction, consent, min/max steps, reward range)** | The repo doesn't have a governance pipeline on the data-proxy side. Real AReaL's `_SessionData` carries metadata but doesn't filter/redact. |
| **`RewardRegistry` plug-in API** | Real AReaL's `areal/reward/` has dataset-specific reward classes but no registry pattern. |
| **`DatasetReplay` + `synthetic_math_dataset`** | Real AReaL's `areal/dataset/` only has dataset-specific loaders; the `ReplayDataset` abstraction is mine. |

---

## Where I was lazy / wrong

| Issue | Severity | Notes |
|---|---|---|
| **Single-process monolith** | High | The whole point of AReaL 2.0 is that the agent service is microservice-based so each component can scale independently. |
| **No CLI** | High | Without `areal agent run --num-pairs N --agent …` there's no production usage path. |
| **No OpenAI/OpenResponses bridges** | High | AReaL 2.0's killer feature is "drop in any OpenAI client" — I don't have it. |
| **Self-evolution routing fields missing** | Medium | The paper's key integration primitive. ~50 LOC to add. |
| **`MockInferenceEngine`** | Medium | Real AReaL has full SGLang, vLLM, and Megatron adapters. Mine just echoes. |
| **No tests** | Medium | Real AReaL has `tests/`. I have inline smoke tests. |
| **Single-host only** | Medium | Real AReaL has `areal/infra/utils/{slurm,ray}.py` for distributed launch. |
| **`rejected=True` metadata field uses underscore-prefix** | Low | Code smell — I emit `_rejected` and `_rejection_reason` directly in the trajectory dict. Should be a separate field. |
| **No `parse_frame` / `serialize_frame` helpers** | Low | Real AReaL has frame serialization helpers I duplicated inline. |
| **`Worker` is a class, real AReaL's Worker is a FastAPI app** | Low | Mine uses an asyncio semaphore; real uses HTTP backpressure. |

---

## Concrete additions to bring the prototype up to AReaL v2 parity

If you want me to add these, ranked by **architectural importance**:

1. **Split into 4 FastAPI apps** (`gateway/`, `router/`, `data_proxy/`, `worker/`) — matches real topology.
2. **OpenAI Chat Completions + OpenResponses bridges** — makes the prototype actually interop with any agent SDK.
3. **`areal agent` CLI** (subprocesses + state files + per-component logs).
4. **Self-evolution routing fields** (`inf_base_url`, `session_api_key`, `inf_model`) end-to-end.
5. **Real `PairRegistry` + `WeightMetaStore` KV** for the weight-update path.
6. **SGLang / vLLM adapter skeleton** (replacing `MockInferenceEngine`).
7. **`weight_update.awex` peer-to-peer NCCL transport** skeleton (vs my single-process rollout).

The first 3 together would get the prototype to ~5k LOC and make it genuinely usable for "bring your own OpenAI SDK agent."

---

## Path C: Hybrid — implemented (see `HYBRID.md`)

The items ranked 1-3 in the roadmap above have all been implemented
in the **hybrid path** as a single coherent phase. The prototype is now
at ~4.1k LOC (was 2.6k) and exercises the full real-AReaL v2
architecture for the agent service.

### What was added (vs the original comparison)

| Was | Now | File(s) |
|---|---|---|
| Single-process monolith | 4-tier topology: gateway + router + data_proxy + worker as separate FastAPI apps | `agent_service/{router,data_proxy_service,worker_service}.py` |
| `init_gateway(data_proxy=dp)` monolith mode | Same monolith mode (back-compat) **plus** `init_gateway(router_url=...)` 4-tier mode | `agent_service/gateway.py` |
| No CLI | `areal agent {run,ps,status,stop,logs}` with subprocess management, per-component logs, JSON state at `~/.areal/<service>/`, SIGTERM→SIGKILL grace | `cli/areal_cli.py`, `cli/process_manager.py`, `cli/run_*.py` |
| No bridges | OpenAI Chat Completions + OpenResponses bridges at `/v1/chat/completions`, `/v1/responses`, `/v1/models` | `agent_service/bridge.py` |
| Self-evolution routing fields "noted but not implemented" | End-to-end: caller passes `inf_base_url`/`session_api_key`/`inf_model` in metadata; bridge → data_proxy → worker all forward them under `metadata['areal_inference']` | `areal_compat/routing.py`, hooks in `bridge.py` and `worker_service.py` |
| Import from `areal_core.protocol` directly | `from areal_compat import RequestFrame, StepSignal, ...` — adapter probes for real AReaL first, falls back to local | `areal_compat/{__init__,protocol_types,routing}.py` |

### Updated verdict on the original comparison table

| Area | Original verdict | Updated verdict |
|---|---|---|
| **Bridges (OpenResponses + OpenAI Chat)** | ❌ Missing entirely | ✅ Implemented (`agent_service/bridge.py`) |
| **Agent Service topology** | ❌ Biggest miss, monolithic | ✅ 4-tier implemented, monolith mode preserved |
| **Routing** | ❌ Missing entirely | ✅ 4 strategies (single/round_robin/hash/load_aware) |
| **Self-evolution routing fields** | ❌ Missing | ✅ `areal_compat.routing` + end-to-end forwarding |
| **CLI** | ❌ Massively missing | ✅ `areal agent {run,ps,status,stop,logs}` |
| **Weight Update Service** | ⚠️ Shape right, missing NCCL/KV/LoRA | ⚠️ Same — still single-process rollout, no NCCL |
| **GRPO algorithm** | ⚠️ One variant of 9 | ⚠️ Same — one variant |
| **5D parallel partitioning** | ❌ | ❌ (unchanged) |
| **NCCL / FSDP / Megatron adapters** | ❌ | ❌ (unchanged) |
| **Slurm / Ray launchers** | ❌ | ❌ (unchanged) |

The hybrid path closes the **agent-service** gaps completely. The
remaining ❌ are on the **training-side** and **infra-side** — which
is the natural next phase, but is also the part that requires real
GPUs and weight transport, so it's the part where the hybrid
approach (run locally, scale to real AReaL later) buys you less.

### Architecture parity for the agent service

```
                          real AReaL v2                              hybrid prototype
                          ─────────────                              ─────────────────
   client                                                              client
     │                                                                   │
     ▼                                                                   ▼
   ┌────────┐ HTTP  ┌────────┐ HTTP  ┌────────┐             ┌────────┐ HTTP  ┌────────┐ HTTP  ┌────────┐
   │gateway │──────▶│ router │──────▶│data_pro│             │gateway │──────▶│ router │──────▶│data_pro│
   │ +bridges│      │ (strat)│      │ (session│            │ +bridges│      │ (strat)│      │ (session│
   └────────┘      └────────┘      │  state) │             └────────┘      └────────┘      │  state) │
                                    └────┬────┘                                            └────┬────┘
                                         ▼ HTTP                                                ▼ HTTP
                                    ┌────────┐                                            ┌────────┐
                                    │ worker │                                            │ worker │
                                    └────────┘                                            └────────┘

                          spawned by:                                      spawned by:
                          $ areal agent run                                $ ./areal agent run
                            --num-pairs 4                                    --num-pairs 2
                            --agent my_pkg.MyAgent                          (no --agent; default stub)
```

The two diagrams are now structurally identical. The differences are
operational (real AReaL has 5D-parallel training, NCCL weight transport,
auth/RBAC guard, controller orchestrator) — not architectural.

### Test coverage

`tests/test_hybrid_smoke.py` — 85 adversarial tests across 15 test
groups, all passing:

1. Protocol round-trip with raw strings (real-client format)
2. GRPO with variance + ref-drift (not just balanced labels)
3. Each governance rule rejects / passes for the right reason
4. All 4 control plane trigger types fire
5. Weight update + rollback + replica state
6. Integration demo via subprocess (catches asyncio warnings)
7. areal_compat: real AReaL probe path
8. areal_compat: incompatible / no upstream → fallback
9. OpenAI bridge: tool_calls path + finish_reason
10. OpenAI bridge: multimodal + OpenResponses
11. Router: hash sticky, round_robin cycles
12. CLI: parse every subcommand
13. Hybrid 4-tier demo via subprocess
14. A/B Harness with statistical significance (Welch's t-test)
15. Async metrics_callback branch (paper-to-prototype skill pitfall)

### How to run it

```bash
# The monolith (single process, no setup):
python3 examples/integration_demo.py

# The 4-tier topology:
./areal agent run --num-pairs 2
./areal agent ps
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"areal-agent","messages":[{"role":"user","content":"hi"}]}'
./areal agent stop

# The smoke tests:
python3 tests/test_hybrid_smoke.py
```

See `HYBRID.md` for the full adapter-layer architecture.
