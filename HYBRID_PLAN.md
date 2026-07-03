# Hybrid Path: AReaL-Compatible Adapter Layer

> **Status:** Implemented and verified. The prototype now has the same
> architecture as real AReaL v2 (4-tier topology, OpenAI bridge, CLI,
> self-evolution routing) while remaining fully CPU-runnable on a laptop
> with no real AReaL installed.

## What "hybrid" means here

The prototype's `areal_compat/` package is an **adapter layer** that:

1. **Prefers real AReaL** when it's importable (`pip install areal-project`
   or the upstream repo on `PYTHONPATH`)
2. **Falls back to local types** when real AReaL is not installed
3. **Exposes a stable API** that downstream code (`agent_service/`,
   `data_proxy/`, `evolution_control/`) imports without knowing which
   backend it's getting

```python
# This works the same whether real AReaL is installed or not:
from areal_compat import (
    RequestFrame, ResponseFrame, EventFrame, StepSignal,
    RunStatus, RequestMethod, FRAME,
    HAS_REAL_AREAL, BACKEND,
)
```

## Why this design

The previous prototype had a single-process monolith that was easy to
run but architecturally far from real AReaL. The choice was always
"rewrite the prototype to depend on real AReaL" vs. "keep the local
fallback and never converge on real AReaL's shape."

The hybrid path threads the needle:

| Property | Local-only prototype | Real AReaL dependency | **Hybrid (this)** |
|---|---|---|---|
| Runs on a laptop without `pip install` | ✅ | ❌ | ✅ |
| Architecturally faithful to AReaL 2.0 | ❌ | ✅ | ✅ |
| Pluggable into real AReaL when ready | ❌ | ✅ (forced) | ✅ (optional) |
| Adapter overhead | none | none | one import-time branch |
| Test surface | in-process | needs real AReaL | both, via `HAS_REAL_AREAL` |

## Resolution order

`areal_compat/protocol_types.py` tries these in order:

| # | Module path | Notes |
|---|---|---|
| 1 | `areal.v2.protocol` | AReaL 2.0 newest naming |
| 2 | `areal.api.protocol` | API-surface types in newer releases |
| 3 | `areal.protocol` | Original AReaL 1.x |
| 4 | `areal.types` | Top-level types module |
| 5 | `areal_core.protocol` (local) | CPU-runnable fallback (always works) |

The result is cached at import time. `BACKEND` reports which one won
(`"real:areal.v2.protocol"`, `"local"`, etc.) and `HAS_REAL_AREAL` is
the boolean.

## What lives in the adapter

| Module | Exports | Purpose |
|---|---|---|
| `areal_compat.protocol_types` | `RequestFrame`, `ResponseFrame`, `EventFrame`, `StepSignal`, enums, `BACKEND`, `HAS_REAL_AREAL` | Frame + step types |
| `areal_compat.routing` | `extract_areal_inference`, `build_areal_inference`, `AREAL_INFERENCE_FIELDS` | The self-evolution routing contract (Pillar I→II→III integration) |
| `areal_compat.__init__` | all of the above re-exported | Stable public API |

The routing helpers are the **single source of truth** for the
`inf_base_url` / `session_api_key` / `inf_model` field set. The
gateway, bridge, data_proxy, and worker all import from there, so the
field names stay in sync.

## Verifying the adapter

`tests/test_hybrid_smoke.py` covers both paths:

```python
# Test [7] — simulate real AReaL import
# Inject a fake areal.v2.protocol module → adapter picks it up
# Verifies: BACKEND starts with "real:", HAS_REAL_AREAL=True,
#           RequestFrame is the fake upstream type

# Test [8] — no upstream / incompatible
# Verifies: BACKEND == "local", HAS_REAL_AREAL=False
```

The integration test runs both code paths in the same test file by
mutating `sys.modules` and clearing the adapter's resolution cache.

## Migration path: from local to real AReaL

When you decide to swap the local types for real AReaL:

1. `pip install areal-project` (or add the upstream repo to `PYTHONPATH`)
2. Run `python -c "from areal_compat import BACKEND; print(BACKEND)"`
3. Confirm it prints `real:areal.v2.protocol` (or similar)
4. Run the smoke test suite: `python tests/test_hybrid_smoke.py`

If any of those steps fail, the adapter falls back to local and the
prototype still runs. The only change required is ensuring real
AReaL's protocol types have the same field names as the local ones:

- `RequestFrame`: `id`, `method`, `params`
- `ResponseFrame`: `id`, `ok`, `payload`
- `EventFrame`: `event`, `payload`
- `StepSignal`: `step_index`, `token_logp`, `reward`, `is_terminal`,
  `tool_name`, `tool_args`, `tool_result`, `session_key`, `run_id`,
  `metadata`

## Architectural additions in the hybrid path

The hybrid path **adds** these on top of the local prototype:

| Component | Files | What it does |
|---|---|---|
| `areal_compat/` | `__init__.py`, `protocol_types.py`, `routing.py` | The adapter (this document) |
| 4-tier topology | `agent_service/router.py`, `agent_service/data_proxy_service.py`, `agent_service/worker_service.py` | Splits the monolith into 4 FastAPI apps per AReaL 2.0 spec |
| OpenAI bridge | `agent_service/bridge.py` | `/v1/chat/completions`, `/v1/responses`, `/v1/models` |
| Self-evolution routing | `areal_compat/routing.py`, hooks in `worker_service.py`, `bridge.py` | Paper Pillar I→II→III integration contract |
| CLI | `cli/areal_cli.py`, `cli/process_manager.py`, `cli/run_*.py` | `areal agent {run,ps,status,stop,logs}` |
| Smoke tests | `tests/test_hybrid_smoke.py` | 85 adversarial tests across all of the above |

## What's still missing (vs real AReaL v2)

From `COMPARISON.md`, the items NOT yet in the hybrid prototype:

- **5D parallel partitioning** for training (`balanced_greedy_partition`)
- **NCCL `awex` mode** for peer-to-peer weight transport
- **FSDP / Megatron / SGLang adapter skeletons** (real weight transport)
- **`PairRegistry` + `WeightMetaStore` KV** for the weight update path
- **`areal inf {run,ps,...}` and `areal training {run,...}` subcommands** (only `agent` exists)
- **Hydra-style `cli_args.py`** (3274 lines of config in real AReaL)
- **Slurm / Ray launchers** (`areal/infra/utils/slurm.py`, `ray.py`)

The hybrid path is **on architectural parity** for the agent service
topology. The training-side and infra-side items above are exactly
where the prototype stops being "pluggable into real AReaL" without
more work — and they're the natural next phase of this path.
