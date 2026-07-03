# SPDX-License-Identifier: Apache-2.0
"""Pillar I: Agent Service (Gateway + Worker + Router + DataProxy + Bridge).

Two operating modes:

**Monolith** (single process)
    - gateway + data_proxy + worker all in-process
    - activated by ``init_gateway(data_proxy=dp)`` with no router_url

**4-tier** (microservice topology)
    - 1 gateway + 1 router + 1 (or N) (data_proxy, worker) pair
    - activated by ``init_gateway(router_url="http://localhost:8081")``
    - each tier is a separate FastAPI process; talk over HTTP

The OpenAI bridge (``bridge.py``) lets any OpenAI SDK client drive an
AReaL-hosted agent by POSTing to ``/v1/chat/completions`` on the gateway.
"""

from agent_service.gateway import (
    app as gateway_app, run_gateway, init_gateway, register_default_driver,
)
from agent_service.worker import AgentWorker, BaseAgent, WorkerConfig
from agent_service.router import (
    app as router_app, PairInfo,
    SingleStrategy, RoundRobinStrategy, HashStrategy, LoadAwareStrategy,
)
from agent_service.data_proxy_service import (
    app as data_proxy_app, init_service as init_data_proxy_service,
)
from agent_service.data_proxy_service import run_service as run_data_proxy_service
from agent_service.worker_service import (
    app as worker_app, init_service as init_worker_service,
)
from agent_service.worker_service import run_service as run_worker_service
from agent_service.bridge import (
    chat_completions, responses, list_models,
    set_driver, set_data_proxy, StepEvent,
)

__all__ = [
    # Gateway (monolith / 4-tier entry point)
    "gateway_app", "run_gateway", "init_gateway", "register_default_driver",
    # Worker (agent runner)
    "AgentWorker", "BaseAgent", "WorkerConfig",
    # Router (scale-out seam)
    "router_app", "PairInfo",
    "SingleStrategy", "RoundRobinStrategy", "HashStrategy", "LoadAwareStrategy",
    # Data Proxy (own session state)
    "data_proxy_app", "run_data_proxy_service", "init_data_proxy_service",
    # Worker Service (HTTP-fronted agent runner)
    "worker_app", "run_worker_service", "init_worker_service",
    # OpenAI bridge
    "chat_completions", "responses", "list_models",
    "set_driver", "set_data_proxy", "StepEvent",
]
