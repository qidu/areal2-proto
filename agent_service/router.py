# SPDX-License-Identifier: Apache-2.0
"""Agent Service Router — selects which (data_proxy, worker) pair handles a request.

This is the **scale-out seam** of the agent service. The router receives
``{session_key, request_type, hint}`` and returns the URL of the data_proxy
(plus the worker URL for that pair) that should handle the request.

Strategies
----------
- ``single``        — one (data_proxy, worker) pair; always returns that URL.
                      Default for development / single-process use.
- ``round_robin``   — cycles through registered pairs in order.
- ``hash``          — hashes ``session_key`` so the same session always
                      lands on the same pair (sticky affinity).
- ``load_aware``    — queries each data_proxy's ``/metrics`` and picks the
                      pair with the fewest active sessions.

Real AReaL v2 has a richer strategy surface; this is a faithful subset.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("agent_service.router")


# ── Pair Registry ─────────────────────────────────────────────────────

class PairInfo(BaseModel):
    """A (data_proxy, worker) pair registered with the router."""
    pair_name: str
    data_proxy_url: str
    worker_url: str
    active_sessions: int = 0  # updated by load-aware strategy
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouteRequest(BaseModel):
    session_key: str
    strategy_hint: str | None = None  # "sticky" → use hash; "ephemeral" → round_robin


class RouteResponse(BaseModel):
    pair_name: str
    data_proxy_url: str
    worker_url: str


# ── Strategies ────────────────────────────────────────────────────────

class RoutingStrategy(Protocol):
    def select(
        self, pairs: list[PairInfo], req: RouteRequest
    ) -> PairInfo: ...


class SingleStrategy:
    """Always returns the only registered pair. Fails if no pairs exist."""
    def select(self, pairs: list[PairInfo], req: RouteRequest) -> PairInfo:
        if not pairs:
            raise HTTPException(503, "no data_proxy/worker pairs registered")
        return pairs[0]


class RoundRobinStrategy:
    """Cycles through pairs; one tick per call."""
    def __init__(self) -> None:
        self._cursor = 0

    def select(self, pairs: list[PairInfo], req: RouteRequest) -> PairInfo:
        if not pairs:
            raise HTTPException(503, "no pairs registered")
        p = pairs[self._cursor % len(pairs)]
        self._cursor += 1
        return p


class HashStrategy:
    """Sticky: same session_key → same pair. Implements the affinity pin
    that real AReaL uses to keep session state on one node."""
    def select(self, pairs: list[PairInfo], req: RouteRequest) -> PairInfo:
        if not pairs:
            raise HTTPException(503, "no pairs registered")
        h = int(hashlib.sha256(req.session_key.encode()).hexdigest(), 16)
        return pairs[h % len(pairs)]


class LoadAwareStrategy:
    """Picks the pair with fewest active_sessions. Pairs update their
    active_sessions count via a /heartbeat endpoint on the router."""
    def select(self, pairs: list[PairInfo], req: RouteRequest) -> PairInfo:
        if not pairs:
            raise HTTPException(503, "no pairs registered")
        return min(pairs, key=lambda p: p.active_sessions)


_STRATEGIES: dict[str, RoutingStrategy] = {
    "single": SingleStrategy(),
    "round_robin": RoundRobinStrategy(),
    "hash": HashStrategy(),
    "load_aware": LoadAwareStrategy(),
}


# ── FastAPI app ───────────────────────────────────────────────────────

app = FastAPI(title="AReaL Agent Router")
_pairs: list[PairInfo] = []
_strategy_name: str = "single"


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "pairs": len(_pairs),
        "strategy": _strategy_name,
    }


@app.post("/pairs/register")
async def register_pair(pair: PairInfo) -> dict:
    """Register a (data_proxy, worker) pair."""
    # Replace if same pair_name already exists
    for i, p in enumerate(_pairs):
        if p.pair_name == pair.pair_name:
            _pairs[i] = pair
            return {"ok": True, "replaced": True, "pair": pair.pair_name}
    _pairs.append(pair)
    logger.info("Registered pair %s → %s", pair.pair_name, pair.data_proxy_url)
    return {"ok": True, "replaced": False, "pair": pair.pair_name}


@app.post("/pairs/deregister")
async def deregister_pair(pair_name: str) -> dict:
    global _pairs
    before = len(_pairs)
    _pairs = [p for p in _pairs if p.pair_name != pair_name]
    return {"ok": True, "removed": before - len(_pairs)}


@app.get("/pairs")
async def list_pairs() -> dict:
    return {"pairs": _pairs, "strategy": _strategy_name}


@app.post("/strategy")
async def set_strategy(name: str) -> dict:
    global _strategy_name
    if name not in _STRATEGIES:
        raise HTTPException(400, f"unknown strategy: {name}; options: {list(_STRATEGIES)}")
    _strategy_name = name
    return {"ok": True, "strategy": name}


@app.post("/heartbeat/{pair_name}")
async def heartbeat(pair_name: str, active_sessions: int) -> dict:
    """Called by data_proxy to update its active session count for
    load-aware routing."""
    for p in _pairs:
        if p.pair_name == pair_name:
            p.active_sessions = active_sessions
            return {"ok": True, "active_sessions": active_sessions}
    raise HTTPException(404, f"unknown pair: {pair_name}")


@app.post("/route", response_model=RouteResponse)
async def route(req: RouteRequest) -> RouteResponse:
    """Pick a pair for a request."""
    strat = _STRATEGIES[_strategy_name]
    # 'sticky' hint forces hash regardless of configured strategy
    if req.strategy_hint == "sticky" and "hash" in _STRATEGIES:
        strat = _STRATEGIES["hash"]
    elif req.strategy_hint == "ephemeral" and "round_robin" in _STRATEGIES:
        strat = _STRATEGIES["round_robin"]
    pair = strat.select(_pairs, req)
    return RouteResponse(
        pair_name=pair.pair_name,
        data_proxy_url=pair.data_proxy_url,
        worker_url=pair.worker_url,
    )


# ── In-process helper (for tests) ─────────────────────────────────────

def register_pair_inproc(pair_name: str, dp_url: str, worker_url: str) -> PairInfo:
    """Direct registration, bypassing the HTTP layer. Used in tests."""
    pair = PairInfo(pair_name=pair_name, data_proxy_url=dp_url, worker_url=worker_url)
    _pairs.append(pair)
    return pair


def reset_for_test() -> None:
    """Wipe all state. Tests only."""
    _pairs.clear()
    global _strategy_name
    _strategy_name = "single"
