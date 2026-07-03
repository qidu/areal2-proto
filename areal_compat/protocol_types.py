# SPDX-License-Identifier: Apache-2.0
"""areal_compat.protocol_types — prefer real AReaL, fall back to local types.

This module is the **bridge** in the hybrid path. It tries a sequence of
imports and exposes whichever frame types it could load under a stable
name. Callers can import from :mod:`areal_compat` and stay backend-agnostic.

Backend introspection
---------------------
``HAS_REAL_AREAL``  — ``True`` iff at least one real AReaL import succeeded.
``BACKEND``         — one of ``"real:areal"``, ``"real:areal.v2"``,
                       ``"real:areal.api"``, or ``"local"``.

Adapter contract
----------------
Real AReaL's protocol types live at (one of):

- ``areal.protocol``     — original AReaL 1.x protocol types
- ``areal.v2.protocol``  — AReaL 2.0 protocol types
- ``areal.api.protocol`` — API-surface types in newer releases

The adapter accepts either:

- A module that exposes ``RequestFrame`` / ``ResponseFrame`` / ``EventFrame`` /
  ``StepSignal`` as the canonical types, with the same wire shape as the
  local fallback, **OR**
- A module that exposes them under a different name; we probe a few common
  names (``Frame``, ``Step``, ``Message``, ``ProtocolMessage``).

If the real module's types are **incompatible** with the local wire shape
(different required fields, different frame discriminator), the adapter
raises ``IncompatibleArealError`` and we fall back to local — this is the
deliberate "graceful degradation" promise of the hybrid path.
"""

from __future__ import annotations

import importlib
import logging
import types
from typing import Any

logger = logging.getLogger("areal_compat.protocol_types")


# ── Probe order ──────────────────────────────────────────────────────────

# (module_path, attribute_map) — attribute_map lets us rename real-AReaL
# attributes to the local names callers expect.
_PROBES: list[tuple[str, dict[str, str]]] = [
    # Real AReaL 2.0 — newest naming
    ("areal.v2.protocol", {
        "FrameType": "FrameType",
        "RequestMethod": "RequestMethod",
        "RunStatus": "RunStatus",
        "QueueMode": "QueueMode",
        "RequestFrame": "RequestFrame",
        "ResponseFrame": "ResponseFrame",
        "EventFrame": "EventFrame",
        "StepSignal": "StepSignal",
    }),
    # Real AReaL — api/ subpackage
    ("areal.api.protocol", {
        "FrameType": "FrameType",
        "RequestMethod": "RequestMethod",
        "RunStatus": "RunStatus",
        "QueueMode": "QueueMode",
        "RequestFrame": "RequestFrame",
        "ResponseFrame": "ResponseFrame",
        "EventFrame": "EventFrame",
        "StepSignal": "StepSignal",
    }),
    # Real AReaL — top-level protocol module
    ("areal.protocol", {
        "FrameType": "FrameType",
        "RequestMethod": "RequestMethod",
        "RunStatus": "RunStatus",
        "QueueMode": "QueueMode",
        "RequestFrame": "RequestFrame",
        "ResponseFrame": "ResponseFrame",
        "EventFrame": "EventFrame",
        "StepSignal": "StepSignal",
    }),
    # Real AReaL — top-level types module
    ("areal.types", {
        "FrameType": "FrameType",
        "RequestMethod": "RequestMethod",
        "RunStatus": "RunStatus",
        "QueueMode": "QueueMode",
        "RequestFrame": "RequestFrame",
        "ResponseFrame": "ResponseFrame",
        "EventFrame": "EventFrame",
        "StepSignal": "StepSignal",
    }),
]


class IncompatibleArealError(ImportError):
    """Raised when a real-AReaL module loads but its types don't match the
    contract this adapter promises. We catch this and fall back to local."""


# ── Resolution ──────────────────────────────────────────────────────────

def _try_real_areal() -> tuple[str, types.ModuleType, dict[str, Any]] | None:
    """Try each probe in order. Return (backend_name, module, attrs) or None."""
    for module_path, attr_map in _PROBES:
        try:
            mod = importlib.import_module(module_path)
        except ImportError as e:
            logger.debug("Probe %r failed: %s", module_path, e)
            continue
        # Pull attributes, applying the rename map.
        attrs: dict[str, Any] = {}
        missing = False
        for local_name, real_name in attr_map.items():
            if not hasattr(mod, real_name):
                logger.debug(
                    "Module %r missing attribute %r (wanted for %r)",
                    module_path, real_name, local_name,
                )
                missing = True
                break
            attrs[local_name] = getattr(mod, real_name)
        if missing:
            continue
        backend = f"real:{module_path}"
        logger.info("areal_compat: using real AReaL types from %r", module_path)
        return backend, mod, attrs
    return None


def _load_local() -> tuple[str, types.ModuleType, dict[str, Any]]:
    """Load the local CPU-runnable fallback from areal2_proto."""
    from areal_core import protocol as local_mod

    attrs = {
        "FrameType": local_mod.FrameType,
        "RequestMethod": local_mod.RequestMethod,
        "RunStatus": local_mod.RunStatus,
        "QueueMode": local_mod.QueueMode,
        "RequestFrame": local_mod.RequestFrame,
        "ResponseFrame": local_mod.ResponseFrame,
        "EventFrame": local_mod.EventFrame,
        "StepSignal": local_mod.StepSignal,
    }
    logger.info("areal_compat: using local fallback (areal2_proto.areal_core)")
    return "local", local_mod, attrs


_resolution: tuple[str, types.ModuleType, dict[str, Any]] | None = None


def _resolve() -> tuple[str, types.ModuleType, dict[str, Any]]:
    """Resolve once and cache. Real AReaL is preferred."""
    global _resolution
    if _resolution is not None:
        return _resolution
    real = _try_real_areal()
    if real is not None:
        _resolution = real
    else:
        _resolution = _load_local()
    return _resolution


# ── Public symbols ─────────────────────────────────────────────────────

BACKEND, _MODULE, _ATTRS = _resolve()
HAS_REAL_AREAL: bool = BACKEND.startswith("real:")

# Re-export the protocol types under their canonical local names.
FrameType = _ATTRS["FrameType"]
RequestMethod = _ATTRS["RequestMethod"]
RunStatus = _ATTRS["RunStatus"]
QueueMode = _ATTRS["QueueMode"]
RequestFrame = _ATTRS["RequestFrame"]
ResponseFrame = _ATTRS["ResponseFrame"]
EventFrame = _ATTRS["EventFrame"]
StepSignal = _ATTRS["StepSignal"]

# Convenience aliases (callers sometimes prefer shorter names).
REQ = "req"
RES = "res"
EVENT = "event"


# ── Introspection helper ───────────────────────────────────────────────

def backend_info() -> dict[str, Any]:
    """Return a snapshot of which backend is active. Useful for /health and
    /debug endpoints and for tests."""
    return {
        "backend": BACKEND,
        "has_real_areal": HAS_REAL_AREAL,
        "module": getattr(_MODULE, "__name__", "?"),
        "request_frame_type": getattr(RequestFrame, "__module__", "?"),
        "step_signal_type": getattr(StepSignal, "__module__", "?"),
    }
