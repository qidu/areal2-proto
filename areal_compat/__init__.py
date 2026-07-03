# SPDX-License-Identifier: Apache-2.0
"""areal_compat — adapter layer that prefers real AReaL, falls back to local.

This package is the **hybrid path** that lets the prototype run today (with
CPU-runnable local types) while preserving the option to plug into real
AReaL (e.g. ``pip install areal-project``) without rewriting call sites.

Usage
-----
.. code-block:: python

    from areal_compat import (
        FRAME, REQ, RES, EVENT,           # frame + enum types
        RequestFrame, ResponseFrame,
        EventFrame, StepSignal,
        RunStatus, RequestMethod,
        HAS_REAL_AREAL, BACKEND,           # introspection
    )

    if HAS_REAL_AREAL:
        # ...you got the real upstream AReaL types...
    else:
        # ...you got the local CPU-runnable fallback types...

Resolution order:

1. ``import areal``           — top-level real AReaL
2. ``import areal.v2``        — new subpackage
3. ``import areal.api``       — types-only import
4. fall back to areal2_proto's local ``areal_core.protocol``

The local fallback is **always** importable; this package is dependency-free
at the protocol level.
"""

from areal_compat.protocol_types import (
    # Backend introspection
    BACKEND,
    HAS_REAL_AREAL,
    # Frame types
    FrameType as FRAME,
    RequestMethod,
    RunStatus,
    QueueMode,
    # Frame dataclasses
    RequestFrame,
    ResponseFrame,
    EventFrame,
    StepSignal,
    # Re-exports for back-compat
    REQ,
    RES,
    EVENT,
)
from areal_compat.routing import (
    extract_areal_inference,
    build_areal_inference,
    AREAL_INFERENCE_FIELDS,
)

__all__ = [
    "BACKEND",
    "HAS_REAL_AREAL",
    "FRAME",
    "REQ",
    "RES",
    "EVENT",
    "RequestMethod",
    "RunStatus",
    "QueueMode",
    "RequestFrame",
    "ResponseFrame",
    "EventFrame",
    "StepSignal",
    # Self-evolution routing (paper Pillar I→II→III integration seam)
    "extract_areal_inference",
    "build_areal_inference",
    "AREAL_INFERENCE_FIELDS",
]
