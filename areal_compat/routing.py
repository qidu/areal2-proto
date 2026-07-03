# SPDX-License-Identifier: Apache-2.0
"""areal_compat.routing — the self-evolution routing seam.

Real AReaL's central integration primitive (paper Pillar I→II→III):
the caller passes ``inf_base_url``, ``session_api_key``, ``inf_model`` in
the request metadata. The agent service forwards these to the worker,
which uses them to route the LLM call through the caller's own inference
endpoint.

This module is the single place that knows the contract for that
forwarding. The data_proxy and worker both import ``extract_areal_inference``
from here, so the field names are kept in sync.
"""

from __future__ import annotations

from typing import Any

# The three required fields, in the order the user passes them.
AREAL_INFERENCE_FIELDS: tuple[str, ...] = (
    "inf_base_url",
    "session_api_key",
    "inf_model",
)


def extract_areal_inference(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    """Pull the ``areal_inference`` routing dict out of session metadata.

    Returns None if any of the three required fields is missing.
    """
    if not metadata:
        return None
    inf = metadata.get("areal_inference")
    if not isinstance(inf, dict):
        return None
    if not all(k in inf for k in AREAL_INFERENCE_FIELDS):
        return None
    return {k: inf[k] for k in AREAL_INFERENCE_FIELDS}


def build_areal_inference(
    inf_base_url: str, session_api_key: str, inf_model: str
) -> dict[str, str]:
    """Build an ``areal_inference`` routing dict from explicit fields.

    Convenience for callers who don't want to nest into a dict literal.
    """
    return {
        "inf_base_url": inf_base_url,
        "session_api_key": session_api_key,
        "inf_model": inf_model,
    }
