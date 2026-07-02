# SPDX-License-Identifier: Apache-2.0
"""Weight Update Service — synchronizes model weights between training and inference.

Handles the policy weight update step from the EvolutionControlPlane:
  1. Receives new weight snapshots from training workers
  2. Distributes to inference service replicas
  3. Supports rolling updates (staged rollout to avoid downtime)
  4. Tracks version history for rollback
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("weight_update")


@dataclass
class WeightSnapshot:
    """Immutable snapshot of model weights at a point in time."""
    version: int
    step: int
    checksum: str  # SHA256 of serialized weights
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class WeightUpdateService:
    """Manages policy weight version history and distribution to inference replicas.

    Design:
      - Content-addressed: weights identified by SHA256, not step number
      - Append-only history: all versions kept for rollback
      - Staged rollout: update replicas one at a time to avoid downtime
    """

    def __init__(
        self,
        rollout_strategy: str = "immediate",  # "immediate" | "staged"
        staged_replicas_per_step: int = 1,
        rollback_on_error: bool = True,
    ):
        self.rollout_strategy = rollout_strategy
        self.staged_replicas = staged_replicas_per_step
        self.rollback_on_error = rollback_on_error

        self._versions: dict[int, WeightSnapshot] = {}
        self._current_version: int = 0
        self._replicas: dict[str, int] = {}
        self._replica_order: list[str] = []
        self._load_callbacks: list[callable] = []

    def register_load_callback(self, cb: callable) -> None:
        self._load_callbacks.append(cb)

    async def publish_weights(
        self,
        version: int,
        step: int,
        weight_bytes: bytes,
        metadata: dict | None = None,
    ) -> WeightSnapshot:
        checksum = hashlib.sha256(weight_bytes).hexdigest()
        snapshot = WeightSnapshot(
            version=version,
            step=step,
            checksum=checksum,
            metadata=metadata or {},
        )
        self._versions[version] = snapshot
        self._current_version = version
        logger.info("Published weight version %d (step=%d, checksum=%s)",
                    version, step, checksum[:16])
        return snapshot

    def get_current_version(self) -> int:
        return self._current_version

    def get_snapshot(self, version: int) -> WeightSnapshot | None:
        return self._versions.get(version)

    def register_replica(self, replica_id: str) -> None:
        if replica_id not in self._replica_order:
            self._replica_order.append(replica_id)
        self._replicas[replica_id] = self._current_version
        logger.info("Registered replica: %s at version %d", replica_id, self._current_version)

    async def rollout(self, target_version: int | None = None) -> dict:
        if target_version is None:
            target_version = self._current_version
        if target_version not in self._versions:
            logger.error("Version %d not found", target_version)
            return {}

        snapshot = self._versions[target_version]
        results = {}

        if self.rollout_strategy == "immediate":
            for replica_id in self._replica_order:
                results[replica_id] = await self._update_replica(replica_id, snapshot)
                if self.rollback_on_error and not results[replica_id]:
                    await self._rollback_replica(replica_id)
        elif self.rollout_strategy == "staged":
            for i, replica_id in enumerate(self._replica_order):
                logger.info("Staged rollout: replica %d/%d", i + 1, len(self._replica_order))
                success = await self._update_replica(replica_id, snapshot)
                results[replica_id] = success
                if success:
                    await asyncio.sleep(2.0)
                elif self.rollback_on_error:
                    await self._rollback_replica(replica_id)

        return results

    async def _update_replica(self, replica_id: str, snapshot: WeightSnapshot) -> bool:
        self._replicas[replica_id] = snapshot.version
        for cb in self._load_callbacks:
            try:
                if asyncio.iscoroutinefunction(cb):
                    await cb(replica_id, snapshot)
                else:
                    cb(replica_id, snapshot)
            except Exception as e:
                logger.error("Load callback error for %s: %s", replica_id, e)
                return False
        logger.info("Replica %s updated to version %d", replica_id, snapshot.version)
        return True

    async def _rollback_replica(self, replica_id: str) -> bool:
        prev = self._versions.get(self._current_version - 1)
        if prev is None:
            logger.warning("No previous version to rollback to")
            return False
        return await self._update_replica(replica_id, prev)

    def get_replica_status(self) -> dict:
        return {
            rid: {
                "weight_version": v,
                "snapshot": self._versions.get(v).__dict__ if self._versions.get(v) else None,
            }
            for rid, v in self._replicas.items()
        }
