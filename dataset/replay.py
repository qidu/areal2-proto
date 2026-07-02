"""Dataset loaders for replay-based RL training.

These support the paper's offline-mode training pipeline: replay recorded
trajectories from real production workloads into the training service.
"""

from __future__ import annotations

import json
import logging
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

logger = logging.getLogger("dataset")


@dataclass
class TrajectoryRecord:
    """A single replayable trajectory record.

    Format is identical to what DataProxy.export_session() produces,
    ensuring end-to-end format consistency.
    """
    session_key: str
    steps: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    created_at: float = 0.0
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_export(cls, d):
        return cls(
            session_key=d["session_key"],
            steps=d.get("steps", []),
            rewards=d.get("rewards", []),
            created_at=d.get("created_at", 0.0),
            metadata=d.get("metadata", {}),
        )

    def to_training_dict(self):
        return {
            "steps": self.steps,
            "rewards": self.rewards,
            "metadata": self.metadata,
        }

    def is_rejected(self):
        return self.metadata.get("_rejected", False) or len(self.steps) < 1


class ReplayDataset(ABC):
    @abstractmethod
    def __iter__(self): ...
    @abstractmethod
    def __len__(self): ...
    @abstractmethod
    def filter(self, predicate): ...


class InMemoryReplayDataset(ReplayDataset):
    def __init__(self, records=None):
        self._records = records or []

    def add(self, record):
        self._records.append(record)

    def __iter__(self):
        for r in self._records:
            yield r

    def __len__(self):
        return len(self._records)

    def filter(self, predicate):
        return InMemoryReplayDataset([r for r in self._records if predicate(r)])

    def sample(self, n, rng=None):
        rng = rng or random.Random()
        return rng.sample(self._records, min(n, len(self._records)))

    def rejected_count(self):
        return sum(1 for r in self._records if r.is_rejected())

    def stats(self):
        correct = sum(1 for r in self._records
                      if r.metadata.get("is_correct", False))
        return {
            "total": len(self._records),
            "correct": correct,
            "accuracy": correct / len(self._records) if self._records else 0,
            "rejected": self.rejected_count(),
            "mean_steps": sum(len(r.steps) for r in self._records) / max(len(self._records), 1),
        }


class JsonlReplayDataset(ReplayDataset):
    """Replay dataset stored as JSONL on disk."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        self._records = self._load()

    def _load(self):
        records = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    records.append(TrajectoryRecord.from_export(d))
                except json.JSONDecodeError as e:
                    logger.warning("Skipping malformed line: %s", e)
        return records

    def __iter__(self):
        return iter(self._records)

    def __len__(self):
        return len(self._records)

    def filter(self, predicate):
        return InMemoryReplayDataset([r for r in self._records if predicate(r)])


def synthetic_math_dataset(n=1000, seed=42):
    """Generate a synthetic math reasoning dataset for testing."""
    r = random.Random(seed)
    ds = InMemoryReplayDataset()

    for i in range(n):
        a = r.randint(1, 100)
        b = r.randint(1, 100)
        answer = a + b
        correct = r.random() < 0.6
        mock_answer = answer if correct else answer + r.choice([-2, -1, 1, 2])

        n_steps = r.randint(3, 8)
        steps = []
        rewards = []
        for step_idx in range(n_steps):
            is_terminal = step_idx == n_steps - 1
            steps.append({
                "step_index": step_idx,
                "token_logp": r.uniform(-1.5, -0.2),
                "token_ids": list(range(r.randint(10, 50))),
                "tool_name": None,
                "tool_args": None,
                "tool_result": None,
                "is_terminal": is_terminal,
                "session_key": f"math-{i:04d}",
                "run_id": f"run-{i:04d}",
                "metadata": {"problem": f"{a} + {b}", "problem_id": i},
            })
            rewards.append(1.0 if is_terminal and correct else 0.0)

        ds.add(TrajectoryRecord(
            session_key=f"math-{i:04d}",
            steps=steps,
            rewards=rewards,
            metadata={
                "ground_truth": answer,
                "predicted": mock_answer,
                "is_correct": correct,
                "dataset": "synthetic_math",
            },
        ))

    return ds
