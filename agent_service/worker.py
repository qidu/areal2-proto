# SPDX-License-Identifier: Apache-2.0
"""Agent Service Worker — stateless agent execution + step capture.

Runs any agent paradigm (OpenAI Agents, Claude SDK, Qwen Agent, OpenClaw, etc.)
and captures step-level token logprobs for the trajectory protocol.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

logger = logging.getLogger("agent_worker")


class BaseAgent(ABC):
    """Abstract base for any agent implementation."""

    @abstractmethod
    async def run(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[dict]:
        """Run the agent. Yields step events.

        Each yielded dict has:
          step_index, content, tool_name, tool_args, tool_result,
          token_logp, is_terminal, reward
        """
        ...

    @abstractmethod
    def get_system_prompt(self) -> str: ...
    @abstractmethod
    def get_tools(self) -> list[dict]: ...


@dataclass
class StepCollector:
    gateway_url: str
    session_key: str
    run_id: str
    step_index: int = 0
    _steps: list[dict] = field(default_factory=list)

    async def emit(self, step: dict) -> None:
        self._steps.append(step)
        self.step_index += 1

    def get_steps(self) -> list[dict]:
        return self._steps


@dataclass
class WorkerConfig:
    gateway_url: str = "http://localhost:8080"
    step_callback_url: str | None = None
    max_concurrent_runs: int = 32
    run_timeout_s: float = 600.0


class AgentWorker:
    """Stateless worker that runs agents and captures step trajectories."""

    def __init__(self, config: WorkerConfig | None = None):
        self.config = config or WorkerConfig()
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent_runs)

    async def run_agent(
        self,
        agent: BaseAgent,
        message: str,
        session_key: str,
        run_id: str,
        history: list[dict] | None = None,
    ) -> list[dict]:
        collector = StepCollector(
            gateway_url=self.config.gateway_url,
            session_key=session_key,
            run_id=run_id,
        )
        async with self._semaphore:
            try:
                async for step in agent.run(message, history=history, tools=agent.get_tools()):
                    step["session_key"] = session_key
                    step["run_id"] = run_id
                    await collector.emit(step)
                    if step.get("is_terminal"):
                        break
                return collector.get_steps()
            except asyncio.TimeoutError:
                logger.error("Agent run timed out: session=%s run=%s", session_key, run_id)
                return collector.get_steps()
            except Exception as e:
                logger.error("Agent run error: %s", e, exc_info=True)
                return collector.get_steps()

    async def run_with_timeout(
        self,
        agent: BaseAgent,
        message: str,
        session_key: str,
        run_id: str,
        history: list[dict] | None = None,
    ) -> list[dict]:
        return await asyncio.wait_for(
            self.run_agent(agent, message, session_key, run_id, history),
            timeout=self.config.run_timeout_s,
        )
