# SPDX-License-Identifier: Apache-2.0
"""Example: OpenClaw-compatible agent using AReaL 2.0 protocol.

Shows how to integrate the AReaL 2.0 trajectory protocol with an
OpenClaw-style agent workflow.

Usage:
  python examples/openclaw_integration.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass

from areal_core.protocol import (
    RequestFrame, ResponseFrame, EventFrame,
    RunStatus, FrameType, RequestMethod,
)
from agent_service.worker import BaseAgent

logger = logging.getLogger("openclaw_example")


class MockOpenClawAgent(BaseAgent):
    """Mock agent simulating OpenClaw-style tool-use reasoning.

    Replace with actual OpenClaw SDK:
      from openclaw import Agent
      agent = Agent(model="gpt-4o", tools=[...])
    """

    async def run(
        self,
        message: str,
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
    ):
        step_index = 0
        reasoning_steps = [
            f"User asked: {message}",
            "Searching for relevant information...",
            "[TOOL: search {"query": "..."}]",
            "[TOOL_RESULT: Found 3 results]",
            "Based on the search results, here's my answer.",
            "Conclusion: this is the best approach.",
        ]
        for text in reasoning_steps:
            is_terminal = text == reasoning_steps[-1]
            tool_name = None
            tool_args = None

            if "[TOOL:" in text:
                parts = text.split("[TOOL:", 1)
                text = parts[0].strip()
                tool_part = parts[1].rstrip("]").replace("]", "")
                tool_name, args = tool_part.split(" ", 1)
                tool_args = {"raw": args}
                tool_result = "[TOOL_RESULT: Search completed]"
                yield {
                    "step_index": step_index,
                    "content": text,
                    "tool_name": tool_name,
                    "tool_args": tool_args,
                    "tool_result": tool_result,
                    "token_logp": -0.5 - step_index * 0.1,
                    "is_terminal": False,
                    "reward": 0.0,
                }
                step_index += 1
            else:
                yield {
                    "step_index": step_index,
                    "content": text,
                    "tool_name": None,
                    "tool_args": None,
                    "tool_result": None,
                    "token_logp": -0.5 - step_index * 0.1,
                    "is_terminal": is_terminal,
                    "reward": 1.0 if is_terminal else 0.0,
                }
                step_index += 1
            await asyncio.sleep(0.05)

    def get_system_prompt(self) -> str:
        return "You are a helpful AI assistant with search and calculator tools."

    def get_tools(self) -> list[dict]:
        return [
            {"name": "search", "description": "Search the web", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
            {"name": "calculator", "description": "Perform calculations", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}}},
        ]


@dataclass
class OpenClawClient:
    """Client that connects to the AReaL 2.0 Agent Gateway via WebSocket."""
    gateway_url: str = "ws://localhost:8080/ws"
    api_key: str = "test-api-key"
    agent: BaseAgent | None = None

    async def run_session(self, session_key: str, message: str,
                          history: list[dict] | None = None) -> list[dict]:
        """Run a complete agent session via WebSocket."""
        headers = {"x-api-key": self.api_key}
        all_steps = []

        try:
            import websockets
            async with websockets.connect(
                f"{self.gateway_url}/{session_key}",
                extra_headers=headers,
            ) as ws:
                # 1. Start run
                req = RequestFrame(
                    id=str(uuid.uuid4()),
                    method=RequestMethod.START_RUN,
                    params={"message": message, "history": history or []},
                )
                await ws.send(json.dumps(req.to_dict()))
                res_raw = await ws.recv()
                logger.info("Run started: %s", json.loads(res_raw).get("payload", {}))

                # 2. Run agent and stream steps
                if self.agent:
                    async for step in self.agent.run(message, history=history,
                                                     tools=self.agent.get_tools()):
                        step_frame = {
                            "type": "step",
                            "step_index": step["step_index"],
                            "token_logp": step.get("token_logp", 0.0),
                            "tool_name": step.get("tool_name"),
                            "tool_args": step.get("tool_args"),
                            "tool_result": step.get("tool_result"),
                            "is_terminal": step.get("is_terminal", False),
                            "reward": step.get("reward", 0.0),
                        }
                        await ws.send(json.dumps(step_frame))
                        all_steps.append(step)

                        if step.get("is_terminal"):
                            reward_req = RequestFrame(
                                id=str(uuid.uuid4()),
                                method=RequestMethod.SET_REWARD,
                                params={"reward": step.get("reward", 1.0)},
                            )
                            await ws.send(json.dumps(reward_req.to_dict()))

                # 3. Export trajectory
                export_req = RequestFrame(
                    id=str(uuid.uuid4()),
                    method=RequestMethod.EXPORT_TRAJ,
                    params={},
                )
                await ws.send(json.dumps(export_req.to_dict()))
                export_res = await ws.recv()
                logger.info("Trajectory exported: %s", json.loads(export_res).get("event", ""))

        except Exception as e:
            logger.warning("WebSocket not available, running standalone: %s", e)
            # Fallback: run agent directly without gateway
            if self.agent:
                async for step in self.agent.run(message, history=history,
                                                 tools=self.agent.get_tools()):
                    all_steps.append(step)
                    if step.get("is_terminal"):
                        break

        return all_steps


async def main():
    logging.basicConfig(level=logging.INFO)
    client = OpenClawClient(
        gateway_url="ws://localhost:8080/ws",
        api_key="test-api-key",
        agent=MockOpenClawAgent(),
    )
    steps = await client.run_session("session-001", "What is the capital of France?")
    logger.info("Session complete. Steps captured: %d", len(steps))
    for step in steps:
        logger.info("  Step %d: tool=%s terminal=%s reward=%.1f",
                    step["step_index"], step.get("tool_name"),
                    step.get("is_terminal"), step.get("reward", 0))


if __name__ == "__main__":
    asyncio.run(main())
