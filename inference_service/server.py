# SPDX-License-Identifier: Apache-2.0
"""Inference Service — lightweight model serving with dynamic weight loading.

Receives chat completions requests, runs inference, returns responses.
Weights are loaded dynamically from WeightUpdateService, enabling
zero-downtime model updates. OpenAI-compatible /v1/chat/completions API.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger("inference_server")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 2048
    stream: bool = False


class MockInferenceEngine:
    """Mock inference engine for prototype. Replace with SGLang/vLLM/TGI in production."""

    def __init__(self, model_name: str = "Qwen/Qwen2-7B-Instruct"):
        self.model_name = model_name
        self.current_weights_version: int = 0
        self._device = "cpu"  # Would be "cuda" in production

    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.01)  # Simulate inference latency
        return f"[{self.model_name}] Response to: {prompt[:80]}..."

    async def generate_stream(self, prompt: str, **kwargs):
        result = await self.generate(prompt, **kwargs)
        for i in range(0, len(result), 10):
            await asyncio.sleep(0.005)
            yield result[i:i + 10]

    def load_weights(self, version: int) -> None:
        self.current_weights_version = version
        logger.info("Inference engine loaded weights version %d", version)


@dataclass
class InferenceServer:
    engine: MockInferenceEngine
    weight_update_service: Any = None
    port: int = 8900

    def create_app(self) -> FastAPI:
        app = FastAPI(title="AReaL Inference Service v2.0")

        @app.post("/v1/chat/completions")
        async def chat_completions(req: ChatCompletionRequest):
            prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
            if req.stream:
                return StreamingResponse(
                    self._stream_response(prompt, req),
                    media_type="text/event-stream",
                )
            else:
                text = await self.engine.generate(
                    prompt, temperature=req.temperature, max_tokens=req.max_tokens
                )
                return {
                    "id": f"chatcmpl-{int(time.time()*1000)}",
                    "model": req.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }

        @app.get("/health")
        async def health():
            return {
                "status": "ok",
                "model": self.engine.model_name,
                "weight_version": self.engine.current_weights_version,
            }

        @app.get("/weight_version")
        async def weight_version():
            return {"version": self.engine.current_weights_version}

        return app

    async def _stream_response(self, prompt: str, req: ChatCompletionRequest):
        async for chunk in self.engine.generate_stream(prompt, temperature=req.temperature):
            data = f'data: {{"choices": [{{"delta": {{"content": "{chunk}"}}}}]}}\n\n'
            yield data
        yield "data: [DONE]\n\n"

    def run(self, host: str = "0.0.0.0", port: int | None = None):
        import uvicorn
        uvicorn.run(self.create_app(), host=host, port=port or self.port, log_level="info")
