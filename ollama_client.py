"""Ollama OpenAI-compatible client for inference / Gradio."""

from __future__ import annotations

import json
import logging
from typing import Generator, Optional
from urllib.request import Request, urlopen

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, SYSTEM_PROMPT, GenConfig

logger = logging.getLogger(__name__)


class OllamaAssistant:
    """Chat via Ollama's /v1/chat/completions endpoint."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        logger.info("OllamaAssistant ready | url=%s model=%s", self.base_url, self.model)

    def _messages(self, user_query: str) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]

    def _post(self, payload: dict, stream: bool = False):
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urlopen(req, timeout=300)

    def ask(self, query: str, temperature: float = 0.5, max_new_tokens: int = 256) -> str:
        payload = {
            "model": self.model,
            "messages": self._messages(query),
            "temperature": temperature,
            "max_tokens": int(max_new_tokens),
            "stream": False,
        }
        with self._post(payload) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()

    def ask_stream(
        self, query: str, temperature: float = 0.5, max_new_tokens: int = 256
    ) -> Generator[str, None, None]:
        payload = {
            "model": self.model,
            "messages": self._messages(query),
            "temperature": temperature,
            "max_tokens": int(max_new_tokens),
            "stream": True,
        }
        accumulated = ""
        with self._post(payload, stream=True) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    accumulated += delta
                    yield accumulated


def ollama_reachable(base_url: str = OLLAMA_BASE_URL) -> bool:
    root = base_url.replace("/v1", "").rstrip("/")
    try:
        with urlopen(f"{root}/api/tags", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False
