"""Streaming LLM for any OpenAI-compatible chat API: Groq, OpenAI, Gemini, OpenRouter, Ollama.

Raw httpx + server-sent events, so one small class covers every vendor that
speaks `POST /chat/completions` with `"stream": true`.
"""
import json
import os

import httpx

from ..dialogue import SYSTEM_PROMPT, Action
from .base import ProviderError

# name: (base url, env var holding the key, default model, name of the max-tokens field)
PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "qwen/qwen3.8-27b", "max_tokens"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4.1-mini", "max_completion_tokens"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
               "gemini-2.5-flash-lite", "max_tokens"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                   "meta-llama/llama-3.1-8b-instruct", "max_tokens"),
    "ollama": ("http://localhost:11434/v1", None, "llama3.2:3b", "max_tokens"),
}

# Reasoning models think before the first word. Turn that off or down, it is all latency here.
MODEL_OPTIONS = {
    "qwen/qwen3.8-27b": {"reasoning_effort": "none"},
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "max_tokens": 300},  # its thinking counts as output
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "max_tokens": 300},
}


class OpenAICompatLLM:
    def __init__(self, preset: str, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None, client: httpx.AsyncClient | None = None):
        base, key_env, default_model, self.max_field = PRESETS[preset]
        self.name = preset
        self.base = (base_url or os.environ.get("VA_LLM_BASE_URL") or base).rstrip("/")
        self.model = model or os.environ.get("VA_LLM_MODEL") or default_model
        self.key = api_key or (os.environ.get(key_env) if key_env else "ollama")
        if not self.key:
            raise ProviderError(f"{preset}: set {key_env}")
        # one pooled client, so the TLS connection is reused across turns
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0))

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    async def warmup(self) -> None:
        """Open the TCP/TLS connection before the caller speaks, so turn 1 does not pay for it."""
        try:
            await self.client.get(f"{self.base}/models", headers=self._headers())
        except httpx.HTTPError:
            pass

    def body(self, messages: list[dict], note: str) -> dict:
        return {
            "model": self.model,
            "stream": True,
            "temperature": 0.3,
            self.max_field: 150,  # one or two spoken sentences
            # the per-turn note goes in the system message: every vendor accepts that shape
            "messages": [{"role": "system", "content": SYSTEM_PROMPT + note}, *messages],
            **(MODEL_OPTIONS.get(self.model, {}) if self.name == "groq" else {}),
        }

    async def stream(self, messages: list[dict], note: str, action: Action):
        url = f"{self.base}/chat/completions"
        async with self.client.stream("POST", url, headers=self._headers(), json=self.body(messages, note)) as r:
            if r.status_code != 200:
                raise ProviderError(f"{self.name} HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            async for line in r.aiter_lines():
                text = parse_sse_line(line)
                if text is None:
                    break
                if text:
                    yield text


def parse_sse_line(line: str) -> str | None:
    """'' for lines with no text, None at the end of the stream, else the text delta."""
    if not line.startswith("data:"):
        return ""
    data = line[5:].strip()
    if data == "[DONE]":
        return None
    try:
        choices = json.loads(data).get("choices") or []
    except json.JSONDecodeError:
        return ""
    if not choices:
        return ""
    return (choices[0].get("delta") or {}).get("content") or ""
