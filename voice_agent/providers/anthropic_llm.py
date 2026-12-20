"""Streaming LLM via the official Anthropic Python SDK.

Defaults to Claude Opus 5.5 at low effort (thinking cannot be switched off on
this model; low effort keeps it short). Set VA_ANTHROPIC_FAST=1 for fast mode
(higher output speed at a premium price). Server-side fallbacks are on, so a
safety-classifier decline is retried on another model inside the same call.
Model override: VA_LLM_MODEL. Auth: ANTHROPIC_API_KEY, or `ant auth login`.
"""
import os

from ..dialogue import SYSTEM_PROMPT, Action
from .base import user_first

DEFAULT_MODEL = "claude-opus-5-5"
REFUSAL_LINE = {"en": "Sorry, I can't help with that on this line.",
                "hi": "माफ़ कीजिए, इसमें मैं मदद नहीं कर सकती.",
                "te": "Sorry, I can't help with that on this line."}


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str | None = None, client=None):
        import anthropic  # imported here so the rest of the project runs without it

        self.client = client or anthropic.AsyncAnthropic()
        self.model = model or os.environ.get("VA_LLM_MODEL") or DEFAULT_MODEL
        self.effort = os.environ.get("VA_ANTHROPIC_EFFORT", "low")
        self.fast = os.environ.get("VA_ANTHROPIC_FAST") == "1"

    async def warmup(self) -> None:
        try:  # opens the pooled connection; listing models is free
            await self.client.models.list(limit=1)
        except Exception:
            pass

    def request(self, messages: list[dict], note: str) -> dict:
        kwargs = dict(
            model=self.model,
            max_tokens=2048,                       # covers adaptive thinking plus a short reply
            system=SYSTEM_PROMPT + note,
            messages=user_first(messages),
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if self.fast:
            kwargs["speed"] = "fast"
        return kwargs

    async def stream(self, messages: list[dict], note: str, action: Action):
        said = False
        async with self.client.beta.messages.stream(**self.request(messages, note)) as s:
            async for text in s.text_stream:
                said = True
                yield text
            final = await s.get_final_message()
        if final.stop_reason == "refusal" and not said:
            yield REFUSAL_LINE.get(action.lang, REFUSAL_LINE["en"])
