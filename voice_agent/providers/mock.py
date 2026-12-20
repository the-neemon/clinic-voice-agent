"""Mock LLM and TTS with long-tailed, randomised latency.

The medians are typical published numbers for fast hosted providers; they are
assumptions, not measurements. Change them with the environment variables
below to model a different stack, e.g. MOCK_LLM_TTFT_MS=150 for a Groq-like LLM.
"""
import os
import random

from .. import clock
from ..dialogue import Action
from ..text import tokens
from .base import BYTES_PER_SECOND


def _ms(name: str, default: int) -> float:
    return int(os.environ.get(name, default)) / 1000


class Latency:
    def __init__(self, rng: random.Random):
        self.rng = rng

    def sample(self, median: float, spread: float = 0.35) -> float:
        return median * self.rng.lognormvariate(0, spread)


class MockLLM:
    name = "mock"

    def __init__(self, rng: random.Random):
        self.lat = Latency(rng)
        self.ttft = _ms("MOCK_LLM_TTFT_MS", 350)
        self.gap = _ms("MOCK_LLM_TOKEN_MS", 25)
        # hosted LLMs occasionally stall (queueing, rate limits, cold replicas)
        self.stall_p = float(os.environ.get("MOCK_LLM_STALL_P", 0.04))
        self.stall = _ms("MOCK_LLM_STALL_MS", 1500)

    async def warmup(self) -> None:
        pass

    async def stream(self, messages: list[dict], note: str, action: Action):
        wait = self.lat.sample(self.ttft, 0.45)
        if self.lat.rng.random() < self.stall_p:
            wait += self.stall
        await clock.sleep(wait)
        for word in action.template().split(" "):
            yield word + " "
            await clock.sleep(self.lat.sample(self.gap))


class MockTTS:
    """Yields silent PCM. Duration follows word count, so playback time is realistic."""
    name = "mock"
    SECONDS_PER_WORD = 0.28
    FRAME = 0.1  # seconds of audio per chunk

    def __init__(self, rng: random.Random):
        self.lat = Latency(rng)
        self.ttfb = _ms("MOCK_TTS_TTFB_MS", 200)

    async def warmup(self) -> None:
        pass

    async def stream(self, text: str, lang: str):
        await clock.sleep(self.lat.sample(self.ttfb, 0.4))
        seconds = max(1, len(tokens(text))) * self.SECONDS_PER_WORD
        frames = max(1, round(seconds / self.FRAME))
        frame = bytes(int(BYTES_PER_SECOND * self.FRAME))
        for _ in range(frames):
            yield frame
            await clock.sleep(self.FRAME * 0.2)  # synthesis runs ~5x faster than real time
