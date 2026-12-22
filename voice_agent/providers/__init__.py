"""Pick providers by name (CLI flag) or environment (VA_LLM, VA_TTS)."""
import os
import random

from .base import ProviderError

LLM_CHOICES = ["mock", "groq", "openai", "gemini", "openrouter", "ollama", "anthropic"]
TTS_CHOICES = ["mock", "elevenlabs", "deepgram"]


def make_llm(name: str | None, rng: random.Random, hedge_ms: int | None = None, metrics=None):
    """The LLM, wrapped in a hedge when a backup is configured (VA_LLM_BACKUP, or mock in simulations)."""
    llm = _make_one(name, rng)
    backup_name = os.environ.get("VA_LLM_BACKUP") or ("mock" if llm.name == "mock" else None)
    hedge_ms = int(os.environ.get("VA_HEDGE_MS", 0)) or hedge_ms
    if hedge_ms and backup_name:
        from .hedge import HedgedLLM
        backup = _make_one(backup_name, random.Random(rng.random()))
        return HedgedLLM(llm, backup, hedge_ms / 1000, metrics)
    return llm


def _make_one(name: str | None, rng: random.Random):
    # "groq" or "groq:some-model"
    name, _, model = (name or os.environ.get("VA_LLM", "mock")).partition(":")
    if name == "mock":
        from .mock import MockLLM
        return MockLLM(rng)
    if name == "anthropic":
        from .anthropic_llm import AnthropicLLM
        return AnthropicLLM()
    from .openai_compat import PRESETS, OpenAICompatLLM
    if name not in PRESETS:
        raise ProviderError(f"unknown LLM '{name}', choose from {LLM_CHOICES}")
    return OpenAICompatLLM(name, model=model or None)


def make_tts(name: str | None, rng: random.Random):
    name = name or os.environ.get("VA_TTS", "mock")
    if name == "mock":
        from .mock import MockTTS
        return MockTTS(rng)
    if name == "elevenlabs":
        from .elevenlabs import ElevenLabsTTS
        return ElevenLabsTTS()
    if name == "deepgram":
        from .deepgram import DeepgramTTS
        return DeepgramTTS()
    raise ProviderError(f"unknown TTS '{name}', choose from {TTS_CHOICES}")


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader (KEY=value lines), so no extra dependency is needed."""
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
