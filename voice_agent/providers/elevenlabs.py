"""ElevenLabs streaming text-to-speech. Flash v2.5 is their low-latency model and speaks Hindi.

Key: ELEVENLABS_API_KEY (the free tier has a monthly character allowance).
Voice: ELEVENLABS_VOICE_ID, default is a stock multilingual voice.
"""
import os

import httpx

from .base import SAMPLE_RATE, ProviderError, even_bytes

BASE_URL = "https://api.elevenlabs.io"
DEFAULT_VOICE = "EXAVITQu4vr4xnSDxMaL"  # Sarah, a premade voice: the free tier refuses library voices


class ElevenLabsTTS:
    name = "elevenlabs"

    def __init__(self, api_key: str | None = None, voice_id: str | None = None, base_url: str = BASE_URL,
                 model: str | None = None, client: httpx.AsyncClient | None = None):
        self.key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.key:
            raise ProviderError("elevenlabs: set ELEVENLABS_API_KEY")
        self.voice = voice_id or os.environ.get("ELEVENLABS_VOICE_ID", DEFAULT_VOICE)
        self.model = model or os.environ.get("ELEVENLABS_MODEL", "eleven_flash_v2_5")
        self.base = base_url.rstrip("/")
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0))

    async def warmup(self) -> None:
        try:
            await self.client.get(f"{self.base}/v1/models", headers={"xi-api-key": self.key})
        except httpx.HTTPError:
            pass

    async def stream(self, text: str, lang: str):
        url = f"{self.base}/v1/text-to-speech/{self.voice}/stream"
        async with self.client.stream("POST", url, params={"output_format": f"pcm_{SAMPLE_RATE}"},
                                      headers={"xi-api-key": self.key},
                                      json={"text": text, "model_id": self.model}) as r:
            if r.status_code != 200:
                raise ProviderError(f"elevenlabs HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            async for chunk in even_bytes(r.aiter_bytes()):
                yield chunk
