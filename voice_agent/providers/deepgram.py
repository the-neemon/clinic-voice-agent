"""Deepgram streaming speech-to-text (WebSocket) and Aura text-to-speech (HTTP).

STT: nova-3 with language=multi handles English and Hindi, including code
switching inside one sentence. We use Deepgram's own endpointing for the base
silence and layer our turn logic (backchannels, fillers, adaptive wait) on top.
Key: DEEPGRAM_API_KEY. Free tier credit is enough for many test calls.
"""
import asyncio
import json
import os
from urllib.parse import urlencode

import httpx

from .. import clock
from ..events import Endpoint, SpeechStarted, Words
from .base import BYTES_PER_SECOND, SAMPLE_RATE, ProviderError, even_bytes

STT_URL = "wss://api.deepgram.com/v1/listen"
TTS_URL = "https://api.deepgram.com/v1/speak"


def _key(api_key: str | None) -> str:
    key = api_key or os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        raise ProviderError("deepgram: set DEEPGRAM_API_KEY")
    return key


class DeepgramSTT:
    name = "deepgram"

    def __init__(self, endpoint_ms: int, api_key: str | None = None, url: str = STT_URL,
                 model: str | None = None, language: str | None = None, vad_events: bool = True):
        self.key = _key(api_key)
        self.url = url
        self.params = {
            "model": model or os.environ.get("VA_STT_MODEL", "nova-3"),
            "language": language or os.environ.get("VA_STT_LANGUAGE", "multi"),
            "encoding": "linear16", "sample_rate": SAMPLE_RATE, "channels": 1,
            "interim_results": "true",       # partial words, needed for fast barge-in
            "endpointing": endpoint_ms,      # silence before speech_final
            "utterance_end_ms": 1000,        # backup end-of-speech signal in noise
            # SpeechStarted from Deepgram; off when a local VAD already does this job faster
            "vad_events": "true" if vad_events else "false",
            "smart_format": "true",          # "four pm" -> "4 PM", easier to parse
        }

    async def run(self, frames, out: asyncio.Queue) -> None:
        """Stream audio frames up, push SpeechStarted / Words / Endpoint into `out`."""
        from websockets.asyncio.client import connect

        uri = f"{self.url}?{urlencode(self.params)}"
        async with connect(uri, additional_headers={"Authorization": f"Token {self.key}"}) as ws:
            t0, sent = clock.now(), 0.0  # t0: when the first audio was captured

            async def send():
                nonlocal t0, sent
                try:
                    async for frame in frames:
                        # Audio that queued up while we connected goes out in a burst, so it began
                        # before now. Without this every word would be timed that much too late.
                        sent += len(frame) / BYTES_PER_SECOND
                        t0 = min(t0, clock.now() - sent)
                        await ws.send(frame)
                finally:
                    try:  # tell Deepgram to flush the last words and close
                        await ws.send(json.dumps({"type": "CloseStream"}))
                    except Exception:
                        pass

            sender = asyncio.create_task(send())
            try:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    for ev in parse_message(json.loads(raw), t0):
                        await out.put(ev)
            finally:
                sender.cancel()


def parse_message(msg: dict, t0: float) -> list:
    """Map one Deepgram message onto our events. Times are converted to the shared clock."""
    kind = msg.get("type")
    if kind == "SpeechStarted":
        return [SpeechStarted(t0 + float(msg.get("timestamp", 0.0)))]
    if kind == "UtteranceEnd":
        return [Endpoint(source="utterance_end")]
    if kind != "Results":
        return []
    alts = msg.get("channel", {}).get("alternatives") or [{}]
    alt = alts[0]
    text = alt.get("transcript", "").strip()
    words = [(w.get("punctuated_word") or w.get("word", ""), t0 + w["start"], t0 + w["end"])
             for w in alt.get("words", [])]
    events: list = []
    if text:
        events.append(Words(text, bool(msg.get("is_final")), words))
    if msg.get("speech_final"):
        events.append(Endpoint(source="speech_final"))
    return events


class DeepgramTTS:
    """Aura-2 voices. English only at the time of writing; use ElevenLabs for Hindi."""
    name = "deepgram"

    def __init__(self, api_key: str | None = None, voice: str | None = None, url: str = TTS_URL,
                 client: httpx.AsyncClient | None = None):
        self.key = _key(api_key)
        self.voice = voice or os.environ.get("VA_TTS_VOICE", "aura-2-thalia-en")
        self.url = url
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0))

    async def warmup(self) -> None:
        try:
            await self.client.get("https://api.deepgram.com/v1/projects",
                                  headers={"Authorization": f"Token {self.key}"})
        except httpx.HTTPError:
            pass

    async def stream(self, text: str, lang: str):
        params = {"model": self.voice, "encoding": "linear16", "sample_rate": SAMPLE_RATE, "container": "none"}
        async with self.client.stream("POST", self.url, params=params, json={"text": text},
                                      headers={"Authorization": f"Token {self.key}"}) as r:
            if r.status_code != 200:
                raise ProviderError(f"deepgram tts HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            async for chunk in even_bytes(r.aiter_bytes()):
                yield chunk
