"""The three interfaces every provider implements.

    LLM.stream(messages, note, action)  -> async iterator of text tokens
    TTS.stream(text, lang)              -> async iterator of 16 kHz mono int16 PCM bytes
    STT.run(audio_frames, out_queue)    -> puts events (see events.py)

Cancelling the task that iterates a stream must stop the request; every
provider here closes its HTTP stream or socket in a `finally` / context manager.
"""
from typing import AsyncIterator, Protocol

import httpx

from ..dialogue import Action

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2


class ProviderError(RuntimeError):
    pass


class RetryTransport(httpx.AsyncHTTPTransport):
    """Send a request again, once, if the connection dies before any response.

    Servers close idle connections without notice, and between turns ours are idle.
    """

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await super().handle_async_request(request)
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError):
            return await super().handle_async_request(request)


def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=RetryTransport(), timeout=httpx.Timeout(20.0, connect=5.0))


class LLM(Protocol):
    name: str

    def stream(self, messages: list[dict], note: str, action: Action) -> AsyncIterator[str]: ...

    async def warmup(self) -> None: ...


class TTS(Protocol):
    name: str

    def stream(self, text: str, lang: str) -> AsyncIterator[bytes]: ...

    async def warmup(self) -> None: ...


def user_first(messages: list[dict]) -> list[dict]:
    """Drop leading assistant turns (our greeting); some APIs require a user turn first."""
    i = 0
    while i < len(messages) and messages[i]["role"] != "user":
        i += 1
    return messages[i:]


async def even_bytes(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Re-chunk a byte stream so no chunk splits a 16-bit sample."""
    carry = b""
    async for c in chunks:
        c = carry + c
        cut = len(c) - (len(c) % 2)
        carry = c[cut:]
        if cut:
            yield c[:cut]
