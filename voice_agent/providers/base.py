"""The three interfaces every provider implements.

    LLM.stream(messages, note, action)  -> async iterator of text tokens
    TTS.stream(text, lang)              -> async iterator of 16 kHz mono int16 PCM bytes
    STT.run(audio_frames, out_queue)    -> puts events.SpeechStarted / Words / Endpoint

Cancelling the task that iterates a stream must stop the request; every
provider here closes its HTTP stream or socket in a `finally` / context manager.
"""
from typing import AsyncIterator, Protocol

from ..dialogue import Action

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2


class ProviderError(RuntimeError):
    pass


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
