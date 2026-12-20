"""Where agent audio goes, and where caller audio comes from.

NullSink   plays nothing but takes real (clock) time, for simulations.
SpeakerSink plays through the sound card via `sounddevice` (live and chat modes).
MicSource  reads 20 ms frames from the microphone (live mode).

All sinks share one contract: play() returns once that audio has (nearly)
finished playing; stop() silences output at once (barge-in); duck() lowers the
volume while we work out whether the caller is really interrupting.
"""
import asyncio
import threading
from array import array

from . import clock
from .providers.base import BYTES_PER_SECOND, SAMPLE_RATE


class NullSink:
    def __init__(self):
        self.ducked = False

    async def play(self, pcm: bytes) -> None:
        await clock.sleep(len(pcm) / BYTES_PER_SECOND)

    def stop(self) -> None:
        pass

    def duck(self) -> None:
        self.ducked = True

    def unduck(self) -> None:
        self.ducked = False

    async def drain(self) -> None:
        pass


class SpeakerSink:
    LEAD = 0.08  # return from play() this many seconds early so the next chunk is queued gap-free

    def __init__(self):
        import sounddevice as sd  # optional dependency, imported only for audio modes

        self.buf = bytearray()
        self.lock = threading.Lock()
        self.gain = 1.0
        self.played = 0
        self.written = 0
        self.stream = sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                         blocksize=SAMPLE_RATE // 50, callback=self._callback)
        self.stream.start()

    def _callback(self, outdata, frames, time_info, status) -> None:
        n = frames * 2
        with self.lock:
            chunk = bytes(self.buf[:n])
            del self.buf[:n]
            self.played += len(chunk)
            gain = self.gain
        if gain != 1.0 and chunk:
            samples = array("h", chunk)
            chunk = array("h", (int(s * gain) for s in samples)).tobytes()
        outdata[:] = chunk.ljust(n, b"\x00")

    async def play(self, pcm: bytes) -> None:
        with self.lock:
            self.buf.extend(pcm)
            self.written += len(pcm)
            target = self.written - int(self.LEAD * BYTES_PER_SECOND)
        while self.played < target:
            await asyncio.sleep(0.01)

    def stop(self) -> None:
        with self.lock:
            self.buf.clear()
            self.played = self.written = 0
            self.gain = 1.0

    def duck(self) -> None:
        self.gain = 0.3

    def unduck(self) -> None:
        self.gain = 1.0

    async def drain(self) -> None:
        while True:
            with self.lock:
                if not self.buf:
                    return
            await asyncio.sleep(0.01)


class MicSource:
    """Async iterator of 20 ms, 16 kHz, mono int16 microphone frames."""

    def __init__(self):
        import sounddevice as sd

        self.loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.stream = sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                        blocksize=SAMPLE_RATE // 50, callback=self._callback)

    def _callback(self, indata, frames, time_info, status) -> None:
        self.loop.call_soon_threadsafe(self.queue.put_nowait, bytes(indata))

    async def frames(self):
        self.stream.start()
        try:
            while True:
                yield await self.queue.get()
        finally:
            self.stream.stop()
