"""Where agent audio goes, and where caller audio comes from.

Every sink has one contract:
  play(pcm)   returns once that audio has (nearly) finished playing
  stop()      silence now and forget queued audio (barge-in)
  pause()     silence now but keep the position; resume() carries on from there
  duck()      lower the volume while we work out whether the caller is interrupting

NullSink     plays nothing but takes real (clock) time, for simulations.
SpeakerSink  plays through the sound card via `sounddevice`.
(WebSink, in web.py, streams to a browser.)
MicSource    reads 20 ms frames from the microphone.
"""
import asyncio
import threading
from array import array

from . import clock
from .providers.base import BYTES_PER_SECOND, SAMPLE_RATE


class TimedSink:
    """Tracks where playback would be, assuming the device plays in real time.

    Subclasses send the audio somewhere; this class handles the waiting, so
    play() blocks for as long as the audio takes, and stays blocked while paused.
    """
    LEAD = 0.08  # hand the next chunk over this early so playback has no gaps

    def __init__(self):
        self.until = 0.0                 # clock time at which queued audio runs out
        self.paused_at: float | None = None
        self._running = asyncio.Event()
        self._running.set()
        self._stopped = 0                # bumped by stop(), wakes waiting play() calls
        self.ducked = False

    # --- hooks for subclasses
    def _send(self, pcm: bytes) -> None: ...
    def _on_stop(self) -> None: ...
    def _on_pause(self, paused: bool) -> None: ...
    def _on_duck(self, ducked: bool) -> None: ...

    async def play(self, pcm: bytes) -> None:
        start = self.paused_at if self.paused_at is not None else clock.now()
        self.until = max(start, self.until) + len(pcm) / BYTES_PER_SECOND
        self._send(pcm)
        generation = self._stopped
        while generation == self._stopped:
            await self._running.wait()
            remaining = self.until - self.LEAD - clock.now()
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining, 0.05) * clock.get_scale())

    def stop(self) -> None:
        self.until = 0.0
        self.paused_at = None
        self._stopped += 1
        self._running.set()
        self.ducked = False
        self._on_stop()

    def pause(self) -> None:
        if self.paused_at is None:
            self.paused_at = clock.now()
            self._running.clear()
            self._on_pause(True)

    def resume(self) -> None:
        if self.paused_at is not None:
            self.until += clock.now() - self.paused_at
            self.paused_at = None
            self._running.set()
            self._on_pause(False)

    @property
    def paused(self) -> bool:
        return self.paused_at is not None

    def duck(self) -> None:
        self.ducked = True
        self._on_duck(True)

    def unduck(self) -> None:
        self.ducked = False
        self._on_duck(False)

    async def drain(self) -> None:
        while True:
            await self._running.wait()
            remaining = self.until - clock.now()
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining, 0.05) * clock.get_scale())


class NullSink(TimedSink):
    """Silent sink with real timing, for simulations and text chat."""


class SpeakerSink(TimedSink):
    def __init__(self):
        import sounddevice as sd  # optional dependency, imported only for audio modes

        super().__init__()
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.gain = 1.0
        self.hold = False
        self.stream = sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                         blocksize=SAMPLE_RATE // 50, callback=self._callback)
        self.stream.start()

    def _callback(self, outdata, frames, time_info, status) -> None:
        n = frames * 2
        with self.lock:
            if self.hold:
                chunk = b""
            else:
                chunk = bytes(self.buf[:n])
                del self.buf[:n]
            gain = self.gain
        if gain != 1.0 and chunk:
            chunk = array("h", (int(s * gain) for s in array("h", chunk))).tobytes()
        outdata[:] = chunk.ljust(n, b"\x00")

    def _send(self, pcm: bytes) -> None:
        with self.lock:
            self.buf.extend(pcm)

    def _on_stop(self) -> None:
        with self.lock:
            self.buf.clear()
            self.gain, self.hold = 1.0, False

    def _on_pause(self, paused: bool) -> None:
        with self.lock:
            self.hold = paused

    def _on_duck(self, ducked: bool) -> None:
        self.gain = 0.3 if ducked else 1.0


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
