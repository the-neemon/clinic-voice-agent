"""Has the caller finished? Ask a small neural network that listens to how they sound.

Smart Turn v3.2 (Pipecat, BSD-2-Clause) is a Whisper Tiny encoder with one output: the
probability that the last 8 seconds of audio end a turn. It hears intonation and trailing off,
which the word rules in turn_taking.py cannot see.

Optional: needs onnxruntime, numpy and models/smart-turn-v3.2-cpu.onnx.
"""
import asyncio
import functools
import os
from pathlib import Path

from .events import SpeechEnded, TurnScore

MODEL = Path(__file__).parent.parent / "models" / "smart-turn-v3.2-cpu.onnx"
RATE, SECONDS, N_FFT, HOP, N_MELS = 16000, 8, 400, 160, 80
WINDOW_BYTES = RATE * SECONDS * 2


def _mel_filters(np):
    """Whisper's 80 triangular filters (Slaney mel scale, equal area)."""
    log_step = np.log(6.4) / 27

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp(log_step * (m - 15)))

    top = 15 + np.log(RATE / 2 / 1000) / log_step
    edges = to_hz(np.linspace(0, top, N_MELS + 2))
    freqs = np.linspace(0, RATE / 2, N_FFT // 2 + 1)[:, None]
    up = (freqs - edges[:-2]) / np.diff(edges)[:-1]
    down = (edges[2:] - freqs) / np.diff(edges)[1:]
    return np.maximum(0, np.minimum(up, down)) * 2 / (edges[2:] - edges[:-2])


class SmartTurn:
    def __init__(self, path: Path = MODEL):
        import numpy as np
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        opts.inter_op_num_threads = 1
        self.np = np
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.mel = _mel_filters(np)
        self.window = np.hanning(N_FFT + 1)[:-1]
        self.probability(b"\x00" * WINDOW_BYTES)  # the first run is slow

    def features(self, pcm: bytes):
        """Whisper log-mel features of the last 8 s, padded with silence at the start."""
        np = self.np
        x = np.frombuffer(pcm[-WINDOW_BYTES:], dtype="<i2").astype(np.float64) / 32768
        x = np.pad(x, (RATE * SECONDS - len(x), 0))
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        x = np.pad(x, N_FFT // 2, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:-1]
        power = np.abs(np.fft.rfft(frames * self.window)) ** 2
        log = np.log10(np.maximum(power @ self.mel, 1e-10))
        log = np.maximum(log, log.max() - 8)
        return ((log + 4) / 4).T.astype(np.float32)[None]

    def probability(self, pcm: bytes) -> float:
        """0 = still talking, 1 = finished. `pcm` is the caller's turn so far, 16 kHz mono."""
        return float(self.session.run(None, {"input_features": self.features(pcm)})[0][0, 0])


def load_smart_turn() -> SmartTurn | None:
    """The model, or None if it is switched off or not installed (the word rules then decide alone)."""
    if os.environ.get("VA_SMART_TURN") == "0" or not MODEL.exists():
        return None
    try:
        return _shared_model()
    except ImportError:
        return None


@functools.cache
def _shared_model() -> SmartTurn:
    """Loaded once: loading takes long enough to hold up the start of a call."""
    return SmartTurn()


class TurnListener:
    """Keeps the audio of the caller's current turn and scores it at every silence."""

    def __init__(self, model: SmartTurn, agent):
        self.model, self.events = model, agent.events
        self.audio = bytearray()
        self.tasks: set[asyncio.Task] = set()
        agent.on_commit.append(lambda _text: self.audio.clear())

    def feed(self, pcm: bytes) -> None:
        self.audio += pcm
        if len(self.audio) > 2 * WINDOW_BYTES:
            del self.audio[:-WINDOW_BYTES]

    def score(self, ev: SpeechEnded) -> SpeechEnded:
        """Start scoring in a thread. The agent hears that a TurnScore is on its way."""
        task = asyncio.create_task(self._score(ev.t, bytes(self.audio[-WINDOW_BYTES:])))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return SpeechEnded(ev.t, scored=True)

    async def _score(self, t: float, pcm: bytes) -> None:
        await self.events.put(TurnScore(t, await asyncio.to_thread(self.model.probability, pcm)))
