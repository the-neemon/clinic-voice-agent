"""Local voice activity detection on the caller's audio.

Runs on every 20 ms frame, on the laptop, before anything is sent to a server,
so the agent can react to the caller within a few frames. Deepgram also sends
SpeechStarted, but only after a network round trip.

It has to tell speech from other sounds, or every tap and rustle would stop the
agent, so it uses Silero VAD (`pysilero-vad`, no torch). If that is not installed,
a simple energy detector with an adaptive noise floor, which any noise can set off.
"""
import math
from array import array

from . import clock
from .events import SpeechEnded, SpeechStarted
from .providers.base import SAMPLE_RATE

FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * 2 * FRAME_MS // 1000


class EnergyDetector:
    """Speech if the frame is clearly louder than the running noise floor."""
    name = "energy"

    CALIBRATION_FRAMES = 10  # the first 200 ms set the noise floor

    def __init__(self, margin_db: float = 12.0):
        self.floor = None
        self.margin = margin_db
        self.seen = 0

    def is_speech(self, frame: bytes) -> bool:
        samples = array("h", frame)
        rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples))) or 1.0
        db = 20 * math.log10(rms / 32768)
        self.seen += 1
        if self.floor is None or self.seen <= self.CALIBRATION_FRAMES:
            self.floor = db if self.floor is None else max(self.floor, db)
            return False
        speech = db > self.floor + self.margin
        if not speech:  # follow the noise floor slowly, only on non-speech frames
            self.floor = 0.95 * self.floor + 0.05 * db
        return speech


class SileroDetector:
    """Small neural network trained to tell speech from other sounds (about 0.1 ms per frame)."""
    name = "silero"

    def __init__(self, threshold: float = 0.5):
        from pysilero_vad import SileroVoiceActivityDetector

        self.vad = SileroVoiceActivityDetector()
        self.chunk = self.vad.chunk_bytes()  # it wants 32 ms at a time, we get 20 ms
        self.threshold = threshold
        self.buf = b""
        self.speech = False

    def is_speech(self, frame: bytes) -> bool:
        self.buf += frame
        while len(self.buf) >= self.chunk:
            self.speech = self.vad(self.buf[:self.chunk]) >= self.threshold
            self.buf = self.buf[self.chunk:]
        return self.speech


def make_detector():
    try:
        return SileroDetector()
    except ImportError:
        return EnergyDetector()


class VoiceActivity:
    """Turns per-frame speech flags into SpeechStarted / SpeechEnded events.

    Start: `start_frames` speech frames in a row (60 ms), so a click does not count.
    End: `hangover_ms` of non-speech, so the gap between two words does not count.
    The first `warmup_ms` only train the detector: both detectors misfire while they adapt.
    """

    def __init__(self, detector=None, start_frames: int = 3, hangover_ms: int = 200, warmup_ms: int = 200):
        self.detector = detector or make_detector()
        self.start_frames = start_frames
        self.hangover = hangover_ms // FRAME_MS
        self.warmup = warmup_ms // FRAME_MS
        self.frames_seen = 0
        self.speaking = False
        self.run_speech = 0
        self.run_silence = 0
        self.buf = b""
        self.last_voice_t: float | None = None  # end of the last frame that was part of speech

    def feed(self, pcm: bytes, now: float | None = None) -> list:
        """Feed any amount of audio. Returns the events it completes, timed on the shared clock."""
        now = clock.now() if now is None else now
        self.buf += pcm
        n_frames = len(self.buf) // FRAME_BYTES
        # timestamps: assume the audio just received ends "now"
        t0 = now - n_frames * FRAME_MS / 1000
        events = []
        for i in range(n_frames):
            frame = self.buf[i * FRAME_BYTES:(i + 1) * FRAME_BYTES]
            t = t0 + (i + 1) * FRAME_MS / 1000
            self.frames_seen += 1
            if self.detector.is_speech(frame) and self.frames_seen > self.warmup:
                self.run_speech += 1
                self.run_silence = 0
                if not self.speaking and self.run_speech >= self.start_frames:
                    self.speaking = True
                    events.append(SpeechStarted(t - self.start_frames * FRAME_MS / 1000))
                if self.speaking:
                    self.last_voice_t = t
            else:
                self.run_silence += 1
                self.run_speech = 0
                if self.speaking and self.run_silence >= self.hangover:
                    self.speaking = False
                    events.append(SpeechEnded(t - self.hangover * FRAME_MS / 1000))
        self.buf = self.buf[n_frames * FRAME_BYTES:]
        return events


async def tee_with_vad(frames, events_queue, vad: VoiceActivity, stt, listener=None):
    """Pass audio frames through unchanged. VAD events go to the agent, ends of speech to the STT too."""
    async for frame in frames:
        if listener:
            listener.feed(frame)
        for ev in vad.feed(frame):
            if listener and isinstance(ev, SpeechEnded):
                ev = listener.score(ev)
            await events_queue.put(ev)
            if isinstance(ev, SpeechEnded):
                await stt.finalize()
        yield frame
