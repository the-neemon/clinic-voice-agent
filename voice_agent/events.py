"""Events a speech-to-text stream sends to the agent.

The simulated caller, the browser page and the live microphone all produce these,
so the turn-taking code cannot tell them apart.
"""
from dataclasses import dataclass, field

# (word, start_time, end_time) on the shared clock
Word = tuple[str, float, float]


@dataclass
class SpeechStarted:
    """Voice activity began (arrives before any words are recognised)."""
    t: float


@dataclass
class SpeechEnded:
    """Voice activity stopped (local VAD). Says nothing about whether the turn is over."""
    t: float
    scored: bool = False  # a TurnScore for this silence will follow


@dataclass
class TurnScore:
    """How finished the caller sounded when they went quiet (Smart Turn model)."""
    t: float              # the SpeechEnded it belongs to
    finished: float       # 0 = still talking, 1 = done


@dataclass
class Words:
    """Transcript of the current segment so far.

    final=False: interim, may still change. final=True: this segment is fixed.
    """
    text: str
    final: bool
    words: list[Word] = field(default_factory=list)


@dataclass
class Endpoint:
    """The recogniser thinks the speaker paused (Deepgram speech_final / UtteranceEnd)."""
    source: str = "stt"
