"""Turn-taking decisions: is this a backchannel, has the caller finished, should we wait?

Two different "hmm"s:
  * "hmm" / "haan" while the AGENT is talking is a backchannel ("I'm listening").
    It must not interrupt the agent.
  * "umm" at the end of the CALLER's own sentence means they are still thinking.
    The agent must not jump in, so the endpointer waits longer.
"""
from dataclasses import dataclass

from .text import tokens

# Acknowledgements. While the agent speaks: ignore. When the agent is idle and
# waiting for an answer, "haan" / "yes" IS the answer, so these are not dropped then.
BACKCHANNELS = {
    # English
    "hmm", "hm", "mm", "mmm", "mhm", "mm-hmm", "uh-huh", "uh", "huh", "ok", "okay", "right",
    "yes", "yeah", "yep", "sure", "got", "it", "alright", "i", "see",
    # Hindi, romanised and Devanagari
    "haan", "han", "ha", "hanji", "ji", "accha", "achha", "acha", "theek", "thik", "hai",
    "हम्म", "हाँ", "हां", "जी", "अच्छा", "ठीक", "है",
    # Telugu, romanised and script
    "sare", "avunu", "aa", "సరే", "అవును", "ఆ",
}
# Pure thinking sounds. Never a reply on their own.
FILLERS = {"hmm", "hm", "mm", "umm", "um", "uh", "uhh", "er", "erm", "matlab", "woh", "vo", "हम्म", "अं", "उम्म", "ఆ"}
# Words a sentence does not end on: the caller has more to say.
CONNECTORS = {
    "and", "at", "on", "the", "to", "for", "with", "in", "of", "a", "an", "but", "or", "maybe",
    "like", "around", "about", "by", "is", "my", "so",
    "ko", "ki", "ka", "ke", "aur", "mein", "par", "se", "ya", "toh",
    "को", "की", "का", "के", "और", "में", "पर", "से", "या", "तो",
}
POLITE_ENDINGS = {"please", "thanks", "thank", "you", "ji", "dhanyavaad", "धन्यवाद", "कीजिए", "kijiye"}


def has_content(text: str) -> bool:
    """True if the text carries anything beyond backchannels and fillers."""
    return any(t not in BACKCHANNELS and t not in FILLERS for t in tokens(text))


def is_filler_only(text: str) -> bool:
    toks = tokens(text)
    return bool(toks) and all(t in FILLERS for t in toks)


def first_content_index(words: list[str]) -> int | None:
    for i, w in enumerate(words):
        if any(t not in BACKCHANNELS and t not in FILLERS for t in tokens(w)):
            return i
    return None


def trailing_state(text: str, makes_progress: bool) -> str:
    """'incomplete' (still thinking), 'complete' (clearly done) or 'neutral'."""
    toks = tokens(text)
    if not toks:
        return "incomplete"
    last = toks[-1]
    if last in FILLERS or last in CONNECTORS:
        return "incomplete"
    if text.rstrip().endswith("?") or last in POLITE_ENDINGS or makes_progress:
        return "complete"
    return "neutral"


def looks_like_echo(heard: str, agent_text: str, min_words: int = 2) -> bool:
    """Speakerphone echo guard: is the 'caller' just our own TTS coming back?"""
    h, a = tokens(heard), set(tokens(agent_text))
    return len(h) >= min_words and sum(t in a for t in h) / len(h) >= 0.8


@dataclass
class TurnConfig:
    """Knobs for when a turn ends and how early the reply starts."""
    stt_endpoint_ms: int = 500        # silence the recogniser waits before saying "pause"
    adaptive: bool = False            # extra wait depends on how the sentence ended
    filler_extra_ms: int = 700        # fixed mode: extra wait after a trailing "umm"
    neutral_extra_ms: int = 250       # adaptive mode: extra wait when unsure
    incomplete_extra_ms: int = 950    # adaptive mode: extra wait after "umm" / "at" / "ko"
    first_chunk_words: int | None = 6  # words sent to TTS before the first clause ends; None = wait for whole reply
    speculative: bool = False         # start the LLM before the turn is committed
    spec_after_ms: int = 150          # ...after this much silence
    echo_guard: bool = False          # live mode on speakers
    interrupt_mode: str = "duck"      # on caller sound while we talk: "duck" (lower volume) or "pause"
    resume_after_ms: int = 250        # pause mode: resume this long after the sound stops, if no real words came
    false_interrupt_ms: int = 1500    # pause mode: resume anyway if no words arrive at all (cough, door, noise)
    sound_without_words_ms: int = 600  # words arrive within this long of a sound, or it had none
    more_words_ms: int = 1500         # turn end reported while the caller is already talking again: wait for words
    max_false_pauses: int = 2         # pause mode: after this many pauses for nothing, only duck (noisy room)
    filler_after_ms: int | None = None  # play a short "okay," if the caller has waited this long since speaking
    smart_turn: bool = False          # also listen to HOW the caller stopped (real audio only)
    unfinished_below: float = 0.3     # a lower score means "still talking", whatever the words say
    score_wait_ms: int = 150          # hold a finished turn at most this long for a late score
    undo_unheard: bool = False        # caller goes on before our answer is heard: rejoin the two halves
    hedge_ms: int | None = None       # start a backup LLM if the first has sent no token by then

    def extra_wait(self, state: str) -> float:
        if not self.adaptive:
            return self.filler_extra_ms / 1000 if state == "incomplete" else 0.0
        return {"complete": 0.0, "neutral": self.neutral_extra_ms / 1000,
                "incomplete": self.incomplete_extra_ms / 1000}[state]


PRESETS = {
    # each step adds one change on top of the one before it
    "naive": TurnConfig(stt_endpoint_ms=700, first_chunk_words=None),
    "baseline": TurnConfig(),
    "adaptive": TurnConfig(stt_endpoint_ms=250, adaptive=True),
    "speculative": TurnConfig(stt_endpoint_ms=250, adaptive=True, speculative=True),
    "tuned": TurnConfig(stt_endpoint_ms=250, adaptive=True, speculative=True, first_chunk_words=4),
    # tail protection: pause instantly on caller sound, filler when slow, hedged LLM
    "protected": TurnConfig(stt_endpoint_ms=250, adaptive=True, speculative=True, first_chunk_words=4,
                            interrupt_mode="pause", filler_after_ms=1200, hedge_ms=600,
                            smart_turn=True, undo_unheard=True),
}


class TurnBuffer:
    """Joins finalised STT segments with the current interim one."""

    def __init__(self):
        self.finals: list[str] = []
        self.interim = ""

    def update(self, text: str, final: bool) -> None:
        if final:
            self.finals.append(text)
            self.interim = ""
        else:
            self.interim = text

    @property
    def text(self) -> str:
        return " ".join(p for p in [*self.finals, self.interim] if p).strip()

    def reset(self) -> None:
        self.finals, self.interim = [], ""
