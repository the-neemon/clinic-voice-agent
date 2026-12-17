"""Clinic-booking voice agent loop: streaming STT -> LLM -> streaming TTS.

Every stage is a mock with realistic, randomised latency so the turn-taking
logic (endpointing, barge-in, backchannel filtering) can be exercised and timed
without paying for any API. Each stage sits behind a tiny async interface, so a
real provider can be dropped in without touching the loop.

Run:  python3 agent.py            (prints one call transcript + latency table)
      python3 agent.py --calls 40 (more simulated calls for tighter p95)
"""
import argparse
import asyncio
import random
import re
import statistics
import time
from collections import defaultdict

# ---------------------------------------------------------------- tunables
ENDPOINT_SILENCE = 0.50   # silence after speech before we call the turn over
FILLER_SILENCE = 1.20     # longer wait if the caller trailed off on "hmm"/"umm"
WORD_GAP = 0.18           # mock caller speaking rate (s per word)
TTS_WORD = 0.25           # mock agent playback rate (s per word)

# backchannels: while the agent talks these are NOT interruptions
BACKCHANNELS = {
    "hmm", "hm", "mm", "mhm", "uh-huh", "ok", "okay", "right", "yes", "yeah",
    "haan", "ha", "achha", "accha", "acha", "ji", "theek",
    "हम्म", "हाँ", "हां", "अच्छा", "जी", "ठीक",
}
FILLERS = {"hmm", "umm", "um", "uh", "matlab", "woh", "हम्म", "अं"}

rng = random.Random(16)


def lognorm(median, spread=0.35):
    """Latency sample with a long right tail, like real network calls."""
    return median * rng.lognormvariate(0, spread)


def clean(w):
    return re.sub(r"[^\wऀ-ॿ-]", "", w.lower())


# ---------------------------------------------------------------- metrics
class Metrics:
    def __init__(self):
        self.samples = defaultdict(list)

    def add(self, stage, seconds):
        self.samples[stage].append(seconds * 1000)

    def table(self):
        order = ["stt_final", "llm_ttft", "tts_ttfb", "e2e_first_audio", "bargein_stop"]
        lines = [f"{'stage':<18}{'n':>5}{'p50 ms':>10}{'p95 ms':>10}"]
        for k in order:
            v = sorted(self.samples.get(k, []))
            if not v:
                continue
            p95 = v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]
            lines.append(f"{k:<18}{len(v):>5}{statistics.median(v):>10.0f}{p95:>10.0f}")
        return "\n".join(lines)


# ---------------------------------------------------------------- mock STT
class MockStreamingSTT:
    """Turns scripted caller words into partial/final events, with endpointing."""

    async def partial_cost(self):
        # delay between a word being spoken and it showing up as a partial
        await asyncio.sleep(lognorm(0.15))

    async def finalize_cost(self):
        # time the recogniser needs after the endpoint to emit the final text
        await asyncio.sleep(lognorm(0.12))


# ---------------------------------------------------------------- mock LLM
DAYS_EN = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "today", "tomorrow"]
DAYS_HI = {"somvar": "Monday", "mangalvar": "Tuesday", "budhvar": "Wednesday", "aaj": "today",
           "kal": "tomorrow", "सोमवार": "Monday", "मंगलवार": "Tuesday", "आज": "today", "कल": "tomorrow"}


class MockLLM:
    """Slot-filling dialogue policy that streams its reply token by token.

    Swap for any streaming chat API; keep the same async-generator shape.
    """

    def __init__(self):
        self.slots = {}
        self.lang = "en"

    def _update(self, text):
        t = text.lower()
        if re.search(r"[ऀ-ॿ]", text) or re.search(r"\b(mujhe|hai|chahiye|baje|kal|aaj|ji)\b", t):
            self.lang = "hi"
        for d in DAYS_EN:
            if d in t:
                self.slots["day"] = d.capitalize()
        for k, v in DAYS_HI.items():
            if re.search(rf"(^|\s){k}(\s|$)", t):
                self.slots["day"] = v
        m = re.search(r"(\d{1,2})(?::(\d\d))?\s*(am|pm|baje|बजे)?", t)
        if m:
            self.slots["time"] = m.group(1) + (":" + m.group(2) if m.group(2) else "") + (
                " " + m.group(3) if m.group(3) and m.group(3) in ("am", "pm") else ":00")
        for doc in ("dentist", "dermatologist", "general", "skin", "daant"):
            if doc in t:
                self.slots["dept"] = doc
        if re.search(r"\b(yes|confirm|haan|ha|theek|हाँ)\b", t) and "day" in self.slots and "time" in self.slots:
            self.slots["confirmed"] = True

    def _reply(self):
        s, hi = self.slots, self.lang == "hi"
        if s.get("confirmed"):
            return (f"Ho gaya. Aapka appointment {s['day']} {s['time']} par book hai. Dhanyavaad."
                    if hi else f"Done. You're booked for {s['day']} at {s['time']}. Thank you for calling.")
        if "day" not in s:
            return ("Ji, kis din aana chahenge?" if hi else "Sure, which day would you like to come in?")
        if "time" not in s:
            return (f"{s['day']} ke liye kitne baje theek rahega?" if hi
                    else f"What time works for you on {s['day']}?")
        return (f"{s['day']} {s['time']} baje, confirm kar doon?" if hi
                else f"So that's {s['day']} at {s['time']}. Shall I confirm?")

    async def stream(self, text):
        self._update(text)
        await asyncio.sleep(lognorm(0.35, 0.45))       # time to first token
        for tok in self._reply().split():
            yield tok
            await asyncio.sleep(lognorm(0.025))         # inter-token gap


# ---------------------------------------------------------------- mock TTS
class MockStreamingTTS:
    async def first_audio(self):
        await asyncio.sleep(lognorm(0.20, 0.4))         # time to first audio byte


# ---------------------------------------------------------------- the loop
class Call:
    def __init__(self, metrics, verbose):
        self.m, self.verbose = metrics, verbose
        self.stt, self.llm, self.tts = MockStreamingSTT(), MockLLM(), MockStreamingTTS()
        self.t0 = time.perf_counter()
        self.speaking = None        # current agent playback task
        self.stop_flag = asyncio.Event()
        self.bargein_at = None

    def log(self, who, msg):
        if self.verbose:
            print(f"{time.perf_counter() - self.t0:6.2f}s  {who:<6} {msg}")

    async def agent_turn(self, user_text, speech_end):
        """LLM streams tokens; TTS starts on the first clause, not the full reply."""
        self.stop_flag.clear()
        t_final = time.perf_counter()
        self.m.add("stt_final", t_final - speech_end)
        first_tok, clause, said = None, [], []
        try:
            gen = self.llm.stream(user_text)
            async for tok in gen:
                if first_tok is None:
                    first_tok = time.perf_counter()
                    self.m.add("llm_ttft", first_tok - t_final)
                clause.append(tok)
                if tok[-1] in ",.?!" or len(clause) >= 6:
                    break                                # first clause is enough to start TTS
            rest = [t async for t in gen]
            t_tts = time.perf_counter()
            await self.tts.first_audio()
            t_audio = time.perf_counter()
            self.m.add("tts_ttfb", t_audio - t_tts)
            self.m.add("e2e_first_audio", t_audio - speech_end)
            self.log("agent", f"[first audio {1000 * (t_audio - speech_end):.0f} ms after caller stopped]")
            for w in clause + rest:                      # "playback", cancellable word by word
                if self.stop_flag.is_set():
                    raise asyncio.CancelledError
                said.append(w)
                await asyncio.sleep(TTS_WORD)
            self.log("agent", " ".join(said))
        except asyncio.CancelledError:
            if self.bargein_at:
                self.m.add("bargein_stop", time.perf_counter() - self.bargein_at)
            self.log("agent", " ".join(said) + "  <-- cut off by caller")

    async def caller_says(self, text):
        """Stream caller words in. Decide per word whether it is a barge-in."""
        words, heard = text.split(), []
        for i, w in enumerate(words):
            await asyncio.sleep(WORD_GAP)
            t_word = time.perf_counter()
            heard.append(w)
            agent_busy = self.speaking and not self.speaking.done()
            if agent_busy:
                content = [x for x in heard if clean(x) not in BACKCHANNELS]
                if content:                               # real words: stop talking now
                    self.bargein_at = t_word
                    await self.stt.partial_cost()             # word only known once the partial arrives
                    self.stop_flag.set()
                    self.speaking.cancel()
                    self.log("event", f"barge-in on '{w}'")
                elif i == len(words) - 1:                 # only "hmm"/"haan": keep talking
                    self.log("caller", f"{text}   (backchannel, agent keeps talking)")
                    return
        speech_end = time.perf_counter()
        # endpointing: wait for silence; wait longer if they trailed off on a filler
        wait = FILLER_SILENCE if clean(words[-1]) in FILLERS else ENDPOINT_SILENCE
        await asyncio.sleep(wait)
        await self.stt.finalize_cost()
        self.log("caller", text)
        if self.speaking and not self.speaking.done():
            await asyncio.gather(self.speaking, return_exceptions=True)
        self.bargein_at = None
        self.speaking = asyncio.create_task(self.agent_turn(text, speech_end))

    async def run(self, script):
        """script: list of (delay_before_s, caller_text)."""
        for delay, text in script:
            await asyncio.sleep(delay)
            await self.caller_says(text)
        if self.speaking:
            await asyncio.gather(self.speaking, return_exceptions=True)


SCRIPTS = [
    # English: interruption mid-reply, then a backchannel that must be ignored
    [(0, "hi I need to see a dentist"),
     (1.2, "actually make it tomorrow"),
     (0.6, "hmm"),
     (1.2, "around 11 am please"),
     (2.5, "yes confirm")],
    # Hindi (romanised), with a filler before the time
    [(0, "namaste mujhe kal appointment chahiye"),
     (1.0, "haan"),
     (1.8, "shaam ko hmm"),
     (0.3, "5 baje"),
     (2.5, "haan theek hai confirm")],
    # Hindi (Devanagari) with a barge-in
    [(0, "मुझे सोमवार को डॉक्टर से मिलना है"),
     (0.9, "नहीं रुकिए 10 बजे"),
     (2.5, "हाँ confirm")],
]


async def main(n_calls, verbose_first=True):
    m = Metrics()
    await Call(m, verbose_first).run(SCRIPTS[0]) if verbose_first else None
    # the rest run concurrently, quietly, to collect latency samples
    await asyncio.gather(*(Call(m, False).run(SCRIPTS[i % len(SCRIPTS)]) for i in range(n_calls)))
    print("\nper-stage latency (mocked providers, ms)")
    print(m.table())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--script", type=int, default=0, help="which script to show verbosely")
    a = ap.parse_args()
    SCRIPTS.insert(0, SCRIPTS.pop(a.script))
    asyncio.run(main(a.calls))
