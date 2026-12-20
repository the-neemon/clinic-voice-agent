"""The voice-agent loop: STT events in, turn decisions, LLM -> TTS -> speaker out.

    STT events ──► Agent.handle ──► commit turn ──► Reply
                       │                             ├─ LLM tokens ─► Chunker ─► text queue
                       │                             ├─ TTS per chunk ─────────► audio queue
                       └─ barge-in: cancel Reply     └─ playback (sink) ──► caller hears it

The three Reply stages run concurrently, so TTS starts on the first clause
while the LLM is still writing, and playback starts on the first audio bytes.
"""
import asyncio
from dataclasses import dataclass
from datetime import date
from typing import Callable

from . import clock
from .chunker import Chunker
from .dialogue import Action, BookingState, Clinic
from .events import Endpoint, SpeechStarted, Words
from .metrics import Metrics
from .providers.base import BYTES_PER_SECOND
from .turn_taking import (TurnBuffer, TurnConfig, first_content_index, has_content, is_filler_only,
                          looks_like_echo, trailing_state)


@dataclass
class Turn:
    """Bookkeeping for one caller turn, written to results/turns.jsonl."""
    user: str
    action: str
    speech_end: float | None
    t_commit: float
    spec: str = "none"   # none | hit | miss


class Speculation:
    """An LLM call started before the turn was committed.

    If the committed text matches, the reply adopts the tokens already received
    (time to first token is then close to zero). If not, it is thrown away.
    """

    def __init__(self, llm, messages: list[dict], note: str, action: Action, text: str):
        self.text = text
        self.tokens: list[str] = []
        self.done = False
        self._new = asyncio.Event()
        self.task = asyncio.create_task(self._run(llm, messages, note, action))

    async def _run(self, llm, messages, note, action):
        try:
            async for tok in llm.stream(messages, note, action):
                self.tokens.append(tok)
                self._new.set()
        finally:
            self.done = True
            self._new.set()

    async def adopt(self):
        i = 0
        while True:
            if i < len(self.tokens):
                yield self.tokens[i]
                i += 1
                continue
            if self.done:
                if self.task.done() and not self.task.cancelled() and self.task.exception():
                    raise self.task.exception()
                return
            self._new.clear()
            if i < len(self.tokens) or self.done:
                continue
            await self._new.wait()

    def cancel(self) -> None:
        self.task.cancel()


class Reply:
    """One agent utterance: LLM -> chunker -> TTS -> sink, cancellable as a unit."""

    def __init__(self, agent: "Agent", action: Action, speech_end: float | None, t_commit: float,
                 tokens=None):
        self.agent, self.action = agent, action
        self.speech_end, self.t_commit = speech_end, t_commit
        self.tokens = tokens              # async iterator of tokens, or None for canned text
        self.full_text = ""
        self.spoken_chunks: list[str] = []
        self.current_chunk = ""
        self.started_audio = False
        self.interrupted = False
        self.task = asyncio.create_task(self._run())
        # a done-callback, not `finally`: it also fires if we are cancelled before we ever ran
        self.task.add_done_callback(lambda _: agent.on_reply_finished(self))

    def done(self) -> bool:
        return self.task.done()

    def spoken_text(self) -> str:
        return " ".join(self.spoken_chunks + ([self.current_chunk] if self.current_chunk else [])).strip()

    def cancel(self) -> None:
        self.interrupted = True
        self.task.cancel()

    async def _run(self) -> None:
        text_q: asyncio.Queue = asyncio.Queue()
        audio_q: asyncio.Queue = asyncio.Queue()
        producers = [asyncio.create_task(self._produce_text(text_q)),
                     asyncio.create_task(self._synthesise(text_q, audio_q))]
        try:
            await self._play(audio_q)
            for p in producers:
                await p  # surface provider errors
        except asyncio.CancelledError:
            pass
        except Exception as e:  # a provider failed: say so, keep the call alive
            self.agent.log("error", f"{type(e).__name__}: {e}")
            self.agent.metrics.count("provider_error")
        finally:
            for p in producers:
                p.cancel()

    async def _produce_text(self, q: asyncio.Queue) -> None:
        ag = self.agent
        chunker = Chunker(ag.cfg.first_chunk_words)
        if self.tokens is None:  # canned line (the greeting): no LLM call
            await q.put((self.action.template(), clock.now()))
            self.full_text = self.action.template()
            await q.put(None)
            return
        first = True
        async for tok in self.tokens:
            if first:
                ag.metrics.record("llm_ttft", clock.now() - self.t_commit)
                first = False
            self.full_text += tok
            for piece in chunker.push(tok):
                await q.put((piece, clock.now()))
        for piece in chunker.flush():
            await q.put((piece, clock.now()))
        await q.put(None)

    async def _synthesise(self, text_q: asyncio.Queue, audio_q: asyncio.Queue) -> None:
        ag, first_chunk = self.agent, True
        while (item := await text_q.get()) is not None:
            piece, t_ready = item
            t_send = clock.now()
            if first_chunk and self.tokens is not None:
                ag.metrics.record("first_chunk", t_ready - self.t_commit)
            first_audio = True
            async for pcm in ag.tts.stream(piece, self.action.lang):
                if first_audio and first_chunk:
                    ag.metrics.record("tts_ttfb", clock.now() - t_send)
                first_audio = False
                await audio_q.put((pcm, piece))
            await audio_q.put((None, piece))  # end of this chunk
            first_chunk = False
        await audio_q.put(None)

    async def _play(self, audio_q: asyncio.Queue) -> None:
        ag, played = self.agent, 0.0
        while (item := await audio_q.get()) is not None:
            pcm, piece = item
            if pcm is None:
                self.spoken_chunks.append(piece)
                self.current_chunk, played = "", 0.0
                ag.log("agent", piece)
                continue
            if not self.started_audio:
                self.started_audio = True
                if self.speech_end is not None:
                    e2e = clock.now() - self.speech_end
                    ag.metrics.record("e2e", e2e)
                    ag.log("timing", f"first audio {e2e * 1000:.0f} ms after caller stopped")
                ag.agent_started += 1
                ag.notify()
            await ag.sink.play(pcm)
            # words heard so far in this chunk (speech runs ~0.3 s a word), for an honest history on barge-in
            played += len(pcm) / BYTES_PER_SECOND
            self.current_chunk = " ".join(piece.split()[: max(1, int(played / 0.3))])
        await ag.sink.drain()


class Agent:
    def __init__(self, *, llm, tts, sink, cfg: TurnConfig, metrics: Metrics | None = None,
                 clinic: Clinic | None = None, today: date | None = None,
                 log: Callable[[str, str], None] | None = None, greet: bool = True):
        self.llm, self.tts, self.sink, self.cfg = llm, tts, sink, cfg
        self.metrics = metrics or Metrics()
        today = today or date.today()
        self.state = BookingState(clinic or Clinic(today=today), today)
        self.history: list[dict] = []
        self.events: asyncio.Queue = asyncio.Queue()
        self.buf = TurnBuffer()
        self.reply: Reply | None = None
        self.commit_task: asyncio.Task | None = None
        self.spec: Speculation | None = None
        self.spec_timer: asyncio.Task | None = None
        self.last_word_end: float | None = None
        self.agent_started = 0       # replies that reached audio
        self.agent_finished = 0      # replies finished or cut off
        self.commits = 0
        self.turns: list[Turn] = []
        self.on_commit: list[Callable[[str], None]] = []
        self._cond = asyncio.Condition()
        self._log = log
        self.greet = greet
        self.t0 = clock.now()

    # ------------------------------------------------------------------ plumbing
    def log(self, who: str, msg: str) -> None:
        if self._log:
            self._log(who, msg)

    def notify(self) -> None:
        async def _n():
            async with self._cond:
                self._cond.notify_all()
        asyncio.ensure_future(_n())

    async def wait_until(self, predicate: Callable[[], bool], timeout: float) -> None:
        async with self._cond:
            await asyncio.wait_for(self._cond.wait_for(predicate), timeout * clock.get_scale())

    def speaking(self) -> bool:
        return self.reply is not None and not self.reply.done()

    def idle(self) -> bool:
        return not self.speaking() and self.commit_task is None and not self.buf.text

    # ------------------------------------------------------------------ main loop
    async def run(self) -> None:
        await asyncio.gather(self.llm.warmup(), self.tts.warmup())
        if self.greet:
            greeting = Action("greet")
            self.history.append({"role": "assistant", "content": greeting.template()})
            self.reply = Reply(self, greeting, None, clock.now(), tokens=None)
        while (ev := await self.events.get()) is not None:
            await self.handle(ev)
        if self.reply:
            await asyncio.gather(self.reply.task, return_exceptions=True)
        for t in (self.commit_task, self.spec_timer):
            if t:
                t.cancel()
        if self.spec:
            self.spec.cancel()

    async def handle(self, ev) -> None:
        if isinstance(ev, SpeechStarted):
            if self.speaking():
                self.sink.duck()  # lower our voice at once; decide on barge-in when words arrive
                self.metrics.record("duck", clock.now() - ev.t)
            self._cancel_commit()
        elif isinstance(ev, Words):
            self._on_words(ev)
        elif isinstance(ev, Endpoint):
            self._on_endpoint()

    def _on_words(self, ev: Words) -> None:
        if self.cfg.echo_guard and self.speaking() and looks_like_echo(ev.text, self.reply.full_text):
            return
        self.buf.update(ev.text, ev.final)
        if ev.words:
            self.last_word_end = ev.words[-1][2]
        self._cancel_commit()
        if self.spec and not self.buf.text.startswith(self.spec.text):
            self._drop_spec()
        self._arm_spec_timer()
        if self.speaking() and has_content(self.buf.text):
            idx = first_content_index([w for w, _, _ in ev.words])
            t_word = ev.words[idx][1] if idx is not None else clock.now()
            self._barge_in(t_word)

    def _on_endpoint(self) -> None:
        text = self.buf.text
        if not text or self.commit_task is not None:
            return
        if self.speaking() and not has_content(text):
            # "hmm", "haan", "accha" while we talk: a backchannel, keep talking
            self.metrics.count("backchannel_ignored")
            self.log("caller", f"{text}   (backchannel, agent keeps talking)")
            self.buf.reset()
            self.sink.unduck()
            return
        if is_filler_only(text):
            # caller said only "umm": they are thinking, do not answer yet
            self.metrics.count("filler_only_wait")
            return
        state = trailing_state(text, self.state.makes_progress(text))
        extra = self.cfg.extra_wait(state)
        if state == "incomplete":
            self.metrics.count("held_for_more_speech")
        if extra <= 0:
            self._commit()
            return
        if self.cfg.speculative and has_content(text):
            self._start_spec(text)
        self.commit_task = asyncio.create_task(self._commit_after(extra))

    async def _commit_after(self, seconds: float) -> None:
        await clock.sleep(seconds)
        self.commit_task = None
        self._commit()

    def _cancel_commit(self) -> None:
        if self.commit_task is not None:
            self.commit_task.cancel()
            self.commit_task = None

    # ------------------------------------------------------------------ turns
    def _commit(self) -> None:
        text = self.buf.text
        if not text:
            return
        self._cancel_commit()
        if self.spec_timer:
            self.spec_timer.cancel()
        self.buf.reset()
        self.sink.unduck()
        if self.speaking():
            self._barge_in(clock.now())
        now = clock.now()
        speech_end = self.last_word_end
        if speech_end is not None:
            self.metrics.record("endpoint", now - speech_end)
        self.commits += 1
        for cb in self.on_commit:
            cb(text)
        self.log("caller", text)

        action = self.state.apply(text)
        self.history.append({"role": "user", "content": text})
        turn = Turn(text, action.kind, speech_end, now)
        if self.spec and self.spec.text == text:
            tokens, turn.spec = self.spec.adopt(), "hit"
            self.metrics.count("spec_hit")
            self.spec = None
        else:
            if self.spec:
                self.metrics.count("spec_miss")
                turn.spec = "miss"
            self._drop_spec()
            tokens = self.llm.stream(list(self.history), self.state.note(action), action)
        self.turns.append(turn)
        self.metrics.turns.append({**turn.__dict__, "lang": action.lang})
        self.reply = Reply(self, action, speech_end, now, tokens=tokens)
        self.notify()

    def _barge_in(self, t_word: float) -> None:
        r = self.reply
        if r is None or r.done() or r.interrupted:
            return
        r.cancel()
        self.sink.stop()
        self.metrics.record("bargein", clock.now() - t_word)
        self.metrics.count("bargein")
        self.log("event", "barge-in: agent stops talking")

    def on_reply_finished(self, reply: Reply) -> None:
        if reply.interrupted:
            heard = reply.spoken_text()
            if heard:  # keep the history honest: only what the caller actually heard
                self.history.append({"role": "assistant", "content": heard + " ..."})
            self.log("agent", f"[cut off after: \"{heard}\"]")
        elif reply.action.kind != "greet":
            self.history.append({"role": "assistant", "content": reply.full_text.strip()})
        self.agent_finished += 1
        self.notify()

    # ------------------------------------------------------------------ speculation
    def _arm_spec_timer(self) -> None:
        if not self.cfg.speculative:
            return
        if self.spec_timer:
            self.spec_timer.cancel()

        async def fire():
            await clock.sleep(self.cfg.spec_after_ms / 1000)
            text = self.buf.text
            if text and has_content(text) and not self.speaking():
                self._start_spec(text)

        self.spec_timer = asyncio.create_task(fire())

    def _start_spec(self, text: str) -> None:
        if self.spec and self.spec.text == text:
            return
        self._drop_spec()
        action, note = self.state.preview(text)
        messages = self.history + [{"role": "user", "content": text}]
        self.spec = Speculation(self.llm, messages, note, action, text)
        self.metrics.count("spec_started")

    def _drop_spec(self) -> None:
        if self.spec:
            self.spec.cancel()
            self.spec = None
