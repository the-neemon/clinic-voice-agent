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
from .events import Endpoint, SpeechEnded, SpeechStarted, TurnScore, Words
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
        self.filler_done = False
        self.interrupted = False
        self.undone = False
        self.tts_failed = False
        self.t_first_token: float | None = None
        self.t_first_chunk: float | None = None
        self.task = asyncio.create_task(self._run())
        # a done-callback, not `finally`: it also fires if we are cancelled before we ever ran
        self.task.add_done_callback(lambda _: agent.on_reply_finished(self))

    def done(self) -> bool:
        return self.task.done()

    def unheard(self) -> bool:
        return not self.started_audio and not self.filler_done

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
                await p
        except asyncio.CancelledError:
            pass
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
        try:
            async for tok in self.tokens:
                if first:
                    self.t_first_token = clock.now()
                    ag.metrics.record("llm_ttft", self.t_first_token - self.t_commit)
                    first = False
                self.full_text += tok
                for piece in chunker.push(tok):
                    await q.put((piece, clock.now()))
        except Exception as e:
            ag.provider_failed("LLM", e)
        if not self.full_text.strip():  # nothing usable came: say the prepared line for this step
            self.full_text = self.action.template()
            await q.put((self.full_text, clock.now()))
        for piece in chunker.flush():
            await q.put((piece, clock.now()))
        await q.put(None)

    async def _synthesise(self, text_q: asyncio.Queue, audio_q: asyncio.Queue) -> None:
        try:
            await self._synthesise_chunks(text_q, audio_q)
        except Exception as e:
            self.tts_failed = True
            self.agent.provider_failed("TTS", e)
        await audio_q.put(None)  # always sent, or playback would wait forever

    async def _synthesise_chunks(self, text_q: asyncio.Queue, audio_q: asyncio.Queue) -> None:
        ag, first_chunk = self.agent, True
        while (item := await text_q.get()) is not None:
            piece, t_ready = item
            t_send = clock.now()
            if first_chunk and self.tokens is not None:
                self.t_first_chunk = t_ready
                ag.metrics.record("first_chunk", t_ready - self.t_commit)
            first_audio = True
            async for pcm in ag.tts.stream(piece, self.action.lang):
                if first_audio and first_chunk:
                    ag.metrics.record("tts_ttfb", clock.now() - t_send)
                first_audio = False
                await audio_q.put((pcm, piece))
            await audio_q.put((None, piece))  # end of this chunk
            first_chunk = False

    async def _next_audio(self, audio_q: asyncio.Queue):
        """Next audio item; plays the filler first if the caller has waited too long."""
        ag = self.agent
        if (self.started_audio or self.filler_done or ag.cfg.filler_after_ms is None
                or self.tokens is None or self.speech_end is None):
            return await audio_q.get()
        wait = self.speech_end + ag.cfg.filler_after_ms / 1000 - clock.now()
        try:
            return await asyncio.wait_for(audio_q.get(), max(0.0, wait) * clock.get_scale())
        except asyncio.TimeoutError:
            self.filler_done = True
            pcm = ag.fillers.get(self.action.lang) or ag.fillers.get("en")
            if pcm:
                ag.metrics.count("filler_used")
                ag.metrics.record("first_sound", clock.now() - self.speech_end)
                ag.log("agent", f"({ag.filler_text(self.action.lang)}  <- filler while the reply is slow)")
                ag.emit("filler", text=ag.filler_text(self.action.lang))
                await ag.sink.play(pcm)
            return await self._next_audio(audio_q)

    async def _play(self, audio_q: asyncio.Queue) -> None:
        ag, played = self.agent, 0.0
        while (item := await self._next_audio(audio_q)) is not None:
            pcm, piece = item
            if pcm is None:
                self.spoken_chunks.append(piece)
                self.current_chunk, played = "", 0.0
                ag.log("agent", piece)
                continue
            if played == 0.0:
                ag.emit("agent_chunk", text=piece)
            if not self.started_audio:
                self.started_audio = True
                now = clock.now()
                if self.speech_end is not None:
                    e2e = now - self.speech_end
                    ag.metrics.record("e2e", e2e)
                    if not self.filler_done:
                        ag.metrics.record("first_sound", e2e)
                    ag.log("timing", f"first audio {e2e * 1000:.0f} ms after caller stopped")
                    ag.emit("turn_timing", speech_end=self.speech_end, commit=self.t_commit,
                            first_token=self.t_first_token, first_chunk=self.t_first_chunk, first_audio=now,
                            filler=self.filler_done)
                ag.agent_started += 1
                ag.notify()
            await ag.sink.play(pcm)
            # words heard so far in this chunk (speech runs ~0.3 s a word), for an honest history on barge-in
            played += len(pcm) / BYTES_PER_SECOND
            self.current_chunk = " ".join(piece.split()[: max(1, int(played / 0.3))])
        await ag.sink.drain()


class Agent:
    FILLERS = {"en": "Okay,", "hi": "जी,", "te": "సరే,"}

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
        self.on_commit: list[Callable[[str], None]] = []
        self.on_event: list[Callable[[dict], None]] = []   # UI hooks (web demo)
        self.fillers: dict[str, bytes] = {}
        self.resume_task: asyncio.Task | None = None
        self.content_since_sound = False
        self.sound_t: float | None = None
        self.false_pauses = 0        # pauses for a sound that had no words in it
        self.commit_held = False     # a sound cancelled the pending end of turn
        self.caller_speaking = False # according to the local VAD
        self.score_for: float | None = None    # the silence whose TurnScore is still to come
        self.sounded_unfinished = False
        self.endpoint: tuple[float, float] | None = None  # pending turn end: (when, extra wait)
        self.undo: tuple[str, BookingState, int] | None = None  # last turn: text, state and history before it
        self.unheard_at_sound = False  # the caller made a sound before our answer had started
        self.answered_until = 0.0    # end of the last word already answered
        self._cond = asyncio.Condition()
        self._log = log
        self.greet = greet
        self.t0 = clock.now()

    # ------------------------------------------------------------------ plumbing
    def log(self, who: str, msg: str) -> None:
        if self._log:
            self._log(who, msg)

    def provider_failed(self, what: str, e: Exception) -> None:
        self.log("error", f"{what} failed: {type(e).__name__}: {e}")
        self.metrics.count("provider_error")

    def emit(self, event_type: str, /, **data) -> None:
        for cb in self.on_event:
            cb({"type": event_type, "t": clock.now() - self.t0, **data})

    def filler_text(self, lang: str) -> str:
        return self.FILLERS.get(lang, self.FILLERS["en"])

    async def _prepare_fillers(self) -> None:
        """Synthesise the filler words once, so playing one costs no TTS time."""
        if self.cfg.filler_after_ms is None:
            return
        for lang, text in self.FILLERS.items():
            try:
                self.fillers[lang] = b"".join([c async for c in self.tts.stream(text, lang)])
            except Exception:
                pass  # e.g. an English-only voice: fall back to the English filler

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
        await self._prepare_fillers()
        if self.greet:
            greeting = Action("greet")
            self.history.append({"role": "assistant", "content": greeting.template()})
            self.reply = Reply(self, greeting, None, clock.now(), tokens=None)
        while (ev := await self.events.get()) is not None:
            await self.handle(ev)
        if self.reply:
            await asyncio.gather(self.reply.task, return_exceptions=True)
        for t in (self.commit_task, self.spec_timer, self.resume_task):
            if t:
                t.cancel()
        if self.spec:
            self.spec.cancel()

    async def handle(self, ev) -> None:
        if isinstance(ev, SpeechStarted):
            self.emit("vad", speaking=True)
            self.caller_speaking = True
            self.score_for, self.sounded_unfinished = None, False
            # On speakers the mic hears our own voice, so there only words can interrupt.
            if (self.speaking() and not self.cfg.echo_guard
                    and not self.sink.paused and not self.sink.ducked):
                # react at once, decide on barge-in when words arrive
                self.content_since_sound = False
                self.sound_t = ev.t
                self.unheard_at_sound = self.reply.unheard()
                if self.cfg.interrupt_mode == "pause" and self.false_pauses < self.cfg.max_false_pauses:
                    self.sink.pause()
                else:
                    self.sink.duck()
                # if no real words ever come (cough, door, background voice), carry on
                self._schedule_resume(self.cfg.false_interrupt_ms / 1000, "false_interruption_recovered")
                self.metrics.record("react", clock.now() - ev.t)
            self.commit_held = self.commit_held or self.commit_task is not None
            self._cancel_commit()
        elif isinstance(ev, SpeechEnded):
            self.emit("vad", speaking=False)
            self.caller_speaking = False
            self.score_for = ev.t if ev.scored else None
            if self.commit_held and self.commit_task is None:
                # the sound stopped us from answering: answer after all if no words follow
                self.commit_task = asyncio.create_task(self._commit_after(self.cfg.sound_without_words_ms / 1000))
            self.commit_held = False
            if (self.sink.paused or self.sink.ducked) and not has_content(self.buf.text):
                reason = "resumed_after_backchannel" if self.buf.text else "false_interruption_recovered"
                self._schedule_resume(self.cfg.resume_after_ms / 1000, reason)
        elif isinstance(ev, Words):
            self._on_words(ev)
        elif isinstance(ev, Endpoint):
            self._on_endpoint(ev)
        elif isinstance(ev, TurnScore):
            self._on_score(ev)

    def _on_words(self, ev: Words) -> None:
        if any(start < self.answered_until for _, start, _ in ev.words):
            # the final version of words we have already answered: keep only what is new
            new = [w for w in ev.words if w[1] >= self.answered_until]
            if not new:
                return
            ev = Words(" ".join(w for w, _, _ in new), ev.final, new)
        if self.cfg.echo_guard and self.speaking():
            # one interim word that we are saying is most likely our own: wait for more words
            if looks_like_echo(ev.text, self.reply.full_text, min_words=2 if ev.final else 1):
                return
        self.buf.update(ev.text, ev.final)
        self.commit_held = False
        if ev.words:
            self.last_word_end = ev.words[-1][2]
        self._cancel_commit()
        if self.spec and not self.buf.text.startswith(self.spec.text):
            self._drop_spec()
        self._arm_spec_timer()
        self.emit("caller_words", text=self.buf.text, final=ev.final)
        if self.speaking() and has_content(self.buf.text):
            self.content_since_sound = True
            if (self.cfg.undo_unheard and self.undo
                    and (self.reply.unheard() or self.sink.paused and self.unheard_at_sound)):
                self._undo_turn()
                return
            idx = first_content_index([w for w, _, _ in ev.words])
            t_word = ev.words[idx][1] if idx is not None else clock.now()
            self._barge_in(t_word)

    def _on_endpoint(self, ev: Endpoint) -> None:
        text = self.buf.text
        if not text or self.commit_task is not None:
            return
        if self.speaking() and not has_content(text):
            # "hmm", "haan", "accha" while we talk: a backchannel, keep talking
            self.metrics.count("backchannel_ignored")
            self.log("caller", f"{text}   (backchannel, agent keeps talking)")
            self.emit("backchannel", text=text)
            self.buf.reset()
            self._resume("resumed_after_backchannel")
            return
        if is_filler_only(text):
            # caller said only "umm": they are thinking, do not answer yet
            self.metrics.count("filler_only_wait")
            return
        state = trailing_state(text, self.state.makes_progress(text))
        if self.sounded_unfinished and state != "incomplete":
            state = "incomplete"
            self.metrics.count("held_by_voice")
        extra = self.cfg.extra_wait(state)
        if state == "incomplete":
            self.metrics.count("held_for_more_speech")
        if ev.source not in ("browser", "enter") and (self.caller_speaking or self.buf.interim):
            # this is the end of earlier words, and the caller is already saying more
            extra = max(extra, self.cfg.more_words_ms / 1000)
        endpoint = (clock.now(), extra)
        if self.score_for is not None:
            extra = max(extra, self.cfg.score_wait_ms / 1000)
        if extra <= 0:
            self._commit()
            return
        if self.cfg.speculative and has_content(text):
            self._start_spec(text)
        self.commit_task = asyncio.create_task(self._commit_after(extra))
        self.endpoint = endpoint

    def _on_score(self, ev: TurnScore) -> None:
        """The voice can only make us wait longer: a "finished" score is right less often."""
        if ev.t != self.score_for:
            return  # the caller has spoken again, or the turn was already answered
        self.score_for = None
        self.sounded_unfinished = ev.finished < self.cfg.unfinished_below
        self.emit("turn_score", finished=round(ev.finished, 2), unfinished=self.sounded_unfinished)
        if self.endpoint is None:
            return  # no turn end yet: _on_endpoint will use the score
        t, extra = self.endpoint
        longer = self.cfg.extra_wait("incomplete")
        if self.sounded_unfinished and extra < longer:
            extra = longer
            self.metrics.count("held_by_voice")
        self._cancel_commit()
        left = t + extra - clock.now()
        if left <= 0:
            self._commit()
        else:
            self.commit_task = asyncio.create_task(self._commit_after(left))

    async def _commit_after(self, seconds: float) -> None:
        await clock.sleep(seconds)
        self.commit_task = None
        self._commit()

    def _cancel_commit(self) -> None:
        self.endpoint = None
        if self.commit_task is not None:
            self.commit_task.cancel()
            self.commit_task = None

    # ------------------------------------------------------------------ turns
    def _commit(self) -> None:
        text = self.buf.text
        if not text:
            return
        self._cancel_commit()
        self.score_for, self.sounded_unfinished = None, False
        if self.spec_timer:
            self.spec_timer.cancel()
        self.buf.reset()
        self._resume(None)
        if self.speaking():
            self._barge_in(clock.now())
        now = clock.now()
        speech_end = self.last_word_end
        if speech_end is not None:
            self.answered_until = speech_end
            self.metrics.record("endpoint", now - speech_end)
        for cb in self.on_commit:
            cb(text)
        self.log("caller", text)
        self.emit("caller_turn", text=text)

        self.undo = (text, self.state.snapshot(), len(self.history))
        action = self.state.apply(text)
        self.emit("action", kind=action.kind, lang=action.lang, data=action.data)
        self.history.append({"role": "user", "content": text})
        turn = Turn(text, action.kind, speech_end, now)
        if action.fixed:
            self._drop_spec()
            tokens = None
        elif self.spec and self.spec.text == text:
            tokens, turn.spec = self.spec.adopt(), "hit"
            self.metrics.count("spec_hit")
            self.spec = None
        else:
            if self.spec:
                self.metrics.count("spec_miss")
                turn.spec = "miss"
            self._drop_spec()
            tokens = self.llm.stream(list(self.history), self.state.note(action), action)
        self.metrics.turns.append({**turn.__dict__, "lang": action.lang})
        self.reply = Reply(self, action, speech_end, now, tokens=tokens)
        self.notify()

    def _undo_turn(self) -> None:
        """We answered too early and nobody heard it: take the turn back and wait for the whole sentence."""
        text, state, n_history = self.undo
        self.undo = None
        self.reply.undone = True
        self.reply.cancel()
        self.sink.stop()
        if self.resume_task:
            self.resume_task.cancel()
        self.state.restore(state)
        del self.history[n_history:]
        self.metrics.turns.pop()
        self.buf.finals.insert(0, text)
        self.metrics.count("turn_undone")
        self.log("event", f"caller went on, unheard answer to \"{text}\" dropped")
        self.emit("turn_undone", text=text)

    def _barge_in(self, t_word: float) -> None:
        r = self.reply
        if r is None or r.done() or r.interrupted:
            return
        r.cancel()
        if self.sound_t is not None:  # pause mode went silent at the sound, duck mode only now
            silent_at = self.sink.paused_at if self.sink.paused else clock.now()
            self.metrics.record("quiet", silent_at - self.sound_t)
        self.sound_t = None
        self.sink.stop()
        if self.resume_task:
            self.resume_task.cancel()
        self.metrics.record("bargein", clock.now() - t_word)
        self.metrics.count("bargein")
        self.log("event", "barge-in: agent stops talking")
        self.emit("bargein", heard=r.spoken_text())

    def on_reply_finished(self, reply: Reply) -> None:
        if reply.undone:
            pass
        elif reply.interrupted or reply.tts_failed:
            heard = reply.spoken_text()
            if heard:  # keep the history honest: only what the caller actually heard
                self.history.append({"role": "assistant", "content": heard + " ..."})
            self.log("agent", f"[cut off after: \"{heard}\"]")
        elif reply.action.kind != "greet":
            self.history.append({"role": "assistant", "content": reply.full_text.strip()})
        self.agent_finished += 1
        self.notify()

    # ------------------------------------------------------------------ pause / resume
    def _schedule_resume(self, after: float, reason: str) -> None:
        if self.resume_task:
            self.resume_task.cancel()

        async def later():
            await clock.sleep(after)
            if not self.content_since_sound and not has_content(self.buf.text):
                self._resume(reason)

        self.resume_task = asyncio.create_task(later())

    def _resume(self, reason: str | None) -> None:
        """Carry on talking after a sound that turned out not to be an interruption."""
        if (self.sink.paused or self.sink.ducked) and reason and self.speaking():
            self.metrics.count(reason)
            self.log("event", f"agent resumes ({reason.replace('_', ' ')})")
            self.emit("resume", reason=reason)
        if self.sink.paused:
            self.false_pauses += reason == "false_interruption_recovered"
            self.sink.resume()
        if self.sink.ducked:
            self.sink.unduck()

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
        if action.fixed:
            return
        messages = self.history + [{"role": "user", "content": text}]
        self.spec = Speculation(self.llm, messages, note, action, text)
        self.metrics.count("spec_started")

    def _drop_spec(self) -> None:
        if self.spec:
            self.spec.cancel()
            self.spec = None
