"""Scripted callers and a simulated streaming recogniser.

A caller "speaks" word by word in real (clock) time. SimSTT turns that into the
same events Deepgram sends: SpeechStarted, interim Words, final Words and
Endpoint after a configurable silence, each with randomised recogniser delay.
Scripts can react to the agent ("start talking 0.6 s after the agent starts"),
which is how barge-in and backchannels are exercised on purpose.
"""
import asyncio
import random
import re
from dataclasses import dataclass, field
from datetime import date

from . import clock
from .agent import Agent
from .events import Endpoint, SpeechEnded, SpeechStarted, Words
from .providers.mock import Latency

PAUSE = re.compile(r"<(\d+(?:\.\d+)?)>")
NOISE = re.compile(r"<noise:(\d+(?:\.\d+)?)>")   # a cough or bang: voice activity, no words


class SimSTT:
    def __init__(self, agent: Agent, rng: random.Random, endpoint_ms: int):
        self.agent, self.lat = agent, Latency(rng)
        self.endpoint_s = endpoint_ms / 1000
        self.segment: list[tuple[str, float, float]] = []
        self.timer: asyncio.Task | None = None
        self.last_at = 0.0
        self.vad_speaking = False
        self.vad_end: asyncio.Task | None = None
        # one dispatcher, fed in time order, so two events due microseconds apart never swap
        self.outbox: asyncio.Queue = asyncio.Queue()
        self.dispatcher = asyncio.create_task(self._dispatch())

    async def _dispatch(self) -> None:
        while True:
            at, ev = await self.outbox.get()
            await clock.sleep(at - clock.now())
            await self.agent.events.put(ev)
            self.outbox.task_done()

    def _deliver(self, ev, delay: float) -> None:
        at = max(clock.now() + delay, self.last_at)   # recogniser output never overtakes itself
        self.last_at = at
        self.outbox.put_nowait((at, ev))

    VAD_HANGOVER = 0.15  # silence before the VAD says speech ended

    def voice_start(self, t: float) -> None:
        """Caller made a sound: resets the silence timers; VAD fires SpeechStarted if it was quiet."""
        if self.timer and not self.timer.done():
            self.timer.cancel()
        if self.vad_end and not self.vad_end.done():
            self.vad_end.cancel()
        if not self.vad_speaking:
            self.vad_speaking = True
            self._deliver(SpeechStarted(t), self.lat.sample(0.05))   # VAD is fast

    def voice_stop(self, t: float) -> None:
        async def end():
            await clock.sleep(self.VAD_HANGOVER)
            self.vad_speaking = False
            self._deliver(SpeechEnded(t), self.lat.sample(0.02))

        self.vad_end = asyncio.create_task(end())

    def word(self, w: str, start: float, end: float) -> None:
        self.segment.append((w, start, end))
        seg = list(self.segment)
        self._deliver(Words(" ".join(x[0] for x in seg), False, seg), self.lat.sample(0.15))  # interim
        if self.timer:
            self.timer.cancel()
        self.timer = asyncio.create_task(self._endpoint())

    async def _endpoint(self) -> None:
        await clock.sleep(self.endpoint_s)        # silence the recogniser waits for
        seg, self.segment = self.segment, []
        finalise = self.lat.sample(0.12)          # time to emit the final transcript
        self._deliver(Words(" ".join(x[0] for x in seg), True, seg), finalise)
        self._deliver(Endpoint(), finalise)

    async def drain(self) -> None:
        for t in (self.timer, self.vad_end):
            if t:
                await asyncio.gather(t, return_exceptions=True)
        await self.outbox.join()

    def close(self) -> None:
        self.dispatcher.cancel()


@dataclass
class Say:
    text: str                 # words, with "<0.8>" for a pause inside the utterance
    after: str = "agent_end"  # agent_end | agent_start | prev
    delay: float = 0.3


@dataclass
class Scenario:
    name: str
    description: str
    steps: list[Say]
    expect_booking: tuple[int, tuple[int, int]] | None = None   # (weekday, (hour, minute))
    expect_bargeins: int | None = 0      # None: do not check
    expect_backchannels: int = 0
    stress: bool = False                 # premature turn ends are measured, not failed
    expect_resume: bool = False          # a noise while the agent talks must not end its reply
    taken: set = field(default_factory=set)                     # slots pre-booked for this call


@dataclass
class CallResult:
    scenario: str
    transcript: list[str]
    failures: list[str]
    commits: int
    premature: int


class SimCaller:
    def __init__(self, agent: Agent, stt: SimSTT, rng: random.Random):
        self.agent, self.stt, self.rng = agent, stt, rng
        self.in_utterance = False
        self.premature = 0
        agent.on_commit.append(self._check_commit)

    def _check_commit(self, text: str) -> None:
        if self.in_utterance:   # the agent took the turn while the caller was mid-sentence
            self.premature += 1
            self.agent.metrics.count("premature_commit")

    async def say(self, text: str) -> None:
        self.in_utterance = True
        for tok in text.split():
            m = PAUSE.fullmatch(tok)
            if m:
                await clock.sleep(float(m.group(1)))
                continue
            m = NOISE.fullmatch(tok)
            start = clock.now()
            self.stt.voice_start(start)
            if m:
                await clock.sleep(float(m.group(1)))
                self.stt.voice_stop(clock.now())
                continue
            await clock.sleep((0.16 + 0.02 * len(tok)) * self.rng.uniform(0.8, 1.2))
            self.stt.word(tok, start, clock.now())
            self.stt.voice_stop(clock.now())
        self.in_utterance = False

    async def run(self, steps: list[Say]) -> None:
        ag = self.agent
        for step in steps:
            if step.after == "agent_start":
                n = ag.agent_started
                await ag.wait_until(lambda: ag.agent_started > n, 20)
            elif step.after == "agent_end":
                n = ag.agent_finished
                await ag.wait_until(lambda: ag.agent_finished > n and not ag.speaking(), 20)
            await clock.sleep(step.delay)
            await self.say(step.text)
        # wait for the agent to answer the last line and go quiet
        await clock.sleep(0.2)
        await self.stt.drain()
        await clock.sleep(1.5)
        await ag.wait_until(lambda: ag.idle(), 20)


async def run_call(scenario: Scenario, *, llm, tts, sink, cfg, metrics, rng: random.Random,
                   today: date, log=None) -> CallResult:
    from .dialogue import Clinic

    transcript: list[str] = []

    def _log(who, msg):
        line = f"{clock.now() - agent.t0:6.2f}s  {who:<7} {msg}"
        transcript.append(line)
        if log:
            log(line)

    agent = Agent(llm=llm, tts=tts, sink=sink, cfg=cfg, metrics=metrics,
                  clinic=Clinic(taken=set(scenario.taken)), today=today, log=_log)
    stt = SimSTT(agent, rng, cfg.stt_endpoint_ms)
    caller = SimCaller(agent, stt, rng)
    runner = asyncio.create_task(agent.run())
    failures: list[str] = []
    try:
        await caller.run(scenario.steps)
    except asyncio.TimeoutError:
        failures.append("timed out waiting for the agent")
    await agent.events.put(None)
    await runner
    stt.close()

    b = agent.state.booking
    if scenario.expect_booking:
        wd, slot = scenario.expect_booking
        if not b or b["day"].weekday() != wd or b["slot"] != slot:
            failures.append(f"booking {b and (b['day'], b['slot'])} != expected weekday {wd} {slot}")
    n_barge = sum(1 for line in transcript if "barge-in" in line)
    if scenario.expect_bargeins is not None and n_barge != scenario.expect_bargeins:
        failures.append(f"barge-ins {n_barge} != {scenario.expect_bargeins}")
    n_bc = sum(1 for line in transcript if "(backchannel" in line)
    if scenario.expect_resume and not any("false interruption recovered" in line for line in transcript):
        failures.append("agent did not resume after a noise")
    if n_bc < scenario.expect_backchannels:
        failures.append(f"backchannels ignored {n_bc} < {scenario.expect_backchannels}")
    if caller.premature and not scenario.stress:
        failures.append(f"{caller.premature} premature turn end(s)")
    return CallResult(scenario.name, transcript, failures, agent.commits, caller.premature)
