"""Turns that ended too early: the caller goes on before our answer was heard."""
import asyncio
import random
from dataclasses import replace
from datetime import date, timedelta

import pytest

from voice_agent import clock
from voice_agent.agent import Agent
from voice_agent.audio_io import NullSink
from voice_agent.dialogue import Clinic, parse_dept
from voice_agent.events import Endpoint, SpeechEnded, SpeechStarted, Words
from voice_agent.providers.mock import MockLLM, MockTTS
from voice_agent.turn_taking import PRESETS

TUESDAY = date(2026, 12, 22)


@pytest.fixture(autouse=True)
def fast_clock():
    clock.set_scale(0.25)
    yield
    clock.set_scale(1.0)


def _call(lines, go_on_after: float, undo: bool = True):
    """Say the lines. The last one starts `go_on_after` seconds after the one before was answered
    (counted from the decision), the others wait for the agent to finish. Returns the agent."""
    async def go():
        rng = random.Random(16)
        cfg = replace(PRESETS["protected"], undo_unheard=undo, filler_after_ms=None)
        agent = Agent(llm=MockLLM(rng), tts=MockTTS(rng), sink=NullSink(), cfg=cfg, greet=False,
                      clinic=Clinic(taken=set()), today=TUESDAY)
        runner = asyncio.create_task(agent.run())
        await asyncio.sleep(0.3)
        for i, line in enumerate(lines):
            if i == len(lines) - 1:
                await clock.sleep(go_on_after)
            elif i:
                while agent.speaking():
                    await asyncio.sleep(0.01)
            t = clock.now()
            for ev in (SpeechStarted(t), Words(line, True, [(w, t, t) for w in line.split()]), SpeechEnded(t),
                       Endpoint(source="vad")):
                await agent.events.put(ev)
            commits = agent.metrics.turns
            n = len(commits)
            for _ in range(200):                             # until the agent has decided
                await asyncio.sleep(0.01)
                if len(commits) > n or (agent.metrics.counts["turn_undone"] and commits):
                    break
        await agent.events.put(None)
        await asyncio.wait_for(runner, 20)
        return agent
    return asyncio.run(go())


def test_unheard_answer_is_dropped_and_the_sentence_rejoined():
    agent = _call(["I want a dentist", "tomorrow at 4 pm"], 0.1)
    assert agent.metrics.counts["turn_undone"] == 1 and agent.metrics.counts["bargein"] == 0
    assert [t["user"] for t in agent.metrics.turns] == ["I want a dentist tomorrow at 4 pm"]
    users = [m["content"] for m in agent.history if m["role"] == "user"]
    assert users == ["I want a dentist tomorrow at 4 pm"]


def test_unheard_booking_is_taken_back():
    lines = ["I want a dentist tomorrow at 4 pm", "yes please", "no wait, Friday instead"]
    agent = _call(lines, 0.05)
    assert agent.state.clinic.bookings == [] and agent.state.stage == "confirming"
    assert agent.state.day == TUESDAY + timedelta(days=3)
    # without undo the wrong day stays booked
    assert len(_call(lines, 0.05, undo=False).state.clinic.bookings) == 1


def test_an_answer_the_caller_heard_is_not_undone():
    agent = _call(["I want a dentist", "tomorrow at 4 pm"], 2.0)
    assert agent.metrics.counts["turn_undone"] == 0
    assert [t["user"] for t in agent.metrics.turns] == ["I want a dentist", "tomorrow at 4 pm"]


def test_hmm_does_not_undo_a_turn():
    agent = _call(["I want a dentist tomorrow at 4 pm", "hmm"], 0.05)
    assert agent.metrics.counts["turn_undone"] == 0 and len(agent.metrics.turns) == 1


@pytest.mark.parametrize("text, dept", [
    ("a dentist, sorry, a skin doctor", "Dermatology"), ("skin doctor", "Dermatology"), ("dentist", "Dental")])
def test_last_department_wins(text, dept):
    assert parse_dept(text) == dept
