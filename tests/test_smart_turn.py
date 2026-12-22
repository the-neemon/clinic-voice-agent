"""The end-of-turn model: its audio front end, and how its score changes the agent's waiting."""
import asyncio
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from voice_agent import clock
from voice_agent.agent import Agent
from voice_agent.audio_io import NullSink
from voice_agent.events import Endpoint, SpeechEnded, SpeechStarted, TurnScore, Words
from voice_agent.providers.mock import MockLLM, MockTTS
from voice_agent.smart_turn import load_smart_turn
from voice_agent.turn_taking import PRESETS

CFG = replace(PRESETS["protected"], filler_after_ms=None)


async def _committed_after(script) -> list[tuple[str, float]]:
    """Play (time, event) pairs to an agent. Returns each turn with its time since the script began."""
    import random
    rng = random.Random(16)
    agent = Agent(llm=MockLLM(rng), tts=MockTTS(rng), sink=NullSink(), cfg=CFG, greet=False)
    turns, runner = [], asyncio.create_task(agent.run())
    await asyncio.sleep(0.3)
    t0 = clock.now()
    agent.on_commit.append(lambda text: turns.append((text, clock.now() - t0)))
    for at, ev in script:
        await clock.sleep(max(0.0, t0 + at - clock.now()))
        await agent.events.put(ev)
    await clock.sleep(1.6)
    runner.cancel()
    await asyncio.gather(runner, return_exceptions=True)
    return turns


def _script(text, score=None, score_at=0.05, scored=True):
    s = [(0.0, SpeechStarted(0.0)), (0.0, SpeechEnded(1.0, scored=scored)),
         (0.1, Words(text, True)), (0.1, Endpoint(source="vad"))]
    if score is not None:
        s.append((score_at, TurnScore(1.0, score)))
    return sorted(s, key=lambda x: x[0])


@pytest.mark.parametrize("name, script, low, high", [
    ("finished words, finished voice", _script("tomorrow at 4 pm", 0.9), 0.05, 0.3),
    ("finished words, unfinished voice", _script("tomorrow at 4 pm", 0.1), 0.95, 1.3),
    ("the score comes after the turn end", _script("tomorrow at 4 pm", 0.1, score_at=0.18), 0.95, 1.3),
    ("a late good score releases the turn", _script("tomorrow at 4 pm", 0.9, score_at=0.18), 0.15, 0.24),
    ("a score that never comes", _script("tomorrow at 4 pm"), 0.2, 0.45),
    ("no model", _script("tomorrow at 4 pm", scored=False), 0.05, 0.2),
    ("a good score does not overrule 'umm'", _script("tomorrow at umm", 0.99), 0.95, 1.3),
])
def test_score_changes_the_wait(name, script, low, high):
    turns = asyncio.run(_committed_after(script))
    assert len(turns) == 1 and low <= turns[0][1] <= high, (name, turns)


def test_score_of_an_earlier_silence_is_ignored():
    turns = asyncio.run(_committed_after([
        (0.0, SpeechStarted(0.0)), (0.0, SpeechEnded(1.0, scored=True)),
        (0.05, SpeechStarted(1.1)), (0.1, TurnScore(1.0, 0.0)), (0.2, SpeechEnded(1.3)),
        (0.3, Words("tomorrow at 4 pm", True)), (0.3, Endpoint(source="vad"))]))
    assert len(turns) == 1 and turns[0][1] < 0.45


def test_model_hears_a_finished_sentence():
    model = load_smart_turn()
    if model is None:
        pytest.skip("onnxruntime or the model file is missing")
    with wave.open(str(Path(__file__).parent / "data" / "no_wait.wav")) as w:
        pcm = w.readframes(w.getnframes())
    assert model.features(pcm).shape == (1, 80, 800)
    assert model.probability(pcm + b"\x00" * 6400) > 0.5          # "No wait, Friday instead."


def test_model_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("VA_SMART_TURN", "0")
    assert load_smart_turn() is None
