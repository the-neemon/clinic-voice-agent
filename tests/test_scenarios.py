"""Every scripted call must pass under every preset, across several seeds."""
import asyncio
import random

import pytest

from voice_agent import clock
from voice_agent.audio_io import NullSink
from voice_agent.metrics import Metrics
from voice_agent.providers import make_llm
from voice_agent.providers.mock import MockTTS
from voice_agent.scenarios import SCENARIOS, TODAY
from voice_agent.sim import run_call
from voice_agent.turn_taking import PRESETS


async def _run_all(preset: str, seeds: range) -> list:
    jobs = []
    for seed in seeds:
        for sc in SCENARIOS:
            rng = random.Random(seed)
            jobs.append(run_call(sc, llm=make_llm("mock", rng, PRESETS[preset].hedge_ms), tts=MockTTS(rng),
                                 sink=NullSink(), cfg=PRESETS[preset], metrics=Metrics(), rng=rng, today=TODAY))
    return await asyncio.gather(*jobs)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_all_scenarios_pass(preset):
    clock.set_scale(0.1)
    try:
        results = asyncio.run(_run_all(preset, range(16, 20)))
    finally:
        clock.set_scale(1.0)
    failures = [(r.scenario, r.failures, "\n".join(r.transcript)) for r in results if r.failures]
    assert not failures, failures[0]
