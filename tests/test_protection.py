"""VAD, pausable playback, hedged LLM calls and the web server's file serving."""
import asyncio
import math
import random
from array import array

import pytest

from voice_agent import clock
from voice_agent.audio_io import NullSink
from voice_agent.dialogue import Action
from voice_agent.events import SpeechEnded, SpeechStarted
from voice_agent.providers.base import BYTES_PER_SECOND, SAMPLE_RATE
from voice_agent.providers.hedge import HedgedLLM
from voice_agent.vad import EnergyDetector, VoiceActivity, WebRTCDetector

# ------------------------------------------------------------------ VAD


def _voiced(sec: float) -> bytes:
    """A buzzy 130 Hz tone with a syllable-rate envelope: close enough to voice for a VAD."""
    out = array("h")
    for i in range(int(sec * SAMPLE_RATE)):
        t = i / SAMPLE_RATE
        env = 0.6 + 0.4 * math.sin(2 * math.pi * 4 * t)
        out.append(int(3000 * env * sum(math.sin(2 * math.pi * 130 * k * t) / k for k in range(1, 15))))
    return out.tobytes()


def _noise(sec: float, amp: int = 60) -> bytes:
    rng = random.Random(16)
    return array("h", (int(rng.gauss(0, amp)) for _ in range(int(sec * SAMPLE_RATE)))).tobytes()


def _events(detector, audio: bytes):
    vad, out = VoiceActivity(detector), []
    step = 640
    for i in range(0, len(audio), step):
        out += vad.feed(audio[i:i + step], now=(i + step) / 2 / SAMPLE_RATE)
    return out


@pytest.mark.parametrize("make", [EnergyDetector, WebRTCDetector])
def test_vad_finds_speech_quickly_and_ends_it(make):
    try:
        det = make()
    except ImportError:
        pytest.skip("webrtcvad not installed")
    evs = _events(det, _noise(0.5) + _voiced(0.6) + _noise(0.8))
    assert [type(e) for e in evs] == [SpeechStarted, SpeechEnded]
    assert abs(evs[0].t - 0.5) < 0.06          # onset found within a few frames
    assert 1.05 < evs[1].t < 1.3               # end reported after the hangover


def test_vad_ignores_steady_noise():
    assert _events(EnergyDetector(), _noise(2.0, amp=300)) == []


# ------------------------------------------------------------------ pausable sink


def test_sink_pause_extends_playback():
    async def go():
        sink = NullSink()
        start = clock.now()
        play = asyncio.create_task(sink.play(bytes(int(0.4 * BYTES_PER_SECOND))))
        await asyncio.sleep(0.1)
        sink.pause()
        await asyncio.sleep(0.3)
        assert not play.done()                 # paused: audio not used up
        sink.resume()
        await play
        await sink.drain()
        return clock.now() - start

    assert 0.65 < asyncio.run(go()) < 0.85     # 0.4 s of audio + 0.3 s paused


def test_sink_stop_releases_paused_play():
    async def go():
        sink = NullSink()
        play = asyncio.create_task(sink.play(bytes(int(2 * BYTES_PER_SECOND))))
        await asyncio.sleep(0.05)
        sink.pause()
        sink.stop()
        await asyncio.wait_for(play, 0.5)

    asyncio.run(go())


# ------------------------------------------------------------------ hedged LLM


class FakeLLM:
    def __init__(self, name, delay, fail=False):
        self.name, self.delay, self.fail, self.started = name, delay, fail, False

    async def warmup(self):
        pass

    async def stream(self, messages, note, action):
        self.started = True
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("rate limited")
        for w in ("from", self.name):
            yield w + " "


def _collect(llm):
    async def go():
        return "".join([t async for t in llm.stream([], "", Action("greet"))])
    return asyncio.run(go())


def test_hedge_not_used_when_primary_is_fast():
    backup = FakeLLM("backup", 0.0)
    assert _collect(HedgedLLM(FakeLLM("primary", 0.05), backup, 0.3)) == "from primary "
    assert not backup.started


def test_hedge_backup_wins_when_primary_stalls():
    assert _collect(HedgedLLM(FakeLLM("primary", 2.0), FakeLLM("backup", 0.05), 0.1)) == "from backup "


def test_hedge_primary_still_wins_if_it_answers_first():
    assert _collect(HedgedLLM(FakeLLM("primary", 0.2), FakeLLM("backup", 1.0), 0.1)) == "from primary "


def test_hedge_fails_over_on_error_at_once():
    async def go():
        t0 = asyncio.get_running_loop().time()
        llm = HedgedLLM(FakeLLM("primary", 0.0, fail=True), FakeLLM("backup", 0.0), 5.0)
        text = "".join([t async for t in llm.stream([], "", Action("greet"))])
        return text, asyncio.get_running_loop().time() - t0

    text, took = asyncio.run(go())
    assert text == "from backup " and took < 0.5


def test_hedge_raises_when_both_fail():
    with pytest.raises(RuntimeError):
        _collect(HedgedLLM(FakeLLM("a", 0.0, fail=True), FakeLLM("b", 0.0, fail=True), 0.1))


# ------------------------------------------------------------------ web server


def test_web_serves_page_and_blocks_traversal():
    import httpx

    from voice_agent.web import serve

    async def go():
        server = asyncio.create_task(serve(port=8791))
        await asyncio.sleep(0.5)
        try:
            async with httpx.AsyncClient(base_url="http://127.0.0.1:8791") as c:
                page = await c.get("/")
                js = await c.get("/app.js")
                bad = await c.get("/%2e%2e/cli.py")
            return page, js, bad
        finally:
            server.cancel()

    page, js, bad = asyncio.run(go())
    assert page.status_code == 200 and "Sunrise Clinic" in page.text
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert bad.status_code == 404
