"""VAD, pausable playback, hedged LLM calls, provider failures and the web server."""
import asyncio
import json
import math
import random
from array import array
from dataclasses import replace

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from voice_agent import clock
from voice_agent.agent import Agent
from voice_agent.audio_io import NullSink
from voice_agent.dialogue import Action
from voice_agent.events import Endpoint, SpeechEnded, SpeechStarted, Words
from voice_agent.providers.base import BYTES_PER_SECOND, SAMPLE_RATE
from voice_agent.providers.hedge import HedgedLLM
from voice_agent.providers.mock import MockTTS
from voice_agent.turn_taking import PRESETS
from voice_agent.vad import EnergyDetector, VoiceActivity, WebRTCDetector
from voice_agent.web import serve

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


# ------------------------------------------------------------------ failures and speakerphone


class BrokenLLM(FakeLLM):
    async def stream(self, messages, note, action):
        raise RuntimeError("HTTP 429")
        yield ""


class BrokenTTS(MockTTS):
    broken = False

    async def stream(self, text, lang):
        if self.broken:
            raise RuntimeError("HTTP 401")
        async for pcm in super().stream(text, lang):
            yield pcm


async def _say(agent, text, final=True):
    t = clock.now()
    await agent.events.put(SpeechStarted(t))
    await agent.events.put(Words(text, final, [(w, t, t) for w in text.split()]))
    if final:
        await agent.events.put(Endpoint())


@pytest.fixture
def fast_clock():
    clock.set_scale(0.1)
    yield
    clock.set_scale(1.0)


@pytest.mark.parametrize("llm", [BrokenLLM("broken", 0), FakeLLM("mute", 0)])
def test_llm_failure_falls_back_to_the_prepared_line(llm, fast_clock):
    if llm.name == "mute":
        async def nothing(*_):
            return
            yield
        llm.stream = nothing

    async def go():
        agent = Agent(llm=llm, tts=MockTTS(random.Random(16)), sink=NullSink(), cfg=PRESETS["protected"], greet=False)
        run = asyncio.create_task(agent.run())
        for i, line in enumerate(["dentist tomorrow at 11 am please", "yes please"], start=1):
            await _say(agent, line)
            await agent.wait_until(lambda n=i: agent.agent_finished == n and not agent.speaking(), 20)
        await agent.events.put(None)
        await run
        return agent

    agent = asyncio.run(go())
    assert agent.state.booking                               # the call still ends in a booking
    assert all(m["content"].strip() for m in agent.history)  # some APIs reject empty messages


def test_tts_failure_ends_the_reply_and_the_call_goes_on(fast_clock):
    async def go():
        tts = BrokenTTS(random.Random(16))
        agent = Agent(llm=FakeLLM("ok", 0), tts=tts, sink=NullSink(), cfg=PRESETS["tuned"], greet=False)
        run = asyncio.create_task(agent.run())
        tts.broken = True
        await _say(agent, "dentist tomorrow at 11 am please")
        await agent.wait_until(lambda: agent.agent_finished == 1, 20)
        unheard = [m["role"] for m in agent.history]
        tts.broken = False
        await _say(agent, "yes please")
        await agent.wait_until(lambda: agent.agent_started == 1, 20)
        await agent.events.put(None)
        await run
        return unheard

    assert asyncio.run(go()) == ["user"]                     # a reply nobody heard is not in the history


@pytest.mark.parametrize("heard, stops", [("Sunrise", False), ("Sunrise Clinic", False), ("wait Tuesday", True)])
def test_on_speakers_only_the_callers_words_interrupt(heard, stops, fast_clock):
    async def go():
        cfg = replace(PRESETS["protected"], echo_guard=True)
        agent = Agent(llm=FakeLLM("ok", 0), tts=MockTTS(random.Random(16)), sink=NullSink(), cfg=cfg)
        run = asyncio.create_task(agent.run())
        await agent.wait_until(lambda: agent.agent_started == 1, 20)
        await agent.events.put(SpeechStarted(clock.now()))
        await asyncio.sleep(0.01)
        paused = agent.sink.paused
        await _say(agent, heard, final=False)
        await asyncio.sleep(0.01)
        interrupted = agent.metrics.counts["bargein"]
        await agent.events.put(None)
        await run
        return paused, bool(interrupted)

    assert asyncio.run(go()) == (False, stops)


# ------------------------------------------------------------------ web calls


async def _web(port, client):
    server = asyncio.create_task(serve(port=port))
    await asyncio.sleep(0.3)
    try:
        return await asyncio.wait_for(client(f"ws://127.0.0.1:{port}/ws"), 20)
    finally:
        server.cancel()
        await asyncio.gather(server, return_exceptions=True)  # frees the port


@pytest.mark.parametrize("origin, allowed", [
    ("http://localhost:8792", True), ("https://evil.example", False)])
def test_web_accepts_calls_only_from_its_own_page(origin, allowed):
    async def client(url):
        try:
            async with connect(url, origin=origin) as ws:
                return json.loads(await ws.recv())["type"] == "config"
        except InvalidStatus as e:
            assert e.response.status_code == 403
            return False

    assert asyncio.run(_web(8792, client)) is allowed


def test_web_names_the_missing_key(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)

    async def client(url):
        async with connect(url + "?stt=deepgram") as ws:
            return [json.loads(m) async for m in ws]         # ends because the server hangs up cleanly

    messages = asyncio.run(_web(8793, client))
    assert [m["who"] for m in messages] == ["error"] and "DEEPGRAM_API_KEY" in messages[0]["msg"]


def test_web_counts_the_browser_recognisers_delay():
    async def client(url):
        async with connect(url + "?stt=browser&preset=tuned") as ws:
            while json.loads(await ws.recv()).get("who") != "agent":
                pass
            await asyncio.sleep(0.3)
            audio = _noise(0.3) + _voiced(0.6) + _noise(0.8)
            for i in range(0, len(audio), 640):              # real time, like a microphone
                await ws.send(audio[i:i + 640])
                await asyncio.sleep(0.02)
            await ws.send(json.dumps({"type": "stt", "text": "dentist tomorrow at 11 am", "final": True}))
            while (ev := json.loads(await ws.recv()))["type"] != "turn_timing":
                pass
            return ev["commit"] - ev["speech_end"]

    # 0.8 s until the text arrives + 0.25 s silence wait; counted from the text it would be 0.25
    assert asyncio.run(_web(8794, client)) > 0.9
