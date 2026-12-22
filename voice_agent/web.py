"""Browser demo: talk to the agent through the browser and watch each turn's latency.

    python -m voice_agent web        then open http://localhost:8765

One local server does both jobs: plain HTTP for the page, and a WebSocket at /ws
carrying microphone audio up (16 kHz PCM) and agent audio plus UI events down.

Speech-to-text, chosen in the page:
  deepgram  mic audio goes through the server to Deepgram (needs DEEPGRAM_API_KEY)
  browser   Chrome's built-in recogniser; free, no key, slower to finalise
Either way the server runs local VAD on the mic audio, so barge-in reacts fast.
"""
import asyncio
import copy
import json
import os
import random
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import clock
from .agent import Agent
from .audio_io import TimedSink
from .events import Endpoint, SpeechEnded, Words
from .metrics import Metrics
from .providers import ProviderError, make_llm, make_tts
from .smart_turn import TurnListener, load_smart_turn
from .turn_taking import PRESETS
from .vad import VoiceActivity

STATIC = Path(__file__).parent / "web"
MAX_STT_DELAY = 3.0  # Chrome's text is matched to voice heard at most this long ago
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}


class WebSink(TimedSink):
    """Sends agent audio to the browser. Pause / stop / duck become small control messages."""

    def __init__(self, send, send_audio: bool):
        super().__init__()
        self.send, self.send_audio = send, send_audio

    def _send(self, pcm: bytes) -> None:
        if self.send_audio:
            self.send(pcm)

    def _on_stop(self) -> None:
        self.send({"type": "audio", "action": "stop"})

    def _on_pause(self, paused: bool) -> None:
        self.send({"type": "audio", "action": "pause" if paused else "resume"})

    def _on_duck(self, ducked: bool) -> None:
        self.send({"type": "audio", "action": "duck" if ducked else "unduck"})


class BrowserEndpointer:
    """Chrome's recogniser has no endpoint event, so end the turn after silence on our side."""

    def __init__(self, agent: Agent, vad: VoiceActivity, silence_ms: int):
        self.agent, self.vad, self.silence = agent, vad, silence_ms / 1000
        self.task: asyncio.Task | None = None

    def poke(self) -> None:
        if self.task:
            self.task.cancel()

        async def later():
            await clock.sleep(self.silence)
            while self.vad.speaking:     # still talking: wait for the VAD to go quiet
                await asyncio.sleep(0.02)
            await self.agent.events.put(Endpoint(source="browser"))

        self.task = asyncio.create_task(later())


async def session(ws) -> None:
    query = parse_qs(urlparse(ws.request.path).query)
    preset = query.get("preset", ["protected"])[0]
    stt_mode = query.get("stt", ["browser"])[0]
    headphones = query.get("headphones", ["0"])[0] == "1"
    cfg = copy.copy(PRESETS.get(preset, PRESETS["protected"]))
    cfg.echo_guard = not headphones

    outbox: asyncio.Queue = asyncio.Queue()

    def send(msg) -> None:
        outbox.put_nowait(msg if isinstance(msg, bytes) else json.dumps(msg, ensure_ascii=False, default=str))

    async def sender():
        while True:
            await ws.send(await outbox.get())

    rng, metrics = random.Random(16), Metrics()
    try:
        llm = make_llm(None, rng, cfg.hedge_ms, metrics)
        tts = make_tts(None, rng)
        stt = None
        if stt_mode == "deepgram":
            from .providers.deepgram import DeepgramSTT
            stt = DeepgramSTT(cfg.stt_endpoint_ms, vad_events=False)
    except ProviderError as e:  # usually a missing key: say so in the page, then hang up
        await ws.send(json.dumps({"type": "log", "who": "error", "msg": str(e)}))
        return
    sink = WebSink(send, send_audio=tts.name != "mock")
    agent = Agent(llm=llm, tts=tts, sink=sink, cfg=cfg, metrics=metrics, today=date.today(),
                  log=lambda who, msg: send({"type": "log", "who": who, "msg": msg}))
    agent.on_event.append(send)
    vad = VoiceActivity(hangover_ms=cfg.stt_endpoint_ms)
    model = load_smart_turn() if cfg.smart_turn else None
    listener = TurnListener(model, agent) if model else None
    endpointer = BrowserEndpointer(agent, vad, cfg.stt_endpoint_ms)
    audio_q: asyncio.Queue = asyncio.Queue()

    async def frames():
        while (f := await audio_q.get()) is not None:
            yield f

    send({"type": "config", "llm": llm.name, "tts": tts.name, "stt": stt_mode, "preset": preset,
          "vad": vad.detector.name, "smart_turn": listener is not None,
          "browser_tts": tts.name == "mock", "filler_ms": cfg.filler_after_ms})

    async def run_agent():
        try:
            await agent.run()
        except Exception as e:  # show it in the page instead of dying silently
            send({"type": "log", "who": "error", "msg": f"agent crashed: {type(e).__name__}: {e}"})
            raise

    tasks = [asyncio.create_task(sender()), asyncio.create_task(run_agent())]
    if stt:
        async def run_stt():
            try:
                await stt.run(frames(), agent.events)
            except Exception as e:  # wrong key, connection lost
                send({"type": "log", "who": "error", "msg": f"speech to text failed: {type(e).__name__}: {e}"})

        tasks.append(asyncio.create_task(run_stt()))

    try:
        async for msg in ws:
            if isinstance(msg, bytes):
                if listener:
                    listener.feed(msg)
                for ev in vad.feed(msg):
                    if listener and isinstance(ev, SpeechEnded):
                        ev = listener.score(ev)
                    await agent.events.put(ev)
                    if isinstance(ev, SpeechEnded):
                        if stt:
                            await stt.finalize()
                        elif agent.buf.text:
                            endpointer.poke()
                if stt:
                    await audio_q.put(msg)
                continue
            data = json.loads(msg)
            if data.get("type") == "stt":         # browser speech recognition result
                # Chrome gives no word times and its text comes late, so take the end of speech
                # from the microphone audio. Otherwise its delay would be missing from every latency.
                t = clock.now()
                if vad.last_voice_t is not None and t - vad.last_voice_t < MAX_STT_DELAY:
                    t = vad.last_voice_t
                words = [(w, t, t) for w in data["text"].split()]
                await agent.events.put(Words(data["text"].strip(), bool(data.get("final")), words))
                endpointer.poke()
            elif data.get("type") == "stats":
                send({"type": "stats", "stages": metrics.summary(), "counts": dict(metrics.counts)})
    finally:
        await audio_q.put(None)
        await agent.events.put(None)
        for t in tasks[2:]:
            t.cancel()
        await asyncio.gather(tasks[1], return_exceptions=True)
        tasks[0].cancel()


def _serve_file(connection, request):
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    path = urlparse(request.path).path
    if path == "/ws":
        return None  # continue with the WebSocket handshake
    name = "index.html" if path == "/" else path.lstrip("/")
    file = (STATIC / name).resolve()
    if STATIC.resolve() not in file.parents or not file.is_file():
        return connection.respond(404, "not found\n")
    body = file.read_bytes()
    headers = Headers([("Content-Type", TYPES.get(file.suffix, "application/octet-stream")),
                       ("Content-Length", str(len(body))), ("Cache-Control", "no-store")])
    return Response(200, "OK", headers, body)


async def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    from websockets.asyncio.server import serve as ws_serve

    load_smart_turn()  # now, not during the first call
    # Browsers send the page's origin. Refusing others stops any website the user has open from
    # connecting here and spending their API credit. None: scripts, which send no origin.
    origins = [f"http://{h}:{port}" for h in {"localhost", "127.0.0.1", host}] + [None]
    async with ws_serve(session, host, port, process_request=_serve_file, origins=origins, max_size=2 ** 20):
        print(f"Open http://{'localhost' if host == '127.0.0.1' else host}:{port} in Chrome. Ctrl+C to stop.")
        print(f"LLM={os.environ.get('VA_LLM', 'mock')}  TTS={os.environ.get('VA_TTS', 'mock')}  "
              f"(set in .env or with --llm / --tts)")
        await asyncio.Future()
