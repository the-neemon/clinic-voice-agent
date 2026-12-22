"""Command line: sim, bench, chat, live, check, web.  Run `python -m voice_agent -h`."""
import argparse
import asyncio
import os
import random
import sys
import time
import wave
from datetime import date

from . import clock
from .agent import Agent
from .audio_io import NullSink
from .dialogue import BookingState, Clinic
from .events import Endpoint, SpeechStarted, Words
from .metrics import Metrics, percentile
from .providers import LLM_CHOICES, TTS_CHOICES, ProviderError, load_dotenv, make_llm, make_tts
from .providers.base import BYTES_PER_SECOND, SAMPLE_RATE
from .scenarios import BY_NAME, SCENARIOS, TODAY
from .sim import run_call
from .turn_taking import PRESETS

SEED = 16
RESULTS = "results"


def _real(args) -> bool:
    return (args.llm or os.environ.get("VA_LLM", "mock")) != "mock" or \
           (args.tts or os.environ.get("VA_TTS", "mock")) != "mock"


def _print(line: str) -> None:
    print(line, flush=True)


# --------------------------------------------------------------------------- sim
async def cmd_sim(args) -> int:
    real = _real(args)
    clock.set_scale(1.0 if real else args.speed)
    scenarios = SCENARIOS if args.scenario == "all" else [BY_NAME[args.scenario]]
    cfg = PRESETS[args.preset]
    metrics, failed = Metrics(), 0
    print(f"preset={args.preset}  llm={args.llm or os.environ.get('VA_LLM', 'mock')}  "
          f"tts={args.tts or os.environ.get('VA_TTS', 'mock')}  stt=simulated  "
          f"speed={'1x (real providers)' if real else f'{1 / args.speed:g}x'}\n")
    for sc in scenarios:
        rng = random.Random(SEED)
        print(f"=== {sc.name}: {sc.description}")
        res = await run_call(sc, llm=make_llm(args.llm, rng, cfg.hedge_ms, metrics),
                             tts=make_tts(args.tts, rng), sink=NullSink(), cfg=cfg, metrics=metrics,
                             rng=rng, today=TODAY, log=None if args.quiet else _print)
        failed += bool(res.failures)
        print(f"--> {'FAIL ' + '; '.join(res.failures) if res.failures else 'PASS'}\n")
    print(metrics.table())
    os.makedirs(RESULTS, exist_ok=True)
    metrics.dump_turns(f"{RESULTS}/turns.jsonl")
    print(f"\n{len(scenarios) - failed}/{len(scenarios)} scenarios passed. Per-turn log: {RESULTS}/turns.jsonl")
    return 1 if failed else 0


# --------------------------------------------------------------------------- bench
async def cmd_bench(args) -> int:
    if _real(args) and not args.allow_real:
        print("bench runs many calls at once; with real providers that spends credit. "
              "Pass --allow-real to do it anyway.")
        return 2
    clock.set_scale(1.0 if _real(args) else args.speed)
    rows = []
    for preset in args.presets.split(","):
        cfg, metrics = PRESETS[preset], Metrics()
        jobs = []
        for rep in range(args.reps):
            for sc in SCENARIOS:
                rng = random.Random(SEED * 1000 + rep * 100 + SCENARIOS.index(sc))
                jobs.append(run_call(sc, llm=make_llm(args.llm, rng, cfg.hedge_ms, metrics),
                                     tts=make_tts(args.tts, rng), sink=NullSink(), cfg=cfg, metrics=metrics,
                                     rng=rng, today=TODAY))
        t = time.perf_counter()
        results = await asyncio.gather(*jobs)
        passed = sum(not r.failures for r in results)
        s, c = metrics.samples, metrics.counts
        hits, misses = c["spec_hit"], c["spec_miss"]
        rows.append((preset, percentile(s["e2e"], 50), percentile(s["e2e"], 95), percentile(s["first_sound"], 95),
                     percentile(s["endpoint"], 50), percentile(s["llm_ttft"], 50), percentile(s["quiet"], 50),
                     c["premature_commit"], f"{hits}/{hits + misses}" if hits + misses else "-",
                     c["filler_used"], c["hedge_fired"], f"{passed}/{len(results)}"))
        print(f"{preset:<12} done: {len(results)} calls in {time.perf_counter() - t:.1f}s wall", flush=True)
        if args.verbose:
            print(metrics.table())
    head = ["preset", "e2e p50", "e2e p95", "first sound p95", "endpoint p50", "llm ttft p50",
            "silent after interruption p50", "premature turn ends", "speculation hits", "fillers", "hedges",
            "calls passed"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        md.append("| " + " | ".join(x if isinstance(x, str) else f"{x:.0f}" if isinstance(x, float) else str(x)
                                    for x in r) + " |")
    table = "\n".join(md)
    print("\nAll times in ms. Each preset adds one change to the row above it.\n")
    print(table)
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/bench.md", "w") as f:
        f.write(f"# Benchmark ({args.reps} x {len(SCENARIOS)} scripted calls per preset, seed {SEED}, "
                "mocked providers)\n\n")
        f.write("All times in ms. Each preset adds one change to the row above it.\n\n" + table + "\n")
    print(f"\nSaved to {RESULTS}/bench.md")
    return 0


# --------------------------------------------------------------------------- chat
async def cmd_chat(args) -> int:
    """Type as the caller. Typing while the agent 'speaks' is a barge-in (or a backchannel)."""
    rng = random.Random(SEED)
    sink = _speaker_or_null(args.speak)
    cfg, metrics = PRESETS[args.preset], Metrics()
    agent = Agent(llm=make_llm(args.llm, rng, cfg.hedge_ms, metrics), tts=make_tts(args.tts, rng), sink=sink,
                  cfg=cfg, metrics=metrics, today=date.today(), log=lambda who, msg: _print(f"  {who:<7} {msg}"))
    print("Type what the caller says, Enter to 'speak'. Try typing 'hmm' or 'wait, Tuesday' while the agent "
          "is still talking. Ctrl+D to hang up.\n")
    runner = asyncio.create_task(agent.run())
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        t = clock.now()
        await agent.events.put(SpeechStarted(t))
        await agent.events.put(Words(line, True, [(w, t, t) for w in line.split()]))
        await agent.events.put(Endpoint(source="enter"))
    await agent.events.put(None)
    await runner
    print("\n" + agent.metrics.table())
    return 0


def _speaker_or_null(speak: bool):
    if not speak:
        return NullSink()
    try:
        from .audio_io import SpeakerSink
        return SpeakerSink()
    except Exception as e:  # no sounddevice / no audio device
        print(f"(no audio output: {e}; continuing silently)")
        return NullSink()


# --------------------------------------------------------------------------- live
async def cmd_live(args) -> int:
    from .audio_io import MicSource, SpeakerSink
    from .providers.deepgram import DeepgramSTT
    from .smart_turn import TurnListener, load_smart_turn
    from .vad import VoiceActivity, tee_with_vad

    rng = random.Random(SEED)
    cfg = PRESETS[args.preset]
    cfg.echo_guard = not args.headphones
    metrics = Metrics()
    agent = Agent(llm=make_llm(args.llm, rng, cfg.hedge_ms, metrics), tts=make_tts(args.tts, rng),
                  sink=SpeakerSink(), cfg=cfg, metrics=metrics, today=date.today(),
                  log=lambda who, msg: _print(f"  {who:<7} {msg}"))
    stt = DeepgramSTT(cfg.stt_endpoint_ms, vad_events=False)
    mic = MicSource()
    print("Live call. Speak after the greeting. Ctrl+C to hang up."
          + ("" if args.headphones else "  (Speakers: echo guard on. Headphones work better: --headphones)"))
    runner = asyncio.create_task(agent.run())
    try:
        # local VAD: faster than Deepgram's own speech events, and it still works in a noisy room
        vad = VoiceActivity(hangover_ms=cfg.stt_endpoint_ms)
        model = load_smart_turn() if cfg.smart_turn else None
        listener = TurnListener(model, agent) if model else None
        await stt.run(tee_with_vad(mic.frames(), agent.events, vad, stt, listener), agent.events)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await agent.events.put(None)
        await runner
        print("\n" + agent.metrics.table())
    return 0


# --------------------------------------------------------------------------- check
async def cmd_check(args) -> int:
    """Smoke-test the configured real providers with one request each, and time them."""
    rng, ok = random.Random(SEED), True
    state = BookingState(Clinic(today=date.today()), date.today())
    text = "Hi, I need to see a dentist tomorrow at 11 am"
    action = state.apply(text)
    print(f"LLM  ({args.llm or os.environ.get('VA_LLM', 'mock')})")
    try:
        llm = make_llm(args.llm, rng)
        await llm.warmup()
        t, first, out = time.perf_counter(), None, ""
        async for tok in llm.stream([{"role": "user", "content": text}], state.note(action), action):
            first = first or time.perf_counter()
            out += tok
        print(f"  ttft {1000 * (first - t):.0f} ms, total {1000 * (time.perf_counter() - t):.0f} ms")
        print(f"  reply: {out.strip()}")
    except Exception as e:
        ok = False
        print(f"  FAILED: {type(e).__name__}: {e}")

    tts_name = args.tts or os.environ.get("VA_TTS", "mock")
    print(f"TTS  ({tts_name})")
    audio = b""
    try:
        tts = make_tts(args.tts, rng)
        await tts.warmup()
        for lang, line in [("en", "Hello, this is Sunrise Clinic. How can I help you?"),
                           ("hi", "नमस्ते, सनराइज़ क्लिनिक में आपका स्वागत है.")]:
            if tts_name == "deepgram" and lang == "hi":
                print("  (skipping Hindi: Deepgram Aura voices are English)")
                continue
            t, first, pcm = time.perf_counter(), None, b""
            async for chunk in tts.stream(line, lang):
                first = first or time.perf_counter()
                pcm += chunk
            print(f"  {lang}: first audio {1000 * (first - t):.0f} ms, {len(pcm) / BYTES_PER_SECOND:.1f} s of audio")
            audio += pcm
        if audio and tts_name != "mock":
            os.makedirs(RESULTS, exist_ok=True)
            with wave.open(f"{RESULTS}/check_tts.wav", "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
                w.writeframes(audio)
            print(f"  saved {RESULTS}/check_tts.wav, listen to it")
    except Exception as e:
        ok = False
        print(f"  FAILED: {type(e).__name__}: {e}")

    if os.environ.get("DEEPGRAM_API_KEY") or args.stt == "deepgram":
        print("STT  (deepgram) streaming the TTS audio back in real time")
        try:
            from .providers.deepgram import DeepgramSTT
            pcm = audio if tts_name != "mock" and audio else bytes(BYTES_PER_SECOND)
            pcm += bytes(BYTES_PER_SECOND * 2)  # trailing silence so the endpoint fires

            async def frames():
                step = BYTES_PER_SECOND // 50
                for i in range(0, len(pcm), step):
                    yield pcm[i:i + step]
                    await asyncio.sleep(0.02)

            q: asyncio.Queue = asyncio.Queue()
            t = time.perf_counter()

            async def show():
                while (ev := await q.get()) is not None:
                    print(f"  +{1000 * (time.perf_counter() - t):5.0f} ms  {type(ev).__name__}: "
                          f"{getattr(ev, 'text', '')} {'(final)' if getattr(ev, 'final', False) else ''}")

            shower = asyncio.create_task(show())
            await asyncio.wait_for(DeepgramSTT(300).run(frames(), q), timeout=30)
            await q.put(None)
            await shower
        except Exception as e:
            ok = False
            print(f"  FAILED: {type(e).__name__}: {e}")
    return 0 if ok else 1


# --------------------------------------------------------------------------- web
async def cmd_web(args) -> int:
    from .web import serve

    # the page picks the preset and STT per call; providers come from flags or .env
    if args.llm:
        os.environ["VA_LLM"] = args.llm
    if args.tts:
        os.environ["VA_TTS"] = args.tts
    await serve(port=args.port)
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m voice_agent", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def providers(p):
        p.add_argument("--llm", choices=LLM_CHOICES, help="default: $VA_LLM or mock")
        p.add_argument("--tts", choices=TTS_CHOICES, help="default: $VA_TTS or mock")
        p.add_argument("--preset", choices=list(PRESETS), default="tuned")

    p = sub.add_parser("sim", help="scripted calls with printed transcripts and latency table")
    providers(p)
    p.add_argument("--scenario", default="all", choices=["all", *BY_NAME])
    p.add_argument("--speed", type=float, default=1.0, help="clock scale for mocks, e.g. 0.25 = 4x faster")
    p.add_argument("--quiet", action="store_true")

    p = sub.add_parser("bench", help="compare presets over many simulated calls")
    providers(p)
    p.add_argument("--presets", default=",".join(PRESETS))
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--speed", type=float, default=0.25)
    p.add_argument("--allow-real", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")

    p = sub.add_parser("chat", help="type as the caller; real LLM/TTS optional")
    providers(p)
    p.add_argument("--speak", action="store_true", help="play TTS audio (needs sounddevice)")

    p = sub.add_parser("live", help="microphone + Deepgram STT + speaker")
    providers(p)
    p.add_argument("--headphones", action="store_true", help="turn off the speakerphone echo guard")

    p = sub.add_parser("check", help="one timed request to each configured real provider")
    providers(p)
    p.add_argument("--stt", choices=["deepgram"])

    p = sub.add_parser("web", help="browser demo with a live latency timeline")
    p.add_argument("--llm", choices=LLM_CHOICES, help="default: $VA_LLM or mock")
    p.add_argument("--tts", choices=TTS_CHOICES, help="default: $VA_TTS or mock")
    p.add_argument("--port", type=int, default=8765)

    args = ap.parse_args(argv)
    cmd = {"sim": cmd_sim, "bench": cmd_bench, "chat": cmd_chat, "live": cmd_live, "check": cmd_check,
           "web": cmd_web}[args.cmd]
    try:
        return asyncio.run(cmd(args))
    except ProviderError as e:
        print(f"error: {e}")
        return 2
    except KeyboardInterrupt:
        return 130
