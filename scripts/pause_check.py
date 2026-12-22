"""Callers who stop for 0.8 s in the middle of a sentence: how often is it split into two turns?

    python scripts/pause_check.py

Speaks the lines of turn_model_check.py (run that first, it makes the audio) to three versions
of the agent through real Deepgram, with the LLM and TTS mocked. Needs DEEPGRAM_API_KEY.
"""
import asyncio
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from voice_agent.metrics import percentile  # noqa: E402
from voice_agent.providers import load_dotenv  # noqa: E402
from voice_agent.turn_taking import PRESETS  # noqa: E402
from voice_agent.web import serve  # noqa: E402

PORT, PAUSE_S, FRAME = 8795, 0.8, 640
VERSIONS = {"rules": (False, False), "rules + model": (True, False), "rules + model + undo": (True, True)}


def audio(pcm: bytes, cut: float | None, rng) -> bytes:
    """1 s of room noise, the line (with a pause at `cut`), then 3.5 s for the answer."""
    a = np.frombuffer(pcm, "<i2").astype(float)
    a = a[:np.flatnonzero(abs(a) > 300)[-1] + 1].copy()
    if cut:
        i = int(cut * 16000)
        a[i - 960:i] *= np.linspace(1, 0, 960)
        a = np.concatenate([a[:i], np.zeros(int(16000 * PAUSE_S)), a[i:]])
    a = np.concatenate([np.zeros(16000), a, np.zeros(56000)])
    return (a + rng.normal(0, 20, len(a))).clip(-32768, 32767).astype("<i2").tobytes()


async def call(version: str, pcm: bytes, slots: asyncio.Semaphore) -> tuple[list[str], list[float]]:
    """The turns that stood, and how long after the caller's last word each was ended (ms)."""
    turns, ends = [], []
    async with slots, connect(f"ws://127.0.0.1:{PORT}/ws?stt=deepgram&headphones=1&preset={version}",
                              max_size=None) as ws:
        async def listen():
            async for msg in ws:
                ev = json.loads(msg)
                if ev["type"] == "caller_turn":
                    turns.append(ev["text"])
                elif ev["type"] == "turn_undone":
                    turns.pop()
                elif ev["type"] == "turn_timing":
                    ends.append(1000 * (ev["commit"] - ev["speech_end"]))

        listener, t0 = asyncio.create_task(listen()), time.perf_counter()
        for i in range(0, len(pcm), FRAME):
            await ws.send(pcm[i:i + FRAME])
            await asyncio.sleep(max(0.0, t0 + (i / FRAME + 1) * 0.02 - time.perf_counter()))
        listener.cancel()
    return turns, ends


async def main() -> None:
    load_dotenv()
    os.environ["VA_LLM"] = os.environ["VA_TTS"] = "mock"
    clips = [c for f in sorted((ROOT / "results").glob("turn_clips_*.pkl")) for c in pickle.loads(f.read_bytes())]
    if not clips:
        sys.exit("No audio yet: run scripts/turn_model_check.py first")
    names = {}
    for name, (model, undo) in VERSIONS.items():
        names[name] = f"v{len(names)}"
        PRESETS[names[name]] = replace(PRESETS["protected"], smart_turn=model, undo_unheard=undo)
    server = asyncio.create_task(serve(port=PORT))
    await asyncio.sleep(1)
    rng, slots = np.random.default_rng(16), asyncio.Semaphore(15)
    jobs = [(lang, cut) for lang, _, _, cuts in clips for cut in [None] + [end for _, end in cuts]]
    sounds = [audio(pcm, cut, rng) for _, _, pcm, cuts in clips for cut in [None] + [end for _, end in cuts]]
    # the versions take turns, so a busy moment hits all of them alike
    tasks = [[asyncio.create_task(call(preset, s, slots)) for preset in names.values()] for s in sounds]
    results = [await asyncio.gather(*row) for row in tasks]
    server.cancel()
    print("| Version | Sentences with a pause that were split, English | Hindi | Turn end after an unbroken sentence, p50 / p95 |")
    print("|---|---|---|---|")
    for k, name in enumerate(names):
        cells = []
        for lang in ("en", "hi"):
            paused = [row[k][0] for job, row in zip(jobs, results) if job[0] == lang and job[1]]
            cells.append(f"{sum(len(turns) > 1 for turns in paused)} of {len(paused)}")
        ends = [ms for job, row in zip(jobs, results) if not job[1] for ms in row[k][1]]
        print(f"| {name} | {cells[0]} | {cells[1]} | {percentile(ends, 50):.0f} / {percentile(ends, 95):.0f} ms |")


asyncio.run(main())
