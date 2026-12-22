"""Phone the web server with spoken audio and time the answers from the caller's side.

    python -m voice_agent web --llm groq --tts elevenlabs      (in one terminal)
    python scripts/real_call.py                                (in another)

Every part is real: the caller's lines are synthesised once with ElevenLabs, streamed in real
time as microphone audio, recognised by Deepgram and answered by the LLM and TTS. "heard" is
measured here, from the last voiced frame sent to the first audio received, so it does not
depend on the agent's own bookkeeping. Uses about 200 ElevenLabs characters plus the replies.
"""
import argparse
import asyncio
import json
import math
import random
import sys
import time
from array import array
from pathlib import Path

from websockets.asyncio.client import connect

sys.path.insert(0, str(Path(__file__).parent.parent))
from voice_agent.metrics import percentile  # noqa: E402
from voice_agent.providers import load_dotenv  # noqa: E402
from voice_agent.providers.base import BYTES_PER_SECOND, SAMPLE_RATE  # noqa: E402
from voice_agent.providers.elevenlabs import ElevenLabsTTS  # noqa: E402

FRAME = BYTES_PER_SECOND // 50
CALLER_VOICE = "JBFqnCBsd6RMkjVDRZzb"  # not the agent's voice
# (line, seconds into the agent's reply to start at, or None to wait until it has finished)
CALLS = {
    "english": [("I want a dentist tomorrow at eleven thirty", None), ("yes please", None)],
    "hindi": [("मुझे परसों सुबह ग्यारह बजे दांत के डॉक्टर से मिलना है", None), ("हाँ ठीक है", None)],
    "interrupt": [("I need a skin doctor on Thursday at 3 pm", None), ("no wait, Friday instead", 1.0),
                  ("yes please", None)],
    "backchannel": [("I need a skin doctor on Thursday at 3 pm", None), ("hmm", 1.0), ("yes please", None)],
    "off_topic": [("I want a dentist tomorrow at eleven thirty", None), ("yes please", None),
                  ("What is one plus one?", None), ("No, that's it, thank you", None)],
}

TURNS: list[dict] = []   # the agent's own timing of every turn, to compare with ours


def last_sound(pcm: bytes) -> float:
    """Seconds until the last audible sample of a clean clip."""
    samples = array("h", pcm)
    return max(i for i, s in enumerate(samples) if abs(s) > 300) / SAMPLE_RATE


def room_noise(seconds: int = 20) -> array:
    """A fan plus a thump or key click about every second, looped under the whole call."""
    rng, out, fan, thump = random.Random(16), array("h"), 0.0, 0.0
    hits = {int((s + rng.random()) * SAMPLE_RATE): rng.random() < 0.5 for s in range(seconds)}
    hit_at, low = -SAMPLE_RATE, False
    for i in range(seconds * SAMPLE_RATE):
        if i in hits:
            hit_at, low = i, hits[i]
        age = (i - hit_at) / SAMPLE_RATE
        fan = 0.95 * fan + rng.gauss(0, 120)
        thump = 0.93 * thump + 0.07 * rng.gauss(0, 25000)
        hit = thump * math.exp(-age / 0.12) if low else rng.gauss(0, 4000) * math.exp(-min(age, 1) / 0.012)
        out.append(max(-32768, min(32767, int(fan + hit))))
    return out


async def call(url: str, name: str, audio: dict[str, bytes], noise: array | None) -> list[float]:
    print(f"\n=== {name}")
    t0, heard = time.perf_counter(), []
    play_end, reply_start, last_voice = 0.0, 0.0, None   # agent audio still playing / caller's last sound
    line = b""                                           # caller audio waiting to be sent

    def say(msg: str) -> None:
        print(f"{time.perf_counter() - t0:6.2f}s  {msg}", flush=True)

    async with connect(url, max_size=None) as ws:
        async def listen():
            nonlocal play_end, reply_start, last_voice
            async for msg in ws:
                now = time.perf_counter()
                if isinstance(msg, bytes):
                    if now > play_end + 0.5:
                        reply_start = now
                    play_end = max(now, play_end) + len(msg) / BYTES_PER_SECOND
                    if last_voice is not None:
                        heard.append((now - last_voice) * 1000)
                        say(f"heard   first agent sound {heard[-1]:.0f} ms after the caller's last")
                        last_voice = None
                    continue
                ev = json.loads(msg)
                if ev["type"] == "turn_timing":
                    TURNS.append(ev)
                if ev["type"] == "log":
                    say(f"{ev['who']:<7} {ev['msg']}")
                elif ev["type"] == "audio":
                    say(f"audio   {ev['action']}")
                    if ev["action"] == "stop":
                        play_end = now

        async def microphone():
            nonlocal line
            due, at = time.perf_counter(), 0
            while True:
                frame, line = line[:FRAME].ljust(FRAME, b"\x00"), line[FRAME:]
                if noise:
                    frame = array("h", (max(-32768, min(32767, s + n)) for s, n in
                                        zip(array("h", frame), noise[at:at + FRAME // 2]))).tobytes()
                    at = (at + FRAME // 2) % len(noise)
                await ws.send(frame)
                due += 0.02
                await asyncio.sleep(max(0.0, due - time.perf_counter()))

        tasks = [asyncio.create_task(listen()), asyncio.create_task(microphone())]
        for text, into_reply in CALLS[name]:
            asked = time.perf_counter()
            while True:
                now = time.perf_counter()
                if into_reply is None and play_end > asked and now > play_end + 0.8:
                    break
                if into_reply is not None and reply_start > asked and now > reply_start + into_reply:
                    break
                if now > asked + 25:
                    say("gave up waiting for the agent")
                    break
                await asyncio.sleep(0.02)
            pcm = audio[text]
            speech_s = last_sound(pcm)
            say(f"(speaks) {text}")
            line, spoken = pcm, time.perf_counter()
            await asyncio.sleep(speech_s)
            if text != "hmm":                            # a backchannel gets no answer
                last_voice = spoken + speech_s
        await asyncio.sleep(6)
        for t in tasks:
            t.cancel()
    return heard


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calls", default=",".join(CALLS))
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--noise", action="store_true", help="add a fan, thumps and key clicks to the caller's audio")
    ap.add_argument("--url", default="ws://localhost:8765/ws?stt=deepgram&headphones=1&preset=protected")
    args = ap.parse_args()
    load_dotenv()
    names = args.calls.split(",")
    tts, audio = ElevenLabsTTS(voice_id=CALLER_VOICE), {}
    for text in dict.fromkeys(t for n in names for t, _ in CALLS[n]):
        audio[text] = b"".join([c async for c in tts.stream(text, "en")])
    heard, noise = [], room_noise() if args.noise else None
    for _ in range(args.reps):
        for name in names:
            heard += await call(args.url, name, audio, noise)
    ms = {"heard by the caller": heard,
          "agent: caller stops -> turn ended": [1000 * (t["commit"] - t["speech_end"]) for t in TURNS],
          "agent: turn ended -> answer audio": [1000 * (t["first_audio"] - t["commit"]) for t in TURNS],
          "agent: caller stops -> answer audio": [1000 * (t["first_audio"] - t["speech_end"]) for t in TURNS]}
    print()
    for name, v in ms.items():
        print(f"{name:<38} n={len(v):<3} p50 {percentile(v, 50):5.0f} ms   p95 {percentile(v, 95):5.0f} ms")


asyncio.run(main())
