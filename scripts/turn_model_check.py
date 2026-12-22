"""Does the Smart Turn model help? Compare it with the word rules on spoken English and Hindi.

    python scripts/turn_model_check.py

Each line is spoken once by ElevenLabs (about 480 characters, cached in results/). '|' marks
places where a caller could stop to think: cutting the audio there gives an unfinished turn,
the whole line a finished one. Prints how long each policy waits after finished turns and how
often it would cut in on a pause in the middle.
"""
import argparse
import asyncio
import base64
import os
import pickle
import sys
from datetime import date
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from voice_agent.dialogue import BookingState, Clinic  # noqa: E402
from voice_agent.providers import load_dotenv  # noqa: E402
from voice_agent.smart_turn import load_smart_turn  # noqa: E402
from voice_agent.turn_taking import PRESETS, trailing_state  # noqa: E402

LINES = {
    "en": ["I want to see|a dentist|tomorrow at|four thirty.", "Can I book|a skin doctor|for Friday?",
           "No, I said|Thursday|not Tuesday.", "My name is|Rahul|Sharma.", "Yes, that works.",
           "The evening is better|for me.", "I have had|a fever since|last night.",
           "Do you have anything|earlier|in the day?", "Umm, maybe|on Monday|after five.", "Eleven thirty."],
    "hi": ["मुझे कल|शाम को|चार बजे|आना है।", "क्या शुक्रवार को|डॉक्टर|मिलेंगे?", "नहीं, मुझे|परसों|आना है।",
           "मेरा नाम|राहुल|शर्मा है।", "हाँ, ठीक है।", "मुझे दांत के|डॉक्टर से|मिलना है।",
           "कल रात से|मुझे बुखार|है।", "सुबह|ग्यारह बजे।"]}
CFG = PRESETS["protected"]
HANGOVER = CFG.stt_endpoint_ms


async def speak(voice: str) -> list[tuple]:
    """[(language, line, whole audio, [(text so far, seconds)])], with cached audio."""
    cache = ROOT / "results" / f"turn_clips_{voice}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    clips = []
    async with httpx.AsyncClient(timeout=60, headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}) as client:
        for lang, line in ((lang, line) for lang in LINES for line in LINES[lang]):
            text = line.replace("|", " ")
            r = await client.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps",
                                  params={"output_format": "pcm_16000"},
                                  json={"text": text, "model_id": "eleven_flash_v2_5"})
            r.raise_for_status()
            data = r.json()
            ends = data["alignment"]["character_end_times_seconds"]
            cuts = [(text[:i], ends[i - 1]) for i, ch in enumerate(line) if ch == "|"]
            clips.append((lang, text, base64.b64decode(data["audio_base64"]), cuts))
    cache.write_bytes(pickle.dumps(clips))
    return clips


def quiet_after(pcm: bytes, noise: float, rng) -> bytes:
    """The clip up to its last sound, faded out, then the silence the VAD waits for, in a noisy room."""
    a = np.frombuffer(pcm, "<i2").astype(float)
    a = a[:np.flatnonzero(abs(a) > 300)[-1] + 1].copy()
    a[-960:] *= np.linspace(1, 0, 960)
    a = np.concatenate([np.zeros(8000), a, np.zeros(16 * HANGOVER)])
    return (a + rng.normal(0, noise, len(a))).clip(-32768, 32767).astype("<i2").tobytes()


def wait_ms(state: str, score: float, policy: str) -> float:
    if policy == "model alone":
        state = "incomplete" if score < 0.5 else "complete"
    elif policy == "rules + model" and score < CFG.unfinished_below:
        state = "incomplete"
    return HANGOVER + 1000 * CFG.extra_wait(state)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default="pNInz6obpgDQGcFmaJgB", help="ElevenLabs voice id")
    args = ap.parse_args()
    load_dotenv()
    model, rng, today = load_smart_turn(), np.random.default_rng(16), date.today()
    if model is None:
        sys.exit("The model is not installed: pip install -r requirements.txt")
    rows = []
    for lang, text, pcm, cuts in await speak(args.voice):
        turns = [(so_far, pcm[:int(end * 16000) * 2], False) for so_far, end in cuts] + [(text, pcm, True)]
        for so_far, audio, finished in turns:
            state = trailing_state(so_far, BookingState(Clinic(today=today), today).makes_progress(so_far))
            for noise in (10, 40, 150):
                rows.append((lang, finished, state, model.probability(quiet_after(audio, noise, rng))))
    print("| Language | Policy | Wait after a finished turn, mean / p95 | Cuts in on a 0.4 s pause | 0.8 s pause |")
    print("|---|---|---|---|---|")
    for lang in LINES:
        for policy in ("rules", "model alone", "rules + model"):
            done, part = ([wait_ms(s, p, policy) for la, f, s, p in rows if la == lang and f == want]
                          for want in (True, False))
            cut = [100 * np.mean(np.array(part) < ms) for ms in (400, 800)]
            print(f"| {lang} | {policy} | {np.mean(done):.0f} / {np.percentile(done, 95):.0f} ms "
                  f"| {cut[0]:.0f}% | {cut[1]:.0f}% |")


asyncio.run(main())
