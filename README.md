# Clinic booking voice agent: fast, natural turn-taking

A voice agent loop (streaming speech-to-text, LLM, streaming text-to-speech) that books
appointments at a made-up clinic, in English and Hindi. Hindi works in Devanagari or
romanised script and callers can mix languages mid-sentence. Most of the work is in
turn-taking: the agent stops when the caller interrupts, talks through "hmm" and "haan" and
waits when the caller trails off on "umm". Every stage is timed with p50 and p95.

Everything runs on mocks out of the box, with no keys and no installs beyond `httpx`. Real
providers plug in with your own API keys: Deepgram for STT, any OpenAI-compatible LLM
(Groq, OpenAI, Gemini, OpenRouter, Ollama) or Claude for the LLM, with ElevenLabs or Deepgram
for TTS.

## Quick start (no keys needed)

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

```bash
python -m voice_agent sim                 # 9 scripted calls with live transcripts and a latency table
```

```bash
python -m voice_agent bench               # 5 configurations x 90 calls, p50/p95 comparison
```

```bash
python -m voice_agent chat                # you type as the caller. Typing while it talks interrupts it
```

```bash
pytest -q                                 # 71 tests, about 20 s
```

`sim` runs in real time by default so the timestamps read naturally. Add `--speed 0.25` to
run it 4x faster. Reported latencies stay in call time either way.

## With your own API keys

```bash
cp .env.example .env        # fill in whichever keys you have
python -m voice_agent check --llm groq --tts elevenlabs     # one timed request per provider
```

`check` sends one request to each configured provider and prints its real time to first
token or first audio. It saves the TTS output to `results/check_tts.wav`. If
`DEEPGRAM_API_KEY` is set, it also streams that audio into Deepgram and prints the
transcript events as they arrive.

| Stage | Provider | Key | Notes |
|---|---|---|---|
| STT | `deepgram` | `DEEPGRAM_API_KEY` | WebSocket streaming, `nova-3`, `language=multi` (English + Hindi with code switching) |
| LLM | `groq` | `GROQ_API_KEY` | default `llama-3.1-8b-instant`, the fastest free option |
| LLM | `gemini` | `GEMINI_API_KEY` | default `gemini-2.5-flash-lite`, free tier |
| LLM | `openai` | `OPENAI_API_KEY` | default `gpt-4.1-mini` |
| LLM | `openrouter` | `OPENROUTER_API_KEY` | any model it hosts |
| LLM | `ollama` | none | local, `llama3.2:3b` |
| LLM | `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` at low effort through the official SDK. `VA_ANTHROPIC_FAST=1` turns on fast mode |
| TTS | `elevenlabs` | `ELEVENLABS_API_KEY` | `eleven_flash_v2_5`, speaks Hindi |
| TTS | `deepgram` | `DEEPGRAM_API_KEY` | Aura-2, English voices only |

Any model can be overridden with `VA_LLM_MODEL`. Any other OpenAI-compatible endpoint works
through `VA_LLM_BASE_URL`.

Then:

```bash
python -m voice_agent sim --llm groq --tts elevenlabs       # scripted caller, real LLM and TTS
```

```bash
python -m voice_agent chat --llm groq --tts elevenlabs --speak   # you type, it speaks
```

```bash
pip install -r requirements-audio.txt
python -m voice_agent live --llm groq --tts elevenlabs      # microphone in, speaker out
```

`live` needs a Deepgram key. Use headphones and pass `--headphones`. On speakers, an echo
guard ignores transcripts that match what the agent is saying, so it does not interrupt
itself.

## How it works

```mermaid
flowchart LR
    MIC[caller audio] --> STT[streaming STT]
    STT -- SpeechStarted --> TT{turn-taking}
    STT -- interim / final words --> TT
    STT -- endpoint --> TT
    TT -- duck volume --> SPK
    TT -- barge-in: cancel reply --> R
    TT -- commit turn --> D[booking logic]
    D -- next action --> R
    subgraph R [Reply, all three stages run at once]
      LLM[LLM tokens] --> CH[chunker: first clause]
      CH --> TTS[TTS per chunk]
      TTS --> SPK[speaker]
    end
```

The simulated caller and real Deepgram produce exactly the same three events
(`SpeechStarted`, `Words`, `Endpoint`), so the turn-taking code is the same in simulation and
in a live call.

### Turn-taking

| Situation | What the agent does |
|---|---|
| Caller makes any sound while the agent talks | Lowers its volume within about 50 ms (simulated voice-activity delay, no words needed yet). |
| ...and the words are real ("no wait", "Tuesday", "नहीं") | Stops talking and cancels the LLM and TTS calls in flight (barge-in). |
| ...and the words are only backchannels ("hmm", "okay", "haan", "accha", "जी", Telugu "sare") | Restores the volume and keeps talking. Nothing goes to the LLM. |
| Caller pauses after "umm", "at", "and", "ko", "aur" | Treats the sentence as unfinished and waits about 1.2 s before answering. |
| Caller pauses after something that answers the question ("tomorrow at 4 pm") | Answers at once. |
| Caller says only "umm" | Waits. A thinking sound is never a reply. |
| Caller says only "haan" while the agent is quiet | Treats it as an answer ("yes"), since that is what it means there. |

The two kinds of "hmm" need opposite handling. A "hmm" while the agent speaks means "go on",
so the agent keeps talking. An "umm" at the end of the caller's own sentence means "I'm not
done", so the agent holds off on replying.

After a barge-in, the conversation history keeps only the words the caller actually heard,
followed by "...". The LLM therefore does not assume the caller heard the rest of the reply.

### Booking logic: code decides, the LLM phrases

`dialogue.py` holds slot filling (department, day, time), a clinic calendar (Monday to
Saturday, 9 to 5, lunch 1 to 2, some slots already taken) and what to say next: ask for the
day, offer the two nearest free times, read back, book. The LLM only turns that decision into
one or two natural sentences in the caller's language. This keeps the prompt small, which
means a faster first token. The LLM also cannot book a slot that does not exist. The mock LLM
uses fixed templates for the same decisions, so the whole call runs without an API.

The parser handles "tomorrow", "kal", "कल", "मंगलवार", "11:30", "eleven thirty in the
morning", "4 baje", "shaam ko saadhe chaar baje" (4:30 PM), "सुबह दस बजे" and "the second
one" for an offered slot. A bare number only counts as a time when the agent has just asked
for one, so "I need to do a checkup" is not read as 2 o'clock.

## Latency

Medians assumed for the mocked providers: STT finalisation 120 ms, LLM first token 350 ms,
TTS first audio 200 ms, all with long right tails. These are typical published figures for
fast hosted providers. I assumed them and did not measure them. Run `check` with real keys
to get the real numbers for your network.

### Per stage, `tuned` configuration (90 calls)

| Stage | p50 ms | p95 ms | Measures |
|---|---|---|---|
| endpoint | 380 | 503 | caller stops speaking to turn committed (STT silence + finalise + our extra wait) |
| llm_ttft | 304 | 670 | turn committed to first LLM token |
| first_chunk | 353 | 758 | turn committed to first text handed to TTS |
| tts_ttfb | 201 | 399 | text handed to TTS to first audio |
| **e2e** | **971** | **1355** | **caller stops speaking to agent's first audio** |
| duck | 52 | 99 | caller starts making sound to agent volume lowered |
| bargein | 396 | 591 | caller's first real word starts to agent audio stopped |

### What each change buys (`python -m voice_agent bench`)

Each row adds one change to the row above it. Repeated runs move by about 10 ms because the
simulation runs on a real event loop. The raw output is in `results/bench.md`.

| Configuration | Change | e2e p50 | e2e p95 | premature turn ends |
|---|---|---|---|---|
| naive | 700 ms silence, wait for the full LLM reply before TTS | 1959 | 2399 | 0 |
| baseline | 500 ms silence, TTS starts on the first clause | 1308 | 1696 | 0 |
| adaptive | 250 ms silence, then wait longer only if the sentence sounds unfinished | 1060 | 1443 | 10 / 90 calls |
| speculative | start the LLM during the silence, keep it if the transcript does not change | 968 | 1387 | 10 / 90 calls |
| tuned | first TTS chunk after 4 words instead of 6 | 963 | 1357 | 10 / 90 calls |

All 10 premature turn ends come from one deliberate stress call, where the caller pauses for
0.4 s after "on Thursday". Fast endpointing takes the turn there and slower endpointing
waits. The agent still recovers. The caller keeps talking within 400 ms, before the reply has
produced any audio, so the reply is cancelled and the caller hears nothing. The cost is one
wasted LLM call. Speculation costs requests in the same way: about 3.7 LLM requests per turn,
most of them cancelled early.

`LATENCY_NOTE.md` is the one-page note on what to cut first to reach about one second.

## Test calls

| Call | What it checks |
|---|---|
| en_happy_path | dentist tomorrow 11:30, no surprises |
| en_barge_in | caller cuts the agent off with the answer |
| en_backchannels | "mm-hmm" and "okay" during the read-back do not stop the agent |
| en_thinking_pause | a 0.9 s pause on "umm" mid-sentence does not end the turn |
| hi_romanised | Hinglish, a "haan" backchannel, "saadhe chaar baje" |
| hi_devanagari_barge_in | Devanagari Hindi, interrupts to change the day |
| en_slot_taken | requested slot is taken, two alternatives offered, caller picks one |
| mixed_telugu_backchannel | English caller who says "sare" (Telugu "okay") while the agent talks |
| stress_mid_sentence_pause | the endpointing tradeoff above |

Each call checks the final booking, the number of barge-ins, the backchannels ignored and
premature turn ends. `pytest` runs all of them under all five configurations with four seeds.
The provider tests run the real Groq, Anthropic, ElevenLabs and Deepgram clients against fake
local servers that speak each vendor's format, so request shapes and stream parsing are
checked without keys.

## Layout

```
voice_agent/
  agent.py          the loop: events, turn decisions, barge-in, Reply (LLM -> chunker -> TTS -> speaker)
  turn_taking.py    backchannels, fillers, end-of-sentence rules, configurations
  dialogue.py       slots, calendar, parsing (en / hi / te words), what to say next, LLM prompt
  sim.py            simulated streaming STT and scripted callers
  scenarios.py      the test calls
  chunker.py        splits streaming LLM text for TTS
  metrics.py        p50 / p95
  audio_io.py       speaker, microphone, silent sink
  providers/        mock, openai_compat, anthropic_llm, deepgram (STT + TTS), elevenlabs
  cli.py            sim, bench, chat, live, check
tests/              71 tests
results/            bench.md and a sample transcript
```

## Limits and next steps

- I have not run the real providers end to end, since I tested without paid keys. The clients
  are tested against fake servers that use each vendor's wire format. `check` is the first
  thing to run with real keys.
- Backchannel detection is a word list. A real system would also use prosody and the length
  of the sound, since a short "no" and a short "mm" look the same to voice activity detection.
- Barge-in waits for the first recognised word (about 400 ms). The volume drops in about
  50 ms, which covers most of that gap. A small on-device keyword spotter could cut it further.
- Slot parsing is rule based. An LLM extractor running in parallel would handle free phrasing
  better, at extra cost and latency.
- Telugu: backchannels and script are recognised and a real LLM replies in Telugu. The mock
  replies in English.
- No phone line. A Twilio or Exotel media stream would replace the microphone and speaker
  classes.
