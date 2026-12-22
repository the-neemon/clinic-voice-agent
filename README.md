# Clinic booking voice agent: fast, natural turn-taking

A voice agent loop (streaming speech-to-text, LLM, streaming text-to-speech) that books
appointments at a made-up clinic, in English and Hindi. Hindi works in Devanagari or
romanised script and callers can mix languages mid-sentence. Most of the work is in
turn-taking: the agent stops when the caller interrupts, talks through "hmm" and "haan" and
waits when the caller trails off on "umm". If it does answer too early and the caller goes on,
it takes the unheard answer back and treats both halves as one sentence. It goes quiet within about 60 ms of the caller
making a sound and resumes if the sound was a cough. A slow LLM is covered by a short
filler and a hedged backup request. Every stage is timed with p50 and p95. A browser
demo draws each turn's latency as it happens.

Everything runs on mocks out of the box, with no keys. Real providers plug in with your
own API keys: Deepgram for STT, any OpenAI-compatible LLM
(Groq, OpenAI, Gemini, OpenRouter, Ollama) or Claude for the LLM, with ElevenLabs or Deepgram
for TTS.

## Quick start (no keys needed)

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

```bash
python -m voice_agent web                 # browser demo at http://localhost:8765 (Chrome, mic)
```

```bash
python -m voice_agent sim                 # 10 scripted calls with live transcripts and a latency table
```

```bash
python -m voice_agent bench               # 6 configurations x 100 calls, p50/p95 comparison
```

```bash
python -m voice_agent chat                # you type as the caller. Typing while it talks interrupts it
```

```bash
pytest -q                                 # 136 tests, about 80 s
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
| LLM | `groq` | `GROQ_API_KEY` | default `qwen/qwen3.8-27b` with thinking off, the fastest of the free models I tried |
| LLM | `gemini` | `GEMINI_API_KEY` | default `gemini-2.5-flash-lite`, free tier |
| LLM | `openai` | `OPENAI_API_KEY` | default `gpt-4.1-mini` |
| LLM | `openrouter` | `OPENROUTER_API_KEY` | any model it hosts |
| LLM | `ollama` | none | local, `llama3.2:3b` |
| LLM | `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` at low effort through the official SDK. `VA_ANTHROPIC_FAST=1` turns on fast mode |
| TTS | `elevenlabs` | `ELEVENLABS_API_KEY` | `eleven_flash_v2_5`, speaks Hindi |
| TTS | `deepgram` | `DEEPGRAM_API_KEY` | Aura-2, English voices only |

Any model can be overridden with `VA_LLM_MODEL`. Any other OpenAI-compatible endpoint works
through `VA_LLM_BASE_URL`.

Groq's free tier allowed 10 requests a minute and 100 a day per model when I ran this
(December 2026). A real call used about two requests per turn, so a day's allowance is
roughly ten short calls. Each model has its own allowance, so a second model on the same key
works as the backup: `VA_LLM_BACKUP=groq:openai/gpt-oss-20b`. When both run out, the agent
says its prepared lines.

Then:

```bash
python -m voice_agent sim --llm groq --tts elevenlabs       # scripted caller, real LLM and TTS
```

```bash
python -m voice_agent chat --llm groq --tts elevenlabs --speak   # you type, it speaks
```

```bash
pip install -r requirements-audio.txt
python -m voice_agent live --preset protected --llm groq --tts elevenlabs   # microphone in, speaker out
```

`live` needs a Deepgram key. Use headphones and pass `--headphones`. On speakers, an echo
guard ignores transcripts that match what the agent is saying, so it does not interrupt
itself.

## Browser demo

```bash
python -m voice_agent web                 # mocks; add --llm groq --tts elevenlabs for real ones
```

Open http://localhost:8765 in Chrome and press Start call. The page sends microphone audio
to the local server over a WebSocket and plays the agent's audio back. With no keys at all
it still works: Chrome's own speech recogniser does the STT and the browser speaks the
mock replies. Pick Deepgram in the page once `DEEPGRAM_API_KEY` is set.

Each turn becomes one bar, measured from the moment the caller went quiet: waiting for the
end of the turn, the LLM's first token, the first speakable chunk and the TTS's first audio.
Turns over 1 s are marked red. An orange tick shows where a filler covered a slow reply.
Barge-ins, backchannels the agent talked through and noises it recovered from appear under
the turn they happened in. The p50/p95 table under the bars updates during the call.

The server runs Silero voice activity detection on the microphone audio. With headphones,
tick the headphones box and any speech pauses the agent at once. On speakers the microphone
also hears the agent, so sound alone cannot be trusted. The agent then waits for real words
and drops any that match its own speech.

## How it works

```mermaid
flowchart LR
    MIC[caller audio] --> VAD[local VAD]
    MIC --> STT[streaming STT]
    VAD -- SpeechStarted / SpeechEnded --> TT{turn-taking}
    STT -- interim / final words --> TT
    STT -- endpoint --> TT
    TT -- pause / duck --> SPK
    TT -- barge-in: cancel reply --> R
    TT -- commit turn --> D[booking logic]
    D -- next action --> R
    subgraph R [Reply, all three stages run at once]
      LLM[LLM tokens] --> CH[chunker: first clause]
      CH --> TTS[TTS per chunk]
      TTS --> SPK[speaker]
    end
```

The simulated caller, the browser and the live microphone all produce the same four events
(`SpeechStarted`, `SpeechEnded`, `Words`, `Endpoint`). The
turn-taking code is therefore the same in simulation and in a live call. Real audio adds a
fifth event, `TurnScore`.

### Turn-taking

| Situation | What the agent does |
|---|---|
| Caller starts speaking while the agent talks (headphones) | Pauses within about 60 to 130 ms (`protected`), or lowers its volume (the other presets). No words needed yet. |
| ...and the words are real ("no wait", "Tuesday", "नहीं") | Stops talking and cancels the LLM and TTS calls in flight (barge-in). |
| ...and the words are only backchannels ("hmm", "okay", "haan", "accha", "जी", Telugu "sare") | Resumes where it paused. Nothing goes to the LLM. |
| ...and no words come at all (a cough, a door, a voice in the room) | Resumes 250 ms after the sound ends, or after 1.5 s at most. After two such false alarms in a call it only lowers its volume. |
| Caller pauses after "umm", "at", "and", "ko", "aur" | Treats the sentence as unfinished and waits about 1.2 s before answering. |
| Caller's words look finished but the voice does not (a trained model scores it) | Waits about 1.2 s as well (`protected`, real audio only). |
| Caller goes on before the answer to the first half was heard | Takes the turn back, a booking included. The two halves become one sentence and get one answer (`protected`). |
| Caller pauses after something that answers the question ("tomorrow at 4 pm") | Answers at once. |
| Caller says only "umm" | Waits. A thinking sound is never a reply. |
| Caller says only "haan" while the agent is quiet | Treats it as an answer ("yes"), since that is what it means there. |

The two kinds of "hmm" need opposite handling. A "hmm" while the agent speaks means "go on",
so the agent keeps talking. An "umm" at the end of the caller's own sentence means "I'm not
done", so the agent holds off on replying.

#### Listening to how the caller stopped

Word rules cannot hear intonation. When the caller goes quiet, `smart_turn.py` runs
[Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) on the last 8 seconds of their
audio. It is a small open model (8.7 MB, included in `models/`) that gives the probability
that the turn is over. It runs locally in 40 to 130 ms on a laptop CPU. That overlaps with
the wait for Deepgram's final words, so it adds no delay I could measure.

The score is only used to wait longer. In my check a score under 0.3 nearly always meant the
caller was not done, but a high score was often wrong. `VA_SMART_TURN=0` turns the model off.

#### Taking a turn back

The first sound of an answer comes about a second after the caller stops. A caller who
pauses mid-sentence has often started again by then. The agent used to answer the second half
as a turn of its own. Now it restores the booking state and the history from before the first
half, joins the halves and answers once. This also fixes a real error. "Yes please", a pause,
then "no wait, Friday instead" used to leave the wrong day booked.

After a barge-in, the conversation history keeps only the words the caller actually heard,
followed by "...". The LLM therefore does not assume the caller heard the rest of the reply.

### Booking logic: code decides, the LLM phrases

`dialogue.py` holds slot filling (department, day, time), a clinic calendar (Monday to
Saturday, 9 to 5, lunch 1 to 2, some slots already taken) and what to say next: ask for the
day, offer the two nearest free times, read back, book. The LLM only turns that decision into
one or two natural sentences in the caller's language. This keeps the prompt small, which
means a faster first token. The LLM also cannot book a slot that does not exist. The mock LLM
uses fixed templates for the same decisions, so the whole call runs without an API. If a real
LLM fails or returns nothing, the agent says the template for that step and the call goes on.

The agent only books appointments. After a booking, an unrelated question gets a fixed answer
with no LLM call. Earlier in the call the code checks whether the caller's line had anything
to do with the booking. If it did not, the prompt for that turn tells the LLM to refuse and
repeat its question. The prompt also says it has no prices or patient data, since in a test
call it made up a fee.

The parser handles "tomorrow", "kal", "कल", "मंगलवार", "11:30", "eleven thirty in the
morning", "4 baje", "shaam ko saadhe chaar baje" (4:30 PM), "सुबह दस बजे" and "the second
one" for an offered slot. A bare number only counts as a time when the agent has just asked
for one, so "I need to do a checkup" is not read as 2 o'clock.

## Latency

### Measured with real providers

`scripts/real_call.py` phones the web server with spoken audio. Deepgram, Groq and ElevenLabs
are all real. The time is taken on the caller's side, from the last voiced audio sent to the
first agent audio received. Four calls in English and Hindi, 9 answers, from a laptop on home
wifi on 22 December 2026:

| | p50 ms | p95 ms |
|---|---|---|
| **caller's last sound to first agent sound** | **955** | **1496** |

That is a small sample, so read the p95 as the slowest answer seen. The stages below come
from other runs on the same day, since the Groq allowance did not stretch to one long run:

| Stage | p50 ms | p95 ms | Source |
|---|---|---|---|
| turn ended after the last word | 425 | 781 | spoken calls with real Deepgram, 7 turns |
| LLM first token | 235 | 519 | the 10 scripted calls, 20 turns, speculation hits included |
| TTS first audio | 207 | 452 | the 10 scripted calls, 36 chunks |

All 10 scripted calls passed with the real LLM and TTS. In 6 of their 26 turns Groq's
free-tier limit was hit and the agent used its prepared line.

The agent's own figures, also shown in the browser, read about 200 ms lower than the caller's.
Deepgram places the end of a word slightly after the voice stops.

### A person on the microphone

One call through Chrome with headphones, real Deepgram, Groq (`gpt-oss-120b`) and ElevenLabs:
p50 1013 ms and p95 1773 ms over 13 answers. These are the agent's own figures.

### Background noise

The first call with a person on the microphone was much worse: the agent paused 18 times for
sounds that were not words and took about 3 s to answer. Two things caused it. The WebRTC
voice detector I used at first takes taps and rustles for speech. Deepgram's silence detection
also stops working in a noisy room, which leaves its slower fallback to end the turn. The
agent now uses Silero, a small neural network trained on speech, and ends the turn itself by
telling Deepgram to finalise when Silero hears the caller stop.

I replayed the same three spoken calls through both versions with a fan, thumps and key
clicks mixed in (`scripts/real_call.py --noise`, real Deepgram, mocked LLM):

| | False pauses | Caller's last sound to first agent sound, p50 |
|---|---|---|
| before | 49 | 1516 ms |
| after | 0 | 1402 ms |

With real Groq (`gpt-oss-120b`, slower than the default) and ElevenLabs the noisy calls took
p50 1269 ms over 7 answers, again with no false pauses.

### Pauses in the middle of a sentence

`scripts/pause_check.py` speaks 18 English and Hindi sentences through real Deepgram, whole
and with a 0.8 s pause at each natural break (synthesised voice, mocked LLM and TTS):

| Version | Split in two, English | Split in two, Hindi | Turn end after an unbroken sentence, p50 / p95 |
|---|---|---|---|
| word rules | 10 of 16 | 7 of 14 | 536 / 824 ms |
| + Smart Turn | 10 of 16 | 5 of 14 | 513 / 910 ms |
| + taking turns back | 1 of 16 | 0 of 14 | 513 / 781 ms |

The undo does nearly all the work. The model alone helped a little in each of three runs (6,
5 and 2 fewer splits out of 30) and part of that is Deepgram varying between runs. The undo
cannot help once the caller has heard the answer start, so a pause of over a second still
splits the sentence unless the words or the voice sounded unfinished.

`scripts/turn_model_check.py` tests the model without the rest of the pipeline. With a voice
I had not used to pick the threshold, the model lowered the share of 0.8 s pauses the agent
would cut into from 64% to 43% in Hindi but only from 81% to 77% in English. These sentences
are cut from fluent speech. People slow down before they stop to think, so real callers may
give the model more to work with. I have not measured that.

### Simulated, to compare designs

The rest of this section uses mocked providers, because comparing six configurations takes
1200 calls. Medians assumed for the mocked providers: STT finalisation 120 ms, LLM first token 350 ms,
TTS first audio 200 ms, all with long right tails. On top of that, 4% of LLM calls stall for
an extra 1.5 s, the way hosted APIs occasionally do under load. I assumed
these figures before I had keys. The LLM and TTS turned out close to them. Deepgram did not:
with 250 ms endpointing the turn ends about 600 ms after the last sound, where the
simulation assumes about 370 ms.

#### Per stage, `protected` configuration (200 calls)

| Stage | p50 ms | p95 ms | Measures |
|---|---|---|---|
| endpoint | 393 | 584 | caller stops speaking to turn committed (STT silence + finalise + our extra wait) |
| llm_ttft | 306 | 794 | turn committed to first LLM token |
| first_chunk | 354 | 848 | turn committed to first text handed to TTS |
| tts_ttfb | 207 | 383 | text handed to TTS to first audio |
| **e2e** | **980** | **1521** | **caller stops speaking to the answer's first audio** |
| first sound | 980 | 1205 | caller stops speaking to any agent sound, filler included |
| quiet | 53 | 101 | caller starts an interruption to agent silent |
| bargein | 395 | 516 | caller's first real word to the reply cancelled |

#### What each change buys (`python -m voice_agent bench`)

Each row adds one change to the row above it. The simulation runs on a real event loop, so
p50 moves by tens of ms and p95 by 100 ms or more between runs. The raw output is in
`results/bench.md`.

| Configuration | Change | e2e p50 | e2e p95 | first sound p95 | silent after interruption p50 |
|---|---|---|---|---|---|
| naive | 700 ms silence, wait for the full LLM reply before TTS | 1972 | 2611 | 2611 | 425 |
| baseline | 500 ms silence, TTS starts on the first clause | 1292 | 1982 | 1982 | 412 |
| adaptive | 250 ms silence, then wait longer only if the sentence sounds unfinished | 1065 | 1751 | 1751 | 405 |
| speculative | start the LLM during the silence, keep it if the transcript does not change | 1014 | 1707 | 1707 | 403 |
| tuned | first TTS chunk after 4 words instead of 6 | 983 | 1672 | 1672 | 392 |
| protected | pause on any sound, filler after 1.2 s, backup LLM after 600 ms | 981 | 1451 | 1205 | 63 |

`protected` leaves the median alone and works on the tail and on interruptions:

- **Pause on sound.** Voice activity fires about 60 to 130 ms after the caller starts. Waiting for a
  recognised word takes about 400 ms. Pausing on the sound makes the agent go quiet six times
  sooner. If no words follow, it resumes from where it stopped. 20 test calls include a cough
  during the read-back and all 20 resume.
- **Filler.** If the answer has not started 1.2 s after the caller stopped, the agent says
  "Okay," / "जी," / "సరే," from audio made once at start-up. That caps first sound at about
  1.2 s even when the LLM stalls (first sound p95 was 1205 to 1240 ms in all five repeat
  runs). It fired in about one turn in five here, because the test calls are built around
  hard cases and the mocks stall often.
- **Hedged LLM request.** If the LLM sends nothing in 600 ms, a second provider gets the
  same request and the first token from either wins. The other request is cancelled. It
  also fails over at once when the first provider errors. In 200 calls it fired 101 times
  over 523 turns (speculative requests included) and the backup won 22 times. Over five
  repeat runs, `protected` lowered e2e p95 by 70 to 150 ms against `tuned`. Part of the
  hedge's gain is spent on the filler, since the answer waits for "Okay," to finish. With
  real keys, set `VA_LLM_BACKUP` and `VA_HEDGE_MS`.

All 20 premature turn ends in the last four rows come from one deliberate stress call, where
the caller pauses for 0.4 s after "on Thursday". Fast endpointing takes the turn there and
slower endpointing waits. The agent still recovers. The caller keeps talking within 400 ms,
before the reply has produced any audio, so the reply is cancelled and the caller hears
nothing. The cost is one wasted LLM call. Speculation costs requests in the same way: about
3.7 LLM requests per turn, most of them cancelled early.

`LATENCY_NOTE.md` is the one-page note on what to cut first to reach about one second.

## Test calls

| Call | What it checks |
|---|---|
| en_happy_path | dentist tomorrow 11:30, no surprises |
| en_barge_in | caller cuts the agent off with the answer |
| en_backchannels | "mm-hmm" and "okay" during the read-back do not stop the agent |
| en_cough_while_agent_talks | a cough (sound, no words) during the read-back: the agent must carry on |
| en_thinking_pause | a 0.9 s pause on "umm" mid-sentence does not end the turn |
| hi_romanised | Hinglish, a "haan" backchannel, "saadhe chaar baje" |
| hi_devanagari_barge_in | Devanagari Hindi, interrupts to change the day |
| en_slot_taken | requested slot is taken, two alternatives offered, caller picks one |
| mixed_telugu_backchannel | English caller who says "sare" (Telugu "okay") while the agent talks |
| stress_mid_sentence_pause | the endpointing tradeoff above |

Each call checks the final booking, the number of barge-ins, the backchannels ignored and
premature turn ends. `pytest` runs all of them under all six configurations with four seeds.
The provider tests run the real Groq, Anthropic, ElevenLabs and Deepgram clients against fake
local servers that speak each vendor's format, so request shapes and stream parsing are
checked without keys.

## Layout

```
voice_agent/
  agent.py          the loop: events, turn decisions, pause / resume, barge-in, filler,
                    Reply (LLM -> chunker -> TTS -> speaker)
  turn_taking.py    backchannels, fillers, end-of-sentence rules, configurations
  dialogue.py       slots, calendar, parsing (en / hi / te words), what to say next, LLM prompt
  sim.py            simulated streaming STT and scripted callers
  scenarios.py      the test calls
  chunker.py        splits streaming LLM text for TTS
  metrics.py        p50 / p95
  audio_io.py       pausable playback: speaker, microphone, silent sink
  vad.py            voice activity detection (Silero, or energy as a fallback)
  smart_turn.py     end-of-turn model: audio features, scoring in a thread
  web.py, web/      browser demo server and page
  providers/        mock, openai_compat, anthropic_llm, deepgram (STT + TTS), elevenlabs, hedge
  cli.py            sim, bench, chat, live, check, web
models/             Smart Turn v3.2 and its licence (BSD 2-Clause, Daily)
scripts/            real_call.py: spoken calls against real providers, timed by the caller
                    turn_model_check.py, pause_check.py: pauses in the middle of a sentence
tests/              136 tests
results/            bench.md and a sample transcript
```

## Limits and next steps

- The timed calls used synthesised callers and synthetic noise. I have not measured phone
  audio. Only one timed call so far used a real voice. Other people talking near the microphone still count as speech.
- Chrome's recogniser gives no word times, so the browser demo takes the end of speech from
  voice activity on the microphone. Barge-in times in that mode still start when the text
  arrives, so they look shorter than they are.
- On speakers, an echo that Chrome transcribes after the agent has finished talking can still
  be taken as a caller turn. Headphones avoid it.
- If the TTS fails, the agent has no other voice to use, so that one reply is silent.
- Backchannel detection is a word list. A real system would also use prosody and the length
  of the sound, since a short "no" and a short "mm" look the same to voice activity detection.
- On speakers, fast pausing is off because the microphone hears the agent. Browser echo
  cancellation helps but is not reliable enough to pause on. A model that separates the
  caller's voice from the agent's would allow it.
- The filler is one fixed word per language. A real system would vary it so the caller does
  not hear "Okay," three times in one call.
- Slot parsing is rule based. An LLM extractor running in parallel would handle free phrasing
  better, at extra cost and latency.
- Telugu: backchannels and script are recognised and a real LLM replies in Telugu. The mock
  replies in English.
- No phone line. A Twilio or Exotel media stream would replace the microphone and speaker
  classes.
