# Clinic booking voice agent: fast, natural turn-taking

A small voice-agent loop (streaming STT, LLM, streaming TTS) for booking a clinic
appointment in English and Hindi (romanised or Devanagari). All three providers are
mocked with randomised, long-tailed latencies so the turn-taking logic can be run
and timed for free. Standard library only.

## Run

```bash
python3 agent.py                  # one call printed with timestamps, then 30 calls for p50/p95
python3 agent.py --script 2       # show the Devanagari call instead (0 = English, 1 = Hinglish)
python3 agent.py --calls 100      # more samples for a steadier p95
```

Needs Python 3.9+. No installs, no API keys. A full run takes about 30 s because the
mocks sleep in real time and the calls run concurrently.

## What it does

| Requirement | How |
|---|---|
| Streaming STT | Caller words arrive one by one as partials. A turn ends after 500 ms of silence (endpointing). |
| LLM | Slot-filling policy (day, time, confirm) that streams its reply token by token, in the caller's language. |
| Streaming TTS | Starts speaking on the **first clause** of the LLM output, not the full reply. |
| Interruptions | While the agent talks, any non-backchannel word from the caller cancels playback and the in-flight LLM call (barge-in). |
| "hmm" | Backchannels (`hmm`, `ok`, `haan`, `accha`, `जी`, ...) during agent speech are ignored, so the agent keeps talking. If the caller *trails off* on a filler (`shaam ko hmm`), the endpointer waits 1.2 s instead of 500 ms so it does not jump in. |
| Latency | Per stage p50 and p95, printed at the end. |

## Stages measured

- `stt_final`: caller stops speaking to final transcript (endpoint silence + recogniser finalisation)
- `llm_ttft`: final transcript to first LLM token
- `tts_ttfb`: first clause ready to first audio byte
- `e2e_first_audio`: caller stops speaking to agent's first audio (what the caller feels)
- `bargein_stop`: caller's first real word to agent playback stopped

## Sample result (30 simulated calls, seed 16)

```
stage                 n    p50 ms    p95 ms
stt_final           114       632      1323
llm_ttft            113       326       739
tts_ttfb            105       178       388
e2e_first_audio     105      1433      1863
bargein_stop         48       151       269
```

Full output in `sample_run.txt`. These numbers come from the mocks' assumed latencies
(medians: STT finalise 120 ms, LLM first token 350 ms, TTS first audio 200 ms), so they
show the *shape* of the budget, not a measurement of any real vendor.
The `stt_final` p95 is high on purpose: it includes the 1.2 s filler wait.

## Swapping in real providers

Each stage is one small class in `agent.py`: `MockStreamingSTT`, `MockLLM.stream()`
(an async generator of tokens) and `MockStreamingTTS.first_audio()`. Replace the
sleep with a real call (for example Deepgram or Sarvam for STT, Groq for the LLM, a
streaming TTS) and the loop, barge-in and metrics keep working.

## Limits

- No real audio. Caller speech is a timed script of words, so VAD is replaced by "a word arrived".
- Backchannel detection is a word list. A real system would also use prosody and the word's duration.
- Intent parsing is regex, not an LLM.

See `LATENCY_NOTE.md` for what I would cut first to get to about one second.
