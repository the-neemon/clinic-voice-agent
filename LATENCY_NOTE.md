# Getting to about one second

With real Deepgram, Groq and ElevenLabs, the time from the caller's last sound to the agent's
first sound was p50 0.96 s over 9 spoken turns. The slowest took 1.5 s. The comparisons below
need far more calls than that, so they come from simulation.

In the `protected` configuration, the time from the caller going quiet to the agent's first
audio is p50 0.98 s and p95 1.45 s over 200 simulated calls. Almost no caller waits more
than 1.2 s for some sound from the agent (first-sound p95 1.21 s). The `baseline`
configuration, with the usual defaults, is p50 1.29 s and p95 1.98 s. The providers are
mocked with assumed latencies. On top of that, 4% of LLM calls stall for an extra 1.5 s.

Where the time goes in the baseline (p50, one turn):

```
endpoint silence + STT finalise    ~630 ms   the agent is waiting to be sure the caller is done
LLM first token                    ~370 ms
first clause ready                 ~ 60 ms
TTS first audio                    ~200 ms
```

The biggest item is the silence the agent waits through before deciding the caller has
finished. No model is involved in it.

## What I would cut, in order

### 1. Endpoint silence: 500 ms down to 250 ms, with a longer wait only when the sentence sounds unfinished

Simulated saving: about 230 ms at p50 (1292 to 1065 ms). After 250 ms of silence, the agent
looks at how the sentence ended. If it answers what was asked ("tomorrow at 4 pm"), it
replies now. If it ends on a filler or a connecting word ("umm", "at", "ko", "aur"), it waits
about a second. Otherwise it waits another 250 ms.

This has a cost. In the stress call, a 0.4 s pause after "on Thursday" gets taken as the end
of the turn. The agent recovers because the caller keeps talking before any audio plays, so
the only loss is one cancelled LLM call. The agent takes the
first half back and answers the whole sentence. In 30 spoken sentences with a 0.8 s pause,
this lowered the number split into two turns from 17 to 1 without a slower turn end. I also
tried a trained end-of-turn model (Smart Turn v3.2). It lowered that number only from 17 to
15 by itself, so I use it only to wait longer when the voice sounds unfinished.

### 2. Start the LLM during the silence

Saves about 50 to 80 ms here and more with a slower LLM. After 150 ms with no new words, the
agent sends the transcript so far to the LLM. If the final transcript matches (over 80% of
turns), the reply already has a head start. If not, the draft is thrown away. The price is
about 3.7 LLM requests per turn, most of them cancelled early, so the rate limit needs room.

### 3. Start speaking on the first clause

This is already in the baseline. Together with the shorter silence, it is worth about 650 ms
against the naive setup that waits for the whole reply. Text goes to TTS at the first comma
or after 4 to 6 words. Connections stay warm, so no turn pays for a TLS handshake.

### 4. Protect the tail instead of the median

The p95 comes from slow LLM calls, not from the pipeline. Two changes cover it. A backup LLM
gets the same request if the first sends nothing in 600 ms. The first token from either
wins. Over five runs that lowered e2e p95 by 70 to 150 ms. If the answer still has not
started at 1.2 s, the agent says "Okay," or "जी," from audio made at start-up. The caller
then hears something within about 1.2 s on 95% of turns, even when the LLM stalls.

### 5. A faster LLM close to the caller

Worth roughly 200 ms against the simulated 350 ms. Slot filling does not need a
large model. Of three free Groq models, Qwen 27B with thinking off gave its first word in
about 120 ms and the two that always think took over 400 ms. The region
matters as much as the model because p95 is mostly network tail. The booking decisions live
in code, so the prompt stays around 200 tokens and the reply is one sentence.

### 6. Cache the predictable lines

The greeting, "which day would you like" and the read-back can be synthesised ahead of time
for each language, which takes TTS out of those turns completely.

The real calls had 1 to 5 in place and still took 0.96 s, because Deepgram ended turns about
600 ms after the caller's last sound, some 240 ms later than the simulation assumes. The end
of the turn is therefore still the first place to look for more time.

## What I would not cut

The longer wait after "umm" stays. Answering "shaam ko umm..." while the caller is still
thinking is worse for them than a slower reply.

Backchannel handling stays too. Indian callers say "haan" and "accha" often. Stopping for
good on each one would make the agent sound jumpy. With headphones the agent pauses about
100 ms after the caller starts to speak and resumes if the sound was "haan" or a cough. A real interruption
feels immediate even though the decision to stop waits for the first word.
