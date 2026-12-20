# Getting to about one second

In the `protected` configuration, the time from the caller going quiet to the agent's first
audio is p50 0.98 s and p95 1.45 s over 200 simulated calls. Almost no caller waits more
than 1.2 s for some sound from the agent (first-sound p95 1.21 s). The `baseline`
configuration, with the usual defaults, is p50 1.29 s and p95 1.98 s. The providers are
mocked with typical published latencies. On top of that, 4% of LLM calls stall for an extra 1.5 s. These
numbers show where the time goes in the pipeline. They say nothing about how fast a given
vendor is.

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

Measured saving: about 230 ms at p50 (1292 to 1065 ms). After 250 ms of silence, the agent
looks at how the sentence ended. If it answers what was asked ("tomorrow at 4 pm"), it
replies now. If it ends on a filler or a connecting word ("umm", "at", "ko", "aur"), it waits
about a second. Otherwise it waits another 250 ms.

This has a cost. In the stress call, a 0.4 s pause after "on Thursday" gets taken as the end
of the turn. The agent recovers because the caller keeps talking before any audio plays, so
the only loss is one cancelled LLM call. A trained end-of-turn model that listens to the
pitch at the end of the phrase would beat word rules here.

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

This is the remaining big lever, worth roughly 200 to 300 ms. Slot filling does not need a
large model: Groq's Llama 3.1 8B or a 1 to 3 B model hosted in India would do. The region
matters as much as the model because p95 is mostly network tail. The booking decisions live
in code, so the prompt stays around 200 tokens and the reply is one sentence.

### 6. Cache the predictable lines

The greeting, "which day would you like" and the read-back can be synthesised ahead of time
for each language, which takes TTS out of those turns completely.

With 1 to 4 in place the measured p50 is just under one second. Adding 5 should bring p50 to
about 0.7 to 0.8 s and p95 under about 1.1 s.

## What I would not cut

The longer wait after "umm" stays. Answering "shaam ko umm..." while the caller is still
thinking is worse for them than a slower reply.

Backchannel handling stays too. Indian callers say "haan" and "accha" often. Stopping for
good on each one would make the agent sound jumpy. With headphones the agent pauses about
60 ms after any sound and resumes if the sound was "haan" or a cough. A real interruption
feels immediate even though the decision to stop waits for the first word.
