# Getting to about one second

Today (mocked): caller stops speaking to first agent audio is **p50 1.43 s, p95 1.86 s**.

```
endpoint silence   500 ms   (fixed wait, 1200 ms after a filler)
STT finalise       120 ms
LLM first token    350 ms   (p95 ~740)
first clause        ~100 ms (tokens until a comma or 6 words)
TTS first audio    200 ms   (p95 ~390)
```

The biggest item is not a model. It is the silence the endpointer waits for.

## What I would cut, in order

1. **Endpoint silence, 500 to ~250 ms (saves ~250 ms).** Replace the fixed timer with a
   semantic end-of-turn check: if the partial transcript already looks complete ("11 am
   please"), end the turn early. If it ends on a filler or a preposition ("at", "ko"), wait
   longer. This keeps the "hmm" behaviour and removes most of the dead air.

2. **Start the LLM on the partial transcript (saves ~200 to 300 ms).** Speculatively send
   the stable partial to the LLM while the endpointer is still waiting. If the final text
   matches, the first token is already there. If it does not, throw the draft away. Costs
   some extra tokens.

3. **Smaller, closer LLM (saves ~150 ms at p50, more at p95).** A small model on a fast
   host (Groq, or a local 1 to 3 B model) for slot filling. Keep the reply short and the
   prompt cached. The p95 here is mostly network tail, so one region close to the caller
   matters more than raw model speed.

4. **Speak sooner (saves ~100 ms).** Send the first 3 to 4 words to TTS instead of waiting
   for a clause, and keep a warm TTS connection so there is no setup per turn.

5. **Filler audio as a last resort.** A pre-recorded "ji" or "okay," played at the
   endpoint hides the remaining gap. Cheap, but overuse sounds robotic.

Cuts 1 to 4 together bring p50 from ~1.43 s to roughly **0.75 to 0.9 s**, and p95 under about 1.2 s.

## What I would not cut

- **Barge-in speed** (p50 151 ms). It is already fine, and making it more eager would
  turn every "hmm" into an interruption.
- **The filler wait.** Ending the turn on "shaam ko hmm" is worse for the caller than a
  slower reply.
