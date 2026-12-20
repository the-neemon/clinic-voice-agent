# Benchmark (10 x 9 scripted calls per preset, seed 16, mocked providers)

All times in ms. Each preset adds one change to the row above it.

| preset | e2e p50 | e2e p95 | endpoint p50 | llm ttft p50 | barge-in p50 | premature turn ends | speculation hits | calls passed |
|---|---|---|---|---|---|---|---|---|
| naive | 1959 | 2399 | 825 | 380 | 434 | 0 | - | 90/90 |
| baseline | 1308 | 1696 | 627 | 387 | 374 | 0 | - | 90/90 |
| adaptive | 1060 | 1443 | 380 | 379 | 373 | 10 | - | 90/90 |
| speculative | 968 | 1387 | 384 | 288 | 394 | 10 | 162/185 | 90/90 |
| tuned | 963 | 1357 | 377 | 286 | 410 | 10 | 169/187 | 90/90 |
