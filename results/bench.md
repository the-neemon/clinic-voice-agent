# Benchmark (20 x 10 scripted calls per preset, seed 16, mocked providers)

All times in ms. Each preset adds one change to the row above it.

| preset | e2e p50 | e2e p95 | first sound p95 | endpoint p50 | llm ttft p50 | silent after interruption p50 | premature turn ends | speculation hits | fillers | hedges | calls passed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| naive | 1972 | 2611 | 2611 | 827 | 361 | 425 | 0 | - | 0 | 0 | 200/200 |
| baseline | 1292 | 1982 | 1982 | 628 | 369 | 412 | 0 | - | 0 | 0 | 200/200 |
| adaptive | 1065 | 1751 | 1751 | 382 | 369 | 405 | 20 | - | 0 | 0 | 200/200 |
| speculative | 1014 | 1707 | 1707 | 390 | 309 | 403 | 20 | 341/404 | 0 | 0 | 200/200 |
| tuned | 983 | 1672 | 1672 | 388 | 311 | 392 | 20 | 355/407 | 0 | 0 | 200/200 |
| protected | 981 | 1451 | 1205 | 399 | 289 | 63 | 20 | 354/405 | 94 | 84 | 200/200 |
