# LLM feature generation (Step 1.6)

Settings (prereg §4, A1–A2): temperature 0.7, generation seeds 101–105,
num_predict 3072, num_ctx 8192, thinking off, Modelfile defaults for the other sampling
parameters. Prompts checked against `prompts/manifest.json`; model digests checked against the
pre-registration.

Status: **ok** = the answer is only the JSON array; **extra_text** = the array was found but the
model wrote other text around it (format violation, formulas still used); **failed** = no usable array.
At most 8 formulas are kept per answer (`over_limit` counts the extra ones).

## Per model and condition

| model | condition | answers | json_ok | extra_text | failed | formulas | over_limit | truncated | mean_tokens |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:9b | L1 | 5 | 5 | 0 | 0 | 38 | 0 | 0 | 386 |
| qwen3.5:9b | L2 | 5 | 5 | 0 | 0 | 37 | 0 | 0 | 368 |
| qwen3.5:9b | L3 | 5 | 4 | 0 | 1 | 31 | 0 | 0 | 381 |
| qwen3.5:9b | L4 | 5 | 5 | 0 | 0 | 38 | 0 | 0 | 396 |
| gemma4:latest | L1 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 504 |
| gemma4:latest | L2 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 504 |
| gemma4:latest | L3 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 471 |
| gemma4:latest | L4 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 506 |
| gemma3:4b | L1 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 359 |
| gemma3:4b | L2 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 336 |
| gemma3:4b | L3 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 369 |
| gemma3:4b | L4 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 359 |

Answers: 60. Generation time (sum of request times): 13 min.

Formulas: `features/formulas.json`. Raw answers: `llm_cache/fe_*.json`. Per answer: `results/llm_generation.csv`.
Formula parsing and the invalid-formula rate (prereg §8, ≤ 10 %) are Step 1.7.
