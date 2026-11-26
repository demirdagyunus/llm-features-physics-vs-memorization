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
| qwen3.5:9b | L1 | 5 | 5 | 0 | 0 | 38 | 0 | 0 | 464 |
| qwen3.5:9b | L2 | 5 | 5 | 0 | 0 | 36 | 0 | 0 | 426 |
| qwen3.5:9b | L3 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 403 |
| qwen3.5:9b | L4 | 5 | 5 | 0 | 0 | 38 | 0 | 0 | 469 |
| gemma4:latest | L1 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 555 |
| gemma4:latest | L2 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 569 |
| gemma4:latest | L3 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 522 |
| gemma4:latest | L4 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 533 |
| gemma3:4b | L1 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 376 |
| gemma3:4b | L2 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 364 |
| gemma3:4b | L3 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 354 |
| gemma3:4b | L4 | 5 | 5 | 0 | 0 | 40 | 0 | 0 | 376 |

Answers: 60. Generation time (sum of request times): 15 min.

Formulas: `features/formulas.json`. Raw answers: `llm_cache/fe_*.json`. Per answer: `results/llm_generation.csv`.
Formula parsing and the invalid-formula rate (prereg §8, ≤ 10 %) are Step 1.7.
