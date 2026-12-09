# Mechanism recovery: B3 null with 1,000 recipes (prereg A7 sensitivity)

Produced by `mechanism_b3null.py`. Sensitivity analysis; the 20-recipe rule stays confirmatory.
Seeds 0–19 reproduce the B3 rows of `results/mechanism.csv` (max |ΔR| = 1.1e-16); the 20-recipe H2 p-values reproduce `results/mechanism_h2.csv` for the three local models.
Run with numpy 2.4.4, pandas 3.0.2, scipy 1.16.1, scikit-learn 1.9.0 (the pinned versions of requirements.txt).

| quantity | p95, 20 recipes | p95, 1,000 recipes | recipes with R = 1 (1,000) | mean R of B3 (1,000) |
|---|---|---|---|---|
| P | 0.979 | 1.000 | 12.0% | 0.947 |
| |log(P/P0)| | 0.608 | 0.630 | 0.0% | 0.576 |
| S_norm | 0.997 | 0.997 | 0.0% | 0.895 |
| ΔT | 1.000 | 1.000 | 14.2% | 0.546 |

Recipes containing `process − air` or `air − process`: 142 of 1,000.

## Samples marked found (160 answers: 8 LLMs × L1–L4 × 5)

| quantity | strict, 20-recipe null | strict, 1,000-recipe null | tie-inclusive, 1,000-recipe null |
|---|---|---|---|
| P | 68 | 0 | 60 |
| |log(P/P0)| | 0 | 0 | 0 |
| S_norm | 23 | 23 | 23 |
| ΔT | 0 | 0 | 0 |

## Per model and condition (found counts out of 5: strict 20 / strict 1,000 / ≥ 1,000; mean margin R − p95₁₀₀₀)

| model | cond | P | |log(P/P0)| | S_norm | ΔT |
|---|---|---|---|---|---|
| qwen3.5:9b | L1 | 4/0/2 (-0.079) | 0/0/0 (-0.067) | 0/0/0 (-0.097) | 0/0/0 (-0.252) |
| qwen3.5:9b | L2 | 1/0/0 (-0.044) | 0/0/0 (-0.031) | 0/0/0 (-0.160) | 0/0/0 (-0.310) |
| qwen3.5:9b | L3 | 0/0/0 (-0.128) | 0/0/0 (-0.098) | 0/0/0 (-0.092) | 0/0/0 (-0.191) |
| qwen3.5:9b | L4 | 0/0/0 (-0.058) | 0/0/0 (-0.060) | 0/0/0 (-0.178) | 0/0/0 (-0.079) |
| gemma4:latest | L1 | 3/0/2 (-0.021) | 0/0/0 (-0.022) | 1/1/1 (-0.090) | 0/0/0 (-0.089) |
| gemma4:latest | L2 | 1/0/1 (-0.079) | 0/0/0 (-0.072) | 0/0/0 (-0.091) | 0/0/0 (-0.099) |
| gemma4:latest | L3 | 1/0/1 (-0.130) | 0/0/0 (-0.141) | 2/2/2 (-0.110) | 0/0/0 (-0.438) |
| gemma4:latest | L4 | 2/0/2 (-0.029) | 0/0/0 (-0.031) | 0/0/0 (-0.163) | 0/0/0 (-0.000) |
| gemma3:4b | L1 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 1/1/1 (-0.046) | 0/0/0 (-0.000) |
| gemma3:4b | L2 | 2/0/2 (-0.025) | 0/0/0 (-0.026) | 0/0/0 (-0.064) | 0/0/0 (-0.000) |
| gemma3:4b | L3 | 0/0/0 (-0.139) | 0/0/0 (-0.147) | 0/0/0 (-0.060) | 0/0/0 (-0.330) |
| gemma3:4b | L4 | 3/0/3 (-0.047) | 0/0/0 (-0.050) | 0/0/0 (-0.213) | 0/0/0 (-0.000) |
| anthropic/claude-sonnet-4.5 | L1 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 3/3/3 (-0.004) | 0/0/0 (-0.000) |
| anthropic/claude-sonnet-4.5 | L2 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 3/3/3 (-0.058) | 0/0/0 (-0.000) |
| anthropic/claude-sonnet-4.5 | L3 | 2/0/1 (-0.025) | 0/0/0 (-0.025) | 3/3/3 (-0.064) | 0/0/0 (-0.000) |
| anthropic/claude-sonnet-4.5 | L4 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 0/0/0 (-0.006) | 0/0/0 (-0.000) |
| deepseek/deepseek-chat-v3-0324 | L1 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 1/1/1 (-0.064) | 0/0/0 (-0.000) |
| deepseek/deepseek-chat-v3-0324 | L2 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 0/0/0 (-0.217) | 0/0/0 (-0.000) |
| deepseek/deepseek-chat-v3-0324 | L3 | 0/0/0 (-0.096) | 0/0/0 (-0.036) | 1/1/1 (-0.056) | 0/0/0 (-0.226) |
| deepseek/deepseek-chat-v3-0324 | L4 | 3/0/2 (-0.015) | 0/0/0 (-0.015) | 0/0/0 (-0.079) | 0/0/0 (-0.000) |
| meta-llama/llama-3.3-70b-instruct | L1 | 0/0/0 (-0.050) | 0/0/0 (-0.052) | 0/0/0 (-0.075) | 0/0/0 (-0.000) |
| meta-llama/llama-3.3-70b-instruct | L2 | 0/0/0 (-0.039) | 0/0/0 (-0.040) | 0/0/0 (-0.085) | 0/0/0 (-0.000) |
| meta-llama/llama-3.3-70b-instruct | L3 | 1/0/1 (-0.120) | 0/0/0 (-0.122) | 1/1/1 (-0.065) | 0/0/0 (-0.219) |
| meta-llama/llama-3.3-70b-instruct | L4 | 0/0/0 (-0.050) | 0/0/0 (-0.053) | 0/0/0 (-0.178) | 0/0/0 (-0.001) |
| openai/gpt-4.1 | L1 | 4/0/3 (-0.012) | 0/0/0 (-0.012) | 2/2/2 (-0.014) | 0/0/0 (-0.000) |
| openai/gpt-4.1 | L2 | 2/0/1 (-0.026) | 0/0/0 (-0.027) | 1/1/1 (-0.054) | 0/0/0 (-0.000) |
| openai/gpt-4.1 | L3 | 1/0/1 (-0.066) | 0/0/0 (-0.070) | 2/2/2 (-0.048) | 0/0/0 (-0.599) |
| openai/gpt-4.1 | L4 | 5/0/5 (-0.000) | 0/0/0 (-0.000) | 0/0/0 (-0.078) | 0/0/0 (-0.000) |
| qwen/qwen-2.5-coder-32b-instruct | L1 | 2/0/2 (-0.019) | 0/0/0 (-0.020) | 1/1/1 (-0.098) | 0/0/0 (-0.001) |
| qwen/qwen-2.5-coder-32b-instruct | L2 | 1/0/1 (-0.029) | 0/0/0 (-0.031) | 0/0/0 (-0.138) | 0/0/0 (-0.000) |
| qwen/qwen-2.5-coder-32b-instruct | L3 | 0/0/0 (-0.025) | 0/0/0 (-0.015) | 1/1/1 (-0.056) | 0/0/0 (-0.429) |
| qwen/qwen-2.5-coder-32b-instruct | L4 | 0/0/0 (-0.039) | 0/0/0 (-0.041) | 0/0/0 (-0.316) | 0/0/0 (-0.000) |

## H2 test, L1 vs B3 (one-sided Mann–Whitney, Holm over 4 quantities)

| model | quantity | L1 mean R | Holm p, 20-recipe null | Holm p, 1,000-recipe null |
|---|---|---|---|---|
| qwen3.5:9b | P | 0.921 | 0.124 | 0.225 |
| qwen3.5:9b | |log(P/P0)| | 0.563 | 0.124 | 0.225 |
| qwen3.5:9b | S_norm | 0.899 | 0.621 | 0.609 |
| qwen3.5:9b | ΔT | 0.748 | 0.122 | 0.225 |
| gemma4:latest | P | 0.979 | 0.392 | 0.641 |
| gemma4:latest | |log(P/P0)| | 0.608 | 0.392 | 0.641 |
| gemma4:latest | S_norm | 0.906 | 0.392 | 0.641 |
| gemma4:latest | ΔT | 0.911 | 0.0636 | 0.106 |
| gemma3:4b | P | 1.000 | 0.00471 | 0.00652 |
| gemma3:4b | |log(P/P0)| | 0.630 | 0.00471 | 0.00652 |
| gemma3:4b | S_norm | 0.950 | 0.0809 | 0.025 |
| gemma3:4b | ΔT | 1.000 | 0.00689 | 0.00652 |
| anthropic/claude-sonnet-4.5 | P | 1.000 | 0.00471 | 0.00489 |
| anthropic/claude-sonnet-4.5 | |log(P/P0)| | 0.630 | 0.00471 | 0.00489 |
| anthropic/claude-sonnet-4.5 | S_norm | 0.993 | 0.00471 | 0.000979 |
| anthropic/claude-sonnet-4.5 | ΔT | 1.000 | 0.00471 | 0.00489 |
| deepseek/deepseek-chat-v3-0324 | P | 1.000 | 0.00471 | 0.00652 |
| deepseek/deepseek-chat-v3-0324 | |log(P/P0)| | 0.630 | 0.00471 | 0.00652 |
| deepseek/deepseek-chat-v3-0324 | S_norm | 0.933 | 0.179 | 0.221 |
| deepseek/deepseek-chat-v3-0324 | ΔT | 1.000 | 0.00689 | 0.00652 |
| meta-llama/llama-3.3-70b-instruct | P | 0.950 | 1 | 1 |
| meta-llama/llama-3.3-70b-instruct | |log(P/P0)| | 0.577 | 1 | 1 |
| meta-llama/llama-3.3-70b-instruct | S_norm | 0.921 | 0.649 | 0.324 |
| meta-llama/llama-3.3-70b-instruct | ΔT | 1.000 | 0.0138 | 0.0111 |
| openai/gpt-4.1 | P | 0.988 | 0.0377 | 0.0632 |
| openai/gpt-4.1 | |log(P/P0)| | 0.618 | 0.0377 | 0.0632 |
| openai/gpt-4.1 | S_norm | 0.983 | 0.0158 | 0.00197 |
| openai/gpt-4.1 | ΔT | 1.000 | 0.0138 | 0.00832 |
| qwen/qwen-2.5-coder-32b-instruct | P | 0.981 | 0.0567 | 0.0948 |
| qwen/qwen-2.5-coder-32b-instruct | |log(P/P0)| | 0.610 | 0.0567 | 0.0948 |
| qwen/qwen-2.5-coder-32b-instruct | S_norm | 0.899 | 0.541 | 0.447 |
| qwen/qwen-2.5-coder-32b-instruct | ΔT | 0.999 | 0.0171 | 0.0187 |
