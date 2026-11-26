# Phase 4 · L3b for the five API models (prereg A19, exploratory)

Produced by `e4_l3b.py`. Design: `docs/phase4-l3b-api-design.md`.

## Generation (names_quantity = physical words or dataset names in the answer text)

| model | gen_seed | status | n_formulas | finish_reason | provider | cost | names_quantity |
|---|---|---|---|---|---|---|---|
| qwen/qwen-2.5-coder-32b-instruct | 101 | ok | 8 | stop | Cloudflare | 8.62e-04 |  |
| qwen/qwen-2.5-coder-32b-instruct | 102 | ok | 8 | stop | Cloudflare | 9.33e-04 | power |
| qwen/qwen-2.5-coder-32b-instruct | 103 | ok | 8 | stop | Cloudflare | 8.86e-04 |  |
| qwen/qwen-2.5-coder-32b-instruct | 104 | bad_items | 0 | stop | Cloudflare | 9.10e-04 |  |
| qwen/qwen-2.5-coder-32b-instruct | 105 | ok | 8 | stop | Cloudflare | 8.98e-04 |  |
| meta-llama/llama-3.3-70b-instruct | 101 | ok | 8 | stop | Groq | 7.08e-04 |  |
| meta-llama/llama-3.3-70b-instruct | 102 | bad_items | 0 | stop | Parasail | 3.58e-04 |  |
| meta-llama/llama-3.3-70b-instruct | 103 | bad_items | 0 | stop | Cloudflare | 0.001 |  |
| meta-llama/llama-3.3-70b-instruct | 104 | ok | 8 | stop | Groq | 7.22e-04 |  |
| meta-llama/llama-3.3-70b-instruct | 105 | bad_items | 0 | stop | Cloudflare | 0.001 |  |
| deepseek/deepseek-chat-v3-0324 | 101 | ok | 8 | stop | Featherless | 0.001 |  |
| deepseek/deepseek-chat-v3-0324 | 102 | ok | 8 | stop | Featherless | 0.001 |  |
| deepseek/deepseek-chat-v3-0324 | 103 | ok | 8 | stop | Featherless | 0.001 |  |
| deepseek/deepseek-chat-v3-0324 | 104 | ok | 8 | stop | Featherless | 0.002 |  |
| deepseek/deepseek-chat-v3-0324 | 105 | ok | 8 | stop | Featherless | 0.001 |  |
| openai/gpt-4.1 | 101 | ok | 8 | stop | OpenAI | 0.004 |  |
| openai/gpt-4.1 | 102 | ok | 8 | stop | OpenAI | 0.005 |  |
| openai/gpt-4.1 | 103 | ok | 8 | stop | OpenAI | 0.005 |  |
| openai/gpt-4.1 | 104 | ok | 8 | stop | OpenAI | 0.004 |  |
| openai/gpt-4.1 | 105 | ok | 8 | stop | OpenAI | 0.004 |  |
| anthropic/claude-sonnet-4.5 | 101 | bad_items | 0 | stop | Claude Platform on AWS | 0.010 |  |
| anthropic/claude-sonnet-4.5 | 102 | extra_text | 8 | stop | Claude Platform on AWS | 0.010 |  |
| anthropic/claude-sonnet-4.5 | 103 | extra_text | 8 | stop | Claude Platform on AWS | 0.010 |  |
| anthropic/claude-sonnet-4.5 | 104 | extra_text | 8 | stop | Claude Platform on AWS | 0.010 |  |
| anthropic/claude-sonnet-4.5 | 105 | extra_text | 8 | stop | Claude Platform on AWS | 0.010 |  |

## Mean PR-AUC

| model | llm_model | condition | 64 | 128 | 256 | 512 | 7000 |
|---|---|---|---|---|---|---|---|
| GBDT | anthropic/claude-sonnet-4.5 | L1 | 0.250 | 0.333 | 0.466 | 0.627 | 0.864 |
| GBDT | anthropic/claude-sonnet-4.5 | L3 | 0.246 | 0.315 | 0.436 | 0.595 | 0.843 |
| GBDT | anthropic/claude-sonnet-4.5 | L3b | 0.247 | 0.314 | 0.432 | 0.589 | 0.835 |
| GBDT | deepseek/deepseek-chat-v3-0324 | L1 | 0.259 | 0.312 | 0.444 | 0.598 | 0.850 |
| GBDT | deepseek/deepseek-chat-v3-0324 | L3 | 0.227 | 0.287 | 0.382 | 0.526 | 0.820 |
| GBDT | deepseek/deepseek-chat-v3-0324 | L3b | 0.224 | 0.282 | 0.373 | 0.520 | 0.816 |
| GBDT | meta-llama/llama-3.3-70b-instruct | L1 | 0.249 | 0.312 | 0.405 | 0.551 | 0.836 |
| GBDT | meta-llama/llama-3.3-70b-instruct | L3 | 0.221 | 0.272 | 0.364 | 0.510 | 0.818 |
| GBDT | meta-llama/llama-3.3-70b-instruct | L3b | 0.215 | 0.267 | 0.349 | 0.478 | 0.805 |
| GBDT | openai/gpt-4.1 | L1 | 0.248 | 0.325 | 0.441 | 0.601 | 0.844 |
| GBDT | openai/gpt-4.1 | L3 | 0.228 | 0.274 | 0.368 | 0.505 | 0.809 |
| GBDT | openai/gpt-4.1 | L3b | 0.221 | 0.282 | 0.364 | 0.499 | 0.805 |
| GBDT | qwen/qwen-2.5-coder-32b-instruct | L1 | 0.247 | 0.314 | 0.417 | 0.575 | 0.836 |
| GBDT | qwen/qwen-2.5-coder-32b-instruct | L3 | 0.225 | 0.275 | 0.361 | 0.482 | 0.799 |
| GBDT | qwen/qwen-2.5-coder-32b-instruct | L3b | 0.214 | 0.263 | 0.339 | 0.450 | 0.785 |
| LR | anthropic/claude-sonnet-4.5 | L1 | 0.290 | 0.316 | 0.409 | 0.460 | 0.534 |
| LR | anthropic/claude-sonnet-4.5 | L3 | 0.290 | 0.327 | 0.425 | 0.477 | 0.548 |
| LR | anthropic/claude-sonnet-4.5 | L3b | 0.279 | 0.306 | 0.403 | 0.457 | 0.531 |
| LR | deepseek/deepseek-chat-v3-0324 | L1 | 0.301 | 0.330 | 0.421 | 0.460 | 0.518 |
| LR | deepseek/deepseek-chat-v3-0324 | L3 | 0.256 | 0.295 | 0.385 | 0.441 | 0.530 |
| LR | deepseek/deepseek-chat-v3-0324 | L3b | 0.252 | 0.293 | 0.385 | 0.437 | 0.522 |
| LR | meta-llama/llama-3.3-70b-instruct | L1 | 0.289 | 0.327 | 0.412 | 0.456 | 0.517 |
| LR | meta-llama/llama-3.3-70b-instruct | L3 | 0.256 | 0.284 | 0.381 | 0.436 | 0.520 |
| LR | meta-llama/llama-3.3-70b-instruct | L3b | 0.270 | 0.298 | 0.390 | 0.439 | 0.528 |
| LR | openai/gpt-4.1 | L1 | 0.296 | 0.325 | 0.414 | 0.460 | 0.526 |
| LR | openai/gpt-4.1 | L3 | 0.286 | 0.315 | 0.420 | 0.475 | 0.537 |
| LR | openai/gpt-4.1 | L3b | 0.262 | 0.291 | 0.394 | 0.450 | 0.538 |
| LR | qwen/qwen-2.5-coder-32b-instruct | L1 | 0.277 | 0.319 | 0.412 | 0.456 | 0.541 |
| LR | qwen/qwen-2.5-coder-32b-instruct | L3 | 0.290 | 0.323 | 0.420 | 0.477 | 0.543 |
| LR | qwen/qwen-2.5-coder-32b-instruct | L3b | 0.271 | 0.299 | 0.398 | 0.457 | 0.548 |

## Paired comparisons (20 seeds; Holm within each family of 8; bootstrap = crossed seeds × samples)

| family | llm_model | model | n | mean | lo | hi | p_holm | boot_lo | boot_hi | p_boot_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | LR | 64 | -0.019 | -0.034 | -0.003 | 0.052 | -0.047 | 0.008 | 0.705 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | LR | 128 | -0.025 | -0.036 | -0.013 | 0.001 | -0.049 | -0.005 | 0.136 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | LR | 256 | -0.023 | -0.033 | -0.013 | 2.54e-04 | -0.055 | 0.007 | 0.705 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | LR | 512 | -0.019 | -0.029 | -0.010 | 7.63e-05 | -0.053 | 0.010 | 0.705 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | GBDT | 64 | -0.011 | -0.022 | -2.11e-04 | 0.097 | -0.031 | 0.006 | 0.705 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | GBDT | 128 | -0.011 | -0.023 | 2.79e-04 | 0.097 | -0.034 | 0.005 | 0.705 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | GBDT | 256 | -0.022 | -0.032 | -0.012 | 0.001 | -0.047 | 0.002 | 0.434 |
| L3b - L3 | qwen/qwen-2.5-coder-32b-instruct | GBDT | 512 | -0.032 | -0.045 | -0.018 | 0.001 | -0.072 | 0.007 | 0.600 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | LR | 64 | -0.025 | -0.037 | -0.014 | 0.002 | -0.039 | -0.011 | 0.016 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | LR | 128 | -0.013 | -0.024 | -0.003 | 0.075 | -0.028 | 0.002 | 0.553 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | LR | 256 | -0.001 | -0.013 | 0.010 | 1.000 | -0.023 | 0.023 | 1.000 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | LR | 512 | 0.012 | 0.002 | 0.022 | 0.103 | -0.017 | 0.042 | 1.000 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | GBDT | 64 | -0.004 | -0.020 | 0.011 | 1.000 | -0.022 | 0.011 | 1.000 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | GBDT | 128 | -0.003 | -0.017 | 0.012 | 1.000 | -0.018 | 0.012 | 1.000 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | GBDT | 256 | -9.53e-04 | -0.011 | 0.009 | 1.000 | -0.014 | 0.014 | 1.000 |
| L3b - floor | qwen/qwen-2.5-coder-32b-instruct | GBDT | 512 | -0.012 | -0.028 | 0.004 | 1.000 | -0.033 | 0.010 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | LR | 64 | 0.014 | 0.004 | 0.025 | 0.038 | -0.017 | 0.046 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | LR | 128 | 0.014 | 0.002 | 0.025 | 0.181 | -0.011 | 0.041 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | LR | 256 | 0.009 | 0.004 | 0.014 | 0.010 | -0.026 | 0.040 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | LR | 512 | 0.003 | -0.005 | 0.010 | 0.660 | -0.033 | 0.038 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | GBDT | 64 | -0.006 | -0.015 | 0.004 | 0.660 | -0.022 | 0.009 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | GBDT | 128 | -0.005 | -0.015 | 0.005 | 0.607 | -0.034 | 0.019 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | GBDT | 256 | -0.016 | -0.028 | -0.003 | 0.181 | -0.048 | 0.017 | 1.000 |
| L3b - L3 | meta-llama/llama-3.3-70b-instruct | GBDT | 512 | -0.031 | -0.042 | -0.021 | 2.14e-04 | -0.088 | 0.030 | 1.000 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | LR | 64 | -0.027 | -0.040 | -0.014 | 0.008 | -0.052 | -0.009 | 0.008 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | LR | 128 | -0.014 | -0.027 | -6.55e-04 | 0.186 | -0.036 | 0.004 | 0.938 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | LR | 256 | -0.009 | -0.019 | 3.68e-04 | 0.615 | -0.036 | 0.013 | 1.000 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | LR | 512 | -0.007 | -0.015 | 0.002 | 0.615 | -0.033 | 0.023 | 1.000 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | GBDT | 64 | -0.003 | -0.018 | 0.012 | 1.000 | -0.020 | 0.014 | 1.000 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | GBDT | 128 | 8.67e-04 | -0.014 | 0.015 | 1.000 | -0.019 | 0.023 | 1.000 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | GBDT | 256 | 0.009 | -0.003 | 0.021 | 0.448 | -0.010 | 0.030 | 1.000 |
| L3b - floor | meta-llama/llama-3.3-70b-instruct | GBDT | 512 | 0.016 | 4.98e-04 | 0.032 | 0.417 | -0.022 | 0.063 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | LR | 64 | -0.004 | -0.017 | 0.008 | 1.000 | -0.035 | 0.025 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | LR | 128 | -0.002 | -0.009 | 0.006 | 1.000 | -0.027 | 0.026 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | LR | 256 | 6.51e-04 | -0.008 | 0.009 | 1.000 | -0.031 | 0.038 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | LR | 512 | -0.003 | -0.010 | 0.003 | 1.000 | -0.033 | 0.026 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | GBDT | 64 | -0.003 | -0.016 | 0.011 | 1.000 | -0.027 | 0.022 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | GBDT | 128 | -0.005 | -0.012 | 0.002 | 1.000 | -0.028 | 0.022 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | GBDT | 256 | -0.009 | -0.023 | 0.005 | 1.000 | -0.056 | 0.044 | 1.000 |
| L3b - L3 | deepseek/deepseek-chat-v3-0324 | GBDT | 512 | -0.006 | -0.016 | 0.003 | 0.985 | -0.074 | 0.064 | 1.000 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | LR | 64 | -0.045 | -0.067 | -0.023 | 0.003 | -0.074 | -0.017 | 0.016 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | LR | 128 | -0.018 | -0.033 | -0.003 | 0.077 | -0.041 | 0.005 | 0.715 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | LR | 256 | -0.013 | -0.022 | -0.005 | 0.086 | -0.041 | 0.012 | 0.966 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | LR | 512 | -0.008 | -0.015 | -0.001 | 0.098 | -0.032 | 0.013 | 1.000 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | GBDT | 64 | 0.006 | -0.010 | 0.022 | 0.475 | -0.014 | 0.030 | 1.000 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | GBDT | 128 | 0.017 | -0.009 | 0.042 | 0.307 | -0.009 | 0.048 | 0.928 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | GBDT | 256 | 0.033 | 0.015 | 0.051 | 0.009 | -0.004 | 0.077 | 0.552 |
| L3b - floor | deepseek/deepseek-chat-v3-0324 | GBDT | 512 | 0.058 | 0.038 | 0.078 | 2.14e-04 | 0.002 | 0.116 | 0.294 |
| L3b - L3 | openai/gpt-4.1 | LR | 64 | -0.024 | -0.042 | -0.007 | 0.014 | -0.051 | 1.62e-04 | 0.288 |
| L3b - L3 | openai/gpt-4.1 | LR | 128 | -0.024 | -0.037 | -0.010 | 0.003 | -0.049 | -2.41e-04 | 0.288 |
| L3b - L3 | openai/gpt-4.1 | LR | 256 | -0.025 | -0.040 | -0.011 | 0.007 | -0.046 | -0.005 | 0.084 |
| L3b - L3 | openai/gpt-4.1 | LR | 512 | -0.025 | -0.034 | -0.015 | 1.07e-04 | -0.043 | -0.006 | 0.064 |
| L3b - L3 | openai/gpt-4.1 | GBDT | 64 | -0.006 | -0.019 | 0.006 | 0.777 | -0.034 | 0.020 | 1.000 |
| L3b - L3 | openai/gpt-4.1 | GBDT | 128 | 0.008 | -0.004 | 0.019 | 0.736 | -0.022 | 0.040 | 1.000 |
| L3b - L3 | openai/gpt-4.1 | GBDT | 256 | -0.004 | -0.022 | 0.014 | 0.777 | -0.056 | 0.052 | 1.000 |
| L3b - L3 | openai/gpt-4.1 | GBDT | 512 | -0.006 | -0.022 | 0.009 | 0.707 | -0.074 | 0.066 | 1.000 |
| L3b - floor | openai/gpt-4.1 | LR | 64 | -0.035 | -0.052 | -0.018 | 0.003 | -0.054 | -0.014 | 0.008 |
| L3b - floor | openai/gpt-4.1 | LR | 128 | -0.020 | -0.037 | -0.003 | 0.060 | -0.046 | 6.67e-05 | 0.357 |
| L3b - floor | openai/gpt-4.1 | LR | 256 | -0.005 | -0.014 | 0.005 | 1.000 | -0.020 | 0.009 | 1.000 |
| L3b - floor | openai/gpt-4.1 | LR | 512 | 0.005 | -0.003 | 0.013 | 0.495 | -0.008 | 0.020 | 1.000 |
| L3b - floor | openai/gpt-4.1 | GBDT | 64 | 0.003 | -0.017 | 0.023 | 1.000 | -0.023 | 0.029 | 1.000 |
| L3b - floor | openai/gpt-4.1 | GBDT | 128 | 0.016 | -2.97e-04 | 0.033 | 0.233 | -0.005 | 0.042 | 0.936 |
| L3b - floor | openai/gpt-4.1 | GBDT | 256 | 0.024 | 0.008 | 0.040 | 0.044 | -0.010 | 0.071 | 0.936 |
| L3b - floor | openai/gpt-4.1 | GBDT | 512 | 0.037 | 0.021 | 0.053 | 0.002 | -0.013 | 0.097 | 0.936 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | LR | 64 | -0.011 | -0.021 | -0.001 | 0.348 | -0.039 | 0.014 | 1.000 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | LR | 128 | -0.021 | -0.036 | -0.006 | 0.016 | -0.055 | 0.005 | 0.928 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | LR | 256 | -0.021 | -0.032 | -0.010 | 0.002 | -0.055 | 0.009 | 1.000 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | LR | 512 | -0.020 | -0.031 | -0.009 | 4.58e-05 | -0.048 | 0.004 | 0.928 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | GBDT | 64 | 0.001 | -0.007 | 0.010 | 1.000 | -0.014 | 0.019 | 1.000 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | GBDT | 128 | -7.46e-04 | -0.015 | 0.013 | 1.000 | -0.023 | 0.023 | 1.000 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | GBDT | 256 | -0.004 | -0.018 | 0.009 | 0.572 | -0.029 | 0.021 | 1.000 |
| L3b - L3 | anthropic/claude-sonnet-4.5 | GBDT | 512 | -0.006 | -0.014 | 0.002 | 0.572 | -0.031 | 0.018 | 1.000 |
| L3b - floor | anthropic/claude-sonnet-4.5 | LR | 64 | -0.018 | -0.038 | 0.002 | 0.248 | -0.044 | 0.008 | 0.680 |
| L3b - floor | anthropic/claude-sonnet-4.5 | LR | 128 | -0.005 | -0.036 | 0.025 | 0.674 | -0.043 | 0.031 | 1.000 |
| L3b - floor | anthropic/claude-sonnet-4.5 | LR | 256 | 0.004 | -0.008 | 0.017 | 0.589 | -0.025 | 0.027 | 1.000 |
| L3b - floor | anthropic/claude-sonnet-4.5 | LR | 512 | 0.011 | 1.97e-04 | 0.023 | 0.200 | -0.014 | 0.031 | 1.000 |
| L3b - floor | anthropic/claude-sonnet-4.5 | GBDT | 64 | 0.028 | 0.004 | 0.053 | 0.200 | 0.003 | 0.054 | 0.125 |
| L3b - floor | anthropic/claude-sonnet-4.5 | GBDT | 128 | 0.049 | 0.013 | 0.084 | 0.072 | 0.014 | 0.082 | 0.048 |
| L3b - floor | anthropic/claude-sonnet-4.5 | GBDT | 256 | 0.092 | 0.063 | 0.121 | 2.67e-05 | 0.064 | 0.125 | 0.000 |
| L3b - floor | anthropic/claude-sonnet-4.5 | GBDT | 512 | 0.127 | 0.101 | 0.152 | 1.53e-05 | 0.099 | 0.156 | 0.000 |

## Mechanism recovery (mean R over 5 samples; R is invariant to the column scaling)

| llm_model | condition | R_P | R_abs_log_P_P0 | R_S_norm | R_dT |
|---|---|---|---|---|---|
| anthropic/claude-sonnet-4.5 | L3 | 0.975 | 0.605 | 0.933 | 1.000 |
| anthropic/claude-sonnet-4.5 | L3b | 0.931 | 0.580 | 0.941 | 1.000 |
| deepseek/deepseek-chat-v3-0324 | L3 | 0.904 | 0.594 | 0.941 | 0.774 |
| deepseek/deepseek-chat-v3-0324 | L3b | 0.913 | 0.540 | 0.900 | 0.790 |
| meta-llama/llama-3.3-70b-instruct | L3 | 0.880 | 0.508 | 0.931 | 0.781 |
| meta-llama/llama-3.3-70b-instruct | L3b | 0.941 | 0.583 | 0.940 | 0.613 |
| openai/gpt-4.1 | L3 | 0.934 | 0.560 | 0.949 | 0.401 |
| openai/gpt-4.1 | L3b | 0.876 | 0.562 | 0.939 | 0.726 |
| qwen/qwen-2.5-coder-32b-instruct | L3 | 0.975 | 0.615 | 0.941 | 0.571 |
| qwen/qwen-2.5-coder-32b-instruct | L3b | 0.949 | 0.602 | 0.936 | 0.579 |
