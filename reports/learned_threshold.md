# Step 3.1: Learned-threshold conditions (LT, LTf)

Produced by `learned_threshold.py` (design: `docs/phase3-design.md`, prereg §3 and A11).

LT: forms P, |log(P/P0)|, S_norm (published P0 and type limits), ΔT. LTf: P (two hinges), wear·torque, ΔT; no published constant.
LR uses one hinge per slot with threshold/direction chosen by inner CV on the training cell; GBDT uses raw + forms.

## Mean PR-AUC

| model | condition | llm_model | 64 | 128 | 256 | 512 | 7000 |
|---|---|---|---|---|---|---|---|
| GBDT | B1 |  | 0.218 | 0.266 | 0.340 | 0.462 | 0.790 |
| GBDT | B2 |  | 0.229 | 0.283 | 0.368 | 0.489 | 0.813 |
| GBDT | B3 |  | 0.225 | 0.283 | 0.365 | 0.475 | 0.801 |
| GBDT | L2 | gemma3:4b | 0.246 | 0.309 | 0.424 | 0.572 | 0.841 |
| GBDT | L2 | gemma4:latest | 0.238 | 0.300 | 0.399 | 0.552 | 0.829 |
| GBDT | L2 | qwen3.5:9b | 0.236 | 0.295 | 0.380 | 0.518 | 0.805 |
| GBDT | LT |  | 0.247 | 0.358 | 0.559 | 0.715 | 0.883 |
| GBDT | LTf |  | 0.264 | 0.342 | 0.484 | 0.648 | 0.871 |
| GBDT | oracle |  | 0.121 | 0.147 | 0.449 | 0.753 | 0.839 |
| LR | B0 |  | 0.297 | 0.312 | 0.399 | 0.445 | 0.504 |
| LR | B2 |  | 0.284 | 0.315 | 0.397 | 0.475 | 0.552 |
| LR | B3 |  | 0.288 | 0.322 | 0.412 | 0.451 | 0.547 |
| LR | L2 | gemma3:4b | 0.306 | 0.334 | 0.430 | 0.469 | 0.527 |
| LR | L2 | gemma4:latest | 0.240 | 0.263 | 0.360 | 0.417 | 0.515 |
| LR | L2 | qwen3.5:9b | 0.292 | 0.333 | 0.425 | 0.462 | 0.538 |
| LR | LT |  | 0.326 | 0.370 | 0.533 | 0.550 | 0.686 |
| LR | LTf |  | 0.316 | 0.358 | 0.483 | 0.520 | 0.664 |
| LR | oracle |  | 0.525 | 0.637 | 0.802 | 0.839 | 0.839 |

## Paired comparisons (20 seeds; Holm within each family of 8)

| family | model | n | mean | lo | hi | p_wilcoxon | p_holm |
|---|---|---|---|---|---|---|---|
| LT - floor | LR | 64 | 0.030 | -0.010 | 0.069 | 0.202 | 0.211 |
| LT - floor | LR | 128 | 0.058 | 0.013 | 0.104 | 0.021 | 0.064 |
| LT - floor | LR | 256 | 0.134 | 0.104 | 0.164 | 1.91e-06 | 1.53e-05 |
| LT - floor | LR | 512 | 0.104 | 0.075 | 0.134 | 3.81e-06 | 1.91e-05 |
| LT - floor | GBDT | 64 | 0.029 | -0.004 | 0.061 | 0.105 | 0.211 |
| LT - floor | GBDT | 128 | 0.092 | 0.051 | 0.133 | 2.61e-04 | 0.001 |
| LT - floor | GBDT | 256 | 0.220 | 0.169 | 0.271 | 1.91e-06 | 1.53e-05 |
| LT - floor | GBDT | 512 | 0.253 | 0.222 | 0.284 | 1.91e-06 | 1.53e-05 |
| LTf - floor | LR | 64 | 0.019 | -0.018 | 0.057 | 0.261 | 0.261 |
| LTf - floor | LR | 128 | 0.047 | -6.00e-04 | 0.094 | 0.070 | 0.139 |
| LTf - floor | LR | 256 | 0.084 | 0.042 | 0.126 | 5.86e-04 | 0.002 |
| LTf - floor | LR | 512 | 0.075 | 0.053 | 0.096 | 3.81e-06 | 2.29e-05 |
| LTf - floor | GBDT | 64 | 0.046 | 0.014 | 0.078 | 0.006 | 0.019 |
| LTf - floor | GBDT | 128 | 0.076 | 0.038 | 0.114 | 2.61e-04 | 0.001 |
| LTf - floor | GBDT | 256 | 0.144 | 0.109 | 0.179 | 1.91e-06 | 1.53e-05 |
| LTf - floor | GBDT | 512 | 0.186 | 0.153 | 0.219 | 1.91e-06 | 1.53e-05 |
| L2 - LT (qwen3.5:9b) | LR | 64 | -0.034 | -0.069 | 6.67e-04 | 0.053 | 0.160 |
| L2 - LT (qwen3.5:9b) | LR | 128 | -0.037 | -0.081 | 0.007 | 0.105 | 0.211 |
| L2 - LT (qwen3.5:9b) | LR | 256 | -0.108 | -0.138 | -0.077 | 1.91e-06 | 1.53e-05 |
| L2 - LT (qwen3.5:9b) | LR | 512 | -0.087 | -0.118 | -0.057 | 1.34e-05 | 6.68e-05 |
| L2 - LT (qwen3.5:9b) | GBDT | 64 | -0.011 | -0.039 | 0.016 | 0.202 | 0.211 |
| L2 - LT (qwen3.5:9b) | GBDT | 128 | -0.062 | -0.093 | -0.031 | 0.002 | 0.007 |
| L2 - LT (qwen3.5:9b) | GBDT | 256 | -0.180 | -0.227 | -0.132 | 1.91e-06 | 1.53e-05 |
| L2 - LT (qwen3.5:9b) | GBDT | 512 | -0.197 | -0.217 | -0.176 | 1.91e-06 | 1.53e-05 |
| L2 - LTf (qwen3.5:9b) | LR | 64 | -0.023 | -0.051 | 0.004 | 0.076 | 0.152 |
| L2 - LTf (qwen3.5:9b) | LR | 128 | -0.026 | -0.067 | 0.016 | 0.261 | 0.261 |
| L2 - LTf (qwen3.5:9b) | LR | 256 | -0.057 | -0.100 | -0.015 | 8.51e-04 | 0.004 |
| L2 - LTf (qwen3.5:9b) | LR | 512 | -0.058 | -0.081 | -0.035 | 8.20e-05 | 4.92e-04 |
| L2 - LTf (qwen3.5:9b) | GBDT | 64 | -0.028 | -0.052 | -0.005 | 0.027 | 0.080 |
| L2 - LTf (qwen3.5:9b) | GBDT | 128 | -0.046 | -0.075 | -0.017 | 0.009 | 0.038 |
| L2 - LTf (qwen3.5:9b) | GBDT | 256 | -0.104 | -0.131 | -0.076 | 1.91e-06 | 1.53e-05 |
| L2 - LTf (qwen3.5:9b) | GBDT | 512 | -0.130 | -0.155 | -0.105 | 1.91e-06 | 1.53e-05 |
| L2 - LT (gemma4:latest) | LR | 64 | -0.086 | -0.130 | -0.043 | 3.62e-05 | 1.45e-04 |
| L2 - LT (gemma4:latest) | LR | 128 | -0.107 | -0.158 | -0.056 | 5.86e-04 | 0.002 |
| L2 - LT (gemma4:latest) | LR | 256 | -0.173 | -0.208 | -0.138 | 1.91e-06 | 1.53e-05 |
| L2 - LT (gemma4:latest) | LR | 512 | -0.133 | -0.163 | -0.103 | 1.91e-06 | 1.53e-05 |
| L2 - LT (gemma4:latest) | GBDT | 64 | -0.010 | -0.034 | 0.015 | 0.430 | 0.430 |
| L2 - LT (gemma4:latest) | GBDT | 128 | -0.058 | -0.089 | -0.026 | 0.003 | 0.006 |
| L2 - LT (gemma4:latest) | GBDT | 256 | -0.161 | -0.201 | -0.120 | 1.91e-06 | 1.53e-05 |
| L2 - LT (gemma4:latest) | GBDT | 512 | -0.163 | -0.185 | -0.140 | 1.91e-06 | 1.53e-05 |
| L2 - LTf (gemma4:latest) | LR | 64 | -0.076 | -0.110 | -0.041 | 3.62e-05 | 1.81e-04 |
| L2 - LTf (gemma4:latest) | LR | 128 | -0.095 | -0.144 | -0.046 | 0.002 | 0.005 |
| L2 - LTf (gemma4:latest) | LR | 256 | -0.122 | -0.170 | -0.075 | 2.10e-04 | 8.39e-04 |
| L2 - LTf (gemma4:latest) | LR | 512 | -0.104 | -0.128 | -0.079 | 1.91e-06 | 1.53e-05 |
| L2 - LTf (gemma4:latest) | GBDT | 64 | -0.027 | -0.058 | 0.005 | 0.154 | 0.154 |
| L2 - LTf (gemma4:latest) | GBDT | 128 | -0.042 | -0.071 | -0.012 | 0.012 | 0.024 |
| L2 - LTf (gemma4:latest) | GBDT | 256 | -0.085 | -0.113 | -0.057 | 2.67e-05 | 1.60e-04 |
| L2 - LTf (gemma4:latest) | GBDT | 512 | -0.096 | -0.115 | -0.076 | 1.91e-06 | 1.53e-05 |
| L2 - LT (gemma3:4b) | LR | 64 | -0.021 | -0.057 | 0.016 | 0.231 | 0.531 |
| L2 - LT (gemma3:4b) | LR | 128 | -0.036 | -0.081 | 0.009 | 0.177 | 0.531 |
| L2 - LT (gemma3:4b) | LR | 256 | -0.103 | -0.138 | -0.069 | 1.91e-06 | 1.53e-05 |
| L2 - LT (gemma3:4b) | LR | 512 | -0.081 | -0.113 | -0.048 | 6.29e-05 | 3.15e-04 |
| L2 - LT (gemma3:4b) | GBDT | 64 | -0.002 | -0.027 | 0.024 | 1.000 | 1.000 |
| L2 - LT (gemma3:4b) | GBDT | 128 | -0.048 | -0.080 | -0.017 | 0.002 | 0.008 |
| L2 - LT (gemma3:4b) | GBDT | 256 | -0.135 | -0.175 | -0.095 | 3.81e-06 | 2.29e-05 |
| L2 - LT (gemma3:4b) | GBDT | 512 | -0.143 | -0.164 | -0.122 | 1.91e-06 | 1.53e-05 |
| L2 - LTf (gemma3:4b) | LR | 64 | -0.010 | -0.046 | 0.026 | 0.596 | 0.883 |
| L2 - LTf (gemma3:4b) | LR | 128 | -0.024 | -0.067 | 0.018 | 0.294 | 0.883 |
| L2 - LTf (gemma3:4b) | LR | 256 | -0.053 | -0.099 | -0.007 | 0.003 | 0.013 |
| L2 - LTf (gemma3:4b) | LR | 512 | -0.051 | -0.076 | -0.026 | 4.83e-04 | 0.003 |
| L2 - LTf (gemma3:4b) | GBDT | 64 | -0.019 | -0.050 | 0.012 | 0.409 | 0.883 |
| L2 - LTf (gemma3:4b) | GBDT | 128 | -0.033 | -0.054 | -0.011 | 0.002 | 0.012 |
| L2 - LTf (gemma3:4b) | GBDT | 256 | -0.059 | -0.087 | -0.032 | 2.10e-04 | 0.001 |
| L2 - LTf (gemma3:4b) | GBDT | 512 | -0.076 | -0.099 | -0.054 | 1.34e-05 | 1.07e-04 |

## Thresholds learned on the full pool (LR; slot:direction:value)

| condition | thresholds |
|---|---|
| LT | 0:lo:8037.75;1:hi:0.375053;2:hi:0.820103;3:hi:9 |
| LTf | 0:lo:8037.75;0:hi:4941.88;1:hi:9282.21;2:hi:9 |

Slots: LT 0 = P [W], 1 = |log(P/P0)|, 2 = S_norm, 3 = ΔT; LTf 0 = P (lo and hi), 1 = wear·torque, 2 = ΔT.
Published values for comparison: P 3500 / 9000 W, |log(P/P0)| edge 0.4722, S_norm 1, ΔT 8.6 K.

## Post hoc (not preregistered): source of the LTf − L2 gap (`lt_ablation.py`)

forms-linear = LR on raw + P, wear·torque, ΔT as plain columns (no hinge). P+dT = GBDT on raw + P + ΔT.
L2+forms = GBDT on raw + the L2 sample's features + the 3 LTf forms (averaged over the 5 samples).

### Mean PR-AUC

| model | condition | llm_model | 256 | 512 |
|---|---|---|---|---|
| GBDT | B1 |  | 0.340 | 0.462 |
| GBDT | L2 | gemma3:4b | 0.424 | 0.572 |
| GBDT | L2 | gemma4:latest | 0.399 | 0.552 |
| GBDT | L2 | qwen3.5:9b | 0.380 | 0.518 |
| GBDT | L2+forms | gemma3:4b | 0.471 | 0.643 |
| GBDT | L2+forms | gemma4:latest | 0.459 | 0.636 |
| GBDT | L2+forms | qwen3.5:9b | 0.461 | 0.622 |
| GBDT | LTf |  | 0.484 | 0.648 |
| GBDT | P+dT |  | 0.439 | 0.598 |
| LR | B0 |  | 0.399 | 0.445 |
| LR | L2 | gemma3:4b | 0.430 | 0.469 |
| LR | L2 | gemma4:latest | 0.360 | 0.417 |
| LR | L2 | qwen3.5:9b | 0.425 | 0.462 |
| LR | LTf |  | 0.483 | 0.520 |
| LR | forms-linear |  | 0.396 | 0.434 |

### Paired comparisons (20 seeds; Holm over all rows)

| comparison | model | n | mean | lo | hi | p_wilcoxon | p_holm |
|---|---|---|---|---|---|---|---|
| forms-linear - B0 | LR | 256 | -0.003 | -0.016 | 0.010 | 0.701 | 0.777 |
| forms-linear - B0 | LR | 512 | -0.011 | -0.022 | -6.03e-04 | 0.036 | 0.181 |
| LTf - forms-linear | LR | 256 | 0.087 | 0.045 | 0.129 | 5.86e-04 | 0.005 |
| LTf - forms-linear | LR | 512 | 0.086 | 0.063 | 0.109 | 1.91e-06 | 3.43e-05 |
| LTf - P+dT | GBDT | 256 | 0.044 | 0.008 | 0.081 | 0.022 | 0.131 |
| LTf - P+dT | GBDT | 512 | 0.050 | 0.030 | 0.070 | 2.10e-04 | 0.003 |
| L2+forms - L2 (qwen3.5:9b) | GBDT | 256 | 0.082 | 0.052 | 0.112 | 1.91e-05 | 2.67e-04 |
| L2+forms - L2 (qwen3.5:9b) | GBDT | 512 | 0.104 | 0.087 | 0.121 | 1.91e-06 | 3.43e-05 |
| LTf - L2+forms (qwen3.5:9b) | GBDT | 256 | 0.022 | 0.007 | 0.037 | 0.012 | 0.085 |
| LTf - L2+forms (qwen3.5:9b) | GBDT | 512 | 0.026 | 0.006 | 0.045 | 0.005 | 0.039 |
| L2+forms - L2 (gemma4:latest) | GBDT | 256 | 0.060 | 0.035 | 0.084 | 2.61e-04 | 0.003 |
| L2+forms - L2 (gemma4:latest) | GBDT | 512 | 0.084 | 0.069 | 0.099 | 1.91e-06 | 3.43e-05 |
| LTf - L2+forms (gemma4:latest) | GBDT | 256 | 0.025 | 0.009 | 0.041 | 3.22e-04 | 0.004 |
| LTf - L2+forms (gemma4:latest) | GBDT | 512 | 0.012 | -0.002 | 0.025 | 0.177 | 0.707 |
| L2+forms - L2 (gemma3:4b) | GBDT | 256 | 0.047 | 0.023 | 0.071 | 3.95e-04 | 0.004 |
| L2+forms - L2 (gemma3:4b) | GBDT | 512 | 0.072 | 0.056 | 0.087 | 1.91e-06 | 3.43e-05 |
| LTf - L2+forms (gemma3:4b) | GBDT | 256 | 0.012 | -0.004 | 0.029 | 0.231 | 0.707 |
| LTf - L2+forms (gemma3:4b) | GBDT | 512 | 0.005 | -0.010 | 0.019 | 0.388 | 0.777 |

### L1/L2 samples (of 5) that contain each exact LTf form (|Spearman| ≥ 0.999)

| llm_model | condition | P | wear*torque | dT | all three |
|---|---|---|---|---|---|
| gemma3:4b | L1 | 5 | 1 | 5 | 1 |
| gemma3:4b | L2 | 2 | 0 | 5 | 0 |
| gemma4:latest | L1 | 2 | 1 | 2 | 0 |
| gemma4:latest | L2 | 1 | 0 | 3 | 0 |
| qwen3.5:9b | L1 | 4 | 0 | 1 | 0 |
| qwen3.5:9b | L2 | 0 | 0 | 1 | 0 |
