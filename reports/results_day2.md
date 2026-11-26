# Day 2 results (Phase 2, Steps 2.1–2.5)

Produced by `stats_report.py` from `results/main.csv`, `results/mechanism*.csv`, `results/fingerprint.csv`,
`results/counterfactual_summary.csv`, `results/shift.csv`, `results/block.csv`.
The hand-written reading of these numbers is in `docs/step-2.5-results-reading.md`.

## Automatic verdicts (decision rules of prereg §6)

- **H1** holds for 0/3 LLM models (needs ≥ 2). LR part: 0/3; GBDT part: 2/3; full-data GBDT difference < 0.02: 1/3.
- **H2** (prediction P and ΔT found in ≥ 3/5 L1 samples): P in 3/3 models, ΔT in 0/3 models (ΔT cannot pass the strict rule, see reports/mechanism.md). |log(P/P0)| is found in 0 samples of any condition.
- **H3d** (twin, GBDT, L2): qwen3.5:9b n=512: M = -1.30 [-3.91, -0.47]; qwen3.5:9b n=7000: M = +1.90 [-24.55, +31.07]; gemma4:latest n=512: M = -1.16 [-2.37, -0.49]; gemma4:latest n=7000: M = +1.48 [-3.68, +7.55]; gemma3:4b n=512: M = -0.98 [-1.89, -0.49]; gemma3:4b n=7000: M = +1.37 [-6.33, +6.14].
- **H4** (L2 retention − floor retention on H): qwen3.5:9b LR: +0.12 [-0.04, +0.34]; qwen3.5:9b GBDT: +0.04 [-0.04, +0.15]; gemma4:latest LR: +0.08 [-0.03, +0.21]; gemma4:latest GBDT: +0.03 [-0.07, +0.15]; gemma3:4b LR: +0.13 [-0.03, +0.33]; gemma3:4b GBDT: +0.04 [-0.08, +0.16].

## H1 · Learning curves (mean PR-AUC; LLM rows averaged over 5 samples and 20 seeds; n = 7000 is the full pool)

![learning curves](../figures/fig1_learning_curves.png)

| llm_model | condition | model | 64 | 128 | 256 | 512 | 7000 |
|---|---|---|---|---|---|---|---|
|  | B1 | GBDT | 0.218 | 0.266 | 0.340 | 0.462 | 0.790 |
|  | B2 | GBDT | 0.229 | 0.283 | 0.368 | 0.489 | 0.813 |
|  | B3 | GBDT | 0.225 | 0.283 | 0.365 | 0.475 | 0.801 |
|  | oracle | GBDT | 0.121 | 0.147 | 0.449 | 0.753 | 0.839 |
| gemma3:4b | L1 | GBDT | 0.240 | 0.318 | 0.438 | 0.600 | 0.850 |
| gemma3:4b | L2 | GBDT | 0.246 | 0.309 | 0.424 | 0.572 | 0.841 |
| gemma3:4b | L3 | GBDT | 0.216 | 0.265 | 0.340 | 0.449 | 0.780 |
| gemma3:4b | L4 | GBDT | 0.241 | 0.307 | 0.432 | 0.577 | 0.844 |
| gemma4:latest | L1 | GBDT | 0.246 | 0.303 | 0.410 | 0.566 | 0.841 |
| gemma4:latest | L2 | GBDT | 0.238 | 0.300 | 0.399 | 0.552 | 0.829 |
| gemma4:latest | L3 | GBDT | 0.212 | 0.271 | 0.360 | 0.485 | 0.809 |
| gemma4:latest | L4 | GBDT | 0.240 | 0.307 | 0.408 | 0.556 | 0.834 |
| qwen3.5:9b | L1 | GBDT | 0.242 | 0.295 | 0.393 | 0.547 | 0.824 |
| qwen3.5:9b | L2 | GBDT | 0.236 | 0.295 | 0.380 | 0.518 | 0.805 |
| qwen3.5:9b | L3 | GBDT | 0.225 | 0.280 | 0.352 | 0.493 | 0.812 |
| qwen3.5:9b | L4 | GBDT | 0.244 | 0.304 | 0.393 | 0.533 | 0.822 |
|  | B0 | LR | 0.297 | 0.312 | 0.399 | 0.445 | 0.504 |
|  | B2 | LR | 0.284 | 0.315 | 0.397 | 0.475 | 0.552 |
|  | B3 | LR | 0.288 | 0.322 | 0.412 | 0.451 | 0.547 |
|  | oracle | LR | 0.525 | 0.637 | 0.802 | 0.839 | 0.839 |
| gemma3:4b | L1 | LR | 0.291 | 0.326 | 0.409 | 0.450 | 0.517 |
| gemma3:4b | L2 | LR | 0.306 | 0.334 | 0.430 | 0.469 | 0.527 |
| gemma3:4b | L3 | LR | 0.285 | 0.309 | 0.420 | 0.475 | 0.523 |
| gemma3:4b | L4 | LR | 0.298 | 0.329 | 0.423 | 0.463 | 0.530 |
| gemma4:latest | L1 | LR | 0.270 | 0.299 | 0.389 | 0.442 | 0.529 |
| gemma4:latest | L2 | LR | 0.240 | 0.263 | 0.360 | 0.417 | 0.515 |
| gemma4:latest | L3 | LR | 0.268 | 0.305 | 0.401 | 0.454 | 0.525 |
| gemma4:latest | L4 | LR | 0.283 | 0.322 | 0.411 | 0.454 | 0.518 |
| qwen3.5:9b | L1 | LR | 0.276 | 0.311 | 0.393 | 0.434 | 0.541 |
| qwen3.5:9b | L2 | LR | 0.292 | 0.333 | 0.425 | 0.462 | 0.538 |
| qwen3.5:9b | L3 | LR | 0.256 | 0.291 | 0.395 | 0.450 | 0.519 |
| qwen3.5:9b | L4 | LR | 0.295 | 0.328 | 0.428 | 0.474 | 0.538 |

### H1 confirmatory family: L2 − floor (B0 for LR, B1 for GBDT), per LLM model

Paired over 20 seeds; Holm over 4 n × 2 learners per model; bootstrap = seeds × LLM samples, crossed (prereg A10); `nested_lo/hi` = prereg §7.4 wording, for comparison.

| llm_model | model | n | mean | lo | hi | p_wilcoxon | p_holm | boot_lo | boot_hi | p_boot_holm | nested_lo | nested_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:9b | LR | 64 | -0.004 | -0.025 | 0.016 | 0.898 | 0.898 | -0.036 | 0.029 | 0.787 | -0.026 | 0.016 |
| qwen3.5:9b | LR | 128 | 0.021 | 0.003 | 0.039 | 0.030 | 0.089 | -0.004 | 0.053 | 0.468 | 0.004 | 0.040 |
| qwen3.5:9b | LR | 256 | 0.027 | 0.018 | 0.035 | 1.91e-06 | 1.53e-05 | 0.002 | 0.054 | 0.170 | 0.015 | 0.037 |
| qwen3.5:9b | LR | 512 | 0.017 | 0.009 | 0.024 | 2.10e-04 | 0.001 | -0.004 | 0.040 | 0.468 | 0.007 | 0.026 |
| qwen3.5:9b | GBDT | 64 | 0.017 | -0.005 | 0.039 | 0.076 | 0.152 | -0.009 | 0.046 | 0.468 | -0.004 | 0.039 |
| qwen3.5:9b | GBDT | 128 | 0.030 | 0.008 | 0.052 | 0.012 | 0.048 | 0.006 | 0.061 | 0.084 | 0.008 | 0.052 |
| qwen3.5:9b | GBDT | 256 | 0.040 | 0.024 | 0.056 | 1.34e-04 | 8.01e-04 | 0.009 | 0.073 | 0.070 | 0.023 | 0.058 |
| qwen3.5:9b | GBDT | 512 | 0.056 | 0.038 | 0.075 | 1.91e-05 | 1.34e-04 | 0.013 | 0.099 | 0.064 | 0.037 | 0.078 |
| gemma4:latest | LR | 64 | -0.057 | -0.086 | -0.028 | 0.001 | 0.004 | -0.086 | -0.030 | 0.004 | -0.084 | -0.030 |
| gemma4:latest | LR | 128 | -0.049 | -0.076 | -0.021 | 0.001 | 0.004 | -0.081 | -0.021 | 0.000 | -0.076 | -0.024 |
| gemma4:latest | LR | 256 | -0.039 | -0.057 | -0.020 | 1.68e-04 | 8.39e-04 | -0.061 | -0.016 | 0.009 | -0.059 | -0.021 |
| gemma4:latest | LR | 512 | -0.029 | -0.039 | -0.018 | 6.29e-05 | 3.78e-04 | -0.043 | -0.017 | 0.000 | -0.040 | -0.018 |
| gemma4:latest | GBDT | 64 | 0.019 | -0.005 | 0.044 | 0.114 | 0.114 | -0.008 | 0.047 | 0.159 | -0.005 | 0.043 |
| gemma4:latest | GBDT | 128 | 0.034 | 0.011 | 0.058 | 0.008 | 0.017 | 0.009 | 0.063 | 0.012 | 0.013 | 0.057 |
| gemma4:latest | GBDT | 256 | 0.059 | 0.036 | 0.082 | 3.62e-05 | 2.54e-04 | 0.033 | 0.088 | 0.000 | 0.037 | 0.082 |
| gemma4:latest | GBDT | 512 | 0.090 | 0.065 | 0.116 | 5.72e-06 | 4.58e-05 | 0.058 | 0.125 | 0.000 | 0.065 | 0.115 |
| gemma3:4b | LR | 64 | 0.009 | -0.018 | 0.036 | 0.475 | 0.475 | -0.017 | 0.034 | 0.485 | -0.016 | 0.033 |
| gemma3:4b | LR | 128 | 0.023 | 3.70e-04 | 0.045 | 0.064 | 0.194 | 3.26e-04 | 0.046 | 0.147 | 0.001 | 0.044 |
| gemma3:4b | LR | 256 | 0.031 | 0.017 | 0.045 | 2.61e-04 | 0.001 | 0.015 | 0.047 | 0.010 | 0.017 | 0.044 |
| gemma3:4b | LR | 512 | 0.024 | 0.013 | 0.034 | 2.10e-04 | 0.001 | 0.012 | 0.035 | 0.000 | 0.014 | 0.033 |
| gemma3:4b | GBDT | 64 | 0.027 | -0.002 | 0.056 | 0.048 | 0.194 | -5.13e-04 | 0.057 | 0.147 | 9.03e-04 | 0.054 |
| gemma3:4b | GBDT | 128 | 0.044 | 0.003 | 0.084 | 0.058 | 0.194 | 0.005 | 0.082 | 0.108 | 0.008 | 0.081 |
| gemma3:4b | GBDT | 256 | 0.085 | 0.057 | 0.112 | 9.54e-06 | 6.68e-05 | 0.054 | 0.117 | 0.000 | 0.060 | 0.111 |
| gemma3:4b | GBDT | 512 | 0.110 | 0.084 | 0.135 | 3.81e-06 | 3.05e-05 | 0.078 | 0.141 | 0.000 | 0.084 | 0.134 |

| llm_model | LR: n passing (≥0.15, Holm p<0.05) | LR holds | LR full-data diff | GBDT: n passing (≥0.05, Holm p<0.05) | GBDT holds | GBDT full-data diff | H1 holds (LR and GBDT) | H1 full-data part (GBDT diff < 0.02) |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:9b | 0/4 () | False | 0.034 | 1/4 (512) | False | 0.015 | False | True |
| gemma4:latest | 0/4 () | False | 0.011 | 2/4 (256, 512) | True | 0.039 | False | False |
| gemma3:4b | 0/4 () | False | 0.023 | 2/4 (256, 512) | True | 0.050 | False | False |

### Wilcoxon vs bootstrap (prereg §7.4)

Rows where the Holm-adjusted Wilcoxon test and the Holm-adjusted crossed bootstrap (A10) disagree on significance
at 0.05. Prereg §7.4: both are reported and the bootstrap is the one quoted in the abstract.

| family | llm_model | model | n | mean | lo | hi | p_holm | boot_lo | boot_hi | p_boot_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | qwen3.5:9b | LR | 256 | 0.027 | 0.018 | 0.035 | 1.53e-05 | 0.002 | 0.054 | 0.170 |
| H1 | qwen3.5:9b | LR | 512 | 0.017 | 0.009 | 0.024 | 0.001 | -0.004 | 0.040 | 0.468 |
| H1 | qwen3.5:9b | GBDT | 128 | 0.030 | 0.008 | 0.052 | 0.048 | 0.006 | 0.061 | 0.084 |
| H1 | qwen3.5:9b | GBDT | 256 | 0.040 | 0.024 | 0.056 | 8.01e-04 | 0.009 | 0.073 | 0.070 |
| H1 | qwen3.5:9b | GBDT | 512 | 0.056 | 0.038 | 0.075 | 1.34e-04 | 0.013 | 0.099 | 0.064 |
| H1-secondary L1 vs floor | qwen3.5:9b | GBDT | 256 | 0.053 | 0.027 | 0.080 | 0.006 | 0.011 | 0.096 | 0.070 |
| H1-secondary L3 vs floor | qwen3.5:9b | GBDT | 512 | 0.032 | 0.013 | 0.050 | 0.014 | -0.008 | 0.080 | 0.870 |
| H1-secondary L1 vs floor | gemma4:latest | LR | 64 | -0.027 | -0.046 | -0.008 | 0.082 | -0.049 | -0.009 | 0.018 |
| H1-secondary L3 vs floor | gemma4:latest | LR | 64 | -0.029 | -0.044 | -0.014 | 0.003 | -0.059 | 0.003 | 0.552 |
| H1-secondary L3 vs floor | gemma4:latest | GBDT | 512 | 0.023 | 0.008 | 0.038 | 0.034 | -0.013 | 0.062 | 1.000 |
| H1-secondary L2 vs B3 | gemma4:latest | LR | 64 | -0.047 | -0.086 | -0.009 | 0.054 | -0.089 | -0.014 | 0.024 |
| H3b L1 vs L3 | gemma4:latest | GBDT | 64 | 0.034 | 0.005 | 0.063 | 0.096 | 0.010 | 0.061 | 0.030 |
| H3b L2 vs L3 | gemma4:latest | LR | 64 | -0.028 | -0.049 | -0.007 | 0.052 | -0.048 | -0.009 | 0.009 |
| H3c L4 vs L3 | gemma4:latest | LR | 128 | 0.018 | 0.004 | 0.032 | 0.092 | 0.005 | 0.031 | 0.036 |
| H3c L4 vs L3 | gemma4:latest | GBDT | 256 | 0.048 | 0.017 | 0.079 | 0.058 | 0.019 | 0.077 | 0.021 |
| H1-secondary L4 vs floor | gemma3:4b | GBDT | 128 | 0.041 | 0.009 | 0.073 | 0.077 | 0.012 | 0.075 | 0.028 |
| H1-secondary L2 vs B2 | gemma3:4b | LR | 256 | 0.033 | 0.006 | 0.059 | 0.144 | 0.008 | 0.061 | 0.014 |
| H1-secondary L2 vs B3 | gemma3:4b | GBDT | 256 | 0.059 | 0.023 | 0.095 | 0.058 | 0.021 | 0.096 | 0.028 |
| H3b L1 vs L3 | gemma3:4b | GBDT | 128 | 0.053 | 0.016 | 0.090 | 0.068 | 0.021 | 0.088 | 0.005 |
| H3b L2 vs L3 | gemma3:4b | LR | 128 | 0.026 | 0.008 | 0.044 | 0.092 | 0.009 | 0.043 | 0.012 |
| H3c L4 vs L3 | gemma3:4b | LR | 512 | -0.012 | -0.021 | -0.002 | 0.107 | -0.020 | -0.003 | 0.045 |
| H3c L4 vs L3 | gemma3:4b | GBDT | 128 | 0.042 | 0.006 | 0.077 | 0.107 | 0.009 | 0.074 | 0.045 |

### Secondary comparisons (Holm within each family of 8 per model)

| family | llm_model | model | mean diff n=64/128/256/512 | Holm-sig n |
|---|---|---|---|---|
| H1-secondary L1 vs floor | gemma3:4b | GBDT | +0.022 / +0.052 / +0.098 / +0.138 | 128,256,512 |
| H1-secondary L1 vs floor | gemma3:4b | LR | -0.005 / +0.014 / +0.011 / +0.004 | - |
| H1-secondary L1 vs floor | gemma4:latest | GBDT | +0.027 / +0.037 / +0.070 / +0.104 | 256,512 |
| H1-secondary L1 vs floor | gemma4:latest | LR | -0.027 / -0.013 / -0.010 / -0.004 | - |
| H1-secondary L1 vs floor | qwen3.5:9b | GBDT | +0.024 / +0.030 / +0.053 / +0.085 | 256,512 |
| H1-secondary L1 vs floor | qwen3.5:9b | LR | -0.021 / -0.000 / -0.006 / -0.011 | - |
| H1-secondary L2 vs B2 | gemma3:4b | GBDT | +0.016 / +0.026 / +0.056 / +0.083 | 512 |
| H1-secondary L2 vs B2 | gemma3:4b | LR | +0.022 / +0.020 / +0.033 / -0.006 | - |
| H1-secondary L2 vs B2 | gemma4:latest | GBDT | +0.008 / +0.017 / +0.030 / +0.064 | 512 |
| H1-secondary L2 vs B2 | gemma4:latest | LR | -0.044 / -0.052 / -0.037 / -0.059 | 128,512 |
| H1-secondary L2 vs B2 | qwen3.5:9b | GBDT | +0.006 / +0.012 / +0.011 / +0.030 | - |
| H1-secondary L2 vs B2 | qwen3.5:9b | LR | +0.009 / +0.018 / +0.028 / -0.013 | - |
| H1-secondary L2 vs B3 | gemma3:4b | GBDT | +0.021 / +0.027 / +0.059 / +0.097 | 512 |
| H1-secondary L2 vs B3 | gemma3:4b | LR | +0.018 / +0.012 / +0.018 / +0.018 | - |
| H1-secondary L2 vs B3 | gemma4:latest | GBDT | +0.013 / +0.017 / +0.033 / +0.077 | 512 |
| H1-secondary L2 vs B3 | gemma4:latest | LR | -0.047 / -0.059 / -0.052 / -0.035 | 128,256,512 |
| H1-secondary L2 vs B3 | qwen3.5:9b | GBDT | +0.011 / +0.013 / +0.014 / +0.043 | - |
| H1-secondary L2 vs B3 | qwen3.5:9b | LR | +0.005 / +0.011 / +0.014 / +0.011 | - |
| H1-secondary L3 vs floor | gemma3:4b | GBDT | -0.003 / -0.001 / -0.000 / -0.013 | - |
| H1-secondary L3 vs floor | gemma3:4b | LR | -0.012 / -0.003 / +0.021 / +0.029 | 256,512 |
| H1-secondary L3 vs floor | gemma4:latest | GBDT | -0.007 / +0.006 / +0.020 / +0.023 | 512 |
| H1-secondary L3 vs floor | gemma4:latest | LR | -0.029 / -0.007 / +0.002 / +0.009 | 64 |
| H1-secondary L3 vs floor | qwen3.5:9b | GBDT | +0.007 / +0.014 / +0.012 / +0.032 | 512 |
| H1-secondary L3 vs floor | qwen3.5:9b | LR | -0.041 / -0.021 / -0.004 / +0.004 | 64 |
| H1-secondary L4 vs floor | gemma3:4b | GBDT | +0.023 / +0.041 / +0.092 / +0.115 | 256,512 |
| H1-secondary L4 vs floor | gemma3:4b | LR | +0.001 / +0.017 / +0.024 / +0.018 | 256,512 |
| H1-secondary L4 vs floor | gemma4:latest | GBDT | +0.022 / +0.041 / +0.068 / +0.094 | 256,512 |
| H1-secondary L4 vs floor | gemma4:latest | LR | -0.014 / +0.011 / +0.012 / +0.008 | - |
| H1-secondary L4 vs floor | qwen3.5:9b | GBDT | +0.026 / +0.038 / +0.053 / +0.071 | 256,512 |
| H1-secondary L4 vs floor | qwen3.5:9b | LR | -0.002 / +0.017 / +0.029 / +0.028 | 256,512 |
| H3b L1 vs L3 | gemma3:4b | GBDT | +0.025 / +0.053 / +0.098 / +0.151 | 256,512 |
| H3b L1 vs L3 | gemma3:4b | LR | +0.006 / +0.017 / -0.010 / -0.025 | 512 |
| H3b L1 vs L3 | gemma4:latest | GBDT | +0.034 / +0.031 / +0.050 / +0.081 | 256,512 |
| H3b L1 vs L3 | gemma4:latest | LR | +0.002 / -0.006 / -0.012 / -0.013 | 512 |
| H3b L1 vs L3 | qwen3.5:9b | GBDT | +0.017 / +0.015 / +0.041 / +0.054 | 256,512 |
| H3b L1 vs L3 | qwen3.5:9b | LR | +0.020 / +0.021 / -0.002 / -0.015 | 128,512 |
| H3b L2 vs L3 | gemma3:4b | GBDT | +0.030 / +0.044 / +0.085 / +0.122 | 256,512 |
| H3b L2 vs L3 | gemma3:4b | LR | +0.021 / +0.026 / +0.010 / -0.006 | - |
| H3b L2 vs L3 | gemma4:latest | GBDT | +0.026 / +0.029 / +0.039 / +0.067 | 256,512 |
| H3b L2 vs L3 | gemma4:latest | LR | -0.028 / -0.042 / -0.040 / -0.038 | 128,256,512 |
| H3b L2 vs L3 | qwen3.5:9b | GBDT | +0.010 / +0.015 / +0.028 / +0.025 | 256,512 |
| H3b L2 vs L3 | qwen3.5:9b | LR | +0.036 / +0.042 / +0.031 / +0.013 | 64,128,256,512 |
| H3c L4 vs L3 | gemma3:4b | GBDT | +0.025 / +0.042 / +0.093 / +0.128 | 256,512 |
| H3c L4 vs L3 | gemma3:4b | LR | +0.013 / +0.021 / +0.004 / -0.012 | 128 |
| H3c L4 vs L3 | gemma4:latest | GBDT | +0.028 / +0.036 / +0.048 / +0.071 | 512 |
| H3c L4 vs L3 | gemma4:latest | LR | +0.015 / +0.018 / +0.010 / -0.001 | - |
| H3c L4 vs L3 | qwen3.5:9b | GBDT | +0.019 / +0.024 / +0.041 / +0.040 | 256,512 |
| H3c L4 vs L3 | qwen3.5:9b | LR | +0.039 / +0.038 / +0.033 / +0.024 | 64,128,256,512 |

### Normalized gain G (ceiling = better oracle learner at that n)

The GBDT oracle is not a ceiling at small n (n = 64: 0.121, n = 128: 0.147, below B1): with 2–7 training failures
LightGBM's `min_child_samples = 3` cannot isolate the few rows with a non-zero excess. The ceiling therefore uses the better
of the two oracle learners. On full data GBDT with LLM features can exceed the oracle (0.85 vs 0.84) because raw tool wear
carries part of the TWF signal, which the oracle excesses leave out.

| model | llm_model | condition | 128 | 512 | 7000 |
|---|---|---|---|---|---|
| GBDT | gemma3:4b | L1 | 0.141 | 0.367 | 1.219 |
| GBDT | gemma3:4b | L2 | 0.117 | 0.291 | 1.031 |
| GBDT | gemma3:4b | L3 | -0.002 | -0.034 | -0.205 |
| GBDT | gemma3:4b | L4 | 0.111 | 0.305 | 1.103 |
| GBDT | gemma4:latest | L1 | 0.099 | 0.277 | 1.034 |
| GBDT | gemma4:latest | L2 | 0.092 | 0.239 | 0.802 |
| GBDT | gemma4:latest | L3 | 0.015 | 0.062 | 0.388 |
| GBDT | gemma4:latest | L4 | 0.111 | 0.250 | 0.905 |
| GBDT | qwen3.5:9b | L1 | 0.080 | 0.226 | 0.703 |
| GBDT | qwen3.5:9b | L2 | 0.080 | 0.149 | 0.310 |
| GBDT | qwen3.5:9b | L3 | 0.039 | 0.084 | 0.443 |
| GBDT | qwen3.5:9b | L4 | 0.103 | 0.189 | 0.643 |
| LR | gemma3:4b | L1 | 0.044 | 0.010 | 0.037 |
| LR | gemma3:4b | L2 | 0.069 | 0.060 | 0.069 |
| LR | gemma3:4b | L3 | -0.009 | 0.074 | 0.057 |
| LR | gemma3:4b | L4 | 0.054 | 0.045 | 0.076 |
| LR | gemma4:latest | L1 | -0.039 | -0.010 | 0.074 |
| LR | gemma4:latest | L2 | -0.149 | -0.073 | 0.032 |
| LR | gemma4:latest | L3 | -0.021 | 0.022 | 0.062 |
| LR | gemma4:latest | L4 | 0.033 | 0.021 | 0.041 |
| LR | qwen3.5:9b | L1 | -5.92e-04 | -0.028 | 0.109 |
| LR | qwen3.5:9b | L2 | 0.065 | 0.043 | 0.102 |
| LR | qwen3.5:9b | L3 | -0.064 | 0.010 | 0.044 |
| LR | qwen3.5:9b | L4 | 0.052 | 0.072 | 0.102 |

| llm_model | model | n | D = G_L3 / G_L1 |
|---|---|---|---|
| gemma3:4b | GBDT | 128 | -0.014 |
| gemma3:4b | GBDT | 512 | -0.093 |
| gemma3:4b | GBDT | 7000 | -0.168 |
| gemma3:4b | LR | 128 | -0.212 |
| gemma3:4b | LR | 512 | 7.076 |
| gemma3:4b | LR | 7000 | 1.553 |
| gemma4:latest | GBDT | 128 | 0.151 |
| gemma4:latest | GBDT | 512 | 0.224 |
| gemma4:latest | GBDT | 7000 | 0.375 |
| gemma4:latest | LR | 128 | 0.528 |
| gemma4:latest | LR | 512 | -2.280 |
| gemma4:latest | LR | 7000 | 0.839 |
| qwen3.5:9b | GBDT | 128 | 0.488 |
| qwen3.5:9b | GBDT | 512 | 0.371 |
| qwen3.5:9b | GBDT | 7000 | 0.630 |
| qwen3.5:9b | LR | 128 | 108.129 |
| qwen3.5:9b | LR | 512 | -0.369 |
| qwen3.5:9b | LR | 7000 | 0.402 |

### Equivalent labels (prereg §7.5)

| llm_model | model | L2 PR-AUC at n=128 | floor at 128 | equivalent n | extra labels |
|---|---|---|---|---|---|
| qwen3.5:9b | LR | 0.333 | 0.312 | 151 | 23.483 |
| qwen3.5:9b | GBDT | 0.295 | 0.266 | 169 | 41.043 |
| gemma4:latest | LR | 0.263 | 0.312 | no gain (L2 ≤ floor at n = 128) |  |
| gemma4:latest | GBDT | 0.300 | 0.266 | 177 | 48.506 |
| gemma3:4b | LR | 0.334 | 0.312 | 153 | 25.049 |
| gemma3:4b | GBDT | 0.309 | 0.266 | 192 | 64.410 |

### Selection variant (prereg §7.6, LR; inner CV picks 4 of a sample's features)

| condition | n | test_all | test_select4 | inner_cv_select4 | optimism (inner CV - test) |
|---|---|---|---|---|---|
| L1 | 64 | 0.279 | 0.284 | 0.499 | 0.215 |
| L1 | 128 | 0.312 | 0.315 | 0.527 | 0.211 |
| L1 | 256 | 0.397 | 0.398 | 0.423 | 0.025 |
| L1 | 512 | 0.442 | 0.440 | 0.505 | 0.064 |
| L2 | 64 | 0.279 | 0.282 | 0.531 | 0.249 |
| L2 | 128 | 0.310 | 0.316 | 0.565 | 0.249 |
| L2 | 256 | 0.405 | 0.406 | 0.440 | 0.034 |
| L2 | 512 | 0.449 | 0.446 | 0.520 | 0.075 |
| L3 | 64 | 0.270 | 0.278 | 0.482 | 0.204 |
| L3 | 128 | 0.301 | 0.306 | 0.514 | 0.208 |
| L3 | 256 | 0.405 | 0.405 | 0.419 | 0.014 |
| L3 | 512 | 0.459 | 0.454 | 0.509 | 0.055 |
| L4 | 64 | 0.292 | 0.290 | 0.509 | 0.220 |
| L4 | 128 | 0.327 | 0.326 | 0.535 | 0.209 |
| L4 | 256 | 0.421 | 0.419 | 0.428 | 0.009 |
| L4 | 512 | 0.463 | 0.457 | 0.518 | 0.061 |

## H2 · Mechanism recovery

![mechanism](../figures/fig2_mechanism_heatmap.png)

| llm_model | quantity | L1_mean_R | B3_mean_R | L1_found | L1_found_ge | p_mwu | p_holm |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b | P | 0.921 | 0.933 | 4 | 4 | 0.041 | 0.124 |
| qwen3.5:9b | abs_log_P_P0 | 0.563 | 0.559 | 0 | 0 | 0.041 | 0.124 |
| qwen3.5:9b | S_norm | 0.899 | 0.896 | 0 | 0 | 0.621 | 0.621 |
| qwen3.5:9b | dT | 0.748 | 0.431 | 0 | 0 | 0.030 | 0.122 |
| gemma4:latest | P | 0.979 | 0.933 | 3 | 3 | 0.131 | 0.392 |
| gemma4:latest | abs_log_P_P0 | 0.608 | 0.559 | 0 | 0 | 0.131 | 0.392 |
| gemma4:latest | S_norm | 0.906 | 0.896 | 1 | 1 | 0.281 | 0.392 |
| gemma4:latest | dT | 0.911 | 0.431 | 0 | 0 | 0.016 | 0.064 |
| gemma3:4b | P | 1.000 | 0.933 | 5 | 5 | 0.001 | 0.005 |
| gemma3:4b | abs_log_P_P0 | 0.630 | 0.559 | 0 | 0 | 0.001 | 0.005 |
| gemma3:4b | S_norm | 0.950 | 0.896 | 1 | 1 | 0.081 | 0.081 |
| gemma3:4b | dT | 1.000 | 0.431 | 0 | 0 | 0.003 | 0.007 |

Threshold fingerprint: 0 of 395 valid formulas (0 of 472 formulas) contain a generator constant (`reports/mechanism.md`).

## H3 · Counterfactual twin (Step 2.3)

Shift s = 0.10; HDF balance t = +0.0005; failure rate 0.0313 → 0.0315;
204 rows change label. Details: `reports/counterfactual.md`.

![memorization](../figures/fig3_memorization.png)

| llm_model | condition | n | ratio_original | ratio_shifted | G_original | G_shifted | M | M_lo | M_hi | ratio_drop | ratio_drop_lo | ratio_drop_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:9b | L1 | 512 | 0.633 | 0.805 | 0.170 | 0.373 | -1.192 | -2.806 | -0.524 | -0.173 | -0.208 | -0.141 |
| qwen3.5:9b | L1 | 7000 | 1.051 | 1.089 | 2.301 | -0.578 | 1.251 | -1.049 | 5.560 | -0.038 | -0.089 | 0.011 |
| qwen3.5:9b | L2 | 512 | 0.616 | 0.783 | 0.131 | 0.302 | -1.297 | -3.905 | -0.470 | -0.168 | -0.197 | -0.138 |
| qwen3.5:9b | L2 | 7000 | 0.986 | 1.089 | 0.638 | -0.577 | 1.904 | -24.546 | 31.072 | -0.103 | -0.173 | -0.043 |
| qwen3.5:9b | L3 | 512 | 0.583 | 0.732 | 0.058 | 0.137 | -1.382 | -9.029 | 8.689 | -0.149 | -0.189 | -0.115 |
| qwen3.5:9b | L3 | 7000 | 0.982 | 1.060 | 0.528 | -0.071 | 1.135 | -11.970 | 17.132 | -0.079 | -0.146 | -0.018 |
| qwen3.5:9b | L4 | 512 | 0.632 | 0.828 | 0.168 | 0.445 | -1.642 | -2.959 | -0.937 | -0.196 | -0.229 | -0.164 |
| qwen3.5:9b | L4 | 7000 | 1.030 | 1.081 | 1.757 | -0.439 | 1.250 | -2.849 | 6.105 | -0.051 | -0.113 | 0.004 |
|  | B2 | 512 | 0.592 | 0.688 | 0.078 | -0.004 | 1.054 | -2.872 | 5.124 | -0.096 | -0.135 | -0.059 |
|  | B2 | 7000 | 1.023 | 1.058 | 1.594 | -0.029 | 1.018 | -0.121 | 2.279 | -0.035 | -0.091 | 0.019 |
| gemma4:latest | L1 | 512 | 0.654 | 0.815 | 0.219 | 0.406 | -0.857 | -1.964 | -0.346 | -0.161 | -0.196 | -0.128 |
| gemma4:latest | L1 | 7000 | 1.053 | 1.107 | 2.364 | -0.900 | 1.381 | -3.144 | 7.275 | -0.053 | -0.106 | -0.009 |
| gemma4:latest | L2 | 512 | 0.638 | 0.812 | 0.183 | 0.395 | -1.164 | -2.374 | -0.486 | -0.174 | -0.212 | -0.135 |
| gemma4:latest | L2 | 7000 | 1.032 | 1.106 | 1.825 | -0.884 | 1.484 | -3.681 | 7.545 | -0.074 | -0.131 | -0.023 |
| gemma4:latest | L3 | 512 | 0.557 | 0.686 | -1.81e-04 | -0.009 | -48.360 | -11.886 | 14.881 | -0.129 | -0.156 | -0.102 |
| gemma4:latest | L3 | 7000 | 0.988 | 1.041 | 0.685 | 0.264 | 0.614 | -7.242 | 10.342 | -0.054 | -0.124 | 0.013 |
| gemma4:latest | L4 | 512 | 0.656 | 0.850 | 0.224 | 0.516 | -1.308 | -2.484 | -0.648 | -0.193 | -0.236 | -0.151 |
| gemma4:latest | L4 | 7000 | 1.065 | 1.109 | 2.662 | -0.938 | 1.352 | -2.020 | 5.784 | -0.044 | -0.092 | -0.001 |
| gemma3:4b | L1 | 512 | 0.697 | 0.864 | 0.315 | 0.561 | -0.781 | -1.455 | -0.314 | -0.167 | -0.210 | -0.120 |
| gemma3:4b | L1 | 7000 | 1.091 | 1.117 | 3.334 | -1.088 | 1.326 | -2.648 | 6.516 | -0.026 | -0.069 | 0.012 |
| gemma3:4b | L2 | 512 | 0.679 | 0.859 | 0.275 | 0.546 | -0.985 | -1.890 | -0.492 | -0.180 | -0.223 | -0.140 |
| gemma3:4b | L2 | 7000 | 1.063 | 1.110 | 2.623 | -0.958 | 1.365 | -6.330 | 6.135 | -0.047 | -0.104 | 0.003 |
| gemma3:4b | L3 | 512 | 0.534 | 0.660 | -0.053 | -0.095 | -0.806 | -6.009 | 0.835 | -0.126 | -0.147 | -0.105 |
| gemma3:4b | L3 | 7000 | 0.959 | 1.029 | -0.055 | 0.485 | 9.746 | -54.969 | 49.126 | -0.070 | -0.149 | 0.001 |
| gemma3:4b | L4 | 512 | 0.680 | 0.849 | 0.277 | 0.515 | -0.856 | -1.722 | -0.354 | -0.169 | -0.213 | -0.124 |
| gemma3:4b | L4 | 7000 | 1.077 | 1.116 | 2.977 | -1.073 | 1.361 | -2.451 | 6.727 | -0.039 | -0.084 | 6.46e-04 |

## H4 · Shift L+M → H and block control (Step 2.4)

| condition | llm_model | model | pr_main | pr_H | retention | retention_lo | retention_hi | effect_vs_floor | effect_lo | effect_hi | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 |  | LR | 0.504 | 0.304 | 0.603 | 0.255 | 1.066 | 0.000 | 0.000 | 0.000 |  |
| B1 |  | GBDT | 0.790 | 0.645 | 0.817 | 0.539 | 1.079 | 0.000 | 0.000 | 0.000 |  |
| B2 |  | LR | 0.552 | 0.397 | 0.720 | 0.366 | 1.134 | 0.117 | -0.061 | 0.318 |  |
| B2 |  | GBDT | 0.813 | 0.696 | 0.856 | 0.601 | 1.084 | 0.039 | -0.067 | 0.162 |  |
| oracle |  | LR | 0.839 | 0.674 | 0.803 | 0.547 | 1.057 | 0.200 | -0.172 | 0.540 | 0.594 |
| oracle |  | GBDT | 0.839 | 0.674 | 0.803 | 0.547 | 1.057 | -0.014 | -0.200 | 0.197 | 0.815 |
| L2 | qwen3.5:9b | LR | 0.538 | 0.391 | 0.726 | 0.375 | 1.144 | 0.124 | -0.041 | 0.340 | 0.288 |
| L2 | qwen3.5:9b | GBDT | 0.805 | 0.692 | 0.859 | 0.602 | 1.093 | 0.042 | -0.044 | 0.149 | 0.344 |
| L2 | gemma4:latest | LR | 0.515 | 0.350 | 0.679 | 0.329 | 1.113 | 0.077 | -0.034 | 0.209 | 0.352 |
| L2 | gemma4:latest | GBDT | 0.829 | 0.706 | 0.852 | 0.610 | 1.078 | 0.035 | -0.065 | 0.151 | 0.535 |
| L2 | gemma3:4b | LR | 0.527 | 0.385 | 0.731 | 0.369 | 1.166 | 0.129 | -0.032 | 0.327 | 0.228 |
| L2 | gemma3:4b | GBDT | 0.841 | 0.721 | 0.858 | 0.630 | 1.061 | 0.041 | -0.076 | 0.162 | 0.517 |

Block split (UDI order) vs stratified, full training set:

| condition | llm_model | model | pr_stratified | pr_block | diff | diff_lo | diff_hi |
|---|---|---|---|---|---|---|---|
| B0 |  | LR | 0.504 | 0.418 | -0.086 | -0.244 | 0.085 |
| B1 |  | GBDT | 0.790 | 0.708 | -0.082 | -0.217 | 0.045 |
| B2 |  | LR | 0.552 | 0.452 | -0.100 | -0.263 | 0.061 |
| B2 |  | GBDT | 0.813 | 0.787 | -0.026 | -0.141 | 0.080 |
| oracle |  | LR | 0.839 | 0.743 | -0.096 | -0.232 | 0.029 |
| oracle |  | GBDT | 0.839 | 0.743 | -0.096 | -0.232 | 0.029 |
| L2 | qwen3.5:9b | LR | 0.538 | 0.456 | -0.083 | -0.243 | 0.081 |
| L2 | qwen3.5:9b | GBDT | 0.805 | 0.721 | -0.084 | -0.214 | 0.037 |
| L2 | gemma4:latest | LR | 0.515 | 0.449 | -0.066 | -0.234 | 0.103 |
| L2 | gemma4:latest | GBDT | 0.829 | 0.680 | -0.149 | -0.322 | 0.007 |
| L2 | gemma3:4b | LR | 0.527 | 0.437 | -0.090 | -0.247 | 0.076 |
| L2 | gemma3:4b | GBDT | 0.841 | 0.685 | -0.155 | -0.325 | -0.004 |

## Mode-wise recall (n = 512)

![mode recall](../figures/fig4_mode_recall.png)

## Phase 2 deliverables (guide §16.1)

- [x] Fixed test set and seed indices on disk (`splits/`)
- [x] Oracle, B0–B3, L1–L4 learning-curve table (`results/main.csv`, Fig. 1)
- [x] Contamination probe result (Step 1.4, `reports/probe.md`)
- [x] Mechanism heat map (Fig. 2, `reports/mechanism.md`)
- [x] Shifted-copy result (Fig. 3, `reports/counterfactual.md`)
- [x] Shift result with bootstrap CI (`reports/shift.md`)
- [x] Paired tests + Holm (`results/stats_pairs.csv`)
- [x] H1–H4 paragraph (`docs/step-2.5-results-reading.md`)
