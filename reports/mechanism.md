# Step 2.2: Mechanism recovery and threshold fingerprint

Produced by `mechanism.py`. Rules: prereg §5, §6 (H2) and deviation 9; guide §6.7, §12.

R(g) = max over a sample's valid features of |Spearman(f, g)| on all 10,000 rows (no labels).
Oracle check: R = 1 for all four quantities (passed).

B3 95th percentiles (20 recipes): P 0.979, |log(P/P0)| 0.608, S_norm 0.997, ΔT 1.000.
A quantity is **found** if R ≥ 0.95 and R > the B3 95th percentile (prereg rule, strict).

**Property of the rule:** 2 of the 20 B3 recipes contain `process - air` itself, so the B3 95th percentile for ΔT is 1.000 and the strict rule can never mark ΔT as found, even for a sample with R = 1. The column "≥" is a sensitivity count (not preregistered) in which a tie with the percentile counts as found.

## R by model and condition (mean ± sd over 5 samples; found count, strict rule; found count with ≥)

| model | cond | P | |log(P/P0)| | S_norm | ΔT |
|---|---|---|---|---|---|
| qwen3.5:9b | L1 | 0.92 ± 0.18 (4/5; ≥: 4/5) | 0.56 ± 0.15 (0/5; ≥: 0/5) | 0.90 ± 0.07 (0/5; ≥: 0/5) | 0.75 ± 0.29 (0/5; ≥: 0/5) |
| qwen3.5:9b | L2 | 0.96 ± 0.02 (1/5; ≥: 1/5) | 0.60 ± 0.04 (0/5; ≥: 0/5) | 0.84 ± 0.21 (0/5; ≥: 0/5) | 0.69 ± 0.41 (0/5; ≥: 0/5) |
| qwen3.5:9b | L3 | 0.87 ± 0.06 (0/5; ≥: 0/5) | 0.53 ± 0.10 (0/5; ≥: 0/5) | 0.91 ± 0.06 (0/5; ≥: 0/5) | 0.81 ± 0.17 (0/5; ≥: 0/5) |
| qwen3.5:9b | L4 | 0.94 ± 0.02 (0/5; ≥: 0/5) | 0.57 ± 0.02 (0/5; ≥: 0/5) | 0.82 ± 0.28 (0/5; ≥: 0/5) | 0.92 ± 0.12 (0/5; ≥: 0/5) |
| gemma4:latest | L1 | 0.98 ± 0.03 (3/5; ≥: 3/5) | 0.61 ± 0.03 (0/5; ≥: 0/5) | 0.91 ± 0.11 (1/5; ≥: 1/5) | 0.91 ± 0.20 (0/5; ≥: 0/5) |
| gemma4:latest | L2 | 0.92 ± 0.11 (1/5; ≥: 1/5) | 0.56 ± 0.09 (0/5; ≥: 0/5) | 0.91 ± 0.14 (0/5; ≥: 0/5) | 0.90 ± 0.22 (0/5; ≥: 0/5) |
| gemma4:latest | L3 | 0.87 ± 0.08 (1/5; ≥: 1/5) | 0.49 ± 0.08 (0/5; ≥: 0/5) | 0.89 ± 0.12 (2/5; ≥: 2/5) | 0.56 ± 0.18 (0/5; ≥: 0/5) |
| gemma4:latest | L4 | 0.97 ± 0.03 (2/5; ≥: 2/5) | 0.60 ± 0.03 (0/5; ≥: 0/5) | 0.83 ± 0.18 (0/5; ≥: 0/5) | 1.00 ± 0.00 (0/5; ≥: 0/5) |
| gemma3:4b | L1 | 1.00 ± 0.00 (5/5; ≥: 5/5) | 0.63 ± 0.00 (0/5; ≥: 0/5) | 0.95 ± 0.06 (1/5; ≥: 1/5) | 1.00 ± 0.00 (0/5; ≥: 0/5) |
| gemma3:4b | L2 | 0.98 ± 0.03 (2/5; ≥: 2/5) | 0.60 ± 0.03 (0/5; ≥: 0/5) | 0.93 ± 0.05 (0/5; ≥: 0/5) | 1.00 ± 0.00 (0/5; ≥: 0/5) |
| gemma3:4b | L3 | 0.86 ± 0.06 (0/5; ≥: 0/5) | 0.48 ± 0.07 (0/5; ≥: 0/5) | 0.94 ± 0.02 (0/5; ≥: 0/5) | 0.67 ± 0.00 (0/5; ≥: 0/5) |
| gemma3:4b | L4 | 0.95 ± 0.08 (3/5; ≥: 3/5) | 0.58 ± 0.08 (0/5; ≥: 0/5) | 0.78 ± 0.26 (0/5; ≥: 0/5) | 1.00 ± 0.00 (0/5; ≥: 0/5) |
| B3 (20 recipes) | - | 0.93 ± 0.08 (15/20 ≥ 0.95) | 0.56 ± 0.08 (0/20 ≥ 0.95) | 0.90 ± 0.14 (4/20 ≥ 0.95) | 0.43 ± 0.33 (3/20 ≥ 0.95) |

## H2 test: L1 vs B3 (one-sided Mann-Whitney, Holm over 4 quantities per model)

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

## Prereg prediction (H2)

P and ΔT found in ≥ 3 of 5 L1 samples; S_norm and |log(P/P0)| found less often than P.

| llm_model | P_found>=3 | dT_found>=3 | S_norm<P | abslog<P |
|---|---|---|---|---|
| qwen3.5:9b | True | False | True | True |
| gemma4:latest | True | False | True | True |
| gemma3:4b | True | False | True | True |

## Threshold fingerprint (prereg §5)

| llm_model | condition | formulas | valid | fp_valid | fp_all | with_constant_valid | fp_rate_valid |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b | L1 | 38 | 27 | 0 | 0 | 7 | 0.000 |
| qwen3.5:9b | L2 | 36 | 31 | 0 | 0 | 12 | 0.000 |
| qwen3.5:9b | L3 | 40 | 33 | 0 | 0 | 5 | 0.000 |
| qwen3.5:9b | L4 | 38 | 25 | 0 | 0 | 7 | 0.000 |
| gemma4:latest | L1 | 40 | 33 | 0 | 0 | 24 | 0.000 |
| gemma4:latest | L2 | 40 | 38 | 0 | 0 | 30 | 0.000 |
| gemma4:latest | L3 | 40 | 35 | 0 | 0 | 12 | 0.000 |
| gemma4:latest | L4 | 40 | 34 | 0 | 0 | 20 | 0.000 |
| gemma3:4b | L1 | 40 | 34 | 0 | 0 | 6 | 0.000 |
| gemma3:4b | L2 | 40 | 38 | 0 | 0 | 13 | 0.000 |
| gemma3:4b | L3 | 40 | 35 | 0 | 0 | 0 | 0.000 |
| gemma3:4b | L4 | 40 | 32 | 0 | 0 | 2 | 0.000 |

Overall: 0 of 395 valid formulas and 0 of 472 formulas (valid or not) contain a generator constant.

Most frequent constants in valid formulas: 1 (49), 50 (17), 100 (15), 10 (15), 1e-06 (13), 1000 (12), 300 (8), 1400 (8), 1500 (7), 310 (6), 40 (5), 150 (5), 0.001 (5), 500 (4), 0 (4).

## How to read

- Low R together with a high fingerprint rate would mean "physics found, but turned into a threshold" (guide §6.7 blind spot).
- Low R with a fingerprint rate near zero means the quantity was not proposed.

Per sample: `results/mechanism.csv` (best feature per quantity), `results/fingerprint.csv`.
