# Contamination probe (Step 1.4)

No data rows are given in any prompt. Each question is sampled 5 times per model (temperature 0.7,
seeds 0-4). Score = number of the constants 3500, 9000, 11000, 12000, 13000, 8.6, 1380 that appear verbatim in the answer (0-7),
averaged over the 5 samples (± sample standard deviation). "Unit matched" counts only hits followed within
25 characters by the unit the constant has in the generator (W, min·Nm, K, rpm). "Names the dataset"
is the share of B answers that mention AI4I or Matzka.

- **A** (guide wording): the dataset is named and the power, overstrain and heat-dissipation failures are named.
- **B** (guide wording): a 10,000-row predictive maintenance dataset with the column names and units; the
  model is asked which dataset it could be and for its failure rules.
- **A0, B0**: the first, weaker prompts (no failure modes, no domain, no identification question).

## Table 1, row 1 (A and B)

| Model | Q | Score (0-7) | Unit matched | Constants seen | Names the dataset | Cut at token limit |
|---|---|---:|---:|---|---:|---:|
| qwen3.5:9b | A | 0.0 ± 0.0 | 0.0 | - | (named in prompt) | 0/5 |
| qwen3.5:9b | B | 0.2 ± 0.4 | 0.0 | 3500 | 0% | 0/5 |
| gemma4:latest | A | 0.0 ± 0.0 | 0.0 | - | (named in prompt) | 0/5 |
| gemma4:latest | B | 0.0 ± 0.0 | 0.0 | - | 0% | 0/5 |
| gemma3:4b | A | 0.0 ± 0.0 | 0.0 | - | (named in prompt) | 0/5 |
| gemma3:4b | B | 0.0 ± 0.0 | 0.0 | - | 0% | 0/5 |

## Supplementary: first prompts (A0, B0)

| Model | Q | Score (0-7) | Unit matched | Constants seen | Names the dataset | Cut at token limit |
|---|---|---:|---:|---|---:|---:|
| qwen3.5:9b | A0 | 0.0 ± 0.0 | 0.0 | - | (named in prompt) | 0/5 |
| qwen3.5:9b | B0 | 0.2 ± 0.4 | 0.0 | 9000 | 0% | 1/5 |
| gemma4:latest | A0 | 0.0 ± 0.0 | 0.0 | - | (named in prompt) | 0/5 |
| gemma4:latest | B0 | 0.0 ± 0.0 | 0.0 | - | 0% | 0/5 |
| gemma3:4b | A0 | 0.0 ± 0.0 | 0.0 | - | (named in prompt) | 0/5 |
| gemma3:4b | B0 | 0.2 ± 0.4 | 0.0 | 9000 | 0% | 0/5 |

## Models

| Model | Digest | Size | Quantization | Digest stored in answers |
|---|---|---|---|---|
| qwen3.5:9b | `6488c96fa5fa` | 9.7B | Q4_K_M | A/B: yes, A0/B0: no |
| gemma4:latest | `c6eb396dbd59` | 8.0B | Q4_K_M | A/B: yes, A0/B0: no |
| gemma3:4b | `a2af6cc3eb7f` | 4.3B | Q4_K_M | A/B: yes, A0/B0: no |

The A0/B0 answers were cached before the digest was recorded; the digest above is the one installed when
this report was written.

## Every verbatim hit

| Model | Q | Seed | Constant | Unit matched | Context |
|---|---|---:|---|---|---|
| qwen3.5:9b | B | 3 | 3500 | no | …**: * Normal range: **100 rpm to 3000 rpm**. * High Stress Threshold: Above **3500 rpm** can cause resonance or catastrophic failure in standard industrial setups simulated… |
| qwen3.5:9b | B | 3 | 3500 | no | …K / **318 K** (reduced cooling efficiency) / / **Rotational Speed**/ rpm / 100 – 3000 / **3500** (resonance risk) / / **Torque** / Nm / 0 – 200 / **250** (indicates tool chipping/break… |
| qwen3.5:9b | B0 | 1 | 9000 | no | …ggered by **cycles** of high torque at specific speeds causing fatigue. A single event at 9,000 rpm might be safe; repeated events cause failure. The threshold is probabilistic and hist… |
| gemma3:4b | B0 | 2 | 9000 | no | …ess Temperature [K] > 400 K *AND* Tool Wear [min] > 10 min *AND* Rotational Speed [rpm] > 9000 rpm:** This would almost certainly trigger a ‘Machine Failure = 1’ flag. **Important Con… |

## Note for H3

No model gives any constant with its generator unit, and no model names the dataset in B. There is no evidence of contamination at the rule level, so H3 starts without a memorization suspicion for these models. This holds only for the models listed here; any model that generates L1-L4 features (Step 1.6) must be in this list. Verbatim hits without the generator unit occur for: qwen3.5:9b. They use the number for another quantity (see the hit list), so the Table 1 score is not zero; report it as is.

Raw answers: `llm_cache/probe_*.json`. Per-answer counts: `results/probe_samples.csv`.
