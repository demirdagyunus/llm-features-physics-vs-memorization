# Phase 4 · E7: row-level memorization: implementation and result

Design fixed beforehand: [`phase4-e7-design.md`](phase4-e7-design.md) (prereg A15). Files: [`e7_rows.py`](../e7_rows.py) → `data/twin_seed0_ai4i_format.csv`, `llm_cache/e7_*.json` (848 answers), [`results/e7_answers.csv`](../results/e7_answers.csv), [`results/e7_tests.csv`](../results/e7_tests.csv), [`results/e7_chance.csv`](../results/e7_chance.csv), [`reports/e7.md`](../reports/e7.md).

## Implementation notes
- As designed. All 848 requests were answered; every answer contained the expected number of CSV rows or values (one DeepSeek feature answer had no number). API cost 0.48 USD.
- The twin CSV writes all temperatures with one decimal; the real file sometimes drops a trailing `.0` (e.g. `309`). The difference affects only the formatting of the predictable fields, not rpm/torque.

## Result

**Preregistered verdict (A15): no model shows row memorization.** For all 8 models and all 3 tests, real hits ≤ 3 and Holm p ≥ 0.34 against the twin control. Row completion at random positions and feature completion of the rotational speed give 0–1 hits per 25 for every model, on both files. That is chance level: a single exact rpm by chance has p ≈ 0.11 over 25 trials.

**Exploratory, not preregistered, and important:** Claude Sonnet 4.5 reproduced **rows 6, 7 and 8 of the file** (the continuation of the first 5 rows) with the exact rotational speed, torque and tool wear (1425/41.9/11, 1558/42.4/14, 1527/40.2/16). It got the Product ID of row 6 wrong. The twin control has too few trials to resolve this (3/15 vs 0/15, Fisher p = 0.11). Under a chance model, a guess that does not recall the row matches rpm and torque with probability ≤ 0.0004 (the most frequent pair in the file), so 3 hits in 15 has p ≈ 3 × 10⁻⁸. These are the rows shown by `df.head(10)` in countless notebooks, the same pattern Bordt et al. report for the header test. From row 9 on, and at k = 10 and 25, Claude's continuation is plausible but invented. Claude remembers the head of the file, not the dataset.

## Contribution K1: what each model knows and uses

| model | rows known (E7) | rules known (probe, Step 1.4 / E4) | rules used in features (fingerprint; excess drop, Step 3.2 / E4) |
|---|---|---|---|
| qwen3.5:9b, gemma4, gemma3:4b | no | no (0–0.2/7) | no (0 %; no drop) |
| Qwen2.5-Coder-32B | no | no (0.2/7) | no (0 %; no drop) |
| Llama 3.3 70B | no | no (0–0.2/7) | no (0 %; no drop) |
| DeepSeek V3 | no | partly (B: 1.6/7, names AI4I) | no (0 %; no drop) |
| GPT-4.1 | no | names AI4I, no constants (0.2/7) | no constants; one borderline excess drop (L2 LR +0.04, Holm p = 0.049) |
| **Claude Sonnet 4.5** | **file head only (rows 6–8; exploratory)** | **yes (6.2/7, units, names AI4I)** | **no (0 %; no drop)** |

## Reading
1. **Row and rule memorization are different things,** and both are different from use. The model with the strongest contamination knows the published rules and a few head rows. It uses neither when asked to engineer features from the column names.
2. Row tests à la Bordt would not have revealed Claude's rule knowledge at the preregistered resolution (only 3 head rows, no random rows). The rule probe found it immediately. This supports the paper's point that rule-level contamination needs its own test.
3. For the main question, whether the AI4I gains are recall, the answer is unchanged: no, for all eight models.
