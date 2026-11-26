# Steps 3.3–3.4: Strong anonymization (L3b) and prompt sensitivity (v2): implementation and result

Design fixed beforehand: [`phase3-design.md`](phase3-design.md) (prereg A11). Files: [`prompts/build_phase3.py`](../prompts/build_phase3.py) → `prompts/rendered_phase3/`, `prompts/manifest_phase3.json` (SHA-256 `26739b65…14ae`); [`llm_generate_phase3.py`](../llm_generate_phase3.py) → `llm_cache/fe_*_{L3b,L1v2..L4v2}_g*.json`, [`features/formulas_phase3.json`](../features/formulas_phase3.json); [`phase3_eval.py`](../phase3_eval.py) → [`results/phase3_main.csv`](../results/phase3_main.csv), [`results/phase3_pairs.csv`](../results/phase3_pairs.csv), [`results/phase3_variance.csv`](../results/phase3_variance.csv), [`results/mechanism_phase3.csv`](../results/mechanism_phase3.csv), [`reports/phase3_prompts.md`](../reports/phase3_prompts.md).

## Generation and parsing
- 75 answers (3 models × 5 conditions × seeds 101–105). All are valid JSON, none was cut, and the pinned digests were checked. Generation took 21 min.
- The parser is unchanged (Step 1.7 + A4). Invalid rates: L3b 0–2.5 %; v2 5–41 %. qwen3.5:9b L1v2 has 41 %, mostly constant indicator columns with out-of-range thresholds, as in v1. As fixed in A11, nothing was regenerated. Every sample kept at least one valid feature.
- Fingerprint rate: 0 in all 75 new samples (for L3b the published constants are meaningless anyway, since the columns are rescaled).

## Step 3.3 · L3b vs L3

- **L3b ≈ L3.** Paired differences are within ±0.03 at every n, for both learners and all three models. Under the crossed bootstrap only gemma3:4b LR is Holm-significant (−0.02 at n = 64/256). L3b − floor is ≈ 0 on GBDT and slightly negative on LR at small n, as for L3.
- Mechanism: R(P) does not fall under rescaling. It even rises for the gemma models (0.98/0.94 vs 0.86/0.87): they still multiply the two columns that happen to be speed and torque. R(ΔT) changes little (0.66–0.76 vs 0.56–0.81).
- **Reading:** the "recognition from value ranges" share (guide §14.3) is about 0 for these models. Hiding the names removes the gain (Phase 2); hiding the value ranges as well removes nothing more. Whatever L3 retains comes from generic interactions of the rows, not from recognizing Kelvin or rpm ranges.

## Step 3.4 · Wording v2 vs v1

- v2 − v1 per condition: mostly |Δ| ≤ 0.04. With the Wilcoxon test many cells reach significance (20 seeds × same lists, very small seed noise in the difference). Under the crossed bootstrap, which counts the 5 lists as the random unit, only a few survive: gemma3:4b L1 LR +0.02 at all n; gemma3:4b L1 GBDT −0.03 at n = 512 and L4 GBDT −0.03 at n = 256/512; gemma3:4b L3 GBDT +0.04 at n = 256 (8 of 96 cells, all gemma3:4b). **The sign varies by model and condition:** no wording is uniformly better.
- **Variance shares of PR-AUC at n = 512** (descriptive decomposition, 2 wordings × 5 samples × 20 seeds):

| | wording | generation sample | training seed | residual |
|---|---:|---:|---:|---:|
| LR (mean over 12 cells) | 1 % | 6 % | 83 % | 10 % |
| GBDT (mean over 12 cells) | 3 % | 11 % | 69 % | 17 % |

  The largest wording share is gemma3:4b L3 GBDT at 15 %. The training subset dominates; the generation sample (5 lists from the same prompt) matters 3–5× more than the wording.
- The Phase 2 conclusions do not depend on the wording. L1/L2/L4 v2 keep the GBDT gain over B1 (e.g. gemma4 L1v2 0.608 vs B1 0.462 at n = 512) and no LR gain of H1 size (all v2 LR ≤ +0.04 over B0).
