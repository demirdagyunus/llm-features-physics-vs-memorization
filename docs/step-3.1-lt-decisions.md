# Step 3.1: Learned-threshold conditions (LT, LTf): implementation and result

Design fixed beforehand: [`phase3-design.md`](phase3-design.md) (prereg A11). Files: [`lt.py`](../lt.py), [`learned_threshold.py`](../learned_threshold.py) → [`results/lt.csv`](../results/lt.csv), [`results/lt_pairs.csv`](../results/lt_pairs.csv), [`reports/learned_threshold.md`](../reports/learned_threshold.md).

## Implementation notes
- Exactly as designed: LT = P, |log(P/P0)|, S_norm, ΔT; LTf = P (low and high hinge), wear·torque, ΔT. Thresholds and directions are chosen by inner CV on the training cell only; the test set is touched once.
- **Limitation of the fixed design, seen in the output:** the candidate thresholds are the 5–95 % training quantiles. The published power limits lie in the tails (P < 3500 W is about the 0.3 % quantile, P > 9000 W about the 99.4 %), so the hinges cannot sit at the true edges. On the full pool the chosen thresholds are P 8,038 W (low side!), |log| 0.375 (true 0.472), S_norm 0.82 (true 1), ΔT 9 K "hi". LT/LTf are therefore a *conservative* version of "knowing the form and learning the threshold".

## Result (mean PR-AUC; full table in the report)

| | n=64 | 128 | 256 | 512 | full |
|---|---:|---:|---:|---:|---:|
| B0 (LR) | 0.297 | 0.312 | 0.399 | 0.445 | 0.504 |
| LT (LR) | 0.326 | 0.370 | 0.533 | 0.550 | 0.686 |
| LTf (LR) | 0.316 | 0.358 | 0.483 | 0.520 | 0.664 |
| L2 (LR, best of 3 LLMs) | 0.306 | 0.334 | 0.430 | 0.469 | 0.538 |
| B1 (GBDT) | 0.218 | 0.266 | 0.340 | 0.462 | 0.790 |
| LT (GBDT) | 0.247 | 0.358 | 0.559 | 0.715 | 0.883 |
| LTf (GBDT) | 0.264 | 0.342 | 0.484 | 0.648 | 0.871 |
| L2 (GBDT, best of 3 LLMs) | 0.246 | 0.309 | 0.424 | 0.572 | 0.841 |

- LT − B0 (LR): +0.13 at n = 256 and +0.10 at n = 512 (Holm p < 1e-4). This is close to H1's +0.15 but not over it. LTf, which uses no published constant, still adds +0.08.
- LT − B1 (GBDT): +0.22 at n = 256 and +0.25 at n = 512. LTf: +0.14 and +0.19.
- **L2 is below LTf for every LLM model at n ≥ 256, with both learners** (Holm-significant; GBDT n = 512: −0.08 to −0.13; LR: −0.05 to −0.10). A correct, constant-free physics prior is worth 2–3× what the LLM features give.

## Where the LTf − L2 gap comes from (post hoc check, 25 Nov 2026)

The first version of this page said the gap was the two-sided power band and the AND structure of HDF, and that the missing LR gain was "missing forms, not unknown thresholds". LTf contains neither the band edges nor the HDF AND, so that could not be the reason. [`lt_ablation.py`](../lt_ablation.py) (post hoc, recorded as exploratory in prereg A12; section at the end of `reports/learned_threshold.md`) checks it, n = 256/512:

- **LR: the gain is in the learned thresholds, not in the forms.** Raw + P, wear·torque, ΔT as plain columns gives 0.396/0.434, equal to B0 (0.399/0.445; difference −0.003/−0.011). The hinges at learned thresholds on the same forms add +0.087/+0.086 (Holm p < 0.01). The LLMs did propose these forms (R(P) ≈ 0.9–1, Step 2.2), but without usable thresholds, so LR cannot use them. Corrected reading: the missing LR gain is **missing thresholds, which can be learned from data on the right forms**; it does not need the published constants.
- **GBDT: the gap is inexact forms, not dilution.** Adding the 3 exact LTf forms to each L2 sample lifts GBDT by +0.07 to +0.10 at n = 512 and brings it to within 0.005–0.026 of LTf (at n = 512 n.s. for both gemma models after Holm; qwen3.5:9b still −0.026). The LLM sets usually contain close variants, not the exact forms: of the 30 L1/L2 samples, P is exact in 14, ΔT in 17, wear·torque in 2, and all three in 1. Wear·torque alone is worth +0.05 to GBDT (LTf vs raw + P + ΔT, n = 512).
- Pilot question (guide §13, finding 1): threshold knowledge matters for LR, and a threshold learned from 512 labelled rows on the right form already gives most of it.
