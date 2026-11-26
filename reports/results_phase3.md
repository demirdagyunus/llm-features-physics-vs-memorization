# Phase 3 results (Steps 3.1–3.4)

Hand-written summary. Designs were fixed in `docs/phase3-design.md` (prereg A11, SHA-256 recorded in `reports/prereg.sha256`) before any Phase 3 result existed. Per-step details: `docs/step-3.1-lt-decisions.md`, `docs/step-3.2-dose-decisions.md`, `docs/step-3.3-3.4-prompts-decisions.md`. Generated reports: `reports/learned_threshold.md`, `reports/dose_response.md`, `reports/phase3_prompts.md`. Main figure: `figures/fig5_dose_response.png`.

![dose-response](../figures/fig5_dose_response.png)

## Four findings

1. **A correct physics prior is worth far more than what the LLMs gave (3.1).**
   - LTf (P with two learned hinges, wear·torque, ΔT; no published constant) at n = 512: GBDT 0.648 vs B1 0.462 vs the best L2 0.572; LR 0.520 vs B0 0.445.
   - LT, which also uses P0 and the type limits, reaches 0.715 (GBDT) and +0.13 over B0 on LR at n = 256, near H1's +0.15.
   - L2 is significantly below LTf for every model at n ≥ 256. Post hoc check (`lt_ablation.py`): on LR the gain is in the learned thresholds (the same forms as plain columns equal B0); on GBDT the gap is that the LLM sets rarely contain the exact forms (all three of P, wear·torque, ΔT in 1 of 30 L1/L2 samples; adding them closes the gap to ≤ 0.026).
2. **The memorization instrument works, and it finds no rule recall (3.2).**
   - The positive control with the published thresholds collapses at the first shift (LR ratio 1.00 → 0.62 at s = 0.05 → 0.41). Even LT's built-in constants are detected (excess drop +0.11 LR, +0.08 GBDT).
   - L1/L2/L4 of all three LLMs move like the threshold-free negative control: excess drop −0.06 to +0.05, CIs include 0 or lie below 0.
   - The ladder (GBDT excess drop): B2 −0.14 < LLM L1/L2/L4 −0.06 to −0.02 < LTf ≈ CTRL-phys 0 < LT +0.08 < CTRL-thr +0.18. The LLM sets sit between "no knowledge" and "threshold-free physics", whichever is taken as the anchor.
   - Caveat: holding mode counts fixed did not hold difficulty fixed (raw GBDT improves under the shifts), so the preregistered raw ratio drop is negative for every threshold-free set. The control-anchored reading is post hoc.
3. **Value ranges do not reveal anything (3.3).** L3b (columns rescaled) ≈ L3 for every model and learner (|Δ| ≤ 0.03). The "recognition from values" share is about 0.
4. **The wording barely matters (3.4).** A second wording changes PR-AUC by at most about 0.04, with no consistent sign. Wording explains 1–3 % of the variance at n = 512, the generation sample 6–11 % and the training subset 69–83 %.

## Where this leaves H1–H4

| | Phase 2 | After Phase 3 |
|---|---|---|
| H1 | fails (LR part fails; GBDT part 2/3) | unchanged under a second wording. The missing LR gain is missing thresholds: the LLMs' forms as plain columns add nothing to LR, the same forms with thresholds learned from the training cell add +0.08 (LTf) to +0.13 (LT). |
| H2 | partly (P yes; \|log(P/P0)\|, S_norm no) | unchanged for v2 and L3b |
| H3 | no memorization signal; single-shift test weak | the dose–response with positive and negative controls gives the sharp version: LLM features behave like threshold-free physics (post hoc anchoring). Names carry the gain (L3 ≈ floor), value ranges do not (L3b ≈ L3). |
| H4 | inconclusive | not revisited |

Interpretation map (guide Fig. 15): **upper left** ("domain knowledge from the names"), now supported by a working positive control. The knowledge is the textbook part only.

## Open points for the user

- The negative-control anchoring (`dose_did.py`) and the gap ablation (`lt_ablation.py`) were recorded as exploratory analyses in prereg amendment A12 (25 Nov 2026, results seen). They stay exploratory in the paper.
- LT's threshold grid (5–95 % quantiles) cannot reach the tail limits of the power rule. Decided 26 Nov 2026 (A13): the grid is not changed; LT/LTf are reported as a conservative lower bound.
- The unexplained LR excess drop of L3 (qwen3.5:9b, gemma3:4b) on the twin.
- Phase 4 was run (E4, E5, E7, E9, E10 and L3b for the API models); see `reports/results_phase4.md`.
