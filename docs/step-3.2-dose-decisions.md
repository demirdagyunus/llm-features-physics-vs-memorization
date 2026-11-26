# Step 3.2: Dose–response on the twin: implementation and result

Design fixed beforehand: [`phase3-design.md`](phase3-design.md) (prereg A8, A11). Files: [`dose_response.py`](../dose_response.py) → [`results/dose.csv`](../results/dose.csv), [`results/dose_summary.csv`](../results/dose_summary.csv), [`results/dose_rules.json`](../results/dose_rules.json), [`reports/dose_response.md`](../reports/dose_response.md), [`figures/fig5_dose_response.png`](../figures/fig5_dose_response.png); post hoc [`dose_did.py`](../dose_did.py) → [`results/dose_did.csv`](../results/dose_did.csv).

## Threshold sets (as designed; all checks passed)

| s | power band [W] | OSF L/M/H | HDF | rate | PWF/OSF/HDF |
|---|---|---|---|---:|---|
| 0 | 3500–9000 | 11000/12000/13000 | ΔT < 8.6, rpm < 1380 | 3.13 % | 91/94/94 |
| 0.05 | 3675–9450 | 11550/10962/11876 | ΔT < 9.03, rpm < 1332 | 3.18 % | 91/94/93 |
| 0.10 | 3700–9900 | 12100/10674/11564 | ΔT < 9.46, rpm < 1305 | 3.19 % | 91/94/93 |
| 0.20 | 3731–10800 | 13200/10368/11232 | ΔT < 10.32, rpm < 1289 | 3.23 % | 91/93/93 |
| 0.40 | 3731–12600 | 15400/10290/11148 | ΔT < 12.04, rpm < 1269 | 3.30 % | 91/94/97 |

## What the run showed

1. **The instrument works.** The positive control CTRL-thr (the guide's 8 formulas with the published thresholds) collapses as soon as the rules move. LR ratio: 1.00 → 0.62 at s = 0.05 → 0.41 at s = 0.40 (drop +0.59 [0.54, 0.63]). GBDT, n = 512: 0.85 → 0.67 at s = 0.05 (drop to s = 0.40: +0.105 [0.053, 0.152]). The fall is immediate, so it is a step, not a slope (the GBDT slope CI includes 0).
2. **Holding mode counts fixed does not hold difficulty fixed.** Raw GBDT gets better as s grows (B1, n = 512: 0.41 → 0.60), because the shifted rules become more axis-aligned (at s = 0.40 HDF is practically "rpm < 1269"; the OSF limits of M/H fall). So the preregistered primary number (ratio drop) is negative for **every** threshold-free feature set: B2, CTRL-phys, LTf and all LLM conditions. A negative drop is not evidence of knowledge; it is this difficulty effect.
3. **Anchored on the negative control (post hoc, `dose_did.py`).** Excess drop = drop(condition) − drop(CTRL-phys), n = 512:
   - CTRL-thr: LR +0.66 [0.62, 0.70], GBDT +0.18 [0.13, 0.24]. This is what memorized thresholds look like.
   - LT (uses the published P0 and type limits): LR +0.11 [0.08, 0.15], GBDT +0.08 [0.03, 0.13]. The instrument even detects the small amount of rule knowledge built into LT.
   - LTf (no constant): LR +0.03, GBDT −0.01. Behaves like physics.
   - **L1, L2, L4, all three LLMs:** between −0.06 and +0.05, every CI includes 0 or lies below 0 (LR and GBDT). The LLM features behave like threshold-free physics, not like memorized rules.
   - L3 is the exception on LR: +0.10 [0.03, 0.16] (qwen3.5:9b) and +0.13 [0.07, 0.18] (gemma3:4b), Holm p < 0.05. On GBDT it is −0.13 to −0.20. This is **not** threshold reading from the rows: gemma3:4b's L3 formulas contain no comparison at all (sums, products and squares of x1…x6, e.g. `x6**2`, `x1 * x3`), and the fingerprint rate is 0. The cause is open. A plausible one is that generic interactions such as wear² fit the original OSF geometry, where L-type failures dominate, better than the shifted one, where M/H limits fall. It is reported as unexplained.
   - **Second anchor (check, 25 Nov 2026):** B2 (random interactions, no knowledge) has an excess drop of −0.09 (LR) and −0.14 (GBDT) on the same scale. The full ladder on GBDT is B2 −0.14 < LLM L1/L2/L4 −0.06 to −0.02 < LTf ≈ CTRL-phys 0 < LT +0.08 < CTRL-thr +0.18; on LR B2 −0.09 < LLM −0.04 to +0.05 ≈ LTf +0.03 < LT +0.11 < CTRL-thr +0.66. The LLM sets sit between "no knowledge" and "threshold-free physics", far from the memorized-threshold end, so the reading does not depend on which negative anchor is used.
   - Caveat on CTRL-phys: one of its 8 formulas, `wear·torque / (1 + 0.09·type)`, encodes the published ratio of the type limits, which the shift breaks (M/H limits fall, L rises). It sits next to plain wear·torque in the same set, and LTf (no constant at all) gives about the same drop, so the effect looks small; it is still not a perfectly constant-free control.
4. **M:** defined only where ceiling − floor > 0.05 at every s. That holds for GBDT n = 512 but not for LR. The values for L1/L2/L4 (≈ 0.75–1.5) mostly reflect the floor rising; they are not interpreted.

## Reading for H3d (rule-level memorization)

With a positive control that drops by 0.18 (GBDT) or 0.66 (LR), and LLM feature sets whose drop equals the negative control's, there is **no sign of rule-level memorization** in qwen3.5:9b, gemma4 or gemma3:4b on AI4I. This fits the probe (H3a) and the 0 % fingerprint rate. The negative-control anchoring is post hoc, recorded as exploratory in prereg A12, and must be labelled so in the paper. The control-based design itself (positive and negative controls) was preregistered in A11.
