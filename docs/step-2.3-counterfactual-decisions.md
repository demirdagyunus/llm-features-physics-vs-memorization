# Step 2.3: Decisions for the synthetic twin and the counterfactual test

Related files: [`twin.py`](../twin.py) → [`data/twin_seed0.csv`](../data/twin_seed0.csv), [`splits/twin_splits.json`](../splits/twin_splits.json), [`reports/twin_calibration.md`](../reports/twin_calibration.md); [`counterfactual.py`](../counterfactual.py) → [`results/counterfactual.csv`](../results/counterfactual.csv), [`results/counterfactual_summary.csv`](../results/counterfactual_summary.csv), [`results/counterfactual_rules.json`](../results/counterfactual_rules.json), [`reports/counterfactual.md`](../reports/counterfactual.md)

The twin (plan Step 1.2b) had not been built in Phase 1; it is a prerequisite of Step 2.3 and was done here.

## Twin (Step 1.2b)

### D1. Generation separated from labelling
`generate(seed)` gives the rows and the random TWF/RNF draws; `label(rows, rules)` applies PWF/OSF/HDF for any thresholds. A counterfactual twin is therefore the same rows with other thresholds: only the rule changes.

### D2. Calibration (changes seen only on marginals and mode counts, no model score)
The guide's generator as printed gives PWF 130 (real 95), HDF 76 ± 36 (real 115), rpm sd 214 (real 179). Changes, each matched to the real file:
- type shares 60/30/10 (real; guide 50/30/20);
- air temperature and ΔT: guide's random walks, mapped rank-wise onto the real marginals;
- (torque, rpm) pairs resampled from the real rows. A least-squares fit rpm = 1075.7 + 17135/torque + N(0, 71) was tried first and gave PWF ≈ 190 (2×); rejected;
- wear increments 2/3/5 drawn with the real shares **independently of the row's type** (in the real file the increment does not depend on the row's type, cross-table in the run log); tool change at a wear drawn from the 119 real pre-change values; the next row has wear 0 (as in the real file); TWF probability 46/119.
Result (20 seeds): failure rate 3.32 % (real 3.39 %), TWF 48, HDF 101, PWF 97, OSF 103 (real 46/115/95/98).

### D3. Seed
Twin seed 0, fixed in advance; no seed search. Seed 0 has 3.13 % failures, PWF 91, OSF 94, HDF 94.

### D4. Checkpoint
On the twin, the order oracle > B0/B1 and the shape of the learning curves match the real file; levels are about 10 % lower (full-data LR oracle 0.753 vs 0.839, B1 0.723 vs 0.790). The twin has 61 unpredictable failures (TWF + RNF) of 313; the real file 46 TWF + 1 RNF + 9 unlabelled of 339.

## Counterfactual (Step 2.3)

### D5. Shift rule, fixed before any counterfactual result
Shift size s: power band and the three OSF limits × (1 + s); both HDF thresholds × (1 + t), with t chosen on a grid in [−0.5, 0.5] (step 0.0005) so that the failure rate equals the original rate (tolerance ±0.3 points, prereg §6). Step 2.3 uses s = 0.10. The same function is meant for the Phase 3 dose–response.

### D6. Pilot set not used
The guide's pilot set (3,900–9,400 W, 11,900/12,950/14,050, ΔT 9.0) gives 4.29 % on the calibrated twin (vs 3.32 %), outside the tolerance.

### D7. Ceiling, floor, CIs
G and the ratio use the better oracle learner of the same labelling as ceiling (see step-2.1 D-checkpoint). n = 512: bootstrap over seeds and LLM samples, crossed (prereg A10; re-run 25 Nov 2026, the fits are unchanged). Ceiling = prereg A6. Full data: bootstrap over the 5 samples and the test rows (weighted AP with sklearn's tie handling; checked equal to `average_precision_score` with `sample_weight`).

### D8. Second world (sensitivity, not preregistered)
`real_relabel`: the real rows, TWF/RNF from the real mode columns, PWF/OSF/HDF recomputed with each threshold set.

## What the run showed (and what it means for Phase 3)

1. **HDF effectively did not move.** t = +0.0005 on the twin (ΔT < 8.604 K, rpm < 1380.7); since ΔT has 0.1 K resolution this is the original HDF rule plus the rows with ΔT = 8.6. Only the power and OSF thresholds were really shifted.
2. **The mode mix changed.** PWF 91 → 121, OSF 94 → 29, HDF 94 → 110. B1 rises from 0.413 to 0.508 (n = 512) while the oracle stays at 0.74, so the shifted labelling is easier for raw GBDT and the ratio to the oracle rises for **every** condition, including B2.
3. **M is negative at n = 512** (≈ −1, CIs exclude 0 on the negative side for L1, L2, L4 under the crossed bootstrap too; twin, GBDT): the LLM features gain relative value under the shifted rules. This is the opposite of memorization; it reflects (2): the features carry P and ΔT, which serve PWF and HDF, and the shift moved failures from OSF to PWF/HDF.
4. **Full data: M is not interpretable.** The floor (B1 0.787) exceeds the ceiling (oracle 0.745) under the shifted labelling, so G's denominator is ≤ 0; CIs span ±10 or more.
5. With a 0 % fingerprint rate there is nothing for a threshold shift to break. The test is consistent with "no rule-level memorization" but, as built here, it is not a sharp test.

Proposed for Step 3.2 (needs a prereg amendment, user decision):
- **mode-count-preserving shifts**: move each rule's thresholds so that each mode's count stays the same (e.g. p_lo and p_hi in the same direction with balanced counts; OSF limits by type in opposite directions; ΔT up and rpm down), so that the mode mix is held fixed and only the threshold location changes;
- a ceiling that cannot be beaten by raw columns: oracle excesses + raw columns with GBDT;
- report the ratio drop with CIs as the primary number, M only where the G denominator is clearly positive.
