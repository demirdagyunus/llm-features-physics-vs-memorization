# Step 2.4: Decisions for the shift test (H4) and the block control

Related files: [`shift.py`](../shift.py) → [`results/shift_fits.csv`](../results/shift_fits.csv), [`results/shift.csv`](../results/shift.csv), [`results/block.csv`](../results/block.csv), [`reports/shift.md`](../reports/shift.md)

## Decisions

### D1. Splits and fits
`splits/shift_lm_to_h.json` (train L+M 8,997 rows, test H 1,003 rows, 21 failures), `splits/block_udi.json` (first 70 % / last 30 % by UDI, 61 test failures) and the stratified pool → main test as reference. One fit per condition on the split's full training set, model seed 0. B2 selects by MI on the split's training rows.

### D2. Conditions
B0, B1, B2, oracle (both learners) and all 60 LLM samples (the plan names B0, B2, L2, oracle; the rest is free and is reported in the CSV).

### D3. H4 measure (prereg §6)
Retention = PR-AUC on H / PR-AUC on the main test. Effect = retention(L2, mean of 5 samples) − retention(floor). Two-sided.

### D4. Bootstrap
2,000 draws; H test rows and main test rows resampled independently; the 5 LLM samples resampled. p = two-sided bootstrap p; Holm over the 2 learners per LLM model. A CI that includes 0 is reported as "inconclusive" (prereg).

## Result
- **H4 inconclusive for every model and learner.** Effects are positive (LR +0.08 to +0.13, GBDT +0.03 to +0.04) but every CI includes 0: 21 test failures are too few. The oracle effect is also not significant.
- **Block split:** every condition loses 0.026–0.155 PR-AUC versus the stratified split; most CIs include 0, gemma3:4b L2-GBDT reaches −0.155 [−0.325, −0.004]. The direction is consistent with mild temporal leakage from the random-walk temperatures (guide §7.3); both splits are reported.
