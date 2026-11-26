# Step 2.1: Decisions for the main comparison

Related files: [`lab009.py`](../lab009.py) (shared helpers and unit tests), [`run_main.py`](../run_main.py) → [`results/main.csv`](../results/main.csv), [`results/main_select.csv`](../results/main_select.csv)

Rules come from prereg §3, §5, §7 and guide §9 (Day 2 step 1), §6.8. Nothing from earlier steps was changed.

## Decisions

### D1. Shared module (plan Step 0.3)
`lab009.py` imports the locked model settings, B2/B3 recipes and metrics from `baselines.py` and the formula parser from `parse_features.py`, so every Phase 2 script fits exactly the same models. Its self-test runs the guide's worked examples: P(1500 rpm, 40 Nm) = 6,283 W, S_norm(200, 56, L) = 1.018, AP = 0.722, Spearman = 0.80, Holm (0.004, 0.02, 0.03, 0.2) → (0.016, 0.06, 0.06, 0.2), paired-t example [0.015, 0.043], the parser rejects `__import__`; the oracle excesses for the published thresholds equal `data/oracle_features.csv` and the rules reproduce PWF/OSF/HDF on every row. All pass.

### D2. What is fitted
60 samples × (4 n × 20 seeds + full pool) × {LR, GBDT} = 9,600 few-shot fits + 120 full-data fits. Features are the sample's valid formulas appended to the 6 raw columns, no selection (prereg §3). Model seed = training seed.

### D3. References recomputed in the same file
B0, B1, B2, B3 and the LR oracle are recomputed with the same code; they equal `results/baselines.csv` on all 560 rows (max |diff| 1e-16). Added: GBDT oracle (prereg §3: "the oracle is run with both models") and every reference on full data (needed for the H1 full-data part and for equivalent labels).

### D4. Mode-wise recall
Every row stores recall per mode at the threshold that flags as many test rows as there are test failures (102), prereg §5.

### D5. Selection variant (prereg §7.6)
Ranking of a sample's features: inner stratified CV PR-AUC of LR on raw + that one feature; the top 4 are kept (all if the sample has ≤ 4). Folds = min(5, training positives), because n = 64 can have only 2 positives. The inner-CV score of the chosen set is stored, so its optimism over the test score can be shown. LR-only ranking keeps the cost at about 190k small fits; the chosen set is then fitted with both learners.

### D6. LR convergence
Convergence warnings are recorded per row (`converged`): 0 of 10,368 rows failed to converge.

## Checkpoints
- No undefined PR-AUC.
- References reproduce `results/baselines.csv`.
- "Above the oracle": every flagged case is GBDT, at n = 64/128 (GBDT oracle 0.121/0.147, below B1) or on full data (0.84–0.85 vs 0.839). The fingerprint rate is 0 (Step 2.2), so this is **not** an embedded threshold. Two reasons: (a) with 2–7 training failures LightGBM's `min_child_samples = 3` (and `min_data_in_bin = 3`) cannot split off the few rows with a non-zero excess, so the GBDT oracle is not a ceiling at small n; (b) on full data the raw tool-wear column gives GBDT part of the TWF signal, which the three oracle excesses leave out. Both are properties of the oracle definition, reported as such.
- Consequence for G (decided after seeing D3): the ceiling is the better of the two oracle learners at each n. Recorded as prereg amendment A6 (25 Nov 2026).
