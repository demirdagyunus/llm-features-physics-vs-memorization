# Step 1.3: Decisions for the baselines

Related files: [`baselines.py`](../baselines.py) → [`results/baselines.csv`](../results/baselines.csv)

This document lists the decisions taken on points that the task definition did not state explicitly or that could be interpreted in more than one way. Rules stated explicitly in the task (n ∈ {64,128,256,512}, 20 seeds, fixed test set, LightGBM depth 3 / 200 trees, scaler fit on training data only) were applied as written and are not repeated here.

**No changes were made** to the files from earlier steps (`check-data.py`, `oracle.py`, `splits/`, `data/`).

## Decisions

### D1. Definition of the "6 raw features"
- **Decision:** The 6 model columns in `modeling.csv`: `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
- **Rationale:** "Raw" means unprocessed input. `RAW_MODEL_COLUMNS` in `oracle.py` (power_kw, strain, etc.) are features derived with physics knowledge and belong to the oracle. Giving them to the baselines would make the comparison meaningless.
- **Alternative:** Drop Type and use the 5 sensor columns. In that case the 15 + 30 count in B2 would not hold (5 features give 10 products + 20 ratios).

### D2. `Type` encoding
- **Decision:** Ordinal encoding: L=1, M=2, H=3.
- **Rationale:** Type can be the denominator in B2 ratios. A 0-based encoding (L=0) would cause division by zero. One-hot encoding would push the feature count above 6 and break the "15 + 30" count. The order L < M < H matches the dataset's definition of quality variants.

### D3. Division by zero
- **Decision:** When computing `a / b`, the result is 0 where `b == 0` (`safe_divide`).
- **Rationale:** `Tool wear [min]` can be 0. `inf` or `NaN` breaks LR. A fix such as denominator 0 + ε produces huge values that break scaling. The same rule applies to division in B3.

### D4. B2 candidate set
- **Decision:** 15 unordered products `a*b` (i < j) + 30 ordered ratios `a/b` (i ≠ j) = 45 candidates. All are computed on raw (unscaled) values.
- **Rationale:** The "15 + 30" count in the task corresponds exactly to this definition. Because raw values are used, physically meaningful features (e.g. torque*speed ∝ power) are in the candidate set.

### D5. B2 mutual information (MI) selection
- **Decision:** `sklearn.feature_selection.mutual_info_classif` (default `n_neighbors=3`, `random_state=seed`). Computed on the rows of the training subset only. The 8 candidates with the highest MI among the 45 are selected; ties are broken by candidate order. The 6 raw features are always in the model, so the B2 input size is 6 + 8 = 14.
- **Rationale:** The task says "on the training subset" and "raw + best 8". Selection is redone in every (n, seed) cell, so selection noise at small n shows up in the results.
- **Note:** At n=64 there are at least 2 positive examples. The MI estimate is noisy in this case, but sklearn supports this class size (within-class k = min(3, count − 1)).

### D6. Verifying that B2 never touches the test data
- **Decision:** The selection function receives only training rows as arguments. In every cell, a runtime check confirms that the training and test indices do not intersect; if they do, the script raises `AssertionError`.
- **Revision (v2):** The first version's "shuffle the test labels and repeat the selection" check was removed. Since the selection never sees test rows, that check could never fail; it had no evidential value.

### D7. B3 random arithmetic features
- **Decision:** 8 features are generated. For each, a random distinct (i, j) pair of raw columns and one of the operations {+, −, ×, ÷} are chosen. Random number generator: `default_rng([3, seed])`.
- **Rationale:** The recipe for these features depends only on the seed, not on the data or on n. So the same seed produces the same features across n values, and there is no risk of test data being used in feature selection. Operations are applied to raw values, consistent with B2. Adding raw values may be physically meaningless; this is deliberate, because B3 is the control group for the question "what does adding meaningless features buy?".

### D8. Merging B0/B1 with the {LR, GBDT} cross
- **Decision:** The task says "each × {LR, GBDT}"; however, B0 (raw + LR) and B1 (raw + GBDT) are already two models on the same feature set. Therefore 6 combinations were run: B0-LR, B1-GBDT, B2-LR, B2-GBDT, B3-LR, B3-GBDT.
- **Rationale:** Running B0 with GBDT would be B1 itself, i.e. the same result written twice. The `feature_set` and `model` columns in the CSV show this mapping explicitly.

### D9. LR settings
- **Decision:** `StandardScaler` + `LogisticRegression(max_iter=5000)` in a single `Pipeline`. Other settings are sklearn defaults (L2, C=1).
- **Rationale:** The pipeline ensures the scaler is fit on the training subset only. Settings are the same as in `oracle.py`; the only difference is raising `max_iter` from 2000 to 5000 to avoid convergence warnings.

### D10. LightGBM settings
- **Decision (v2, locked):** `n_estimators=200`, `max_depth=3`, `num_leaves=8` (= 2³), `learning_rate=0.05`, `min_child_samples=3`, `subsample=1.0`, `random_state=seed`, `deterministic=True`, `n_jobs=1`, `verbose=-1`.
- **Rationale:** These are the settings in the guide's reference code (§11.4). At n=64 there are on average 3.2 positives in training; the default `min_child_samples=20` restricts threshold splits. The default `num_leaves=31` cannot be reached at depth 3, so it was set to 8. No scaling (trees are scale-invariant).
- **Selection principle:** The setting was chosen because it is the guide's reference value, not by looking at test scores, and it was locked before any LLM condition was run. From now on all GBDT conditions (including L1–L4 and the oracle) will use this setting.
- **Sensitivity:** The first version's default settings (`learning_rate=0.1`, `min_child_samples=20`) are rerun for B1/B2/B3-GBDT and written to `results/baselines_gbdt_sensitivity.csv`. This file reproduces the first version's GBDT rows exactly (maximum difference 0).
- **Observation:** The setting change improved GBDT only slightly (B1, n=64: 0.207 → 0.218; n=512: 0.447 → 0.462). GBDT trailing LR at small n is mostly due not to the settings but to the tree's inability to learn thresholds from 2–4 positives (B1 − B0, n=64: −0.078 [−0.116; −0.040]).

### D11. Reference rows added to the CSV
- **Decision:** Alongside the baselines, two reference rows are written to `baselines.csv`:
  - `random`: uniformly distributed random scores are assigned to the test set (`default_rng([7, n, seed])`).
  - `oracle`: LR on the three excess features (`power_excess`, `strain_excess`, `heat_excess`); the same pipeline as `oracle.py`.
- **Rationale:** To verify the checkpoints (random ≈ 0.034 and the oracle on top at every n) from the same file. These rows are distinguished by the `baseline` column.

### D12. Numerical criteria for the checkpoints
- **Random:** The difference between the mean PR-AUC and the failure rate in the test set (0.0340) must be ≤ 0.01.
- **Oracle:** For each n, the oracle's mean PR-AUC must be strictly greater than the mean of every baseline/model combination.
- **Rationale:** The task's "≈" and "above" did not give a numerical threshold. The comparison uses means rather than individual seeds, because the oracle's lowest seed score at n=64 is 0.034.

### D13. CSV columns
`baseline, feature_set, model, n, seed, train_positives, pos_TWF, pos_HDF, pos_PWF, pos_OSF, pos_RNF, test_prevalence, n_features, extra_features, pr_auc, roc_auc, brier`

- The primary metric is PR-AUC. The Brier score (v2) was added because it is the guide's second main metric; ROC-AUC is for comparison with the literature.
- The `pos_*` columns (v2) give the distribution of the training positives over failure modes. Because a row can carry more than one mode and some failures have no mode flagged (the 27 mismatches in the protocol), these columns do not have to sum to `train_positives`.
- Example: the oracle's PR-AUC at n=64 seed 1 is 0.034 because both positives are TWF; the oracle's three excess features are zero for these failures, so there is no signal to learn.
- The `extra_features` column holds the names of the 8 features selected in B2 and of the 8 random features generated in B3.

### D14. Environment
- There is no `python` command on the system; the script was run with `python3` (3.11).
- `lightgbm` was not installed; version 4.7.0 was installed with `pip install lightgbm`.
- Other versions: sklearn 1.9.0, pandas 3.0.2, numpy 2.4.4. Versions are recorded in `requirements.txt`.

### D15. Consistency between the Type encoding and the LLM prompts (note for Step 1.5)
- In this step Type was encoded as L=1, M=2, H=3 (D2). The guide's prompt drafts give 0/1/2 for `type_ord`.
- **Decision:** The `type_ord` description in the LLM prompts will be written according to this encoding ("1 = low, 2 = medium, 3 = high"), and the LLM formulas will be computed with the same encoding. If the prompt description and the encoding used in computation differ, the formulas break silently.

## Results summary (v2, mean PR-AUC, 20 seeds)

| | n=64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| B0 raw + LR | 0.297 | 0.312 | 0.399 | 0.445 |
| B1 raw + GBDT | 0.218 | 0.266 | 0.340 | 0.462 |
| B2 + LR | 0.284 | 0.315 | 0.397 | 0.475 |
| B2 + GBDT | 0.229 | 0.283 | 0.368 | 0.489 |
| B3 + LR | 0.288 | 0.322 | 0.412 | 0.451 |
| B3 + GBDT | 0.225 | 0.283 | 0.365 | 0.475 |
| Oracle (LR) | 0.525 | 0.637 | 0.802 | 0.839 |
| Random | 0.037 | 0.037 | 0.038 | 0.035 |

Mean Brier score (lower is better):

| | n=64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| B0 raw + LR | 0.029 | 0.029 | 0.026 | 0.025 |
| B1 raw + GBDT | 0.053 | 0.038 | 0.030 | 0.026 |
| B2 + LR | 0.031 | 0.029 | 0.026 | 0.024 |
| B2 + GBDT | 0.054 | 0.038 | 0.029 | 0.025 |
| B3 + LR | 0.030 | 0.029 | 0.026 | 0.024 |
| B3 + GBDT | 0.046 | 0.036 | 0.030 | 0.026 |
| Oracle (LR) | 0.023 | 0.021 | 0.015 | 0.013 |

Paired differences (PR-AUC, 95% CI, Wilcoxon; Holm correction not yet applied):
- B2-LR − B0: significant only at n=512, +0.030 [0.018; 0.042].
- B2-GBDT − B1: borderline only at n=512, +0.027 [0.003; 0.051], p = 0.036.
- B3 − B0 / B1: no clear gain at any n.
- B1 − B0: GBDT trails LR at n ≤ 256 (−0.078 at n=64).

All three checkpoints passed. At small n, GBDT's Brier score is about twice that of LR; its probabilities are worse calibrated.
