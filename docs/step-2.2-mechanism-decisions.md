# Step 2.2: Decisions for mechanism recovery and the fingerprint rate

Related files: [`mechanism.py`](../mechanism.py) → [`results/mechanism.csv`](../results/mechanism.csv), [`results/mechanism_h2.csv`](../results/mechanism_h2.csv), [`results/fingerprint.csv`](../results/fingerprint.csv), [`reports/mechanism.md`](../reports/mechanism.md)

## Decisions

### D1. Latent quantities
P (W; Spearman ignores the unit), |log(P/P0)| with P0 = √(3500·9000), S_norm = wear·torque / type limit, ΔT = process − air. Computed on all 10,000 rows, no labels (guide §6.7, prereg §5). R is the max over the sample's **valid derived** features; raw columns are not counted (ΔT and P are not raw columns).

### D2. B3 reference
The 20 B3 recipes (seeds 0–19, exactly as in `baselines.py`) give the null distribution; "found" = R ≥ 0.95 **and** R > the B3 95th percentile (prereg §6 H2, deviation 9). Oracle check: R = 1 for all four (passes).

### D3. H2 test (implementation choice, not fixed in the prereg)
Prereg §7.3 gives an H2 Holm family of 4 quantities per model but no test. Chosen: one-sided Mann–Whitney U of the 5 L1 R values against the 20 B3 values, Holm over the 4 quantities.

### D4. Property of the rule, found after the run
Two B3 recipes contain `process − air` itself, so the B3 95th percentile for ΔT is 1.000 and the strict rule cannot mark ΔT as found for any sample. A sensitivity column (`found_ge_*`, tie counts as found) was added **after** this was seen; it does not change any count here (the best ΔT features of the LLM samples reach R ≈ 0.998, not 1). Reported as a limitation of the preregistered rule: with 6 columns, random arithmetic often hits the exact simple quantity. Suggested fix for the paper: a larger B3 null (e.g. 1,000 recipes) and reporting R − p95(B3) instead of a binary label.

### D5. Fingerprint rate
Computed from the constants recorded in Step 1.7, on valid formulas (prereg) and on all formulas. Result: 0 of 395 valid and 0 of 472 formulas contain 3500, 9000, 11000, 12000, 13000, 8.6, 1380, 3.5 or 9.0. The most frequent constants are round numbers (1, 50, 100, 10, 1e-6, 1000, 300, 1400, 1500).

## Main result
- P is found in ≥ 3/5 L1 samples for all three models (prediction holds); ΔT reaches R ≈ 1 for gemma3:4b and gemma4 L4 but cannot pass the strict rule (D4).
- |log(P/P0)| (two-sided power deviation) is never found: R ≤ 0.63 everywhere, the same as B3. The models give P but not "too low **and** too high is bad".
- S_norm: R ≈ 0.9 but found only 4 times in 60 samples; wear × torque without the type limit.
- The L1 vs B3 test is Holm-significant only for gemma3:4b (P, |log|, ΔT).
- R drops from L1/L2 to L3 for P and ΔT (names carry the information).
