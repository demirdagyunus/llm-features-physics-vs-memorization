# ML Lab #009 · Pre-registration

**Title (working):** Knowledge or Recall? Auditing LLM Feature Engineering on a Benchmark with Published Ground-Truth Rules
**Version:** 1.0
**Date:** 25 November 2026
**Plan step:** Implementation Plan, Step 0.4 (guide §5, §9, §12, §15.10)
**Integrity:** the SHA-256 of this file is stored in `reports/prereg.sha256` on the date above. The project is not under git yet; when the repository is created, this file is committed unchanged as the first commit that contains it.

---

## 0. What had been seen before this was written

Pre-registration is meant to come before results. This one comes **after** some steps and **before** any LLM feature has been generated. To be honest about it:

| Already run and seen | Not yet run |
|---|---|
| Data audit and splits (Step 1.1, `reports/protocol.md`) | LLM feature generation for L1–L4 (Step 1.6) |
| Oracle on the real AI4I file (Step 1.2, `reports/oracle.md`) | Formula parsing and feature computation (Step 1.7) |
| Baselines B0–B3, LR and GBDT, n = 64…512, 20 seeds (Step 1.3, `results/baselines.csv`) | Main comparison, mechanism score, fingerprint rate (Steps 2.1–2.2) |
| Contamination probe for the three feature-generating models (Step 1.4, `reports/probe.md`) | Synthetic twin, shifted twins, dose–response (Steps 1.2b, 2.3, 3.2) |
| Literature check (Step 0.1, `reports/literature.md`) | Shift test L+M → H (Step 2.4) |

The hypotheses H1–H4 and their numeric thresholds come from the experiment e-mail and the research guide (written before any of the runs above). The changes made after seeing results are listed in §9 with the reason for each. No LLM feature has been generated or evaluated.

---

## 1. Research question

When an LLM proposes features for the AI4I 2020 predictive-maintenance data from column names alone, how much of the gain comes from transferable domain knowledge, and how much from memorized rules of this well-known dataset?

The contribution claimed is the **measurement** of the memorization share on a famous benchmark with published generating rules, by shifting those rules (counterfactual twin). Anonymization alone is not claimed as new; it is a replication of TabGen (NeurIPS 2026) and MARICL (arXiv 2605.22897), see `reports/literature.md`.

---

## 2. Data and splits (locked)

| Item | Value |
|---|---|
| Data | AI4I 2020 (UCI, CC BY 4.0), 10,000 rows, `data/ai4i2020.csv` |
| Target | `Machine failure` as is (339 failures). The 27 rows where the OR of the five modes differs from the target are kept and reported. |
| Model input | 6 raw columns: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]. UDI, Product ID and the five mode columns never enter a model. |
| Type encoding | Ordinal L = 1, M = 2, H = 3, in all models **and** in the LLM prompts (`type_ord`: 1 = low, 2 = medium, 3 = high). |
| Main test | Stratified 30 %, seed 0: 3,000 rows, 102 failures (`splits/stratified.json`). Touched only for final scoring. |
| Few-shot training | n ∈ {64, 128, 256, 512}, seeds 0–19, drawn from the 7,000-row pool, `default_rng([n, seed])`, at least 2 positives per cell (`splits/fewshot.json`). |
| Full-data training | the 7,000-row pool (n_full = 7,000). |
| Block split (control) | UDI order, first 70 % / last 30 % (3,000 rows, 61 failures). |
| Shift split (H4) | train L + M (8,997 rows, 318 failures), test H (1,003 rows, **21 failures**). |

---

## 3. Conditions (locked)

Every condition adds **at most 8 derived features** to the 6 raw ones. In the main analysis the derived features are added without selection.

| Code | Features | Role |
|---|---|---|
| B0 | raw, LR | floor |
| B1 | raw, GBDT | floor |
| B2 | raw + top 8 of 45 pairwise products/ratios by mutual information on the training subset | domain-free search |
| B3 | raw + 8 random arithmetic features, recipe from `default_rng([3, seed])` | "any interaction term" control |
| L1 | named columns with units, CNC-milling domain, no data rows | LLM, names only |
| L2 | L1 + 10 training rows (5 failures, 5 non-failures) from the same seed's training subset | LLM, names + rows |
| L3 | anonymous columns x1…x6, neutral role ("data scientist"), 10 training rows | LLM, rows only |
| L4 | named columns, misleading domain (greenhouse climate control) | LLM, wrong story |
| LT | "learned threshold": the physical forms P, \|log(P/P0)\|, wear × torque / type limit, ΔT with thresholds learned on the training subset (hinge + LR with threshold by inner 5-fold CV; GBDT learns it itself) | knowledge without memorized thresholds |
| Oracle | the three hinge excesses (power, strain, heat) with the published thresholds | ceiling |

Models: LR = StandardScaler + LogisticRegression(L2, C = 1, max_iter 5000) in one pipeline. GBDT = LightGBM, 200 trees, max_depth 3, num_leaves 8, learning_rate 0.05, min_child_samples 3, subsample 1.0, deterministic, random_state = seed. The oracle is run with both models.

Prompts: the guide's drafts (§10.3), with the Type encoding above. The final prompt texts are saved under `prompts/` before Step 1.6 runs; their SHA-256 values are added to this file as an amendment (§10) before the first generation.

---

## 4. LLM setup (locked)

| Item | Value |
|---|---|
| Models | `qwen3.5:9b` (digest `6488c96fa5fa`, 9.7B), `gemma4:latest` (`c6eb396dbd59`, 8.0B), `gemma3:4b` (`a2af6cc3eb7f`, 4.3B), all Q4_K_M, local Ollama |
| Why these | user decision (25 Nov 2026). They are exactly the models probed in Step 1.4. The guide's Qwen2.5-Coder-7B is not used. |
| Sampling | temperature 0.7, top_p default, thinking off (`think: false`), token limit 3072 |
| Samples | 5 per (model, condition), generation seeds 101–105 |
| L2/L3 example rows | drawn once per generation seed from a fixed training subset (n = 512, seed = generation seed − 101); the same feature list is then evaluated on every n and training seed. Rows never come from the test set. **Known confound:** at small n, the LLM has seen 5 labelled failures that are not in that cell's training subset (n = 64 has 2–7 positives). Generating per training cell would need 20× more calls. The L1 → L2 difference measures the rows' effect, and this confound is reported as a limitation. |
| Output | strict JSON list of at most 8 `{name, formula, reason}`; formulas parsed with the sympy whitelist, never executed as code |
| Version guard | if a model digest changes before or during Step 1.6, the probe (Step 1.4) is rerun for it and the change is reported |

Scale: 3 models × 4 conditions × 5 samples = 60 feature lists. Main comparison: 60 lists × 4 n × 20 seeds × 2 models = 9,600 fits.

---

## 5. Metrics (locked)

| Metric | Use |
|---|---|
| PR-AUC (average precision) on the main test | primary |
| Brier score | secondary (calibration) |
| ROC-AUC | for comparison with the literature only |
| Normalized gain G = (PR-AUC_cond − PR-AUC_B) / (PR-AUC_oracle − PR-AUC_B), with B = B0 for LR and B1 for GBDT | same convention as TabGen's normalized accuracy (floor 0, ceiling 1) |
| Mechanism recovery R(g) = max over a sample's features of \|Spearman(f, g)\|, g ∈ {P, \|log(P/P0)\|, S_norm, ΔT}, computed on all 10,000 rows (uses no labels) | H2, H3 |
| Threshold fingerprint rate: share of a sample's valid formulas that contain 3500, 9000, 11000, 12000, 13000, 8.6, 1380 or their kW forms 3.5 / 9.0 | H3; covers the blind spot of R for binary features |
| Invalid-formula rate per (model, condition) | quality of LLM output |
| Mode-wise recall (PWF, OSF, HDF, TWF) at the threshold that gives the test prevalence | descriptive |
| Memorization share M = (G_original − G_shifted) / G_original, on the synthetic twin with original vs shifted thresholds | H3, main figure |
| Domain-prior share D = G_L3 / G_L1 (MARICL's G_anon / G_full) | reported next to M, never merged with it |

---

## 6. Hypotheses and decision rules

Each hypothesis is evaluated **per LLM model**. A hypothesis "holds for the study" if it holds for at least 2 of the 3 models; per-model results are always reported.

### H1 · Data efficiency (confirmatory)
Adding L2 features (the condition with the most information that is not misleading) raises PR-AUC over the matching floor:
- LR: mean paired difference L2 − B0 ≥ **+0.15**, and
- GBDT: L2 − B1 ≥ **+0.05**,

for at least 2 of the 4 n values, with Holm-adjusted p < 0.05 (family: 4 n × 2 learners, per model). On full data (n = 7,000) the difference shrinks to < **0.02** for GBDT.
Secondary, same rule: L1, L3, L4 against the floor; L2 against B2 and B3 (the gain must exceed the domain-free controls to be read as domain knowledge; otherwise the guide's "interesting failure a" applies).

**Expectation written in advance from the guide's pilot (§13):** on LR a gain of +0.15 is likely only if the features embed thresholds. If H1-LR holds, the fingerprint rate decides how it is read (H3).

### H2 · Mechanism recovery (confirmatory)
For each latent quantity g, a quantity counts as **found** by a sample if R(g) ≥ **0.95** and R(g) exceeds the 95th percentile of R(g) over the 20 B3 recipes. Prediction: P and ΔT are found in ≥ 3 of 5 samples of L1 for each model; S_norm (type-normalized strain) and \|log(P/P0)\| are found less often than P. Reported as a model × condition × quantity table (mean ± sd over samples, share found).

### H3 · Knowledge or recall
- **H3a (done, Step 1.4):** probe score with unit-matched hits and dataset identification. Result: no unit-matched constant and no identification in A or B for any of the three models. H3 therefore starts without a memorization suspicion.
- **H3b (replication of TabGen/MARICL):** R and G drop from L1/L2 to L3 but stay above 0. Not claimed as new.
- **H3c (misleading domain):** L4 < L3 in G (expectation from MARICL's name-permutation result). Two-sided test.
- **H3d (main measurement):** M is estimated per model with a 95 % hierarchical-bootstrap CI, on GBDT at n = 512 and on full data. Prediction from H3a: M's CI includes 0 and the fingerprint rate is below 10 %. Any M > 0 whose CI excludes 0 is reported as rule-level memorization regardless of the prediction.
- **Dose–response:** shifts of 5 %, 10 %, 20 %, 40 % (failure rate held at the original ± 0.3 points). Knowledge-based features: ratio to oracle flat in the shift size; memorized thresholds: decreasing. Tested with a slope test (ratio to oracle vs shift size, per model).

### H4 · Distribution shift (two-sided)
On the shift split (L + M → H), physical features (L2 and Oracle) lose less than raw features, measured as PR-AUC on H relative to PR-AUC on the main test, against B0/B1. Written **two-sided**: TabGen found that LLM features fall below no-FE under drift. With only 21 failures in the H test set, CIs come from 2,000 bootstrap resamples of the test rows; a CI that includes 0 is reported as "inconclusive", not as support.

---

## 7. Statistical analysis (locked)

1. **Unit of analysis:** the training seed. For each (model, condition, n, seed), the 5 LLM samples are first averaged; the 20 seed-level values are then compared with the floor on the same seeds.
2. **Paired test:** mean difference with paired-t 95 % CI and the Wilcoxon signed-rank p-value.
3. **Multiple comparisons:** Holm within each hypothesis family (H1: 4 n × 2 learners per model; H2: 4 quantities per model; H3c, H4: per model).
4. **Sensitivity:** hierarchical bootstrap (resample seeds, then LLM samples within seed, 2,000 draws). If it disagrees with step 2 on significance, both are reported and the bootstrap is the one quoted in the abstract.
5. **Equivalent labels:** for LR and GBDT, the n at which B0/B1 reaches the PR-AUC of L2 at n = 128, by log-linear interpolation of the learning curve.
6. **Selection variant (secondary):** inner 5-fold CV on the training subset picks the best 4 of a sample's features; reported to show selection bias, never as the main result.

---

## 8. Data handling rules (locked)

- A formula that fails parsing, gives NaN/inf, or is constant is dropped and counted. A sample keeps its valid features; a sample with no valid feature is evaluated as raw only and still counts.
- If the invalid rate for a (model, condition) is above 10 % after the first generation, the prompt may be revised **once** for all models and conditions together; the revision is recorded as an amendment, and all samples are regenerated.
- No outlier removal, no re-drawing of seeds, no change of the test set.
- All raw LLM answers are kept in `llm_cache/`, including failed ones.

---

## 9. Deviations from the guide, with reasons

| # | Guide | Here | Reason | Seen results first? |
|---|---|---|---|---|
| 1 | 10 seeds (1–10) | 20 seeds (0–19) | more power at n = 64 | no (set in Step 1.1) |
| 2 | Qwen2.5-Coder-7B, one model | three Ollama models | user decision; not installed; gives a first multi-LLM view | after the probe, before any feature |
| 3 | Type 0/1/2 in prompts | 1/2/3 everywhere | avoids division by zero in B2; one encoding everywhere | no |
| 4 | Power in W | code computes kW; fingerprint searches both | implementation choice in Step 1.2 | no |
| 5 | LightGBM: no setting given in the protocol | guide's reference code settings (§11.4) | the first run used library defaults; switched to the reference values, defaults kept as sensitivity (`results/baselines_gbdt_sensitivity.csv`) | **yes**, baselines were seen; the choice follows the guide, not the scores |
| 6 | Oracle with continuous latent quantities | hinge excesses | continuous features give PR-AUC 0.53, excesses 0.84 (guide's pilot fix) | yes, documented in `reports/oracle.md` |
| 7 | Probe question A/B as drafts | guide wording; first prompts kept as A0/B0 | first prompts gave weaker cues than the L1 prompt | yes, first probe seen |
| 8 | Shifted twin 4,000–8,000 W, strain −15 % | failure rate held constant; 4 shift sizes | the guide's own pilot showed the mail's set triples the failure rate | no |
| 9 | Mechanism "found" if R ≥ 0.95 | R ≥ 0.95 **and** above the B3 95th percentile | random arithmetic reached 0.95 in the pilot | no |
| 10 | Conditions B0–B3, L1–L4, Oracle | + LT (learned threshold) | the pilot's step between knowledge and memorized thresholds | no |
| 11 | H3 as a new finding | H3b as replication; H3d (shifted twin) is the claim | literature check | no |

---

## 10. Amendments

Changes after this date are added below with date, reason, and whether any affected result had been seen. Earlier text is not edited.

| Date | Change | Reason | Results seen? |
|---|---|---|---|
| 25 Nov 2026 | **A1 · Prompts fixed.** Final L1–L4 templates and the 20 rendered prompts are in `prompts/`; `prompts/manifest.json` SHA-256 `36b809cded33bd8d4e130b87464975c198a186a21b9707833b4035b90600a346`. Prompts are in English. Allowed powers are `**2`/`**3` only. L4 uses the role "climate-control engineer". Details: `docs/step-1.5-prompt-decisions.md`. | Planned item (a) below. | No LLM feature generated. |
| 25 Nov 2026 | **A2 · Context and sampling.** Step 1.6 sets `num_ctx = 8192`. Parameters not set in the request stay at the models' Modelfile defaults (qwen3.5:9b: top_k 20, top_p 0.95, presence_penalty 1.5; gemma4 and gemma3: top_k 64, top_p 0.95). This replaces "top_p default" in §4. | Longest prompt 717 tokens + 3072-token answer is close to a 4096-token default context. | No. |
| 25 Nov 2026 | **A3 · L5 not added.** The hinted-ceiling condition is not run. | Planned item (b) below. | No. |
| 25 Nov 2026 | **A4 · Formula normalization before parsing (Step 1.7).** Only meaning-preserving rewrites are applied, then the sympy whitelist parser runs as planned: **N1** whitespace inside a power is removed (`x ** 2` → `x**2`); allowed exponents stay 2 and 3. **N2** function names are case-insensitive: `abs`→`Abs`, `log`/`Log`→`log`, `sqrt`/`Sqrt`→`sqrt`, `min`/`max`→`Min`/`Max` **only with two or more arguments**; a one-argument `min`/`max`/`Min`/`Max` is a column aggregate and is rejected. **N3** `<=` and `>=` are accepted as comparisons like `<` and `>`. **N4** if an answer has no valid JSON array, the `"formula": "..."` fields are recovered with a regex and the answer is marked `repaired` (at most 8 kept). **Still rejected:** Python syntax (`if … else`, `and`/`or`/`AND`/`OR`, `==`), exponents other than 2 and 3 (e.g. `** 0.5`), unknown names, constant or NaN/inf columns. The invalid-formula rate of §8 is computed **after** normalization; the rate before it is reported next to it. | Step 1.6 answers: a dry scan (no feature computed) found 47 spaced powers, 10 lower-case function names and 1 broken JSON answer; under the strict parser these alone could trigger the §8 regeneration rule although the formulas are valid. | Extracted formula strings were seen; no feature was computed and no score exists. |
| 25 Nov 2026 | **A5 · One prompt revision under §8 (user decision).** The shared rules block (`prompts/templates/rules.txt`, used by L1–L4 alike) gets three lines: formulas are computed row by row, with no column statistics (mean, average, sum, one-argument Min/Max); a comparison gives 1/0 and conditions are combined by multiplication, with no `if/else`, `and`, `or`, `==`, `&`, `?:`; square root is written `sqrt(...)`, no other powers. Nothing else changes: same templates, rows, models, seeds 101–105 and options. New `prompts/manifest.json` SHA-256 `ba0e90a8db9ae9ab3bd1b2f9b9e1c3bfb55a15eee5e19d8e06f1cfeaa905157b` (replaces A1's for the main run). All 60 samples are regenerated; the first-generation answers, formulas and features are kept in `archive/prompt-v1/` and are not used in any comparison. This is the only revision §8 allows; the second generation is used whatever its invalid rate. | Step 1.7 on the first generation: 6 of 12 (model, condition) cells above the 10 % limit after A4 (qwen3.5:9b L1, L3, L4; gemma3:4b L1, L2, L4); causes were column aggregates, Python conditionals and non-integer powers. | Formula texts and per-cell invalid rates of the first generation were seen; features were computed but no model was trained and no score exists. |
| 25 Nov 2026 | **A6 · Ceiling of G.** The ceiling in G (§5) and in the ratio to the oracle is the better of the LR and GBDT oracle at each n (and labelling); the floor stays B0 (LR) / B1 (GBDT). Applies to Steps 2.1–2.5 and to Phase 3. | The GBDT oracle is below B1 at n = 64/128 (0.121/0.147 vs 0.218/0.266): with 2–7 training failures, `min_child_samples = 3` cannot isolate the few rows with a non-zero excess, so a learner-matched ceiling gives a negative denominator. | **Yes**, main results (Step 2.1). |
| 25 Nov 2026 | **A7 · H2 reporting.** Besides the preregistered strict rule (R ≥ 0.95 and R > B3 p95), H2 reports (a) a tie-inclusive sensitivity (R ≥ B3 p95) and (b) the margin R − p95(B3). For the paper, the B3 null is enlarged to 1,000 recipes as a sensitivity analysis; the 20-recipe rule stays the confirmatory one. | Two of the 20 B3 recipes contain `process − air`, so p95 for ΔT is 1.000 and the strict rule cannot be met. | **Yes**, Step 2.2. |
| 25 Nov 2026 | **A8 · Step 3.2 design.** The dose–response uses shifts that keep each mode's count (PWF, OSF, HDF) at its original value ± the §6 tolerance, so that only the threshold location changes, not the mode mix. Its ceiling is GBDT on oracle excesses + raw columns, so raw columns cannot beat it. The ratio drop with its CI is the primary number; M is reported only where the G denominator is clearly positive. The exact shift rule is fixed in the Step 3.2 decisions before any Step 3.2 result is computed. | The single s = 0.10 shift of Step 2.3 changed the mode mix (OSF 94 → 29, PWF 91 → 121) and made the shifted labelling easier for raw GBDT; on full data the floor exceeded the ceiling. | **Yes**, Step 2.3. |
| 25 Nov 2026 | **A9 · Note on Step 2.3.** The HDF part of the s = 0.10 shift on the twin is a null shift (t = +0.0005; ΔT has 0.1 K resolution), so Step 2.3 tests power and OSF thresholds only. | Found in the Step 2.3 output. | **Yes**. |
| 25 Nov 2026 | **A10 · Bootstrap design (§7.4).** The two-level bootstrap resamples the 20 seeds and the 5 LLM samples **crossed**: the samples once per draw for all seeds, not again within each seed. The nested version of the §7.4 wording is reported next to it. Applies to `stats_report.py` and to the n = 512 CIs of `counterfactual.py`. | The same 5 feature lists are evaluated on every seed, so samples are crossed with seeds, not nested in them; resampling within seed averages the between-list variance away and gives CIs that are too narrow (e.g. qwen3.5:9b LR L2 − B0, n = 512: nested [0.008, 0.026], crossed [−0.004, 0.038]). | **Yes**, Step 2.5 output. |
| 25 Nov 2026 | **A11 · Phase 3 designs.** Fixed in `docs/phase3-design.md` before any Phase 3 result: (3.1) LT as in §3 (hinge + LR, threshold and direction by inner CV over 19 quantiles; GBDT on the forms) plus LTf, a variant without any published constant (P with two learned hinges, wear·torque, ΔT); (3.2) dose–response on the twin with s ∈ {0, 0.05, 0.10, 0.20, 0.40}, p_hi, L limit and ΔT threshold × (1 + s), p_lo, M/H limits and rpm threshold solved so that each mode count stays at its original value, ceiling max(oracle LR, oracle GBDT, GBDT(oracle + raw)), positive/negative controls from guide §11.7, slope and ratio-drop tests with the crossed bootstrap; (3.3) L3b: L3 with every column scaled by exp(U(log 0.3, log 30)), seed [31, gen_seed], temperatures sharing one constant; (3.4) a second wording v2 of L1–L4, 60 answers; v1 stays confirmatory. New prompts hashed in `prompts/manifest_phase3.json`. | Plan Phase 3 (Steps 3.1–3.4) and A8. | Phase 2 results were seen; no Phase 3 result exists. Only label counts of the shifted twins were computed (feasibility). |
| 25 Nov 2026 | **A12 · Two exploratory Phase 3 analyses (user decision).** Both are labelled exploratory, not confirmatory, in every report and in the paper; no confirmatory rule or result changes. (a) `dose_did.py`: excess ratio drop = drop(condition) − drop(CTRL-phys) from s = 0 to s = 0.40, n = 512, crossed bootstrap (2,000 draws), Holm over L1–L4 × 2 learners per LLM model; B2 is reported as a second, no-knowledge anchor. (b) `lt_ablation.py`: source of the LTf − L2 gap at n = 256/512 — LR on raw + the LTf forms as plain columns, GBDT on raw + P + ΔT, GBDT on raw + each L2 sample + the 3 LTf forms; paired Wilcoxon, Holm over all rows; count of L1/L2 samples containing each exact form (|Spearman| ≥ 0.999). Caveat recorded: CTRL-phys contains `wear·torque / (1 + 0.09·type)`, which encodes the published type-limit ratio. | (a) Holding mode counts fixed did not hold difficulty fixed (raw GBDT 0.41 → 0.60 at n = 512), so the preregistered ratio drop is negative for every threshold-free set and cannot separate physics from memorization without an anchor. (b) The first reading of the LTf − L2 gap named forms that LTf does not contain. | **Yes**, all Phase 3 results (Steps 3.1–3.4). |
| 26 Nov 2026 | **A13 · Phase 4, E4: five more LLMs through OpenRouter; negative-control test made confirmatory for them (user decision).** Design fixed in `docs/phase4-e4-design.md` before any E4 request: `qwen/qwen-2.5-coder-32b-instruct`, `meta-llama/llama-3.3-70b-instruct`, `deepseek/deepseek-chat-v3-0324`, `openai/gpt-4.1`, `anthropic/claude-sonnet-4.5`; same L1–L4 prompts (manifest of A5), probe A/B, temperature 0.7, max_tokens 3072, seed = generation seed where supported, no reasoning; provider and returned model id stored per answer. For these five models the excess ratio drop of A12(a) (vs CTRL-phys, s = 0 → 0.40, n = 512, crossed bootstrap, Holm over L1–L4 × 2 learners per model) is the confirmatory H3d test; for the first three models it stays exploratory. The LT threshold grid is not changed (user decision). | Plan Phase 4 (E4); 16 GB machine cannot run large models. | No E4 result exists. Phase 2–3 results of the first three models were seen. |
| 26 Nov 2026 | **A14 · Phase 4, E5: three new-law datasets (user decision: all three).** Design fixed in `docs/phase4-e5-design.md` after the data and prompts were generated and before any LLM answer or model fit on them: datasets archard, thermal, bearing (AI4I shape, 10,000 rows, failure rate 3.1–3.3 %); thresholds kept secret until publication, commitment SHA-256 of `data/e5_secret/params.json` `cef9271f582ec2ccb233560100a970a8a32ac2eabbe218a1cd236946f79038e6`; prompts L1–L3 (`prompts/manifest_e5.json`); all eight LLMs; conditions B0–B3, oracle, FORM, L1–L3; tests E5-H1 (L1 − B1 > 0), E5-H2 (main: ΔG = G_new − G_AI4I, L1, GBDT, n = 512, crossed bootstrap, Holm over 3 datasets per model), E5-H3 (mechanism vs dataset-specific B3 null), E5-H4 (L1 − L3). | Plan Phase 4 (E5); guide §15.3. | No E5 result exists. |
| 26 Nov 2026 | **A15 · Phase 4, E7: row-level memorization (Bordt et al. 2024).** Design fixed in `docs/phase4-e7-design.md` before any E7 request: header test (k = 5, 10, 25), row completion (25 positions, rng 7) and feature completion of rotational speed (25 positions, rng 8) on the real AI4I file and on the calibrated twin in the same CSV format (control); temperature 0; all eight LLMs; memorization signal = exact rotational speed and torque (the only per-row independent fields; UDI, Product ID, temperatures and tool wear are predictable); one-sided Fisher test real vs twin, Holm over 3 tests per model. | Plan Phase 4 (E7); contribution K1. | No E7 result exists. |
| 26 Nov 2026 | **A16 · Exploratory E7 analysis (user decision).** Labelled exploratory in every report and in the paper; the A15 verdict (no row memorization for any model) is unchanged. Chance model for exact recall: a guess that does not recall the row matches rotational speed and torque with probability at most q = 0.0004 (largest joint frequency of a pair in the real file); p = P(≥ hits | binomial(trials, q)); the exactly recalled rows are listed (`e7_rows.py --score`, `results/e7_chance.csv`). | The twin control has 15–25 trials per test and cannot resolve rare hits; Claude Sonnet 4.5 reproduced rows 6–8 of the file exactly (3/15 vs 0/15, Fisher p = 0.11; chance p ≈ 3 × 10⁻⁸). | **Yes**, E7 output. |
| 26 Nov 2026 | **A17 · Phase 4, E10: Turkish prompt.** Design fixed in `docs/phase4-e10-design.md` before any E10 request: L1–L4 and the rules block translated into Turkish with Turkish technical terms (identifiers, JSON keys and the row tables unchanged; same rows, seeds 101–105); all eight LLMs with the settings of prereg §4/A2 (local) and A13 (API); same parser (A4) and evaluation as Step 2.1; comparison Lk-TR − Lk-EN per model (paired over seeds, crossed bootstrap, Holm over 4 n × 2 learners per condition), mechanism R, fingerprint. Exploratory (guide §15.3 E10 'if time allows'); the English v1 results stay confirmatory. | Plan Phase 4 (E10). | No E10 result exists. |
| 26 Nov 2026 | **A18 · Phase 4, E9: external validity on NASA C-MAPSS FD001.** Design fixed in `docs/phase4-e9-design.md` before any E9 request or fit: 100 turbofan engines (20,631 cycles), binary target RUL ≤ 10 (5.33 % prevalence), 70/30 engine-level group split (seed 0), 8 core non-constant sensors (cycle excluded), few-shot n ∈ {64, 128, 256, 512} × 20 seeds + full pool; conditions B0–B3, EXPERT (7 thermodynamic features replacing oracle), L1–L3 across all 8 LLMs (120 answers, A5 rules block, A4 parser); paired comparisons vs floor, B2, B3, L3 and EXPERT (Wilcoxon + crossed bootstrap, Holm over 4 n × 2 learners per family). Exploratory (guide §15.3 E9 'if time allows'). | Plan Phase 4 (E9). | No E9 result exists. |
| 26 Nov 2026 | **A19 · L3b for the five API models (user decision, exploratory).** Design fixed in `docs/phase4-l3b-api-design.md` before any request: the unchanged L3b prompts of A11 (`prompts/manifest_phase3.json`) sent to the five A13 models with the A13 settings (25 requests); parse and evaluation as Step 3.3; per model L3b − L3 and L3b − floor (Wilcoxon + crossed bootstrap, Holm over 4 n × 2 learners), mechanism R, and counts of answers that name a physical quantity or the dataset. The reading rule for Claude (GBDT, n = 512) was fixed in advance: L3b − L3 CI < 0 and L3b − B1 not significant → gain from visible value ranges; L3b − L3 CI includes 0 and L3b − B1 significant → gain from row patterns; otherwise inconclusive. | Phase 4 check: Claude Sonnet 4.5 keeps L3 − B1 = +0.133 (GBDT, n = 512) without names; Step 3.3 covered only the three local models. | **Yes**, E4 L3 results (no L3b result for these models exists). |

Planned before Step 1.6: (a) SHA-256 of the final prompt files in `prompts/`; (b) whether the optional hinted-ceiling condition L5 (rules given in the prompt, TabGen A.8) is added. If L5 is not added by then, it is not run.

---

## 11. Outcome reading (fixed in advance)

| Outcome | Story |
|---|---|
| H1 holds, M ≈ 0, fingerprint low | LLM feature engineering on AI4I uses transferable knowledge; the protocol shows it. |
| H1 holds, M > 0 | Part of the gain on the famous benchmark is recall of its rules; M quantifies it. Strongest result. |
| Models differ in M | Size/family trend, read together with the probe table. |
| H1 fails or L2 ≈ B3 | LLM features in this model class are not distinguishable from random interactions; negative result, workshop paper. |
