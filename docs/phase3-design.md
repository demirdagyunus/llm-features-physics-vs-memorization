# Phase 3: designs fixed before any Phase 3 result

Written on 25 Nov 2026 before any Phase 3 feature was generated or any Phase 3 model was trained. Only label counts on the twin were computed (feasibility check of the shift rule below). Pre-registered as amendment A11 (`reports/prereg.md`). Result sections are added to the per-step decision documents later; this text is not edited afterwards.

## Step 3.1 · Learned-threshold condition (LT, prereg §3)

Two variants, both evaluated with LR and GBDT on every few-shot cell (n = 64…512 × 20 seeds) and on the full pool, real data, same test set:

- **LT (as preregistered).** Forms: P, |log(P/P0)| (P0 = √(3500·9000)), S_norm = wear·torque / type limit (11000/12000/13000), ΔT.
  - GBDT: raw + the 4 forms (the tree learns the thresholds).
  - LR: raw + 4 hinge features, one per form, `max(f − c, 0)` or `max(c − f, 0)`. For each form separately, c and the direction are chosen by inner stratified CV on the training cell (folds = min(5, training positives)), maximizing the mean PR-AUC of LR on raw + that hinge. Candidates c: the 5 %, 10 %, …, 95 % quantiles of the form in the training cell (19 values) × 2 directions.
  - Note: P0 and the type limits are published constants, so LT carries part of the rules.
- **LTf (threshold-free knowledge, added, not in the original prereg).** No published constant at all. Forms: P, S_raw = wear·torque, ΔT.
  - GBDT: raw + the 3 forms.
  - LR: raw + 4 hinges with learned c: `max(c_lo − P, 0)` and `max(P − c_hi, 0)` (both sides of the power band), a hinge on S_raw and a hinge on ΔT (direction learned). Same inner-CV procedure and candidates.

Reading: LT/LTf vs B0/B1 shows what "knowing the physical form and learning the threshold from data" is worth; LT vs LTf the value of the published constants; LT/LTf vs L1/L2 whether the LLM features fall short of a correct physics prior.

## Step 3.2 · Dose–response on the twin (A8)

Twin seed 0 (Step 1.2b), same rows and TWF/RNF draws for every labelling. Shift sizes s ∈ {0 (original), 0.05, 0.10, 0.20, 0.40}. For each s, each mode's count is held at its original value (PWF 91, OSF 94, HDF 94):

- **PWF:** p_hi' = 9000·(1 + s); p_lo' is chosen on a 1-W grid in [2000, 7000) so that the PWF count is closest to the original (ties: the value closest to 3500·(1 + s)).
- **OSF:** L limit' = 11000·(1 + s); M and H limits' = (12000, 13000)·(1 − u), u on a 0.0005 grid in [0, 0.7) so that the OSF count is closest to the original (ties: smallest u).
- **HDF:** ΔT threshold' = 8.6·(1 + s); rpm threshold' on a 0.5-rpm grid in [1000, 1800) so that the HDF count is closest to the original (ties: closest to 1380).
- Check: overall failure rate within ±0.3 points of the original (prereg §6); each mode count within ±5 % of the original. A violation stops the script.

Feasibility check (label counts only): all four shifts reach PWF 91, OSF 93–94, HDF 93–97 and a rate of 3.18–3.30 % (original 3.13 %). Every published constant is wrong under every shift (p_lo moves by 4–7 %, the others by s or more).

Conditions: B0, B1, B2, oracle (LR, GBDT) of the same labelling, the A8 ceiling GBDT(oracle excesses + raw), the 60 LLM samples L1–L4, LT, LTf, and two hand-written controls from guide §11.7: **CTRL-thr** (the 8 threshold-embedded formulas with the published constants, positive control: must lose value as s grows) and **CTRL-phys** (the 8 threshold-free physical formulas, negative control). n = 512 × 20 seeds and full pool.

Measures: ratio = PR-AUC / ceiling of the same labelling, ceiling = max(oracle LR, oracle GBDT, GBDT(oracle + raw)). Primary: ratio drop from s = 0 to s = 0.40 and the slope of ratio on s (OLS over the 5 shift sizes), GBDT, n = 512, with a two-level crossed bootstrap (A10; seeds and LLM samples, 2,000 draws; seeds paired across shift sizes). Holm over L1–L4 × 2 learners per LLM model. Full data: point estimates and ratio drop with a bootstrap over LLM samples and test rows. M only where the G denominator (ceiling − floor) is > 0.05 at every s.

## Step 3.3 · Strong anonymization L3b

L3 template wording, x1…x6, neutral role, the same 10 rows as L3 for each generation seed, but every column is multiplied by a positive constant c_j = exp(U(log 0.3, log 30)) drawn with `default_rng([31, gen_seed])`; the two temperature columns (x2, x3) share one constant so their difference keeps its meaning. Values are printed with 2 decimals (1 in L3) so that small scaled columns keep their resolution. The features are computed on the scaled columns of all 10,000 rows (the scaling is a fixed per-column constant, so the feature is a function of the raw row). Generation: 3 models × seeds 101–105, settings of prereg §4/A2. Comparison: L3b vs L3 (paired over seeds, Holm over 4 n × 2 learners per model) and R(g) for L3b vs L3.

## Step 3.4 · Prompt sensitivity

A second wording **v2** of L1–L4: different system-role sentence and task sentence, the same column tables, rows, rules block and settings (templates `prompts/templates/L1v2.txt` … `L4v2.txt`). 3 models × 4 conditions × seeds 101–105 = 60 answers, parsed with the Step 1.7 parser (no further prompt revision; invalid formulas are dropped and counted). Reported: v2 − v1 per condition (paired over seeds), and the share of variance in PR-AUC due to wording vs generation sample vs training seed (random-effects decomposition on GBDT/LR at n = 512). The v1 results remain the confirmatory ones.

All new prompts are saved with SHA-256 in `prompts/manifest_phase3.json` before generation.
