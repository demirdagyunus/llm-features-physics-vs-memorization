# Phase 4 · E9: external validity on NASA C-MAPSS (FD001) — design fixed before any E9 result

Written 26 Nov 2026 before any E9 LLM request or model fit (prereg A18, exploratory — guide §15.3 E9 "if time allows"). Results go to `docs/step-4.5-e9-decisions.md`.

## Why
AI4I and E5 have simple closed-form threshold laws. E9 checks external validity on a standard, realistic turbofan degradation benchmark (NASA C-MAPSS FD001; Saxena et al., 2008) where no closed-form rule exists and the sensors are noisy thermodynamic measurements.

## Data and splits (`e9_prepare.py`)
- Source: `data/cmapss_train_FD001.txt` (SHA-256 `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`), 100 turbofan engines, 20,631 cycles.
- Target: binary imminent-failure indicator `y = 1` if remaining useful life `RUL ≤ 10` cycles (1,100 positives, 5.33 % prevalence — matching AI4I's rare-event regime).
- **Group split by engine unit:** 70 engines in the training pool, 30 engines in the fixed test set (`default_rng(0)`). No engine appears in both train and test.
- Few-shot cells: `n ∈ {64, 128, 256, 512}` × 20 seeds (0–19) drawn from the 70-engine training pool (`default_rng([n, seed])`, ≥ 2 positives per cell), plus the full 70-engine training pool.
- **Input columns (8 core non-constant physical sensors; `cycle` is excluded so models predict from instantaneous sensor state):**
  `T24_R` (s2, LPC outlet total temperature [°R]), `T30_R` (s3, HPC outlet total temperature [°R]), `T50_R` (s4, LPT outlet total temperature [°R]), `P30_psia` (s7, HPC outlet total pressure [psia]), `Nf_rpm` (s8, physical fan speed [rpm]), `Nc_rpm` (s9, physical core speed [rpm]), `Ps30_psia` (s11, HPC outlet static pressure [psia]), `phi_pps_psi` (s12, fuel-flow-to-Ps30 ratio [pps/psi]).

## Conditions (LR and GBDT with locked settings)
- **B0 / B1:** raw 8 sensors (LR / GBDT).
- **B2:** raw + top 8 of 84 pairwise products/ratios by mutual information on the training cell.
- **B3:** raw + 8 random arithmetic features (`default_rng([3, seed])`).
- **EXPERT (replaces oracle):** raw + 7 textbook gas-turbine thermodynamic indicators: `T30_R - T24_R`, `T30_R / T24_R`, `T50_R / T30_R`, `P30_psia / T30_R`, `Ps30_psia / P30_psia`, `Nc_rpm / Nf_rpm`, `phi_pps_psi * Ps30_psia` (fuel flow Wf).
- **L1, L2, L3:** named sensors + turbofan story (L1), L1 + 10 training rows (5 positive, 5 negative from the `n = 512` cell of seed `gen_seed - 101`) (L2), anonymous `x1…x8` + neutral role + same 10 rows (L3). Shared rules block of A5 unchanged. All 8 LLMs × 3 conditions × 5 seeds (101–105) = 120 answers. Same parser (Step 1.7 + A4), no prompt revision.

## Analyses (exploratory, per model)
- Paired differences at `n ∈ {64, 128, 256, 512}` (20 seeds, LLM samples averaged first; Wilcoxon and crossed bootstrap A10; Holm over 4 n × 2 learners per family):
  - L1 − floor, L2 − floor, L3 − floor;
  - L2 − B2, L2 − B3, L1 − L3, L2 − EXPERT;
  - EXPERT − floor.
- Parse quality (invalid rate) per model and condition.
