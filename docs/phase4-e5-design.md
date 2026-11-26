# Phase 4 · E5: new-law datasets — design fixed before any E5 result

Written 26 Nov 2026 after the three datasets and prompts were generated and before any LLM answer or model fit on them. Pre-registered as amendment A14 (`reports/prereg.md`). Results go to `docs/step-4.2-e5-decisions.md`; this text is not edited afterwards.

## Why
On AI4I the LLM gain could come from transferable knowledge or from the famous benchmark. E5 repeats the protocol on data whose rules exist nowhere: there is nothing to recall. If the LLMs find the physics here as well, the AI4I result is knowledge; if they find it on AI4I but not here, the AI4I result is suspect (guide §15.3 E5).

## Datasets (`e5_data.py`; rows, thresholds and the generator are git-ignored until publication)
Each has 10,000 independent rows, one class column and five sensor columns, two rule-based failure modes on derived quantities and a 0.1 % random mode. The failure rate is 3.1–3.3 % (AI4I 3.4 %).

| name | domain story given to the LLM | latent quantities (threshold-free) | modes |
|---|---|---|---|
| archard | bushing test rig: grade, load, sliding speed, runtime, oil temperature, humidity (distractor) | wear = load·speed·runtime / hardness(grade); friction power = load·speed; oil temperature | wear > W_lim; friction power > Pf_lim AND oil > T_lim |
| thermal | machine spindles: material, length, operating/ambient temperature, cold clearance, speed | expansion ratio = α(material)·length·(T_op − T_amb) / clearance; ΔT; speed | ratio > r_lim; ΔT > dT_lim AND speed > n_lim |
| bearing | pump bearings: type, C, P, speed, hours, viscosity (distractor) | damage = hours / L10h, L10h = (C/P)^p·10⁶/(60·n), p = 3 / 10/3; load ratio P/C | damage > d_lim; P/C > o_lim |

The thresholds were set once from target mode rates and rounded to two significant digits. Commitment: SHA-256 of `data/e5_secret/params.json` = `cef9271f582ec2ccb233560100a970a8a32ac2eabbe218a1cd236946f79038e6`; of `e5_data.py` = `9795ded42aebfcf450e0c0c4baebe80a940e8933a78952bad4f0a2f8101c14b3`.

## Prompts (`e5_prompts.py`, manifest `prompts/manifest_e5.json`)
L1 (names, units, correct story), L2 (L1 + 10 training rows, 5 failures), L3 (anonymous x1…x6, neutral role, same rows); the rules block of A5, unchanged; seeds 101–105. No threshold value appears in any prompt text (checked). No misleading-story condition (L4): it needs a new false story per dataset and is not needed for the E5 question.

## LLMs and settings
All eight models: qwen3.5:9b, gemma4:latest, gemma3:4b (local Ollama, settings of prereg §4/A2) and the five OpenRouter models of A13 (settings of A13). 8 × 3 datasets × 3 conditions × 5 = 360 answers. Same extraction, the A4 parser (applied with each dataset's column names) and no prompt revision.

## Evaluation (same code paths as Phase 2)
- Per dataset: stratified 30 % test (seed 0); n ∈ {64, 128, 256, 512} × seeds 0–19 (≥ 2 positives) and the full pool; LR and GBDT with the locked settings.
- Conditions: B0, B1, B2, B3, oracle (hinge excesses with the true thresholds; LR, GBDT), **FORM** (the threshold-free latent quantities; LR, GBDT; reference for "knows the exact form"), L1–L3 per model.
- G = (PR − floor) / (ceiling − floor), ceiling = the better oracle learner (A6).

## Hypotheses and tests (per LLM model; Holm as stated; crossed bootstrap A10)
- **E5-H1 (gain on new laws):** L1 − B1 (GBDT) > 0 at n = 512 on each dataset. Family: 3 datasets × 4 n × 2 learners per model; the full paired table for L1, L2, L3 vs floor is reported.
- **E5-H2 (transfer, main):** ΔG = G_new − G_AI4I for L1, GBDT, n = 512, per model and dataset, crossed bootstrap (seeds and samples, 2,000 draws), Holm over 3 datasets per model. ΔG < 0 with Holm p < 0.05 means "the AI4I gain does not carry over to an unpublished law of the same shape". ΔG ≥ 0 or a CI including 0 is read as "no evidence that the AI4I gain is benchmark-specific". Known confound: the new laws may simply be easier or harder for the learners; FORM's G is reported next to ΔG to show this.
- **E5-H3 (mechanism):** R(g) for each dataset's latent quantities, with a dataset-specific null of 20 B3 recipes (strict rule and A7 sensitivity). Prediction: the textbook forms (friction power load·speed, ΔT, P/C) are found more often than the composite ones (wear with hardness, expansion ratio, damage with exponent).
- **E5-H4 (names):** L1 − L3 per dataset, as H3b on AI4I.
