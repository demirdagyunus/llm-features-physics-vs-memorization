# Phase 4 · L3b for the five API models: design fixed before any request

Written 26 Nov 2026, before any L3b request to an API model. Pre-registered as amendment A19 (`reports/prereg.md`), exploratory. Results go to `docs/step-4.6-l3b-api-decisions.md`; this text is not edited afterwards.

## Why
The Phase 4 check found that Claude Sonnet 4.5 keeps most of its AI4I gain without column names: L3 − B1 = +0.133 at n = 512 (GBDT), and L1 − L3 is only +0.03. All five of its L3 answers contain `x3 − x2`, and it calls x2/x3 "temperature-like". Step 3.3 (L3b ≈ L3, "value-range share ≈ 0") was run only for the three local models. L3b rescales every column by a random constant, so the ~300 K and ~1500 rpm ranges are no longer visible. It tests whether the anonymous gain comes from the value ranges.

## Requests
- Models: the five E4 models of A13 (`qwen/qwen-2.5-coder-32b-instruct`, `meta-llama/llama-3.3-70b-instruct`, `deepseek/deepseek-chat-v3-0324`, `openai/gpt-4.1`, `anthropic/claude-sonnet-4.5`).
- Prompts: `prompts/rendered_phase3/L3b_g101–105.json` unchanged, each checked against `prompts/manifest_phase3.json` (A11). Scaling constants come from `default_rng([31, gen_seed])`, and the two temperatures share one constant.
- Settings as A13: temperature 0.7, max_tokens 3072, seed = generation seed where supported, no reasoning, `provider.require_parameters = true`. Cache: `llm_cache/fe_<slug>_L3b_g<seed>.json`. 25 requests; cost guard 10 USD.

## Analysis (same code paths as Step 3.3)
- Parse with the Step 1.7 parser + A4. The features are computed on the scaled columns, as in `phase3_eval.py`. Evaluation as `run_main.run_sample` (raw + features; LR and GBDT; n = 64…512 × 20 seeds and the full pool).
- Per model: L3b − L3 and L3b − floor, paired over seeds, Wilcoxon and crossed bootstrap, Holm over 4 n × 2 learners per family. Also mechanism R(P), R(ΔT), R(S_norm) and the number of answers that name a quantity (temperature, speed, torque, power, wear, Kelvin, rpm, the dataset).

## Reading fixed in advance
- **Claude, GBDT, n = 512:**
  - If L3b − L3 is negative with a bootstrap CI below 0 and L3b − B1 is not significant, the anonymous gain came from the visible value ranges. These could have been read as units or recognized as AI4I; this test cannot tell the two apart.
  - If L3b − L3 has a CI that includes 0 and L3b − B1 stays significant, the gain comes from patterns in the rows, not from value ranges.
  - Anything else is reported as inconclusive.
- The other four models are read with the same rule.
- Exploratory. No confirmatory verdict changes.
