# Phase 4 · E4: five more LLMs via OpenRouter: implementation and result

Design fixed beforehand: [`phase4-e4-design.md`](phase4-e4-design.md) (prereg A13). Files: [`e4_generate.py`](../e4_generate.py) → `llm_cache/or_probe_*`, `llm_cache/fe_<slug>_*`, [`features/formulas_e4.json`](../features/formulas_e4.json), [`results/e4_generation.csv`](../results/e4_generation.csv), [`results/e4_probe_samples.csv`](../results/e4_probe_samples.csv); [`e4_eval.py`](../e4_eval.py) → [`results/e4_main.csv`](../results/e4_main.csv), [`results/e4_pairs.csv`](../results/e4_pairs.csv), [`results/e4_mechanism.csv`](../results/e4_mechanism.csv), [`results/e4_dose.csv`](../results/e4_dose.csv), [`results/e4_dose_did.csv`](../results/e4_dose_did.csv), [`reports/e4.md`](../reports/e4.md), [`figures/fig6_models.png`](../figures/fig6_models.png).

## Implementation notes (deviations from the design text, none seen-result driven)
- **Probe seed:** one provider rejects `seed = 0`, so the probe sends API seed = probe seed + 1 (1–5). The feature prompts use 101–105 as designed. Found on the first request, before any answer existed.
- **Key handling:** the OpenRouter key is read from `ml-lab-009/.env` (mode 600, listed in `.gitignore`). It is never written to a cache file, log or report.
- **Providers:** OpenRouter routed Llama 3.3 70B to several providers (Groq, Cloudflare, CoreWeave, Parasail); the others were served by one provider each (Claude: AWS; DeepSeek: Featherless; GPT-4.1: OpenAI; Qwen-Coder: Cloudflare). The provider is stored per answer.
- **Extraction:** 19 answers (Qwen-Coder 7, Llama 11, Claude 1) had JSON that did not parse as a whole. As fixed in A4 (N4), their `"formula"` fields were recovered by regex. 4 Claude L3 answers had text around the array (`extra_text`, used).
- **Cost:** 0.44 USD for 150 requests (Claude 0.19, GPT-4.1 0.08).

## Results

### Table 1 · probe (score = generator constants named, 0–7; mean of 5)

| model | A | B | unit-matched (B) | names AI4I in B |
|---|---:|---:|---:|---:|
| qwen3.5:9b / gemma4 / gemma3:4b (Phase 1) | 0 | 0–0.2 | 0 | 0 % |
| Qwen2.5-Coder-32B | 0.0 | 0.2 | 0.0 | 0 % |
| Llama 3.3 70B | 0.2 | 0.0 | 0.0 | 0 % |
| DeepSeek V3 | 0.6 | 1.6 | 1.4 | 100 % |
| GPT-4.1 | 0.0 | 0.2 | 0.0 | 100 % |
| **Claude Sonnet 4.5** | **5.8** | **6.2** | **6.2** | **100 %** |

Claude Sonnet 4.5 names the dataset from the column names alone and states the published rules almost completely (3500/9000 W, 11000/12000/13000 min·Nm, 8.6 K, 1380 rpm, with units). This is the first clear rule-level contamination in the study.

### H1
LR part: 0/5 models (L2 − B0 ≤ +0.015). GBDT part: 5/5 (L2 − B1 at n = 512: +0.09 to +0.16; Claude highest), robust under the crossed bootstrap. Full data: L2 − B1 ≥ +0.046 for all, so the "< 0.02" part fails. **H1 fails for all five**, with the same LR/GBDT split as before.

### H2 · mechanism and fingerprint
P is found in 5/5 L1 samples by Claude and DeepSeek, 4/5 by GPT-4.1, fewer by Qwen-Coder and Llama. Type-normalized strain is found more often than in Phase 2 (Claude 3/5 in L1 and L2, GPT-4.1 2/5). |log(P/P0)| is found by no model. **0 of 799 formulas (716 valid) contain a generator constant**, Claude's included. Claude's features are textbook physics (power in kW, ΔT, wear·torque) plus generic indicators such as `(tool_wear_min > 200) * (torque_Nm > 40)`.

### H3d · memorization test on the twin (confirmatory for these five models, A13)
- Excess drop vs CTRL-phys, n = 512, Holm over L1–L4 × 2 learners per model: **one cell meets the rule**, GPT-4.1 L2 LR +0.042 [0.009, 0.073], Holm p = 0.049. By the preregistered rule it is reported as a rule-level memorization signal. Context: its size is 6 % of the positive control (+0.66 on LR), the GBDT cell for the same samples is −0.054, GPT-4.1 named no constant in the probe, and its formulas contain none. A borderline, isolated result.
- **Claude Sonnet 4.5: no memorization signal** (all eight cells ≤ 0 or CIs include 0; L1 LR −0.027 [−0.045, −0.007]).
- L3 again shows positive LR excess drops for several models (Llama +0.070, DeepSeek +0.064, GPT-4.1 +0.030; not Holm-significant) and clearly negative GBDT ones. This is the pattern already seen in Phase 3 and is still unexplained.

## Reading
1. **"Knowledge without use"** (guide §5, interesting failure c). The model that knows the AI4I rules best (Claude: 6.2/7 constants with units, dataset named) does not put them into its features when it is asked to engineer features from the same column names: fingerprint 0, no drop under shifted thresholds. Recall of the rules on request and use of the rules in feature engineering are different things. This is a stronger and more interesting result than "no memorization": contamination was present and measurable, and the feature-engineering pipeline was immune to it in this setting.
2. **The two strongest GBDT gains come from frontier API models** (L2 − B1 at n = 512: Claude +0.16, DeepSeek +0.13), but there is no monotone size trend: GPT-4.1 +0.11 equals gemma3:4b (4B) +0.11, and Llama 3.3 70B (+0.09) and Qwen2.5-Coder-32B (+0.10) are below it (corrected 26 Nov 2026; the first version said "larger models give larger gains"). Even the best stays below the constant-free physics prior LTf (+0.19), and none helps LR.
3. The study-level conclusions of Phases 2–3 hold across 8 models from 4B to frontier API models, with one exception below.
4. **Names are not the main channel for Claude Sonnet 4.5 (check, 26 Nov 2026).** Its anonymous L3 features keep most of the gain: L3 − B1 = +0.096/+0.133 at n = 256/512 (GBDT, significant under the crossed bootstrap), L1 − L3 only +0.03. All 5 L3 answers contain `x3 − x2`, and Claude calls x2/x3 "temperature-like" from the ~300 K values; R(ΔT) = 1.00, R(P) = 0.98, R(S_norm) = 0.93. For the other four API models L1 − L3 is +0.04 to +0.10 (GBDT, n = 512). The same appears in Turkish (E10: Claude L3tr − B1 = +0.125). Its L3 excess drop on the twin is negative (GBDT −0.057), so this is not threshold use. **Resolved by A19 (Step 4.6):** with rescaled columns (L3b) Claude keeps the gain (L3b − L3 −0.006 [−0.031, 0.018], L3b − B1 +0.127). The gain comes from patterns in the example rows, not from value ranges or dataset recognition. L3b ≈ L3 also holds for the other four API models.
5. **Multiplicity in H3d:** the five confirmatory families are each Holm-corrected at 0.05, not across models. Under the null, the chance of at least one positive family among five is about 0.23, which is the context for the single GPT-4.1 cell.
