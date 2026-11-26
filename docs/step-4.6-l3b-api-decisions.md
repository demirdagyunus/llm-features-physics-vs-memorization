# Phase 4 · L3b for the five API models: implementation and result

Design fixed beforehand: [`phase4-l3b-api-design.md`](phase4-l3b-api-design.md) (prereg A19, exploratory). Files: [`e4_l3b.py`](../e4_l3b.py) → `llm_cache/fe_<slug>_L3b_g*.json`, [`features/formulas_e4_l3b.json`](../features/formulas_e4_l3b.json), [`features/parsed_e4_l3b.json`](../features/parsed_e4_l3b.json), [`results/e4_l3b_main.csv`](../results/e4_l3b_main.csv), [`results/e4_l3b_pairs.csv`](../results/e4_l3b_pairs.csv), [`results/e4_l3b_mechanism.csv`](../results/e4_l3b_mechanism.csv), [`reports/e4_l3b.md`](../reports/e4_l3b.md), log `results/e4_l3b.log`.

## Implementation notes
- 25 requests, all answered (one DeepSeek retry after a provider 502). Cost 0.078 USD.
- 6 answers had JSON that did not parse as a whole (Qwen-Coder 1, Llama 3, Claude 1). Their formulas were recovered by the A4/N4 regex. 196 of 200 formulas are valid.
- No answer names a physical quantity or the dataset (regex for temperature, speed, torque, power, wear, Kelvin, rpm, AI4I, machine …). The single hit is a Qwen-Coder answer using the word "power" generically. In L3, Claude had called x2/x3 "temperature-like"; in L3b it calls them "similar-magnitude features".

## Result (n = 512, crossed bootstrap)

| model | L3b − L3, GBDT [CI] | L3b − B1, GBDT [CI] | R(P) L3 → L3b | R(ΔT) L3 → L3b |
|---|---:|---:|---|---|
| **Claude Sonnet 4.5** | −0.006 [−0.031, 0.018] | **+0.127 [0.099, 0.156]** (Holm p < 0.001) | 0.98 → 0.93 | 1.00 → 1.00 |
| DeepSeek V3 | −0.006 [−0.074, 0.064] | +0.058 [0.002, 0.116] (Holm n.s.) | 0.90 → 0.91 | 0.77 → 0.79 |
| GPT-4.1 | −0.006 [−0.074, 0.066] | +0.037 [−0.013, 0.097] | 0.93 → 0.88 | 0.40 → 0.73 |
| Llama 3.3 70B | −0.031 [−0.088, 0.030] | +0.016 [−0.022, 0.063] | 0.88 → 0.94 | 0.78 → 0.61 |
| Qwen2.5-Coder-32B | −0.032 [−0.072, 0.007] | −0.012 [−0.033, 0.010] | 0.98 → 0.95 | 0.57 → 0.58 |

On LR, L3b − L3 is −0.02 to −0.03 for Qwen-Coder, GPT-4.1 and Claude. These differences are Wilcoxon-significant but not significant under the bootstrap.

## Reading (rule fixed in A19)
- **Claude: the anonymous gain comes from patterns in the rows, not from the value ranges.** L3b − L3 has a CI that includes 0, and L3b − B1 stays significant (+0.127). Rescaling hides the ~300 K and ~1,500 rpm ranges, and Claude's features stay the same:
  - `x3 − x2` in 5/5 answers ("gap between similar-magnitude features");
  - `x5 · x6` (torque · wear) in 4/5;
  - `x5 / x4` or `x5² / x4` (torque relative to speed).
  It reads them from the 10 example rows, without naming any quantity. This is neither unit reading nor dataset recognition.
- **Caveat:** by design (A11), the two temperature columns share one scale constant. Their similar magnitude stays visible, and that is the cue Claude names. Without that shared constant the difference would lose its meaning.
- The other four models: L3b ≈ L3 as for the local models (Step 3.3), and L3b − floor is not bootstrap-significant.

## Consequence for the story
- Step 3.3's "value-range share ≈ 0" now holds for all 8 models.
- What Claude does differently is data analysis of the example rows. It finds ΔT and the strain product from 10 anonymous rows, while the other models mostly do not.
- "Names carry the gain" stays true for 7 of 8 models. For Claude, most of the gain survives without names and without value ranges.
- This strengthens the no-memorization reading: the model that knows AI4I best gets its anonymous gain from the rows in front of it.
