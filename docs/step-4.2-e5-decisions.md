# Phase 4 · E5: three unpublished laws: implementation and result

Design fixed beforehand: [`phase4-e5-design.md`](phase4-e5-design.md) (prereg A14). Files: `e5_data.py` and `data/e5_secret/` (git-ignored until publication), [`e5_prompts.py`](../e5_prompts.py) → `prompts/rendered_e5/`, `prompts/manifest_e5.json`; [`e5_generate.py`](../e5_generate.py) → `llm_cache/fe_*_e5-*`, `features/formulas_e5_{ollama,api}.json`; [`e5_eval.py`](../e5_eval.py) → [`results/e5_main.csv`](../results/e5_main.csv), [`results/e5_pairs.csv`](../results/e5_pairs.csv), [`results/e5_transfer.csv`](../results/e5_transfer.csv), [`results/e5_mechanism.csv`](../results/e5_mechanism.csv), [`results/e5_parse.csv`](../results/e5_parse.csv), [`reports/e5.md`](../reports/e5.md), [`figures/fig7_e5.png`](../figures/fig7_e5.png).

## Implementation notes
- **Before A14 (no result existed):** the bearing overload threshold was first set on all rows, which gave a 2.2 % failure rate because overload and fatigue overlap. It was recalibrated on the rows without fatigue failure, giving 3.3 %. The committed hash (A14) is the one after this change.
- **Prompt formatting:** values ≥ 100 are printed as integers (no e-notation).
- **Generation:** 360 answers. API cost 0.76 USD; local generation about 95 min.
- **Extraction:** 54 answers needed the A4/N4 regex recovery (Qwen-Coder and Llama mostly). Invalid-formula rate 0–19 %.
- **No constant within 2 % of a secret threshold in any valid formula** (not even by chance).

## Results (n = 512 unless stated)

### Difficulty differs between datasets
GBDT floor / ceiling: archard 0.65 / 0.96, thermal 0.67 / 0.98, bearing 0.82 / 0.99; AI4I 0.46 / 0.84. Domain-free search (B2) and the exact forms (FORM) as normalized gain G:

| | G B2 | G FORM |
|---|---:|---:|
| archard | 0.43 | 0.78 |
| thermal | 0.10 | 0.68 |
| bearing | 0.69 | 0.70 |
| AI4I | 0.07 | – |

Bearing is nearly solved by domain-free search (P/C is one of the 45 pairwise ratios), so it is a weak test of knowledge. Archard and especially thermal are the informative ones.

### E5-H1 · gain on unpublished laws: holds
L1 − floor is Holm-significant by Wilcoxon at n = 512 in 47 of 48 model × dataset × learner cells (exception: gemma3:4b archard GBDT). Under the crossed bootstrap, which prereg §7.4 quotes in the abstract, it is 37 of 48: the 11 others are 7 LR cells (thermal: 5 models; archard: qwen3.5:9b; bearing: Llama) and 4 GBDT cells (archard: gemma4, gemma3:4b, Qwen-Coder; bearing: Llama) (corrected 26 Nov 2026). Unlike AI4I, **LR gains** too: archard +0.03 to +0.11 (Claude), thermal +0.01 to +0.08, bearing +0.10 to +0.18 (a single ratio such as P/C separates the overload mode linearly).

### E5-H2 · transfer, G_new − G_AI4I (L1, GBDT): no sign that the AI4I gain is benchmark-specific
- 24 model × dataset cells. **12 are Holm-significant, 10 positive and 2 negative:** gemma3:4b archard −0.29 and Claude thermal −0.28. Bearing is positive for 6 of 8 models, but that mostly reflects its ease (B2 alone reaches G 0.69).
- Archard and thermal: L1 G ranges 0.07–0.72 and 0.15–0.48; AI4I L1 G ranges 0.23–0.44. They overlap; there is no systematic AI4I advantage.
- Reading: the LLMs help about as much on laws that exist nowhere as on the famous benchmark. Together with the null memorization tests (Steps 3.2, E4), the AI4I gain is knowledge, not recall.

### E5-H3 · mechanism: holds (textbook forms yes, composite forms rarely)
- Friction power (load·speed) is found in 5/5 L1 samples by Claude, DeepSeek, Llama and GPT-4.1. P/C (load ratio) is found by almost every model in L1 and L2 (5/5).
- The composite laws are rare. Wear with grade hardness: Claude 3/5 only. Expansion ratio α·L·ΔT/clearance: Claude 3/5 (L1) and 5/5 (L2), DeepSeek 1/5, others 0. Bearing damage with the (C/P)^p life law: GPT-4.1 4/5 in L2, Claude 3/5 in L1, others ≤ 1/5.
- ΔT in thermal again cannot pass the strict rule (B3 p95 = 1.00, as on AI4I; A7).
- Same picture as on AI4I: the models supply the one-step textbook quantity, and only the largest models sometimes assemble the full multi-factor law.

### E5-H4 · names: hold mostly
L1 > L3 for most models and datasets on GBDT (archard and thermal +0.03 to +0.17). Exceptions: Claude on thermal (L3 better by 0.03) and the API models on bearing, where the ratio is easy to find from the rows alone.

## Reading for the paper
The E5 control does what it was designed for. On data whose rules exist nowhere, the same protocol gives the same qualitative result as on AI4I:
- gains from textbook physics, larger with larger models;
- composite laws found only by the largest models;
- the names carry the information.

The AI4I gain is therefore transferable knowledge. Caveat: G is not difficulty-free (bearing). The between-dataset comparison is read together with the B2 and FORM reference gains, not alone.
