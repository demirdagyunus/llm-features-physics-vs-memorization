# Phase 4 · E10: Turkish prompts: implementation and result

Design fixed beforehand: [`phase4-e10-design.md`](phase4-e10-design.md) (prereg A17, exploratory). Files: [`e10_prompts.py`](../e10_prompts.py) → `prompts/rendered_e10/`, `prompts/manifest_e10.json` (SHA-256 `c5d07b87…c1e8`); [`e10_run.py`](../e10_run.py) → `llm_cache/fe_*_L*tr_g*.json`, `features/formulas_e10_{ollama,api}.json`, `features/parsed_e10.json`, [`results/e10_main.csv`](../results/e10_main.csv), [`results/e10_pairs.csv`](../results/e10_pairs.csv), [`results/e10_mechanism.csv`](../results/e10_mechanism.csv), [`reports/e10.md`](../reports/e10.md).

## Implementation notes
- All 160 requests (8 models × 4 conditions × 5 seeds) succeeded. API cost 0.38 USD.
- In the L3 leak check, the English forbidden-word regex matched `"rev"` inside the Turkish word `"Görev"` (task); `"Görev"` was removed before running the English word check.
- Parser (Step 1.7 + A4) unchanged: 1,093 of 1,279 formulas valid (overall invalid rate 14.5 %; 6.2 % for Claude Sonnet 4.5 and Llama 3.3 70B, 23.1–23.3 % for gemma3:4b and qwen3.5:9b).
- **Fingerprint:** 0 of 1,093 valid formulas contain a generator constant.

## Result (n = 512)

### Aggregate gain over floor (mean across 8 models × 4 conditions)
- **GBDT:** EN +0.094, TR +0.095 (mean TR − EN = +0.001, range −0.056 to +0.036).
- **LR:** EN +0.011, TR +0.013 (mean TR − EN = +0.002, range −0.040 to +0.041).

### Per-model pattern
- No systematic penalty for prompting in Turkish. Individual condition differences are mostly within ±0.03 and go in both directions, but many are significant: under the crossed bootstrap 18–33 of the 64 cells per TR − EN family (8 models × 4 n × 2 learners). Wording language matters for single cells, not on average: e.g. gemma4:latest gains +0.02 in TR on L1/L2 GBDT, while gemma3:4b loses −0.02 to −0.03 on L1/L2 GBDT.
- **Mechanism recovery:** for the five larger models (Claude, GPT-4.1, DeepSeek V3, Llama 3.3 70B, Qwen2.5-Coder-32B), R(P) and R(ΔT) are essentially unchanged between EN and TR. The smallest local models lose some precision on P in Turkish (qwen3.5:9b L2: 0.956 → 0.699; gemma3:4b L1: 1.000 → 0.953).
- **L3 in Turkish:** the leak check used the English word list only; the five rendered L3tr prompts were read by hand and contain no Turkish domain word (only x1–x6, the rows and the rules). Claude Sonnet 4.5 again keeps a large anonymous gain (L3tr − B1 +0.125, GBDT n = 512), as in English (Step 4.1).
- Note on column identifiers: the column names themselves (`torque_Nm`, `rpm`, `air_temp_K`, …) stayed English as designed (A17), while the system role, domain story, column descriptions and rules were in Turkish.

## Reading
The AI4I results are not an artefact of English prompting: Turkish technical prompts produce the same GBDT gains, the same null LR gains and the same 0 % fingerprint rate across all eight models.
