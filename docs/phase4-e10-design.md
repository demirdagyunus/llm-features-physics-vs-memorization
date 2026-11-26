# Phase 4 · E10: Turkish prompt — design fixed before any E10 result

Written 26 Nov 2026 before any E10 request (prereg A17). Results: `docs/step-4.4-e10-decisions.md`.

## Question
Does the gain from LLM features depend on the prompt language? The paper is written from a Turkish university; maintenance engineers in Turkish industry would prompt in Turkish. The guide lists E10 as "if time allows"; it is exploratory.

## Prompts (`e10_prompts.py`, manifest `prompts/manifest_e10.json`)
- L1–L4 of the confirmatory run (A5) translated into Turkish with Turkish technical terms (iş mili, tork, takım aşınması, proses sıcaklığı, sera, havalandırma fanı …), including the rules block.
- Unchanged: the column identifiers (`type_ord`, `air_temp_K`, … ; x1…x6 in L3), the JSON keys (`name`, `formula`, `reason`), the example rows (same rows as the English L2/L3 for each seed) and seeds 101–105.

## Generation and evaluation
- All eight LLMs (three local with prereg §4/A2 settings, five OpenRouter with A13 settings): 8 × 4 × 5 = 160 answers.
- Parser (A4) and evaluation (`run_main.run_sample`: raw + valid features, LR and GBDT, n = 64…512 × 20 seeds + full pool) unchanged.
- Reported:
  - Lk-TR − Lk-EN per model and condition (paired over seeds, Wilcoxon and crossed bootstrap, Holm over 4 n × 2 learners);
  - invalid-formula rate;
  - fingerprint rate;
  - mechanism R(g) for TR vs EN.
