# Phase 4 · E4: more LLMs via OpenRouter — design fixed before any E4 result

Written 26 Nov 2026 before any E4 request was sent. Pre-registered as amendment A13 (`reports/prereg.md`). Result sections go to `docs/step-4.1-e4-decisions.md`; this text is not edited afterwards.

## Why
Phase 2–3 used three small local models (4–10B). The guide (§15.3 E4) asks for at least a code model, a larger open model and an API model, each with the probe and L1–L4. The 16 GB machine cannot run large models, so these run through the OpenRouter API (user decision, 26 Nov 2026).

## Models (OpenRouter ids; the id, the serving provider and the returned model string are stored with every answer)

| id | role | reasoning |
|---|---|---|
| `qwen/qwen-2.5-coder-32b-instruct` | code model (guide's model family; the 7B is not served) | none |
| `meta-llama/llama-3.3-70b-instruct` | large open dense model | none |
| `deepseek/deepseek-chat-v3-0324` | large open MoE model (671B) | none |
| `openai/gpt-4.1` | API model, OpenAI | none |
| `anthropic/claude-sonnet-4.5` | API model, Anthropic | off (not requested) |

All five are non-reasoning or have reasoning switched off, matching `think: false` of prereg §4.

## Requests
- Same prompts as the confirmatory run: `prompts/rendered/L1–L4_g101–105.json`, checked against `prompts/manifest.json` (A5). Probe questions A and B of Step 1.4, verbatim from `probe.py`, seeds 0–4.
- temperature 0.7, max_tokens 3072, seed = generation seed (the probe: 0–4) where the model supports `seed` (all except Claude), top_p not set, `provider.require_parameters = true`.
- Every answer is cached in `llm_cache/` and never requested again. API sampling is not bit-reproducible; the cache is the record.
- Extraction (Step 1.6), parser (Step 1.7 + A4) and evaluation code are unchanged. No prompt revision for these models (A5 allowed only one, already used); invalid formulas are dropped and counted.

## Analyses (per model, same rules as for the first three models)
- Probe score (A, B), unit-matched hits, dataset identification (Table 1).
- H1 family (L2 − floor, 4 n × 2 learners, Holm), secondary comparisons, full data, equivalent labels; crossed bootstrap (A10).
- H2: R(g) with the 20-recipe B3 rule (strict) and the A7 sensitivity; fingerprint rate.
- **H3d for E4 models (confirmatory, A13):** dose–response on the twin with the Step 3.2 thresholds (A11). The test is the **excess ratio drop** of A12(a): drop(condition) − drop(CTRL-phys) from s = 0 to s = 0.40, n = 512, crossed bootstrap (2,000 draws), Holm over L1–L4 × 2 learners per model. A positive excess drop with Holm p < 0.05 is reported as rule-level memorization. The raw ratio drop (A8) is reported next to it. For the first three models this analysis stays exploratory (A12), because their results were seen first.
- Reference rows (B0–B3, oracles, CEIL, CTRL-thr, CTRL-phys) are the rows already computed in Steps 2.1 and 3.2. The code is deterministic and the twin, splits and seeds are the same.

## Cost guard
5 models × (10 probe + 20 feature answers) = 150 requests. The expected cost is below 3 USD (OpenRouter list prices, 26 Nov 2026). The script stops if the account usage rises by more than 10 USD during the run.
