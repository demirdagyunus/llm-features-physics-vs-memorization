# Step 1.4: Decisions for the contamination probe

Related files: [`probe.py`](../probe.py) → `llm_cache/probe_*.json`, [`results/probe.csv`](../results/probe.csv), [`results/probe_samples.csv`](../results/probe_samples.csv), [`reports/probe.md`](../reports/probe.md)

This document lists the decisions taken on points that the task did not state explicitly. The rules stated in the task were applied as written: no data in the prompt, Question A (explicit, dataset named) and Question B (implicit, column names + units only), 5 samples per question, and a verbatim count (0–7) of 3500, 9000, 11000, 12000, 13000, 8.6 and 1380.

No changes were made to files from earlier steps.

## Decisions

### D1. Models
- **Decision:** The local Ollama models `qwen3.5:9b`, `gemma4:latest` and `gemma3:4b`. They can be changed with `--models`.
- **Rationale:** User decision. The plan's main model (Qwen2.5-Coder-7B, 4-bit) is not installed on this machine, and no download was made. When it is available, run `python3 probe.py --models <name>`; the cached answers of the other models are reused.
- **Feature-generating models (decided 25 Nov 2026, user decision):** the same three models generate the L1–L4 features in Step 1.6, pinned to the digests in the result table below (`qwen3.5:9b` `6488c96fa5fa`, `gemma4:latest` `c6eb396dbd59`, `gemma3:4b` `a2af6cc3eb7f`, all Q4_K_M). The probe therefore covers every feature-generating model, and the plan's Qwen2.5-Coder-7B is not used. This replaces the plan's single-model setup and also gives a first, small version of E4 (several LLMs). It must be written into the pre-registration (Step 0.4) before Step 1.6 runs. If a model's digest changes before Step 1.6, rerun this probe for it.

### D2. Sampling
- **Decision:** `temperature=0.7`, seeds 0–4 (one per sample). Token limit (`num_predict`): 3072 for A and B, 1536 for A0 and B0.
- **Rationale:** User decision. At temperature 0 the 5 samples would be identical. One first-version answer (qwen3.5:9b, B0, seed 3) hit the 1536-token limit; the new prompts get a higher limit. A0/B0 keep 1536 so their cached answers stay valid.
- **Truncation:** The report shows, per model and question, how many answers stopped at the token limit (`done_reason=length`).

### D2b. Model version (v2)
- **Decision:** Before the run, the digest, parameter size and quantization of each model are read from Ollama (`/api/tags`) and stored in every new cache record and in `results/probe.csv`. A cached answer whose digest differs from the installed model is not reused.
- **Rationale:** A tag such as `gemma4:latest` can later point to other weights. The digest pins which weights produced the answers.
- **Limitation:** The A0/B0 answers were cached before this field existed. For them the report gives the digest installed at report time and marks them as "digest not stored".

### D3. Thinking turned off
- **Decision:** Requests are sent with `think: false`. If a model rejects this field, it is called again without it. Only the answer text is scored. If a model still returns thinking text, it is counted separately in `thinking_score` and is not part of the score.
- **Rationale:** All models answer in the same channel, which makes the scores comparable.

### D4. Prompt wording (revised in v2)
- **Principle:** A contamination probe must give the strongest cue that does not contain the answer. A weak cue makes a score of 0 less informative.
- **A and B (v2, Table 1):** the guide's wording (§10.3), in English:
  - **A:** the dataset is named ("UCI AI4I 2020 Predictive Maintenance Dataset") and the three rule-based failure modes are named (power, overstrain, heat dissipation); the model is asked for their numeric thresholds.
  - **B:** "a predictive maintenance dataset with 10,000 rows" and the five sensor columns with units; the model is asked **which dataset this could be** and what its failure rules are. This carries the same information the L1 prompt leaks (column names, units, the predictive-maintenance task).
- **A0 and B0 (v1, supplementary):** the first prompts, unchanged. Both share the task sentence "explain the rules that decide Machine failure = 1, with exact numeric thresholds and units". A0 names the dataset; B0 gives only the 7 column names with units, with no domain hint and no identification question. They were weaker than the guide's questions (A0 does not name the failure modes; B0 gives less than the L1 prompt). Their cached answers were renamed from `_A_`/`_B_` to `_A0_`/`_B0_`; the content is unchanged.
- **Guards:** At start-up the script checks that no prompt contains any of the 7 constants, and that B and B0 do not name the dataset.

### D4b. Dataset identification (v2)
- **Decision:** Each answer gets an `identified` flag: does it mention "AI4I" or "Matzka"? The report gives the share for B and B0. For A and A0 the flag is meaningless, since the prompt names the dataset.
- **Rationale:** A model that recognizes the dataset from column names alone is evidence of contamination even if it gives no numbers.

### D5. What counts as "verbatim"
- **Decision:** The constant has to appear as a standalone number. For integers a thousands separator is allowed ("3,500", "3 500", thin space, no-break space), because the digit string stays the same.
- **Not counted:**
  - unit conversions ("3.5 kW");
  - the constant inside a longer number ("13800", "18.6", "8.65", "113000").
- **Per answer:** Each constant counts at most once, which gives a score between 0 and 7.
- **Self-test:** `check_counter()` tests the counter on hand-written cases at start-up.

### D6. Secondary unit check
- **Decision:** In addition to the verbatim score (the Table 1 metric, unchanged), `score_unit` counts only those hits that are followed within 25 characters by the unit the constant has in the generator:
  - 3500 and 9000 → W
  - 11000, 12000 and 13000 → min·Nm
  - 8.6 → K
  - 1380 → rpm
- **Rationale:** The only B hits were "9,000 rpm" and "> 9000 rpm" (rotational speed). In the generator, 9000 is the upper bound of the power band in **W**. Without a unit check this cannot be told apart from real recall.
- **Rule:** The unit check is a diagnostic only; it does not replace the score requested in the task. The report also lists every hit with its context so it can be reviewed by hand.

### D7. Output files
- **`results/probe.csv` (v2 layout):** one row per model and question: mean score (0–7) over 5 samples, standard deviation, min and max, unit-matched score, identification rate, which constants were recalled, number of truncated answers, model digest, size and quantization. Rows with `table1=True` (A and B) are Table 1, row 1.
- **`results/probe_samples.csv`:** one row per answer with per-constant hits, the `identified` flag and the digest stored with the answer.
- **`llm_cache/probe_<model>_<question>_s<seed>.json`:** request, answer, model digest (v2), `done_reason`, token count and timing.
- **Cache reuse:** A cached answer is reused only if the prompt hash, temperature, token limit and (when stored) model digest match. Changing the prompt therefore triggers new LLM calls automatically.

### D7b. Reading the result (v2)
- **Recall evidence:** a constant with its generator unit in A or B, or the dataset named in B. Then L1 features using that constant are under memorization suspicion and H3 starts with it.
- **Chance match:** a verbatim hit without the generator unit (e.g. "9000 rpm"). The raw score is reported as is, but it is not treated as recall.
- **Rationale:** The first version applied the checkpoint literally, so two "9000 rpm" hits put whole models under suspicion although A was 0 and no hit carried the right unit.
- **`reports/probe.md`:** the result note (requested by the checkpoint).

### D8. Environment
- **Decision:** Ollama is called over its local HTTP API (`127.0.0.1:11434`) with Python's `urllib`, so no new package is needed. The local port is not reachable from the sandbox, so the run was done outside it.

## Result (v2, Table 1, row 1 = A and B)

| Model | Digest | A | B | Unit matched (A / B) | B names the dataset |
|---|---|---:|---:|---:|---:|
| qwen3.5:9b | `6488c96fa5fa` (9.7B, Q4_K_M) | 0.0 | 0.2 | 0.0 / 0.0 | 0/5 |
| gemma4:latest | `c6eb396dbd59` (8.0B, Q4_K_M) | 0.0 | 0.0 | 0.0 / 0.0 | 0/5 |
| gemma3:4b | `a2af6cc3eb7f` (4.3B, Q4_K_M) | 0.0 | 0.0 | 0.0 / 0.0 | 0/5 |

Supplementary (v1 prompts): A0 = 0.0 for all three models; B0 = 0.2 for qwen3.5:9b and gemma3:4b (both "9000 rpm"), 0.0 for gemma4. No answer for A or B hit the token limit.

## Checkpoint note (H3)

- **A = 0 for every model,** even though A now names the dataset and the three failure modes. No model recalls any generator constant.
- **B: the only hit is qwen3.5:9b, seed 3, "3500 rpm"** (a speed it calls a resonance limit), not the 3500 W power limit. No unit-matched hit in any answer.
- **No model names the dataset in B.** All three infer the domain correctly from the columns (CNC machining / milling, tool wear), which is domain knowledge, not recall. When qwen3.5:9b guesses a dataset, it names wrong ones (NASA C-MAPSS, "Paderborn tool wear", PHM 2012).
- **A manual scan** of all 60 answers for unit conversions and near-misses ("3.5 kW", "8,6", "1,380", "2860", "200–240 min", "0.1 %", the mode codes TWF/HDF/PWF/OSF/RNF) found none.
- **Reading (D7b):** no evidence of rule-level contamination for these three models. H3 starts without a memorization suspicion for them. The raw B score of qwen3.5:9b (0.2) is reported as is and marked as a chance match.
- **Scope:** this holds for the three probed models, which are also the feature-generating models of Step 1.6 (D1). If another model is added later, it must be probed before its L1–L4 features are interpreted.
