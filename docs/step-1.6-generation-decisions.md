# Step 1.6: Decisions for LLM feature generation

Related files: [`llm_generate.py`](../llm_generate.py) → `llm_cache/fe_*.json`, [`features/formulas.json`](../features/formulas.json), [`results/llm_generation.csv`](../results/llm_generation.csv), [`reports/llm_generation.md`](../reports/llm_generation.md)

Settings come from the pre-registration (§4, amendments A1–A2). This document lists what the pre-registration did not fix. No files from earlier steps were changed.

## Decisions

### D1. Machine
- **Decision:** Run locally with Ollama, not on Colab.
- **Rationale:** The models are pinned by their Ollama digests. On Colab the same models would have to be loaded from other weights (transformers + bitsandbytes), which is a different model in practice and would require a new probe and an amendment. The local run took 13 minutes in total.

### D2. Guards
- Every rendered prompt is checked against `prompts/manifest.json`; every model against the digest pinned in prereg §4. A mismatch stops the script.
- The run was started under `caffeinate -i` so the machine could not sleep mid-run.

### D3. Request
- `system` and `user` messages as rendered in Step 1.5; `think: false`; options `temperature 0.7`, `seed` = generation seed, `num_predict 3072`, `num_ctx 8192`. All other sampling parameters stay at the Modelfile defaults (prereg A2).
- A cached answer is reused only if prompt hash, options and model digest all match.

### D4. One trial call before the full run
- `gemma3:4b`, L2, seed 101 was run alone first to check the pipeline. It is a regular sample with the final settings, so it was kept as part of the 60; no setting was changed after it.

### D5. Extracting the formulas (this step) vs parsing them (Step 1.7)
- **This step only extracts** the formula strings: the first JSON array of objects with a `"formula"` key, in a ```json fence or anywhere in the text. Nothing the model writes is executed.
- **Status per answer:** `ok` (the answer is only the array), `extra_text` (array found, other text around it), `bad_items` / `no_json` (no usable array).
- At most 8 formulas are kept per answer; extra ones are counted (none occurred).

## Result

| | qwen3.5:9b | gemma4:latest | gemma3:4b |
|---|---:|---:|---:|
| Answers | 20 | 20 | 20 |
| Valid JSON | 19 | 20 | 20 |
| Formulas extracted | 144 | 160 | 160 |
| Truncated at the token limit | 0 | 0 | 0 |

- **One failure:** `qwen3.5:9b` L3 seed 104 wrote invalid JSON (closing quotes missing after most `reason` strings). The formulas themselves are readable.
- **No formula contains any of the seven generator constants** (same counter as the probe). The threshold fingerprint rate is 0 before parsing.
- Total generation time 13 min; mean answer length 340–510 tokens.

## Formula problems found, decided for Step 1.7

**Decided (25 Nov 2026, user decision):** the meaning-preserving cases are normalized before parsing; the rules are pre-registered as amendment A4 in `reports/prereg.md` (N1 spaced powers, N2 case-insensitive function names with one-argument min/max rejected, N3 `<=`/`>=`, N4 regex recovery of broken JSON). Python syntax and other powers stay invalid. The dry scan below is the basis of that decision; it was done before any feature was computed.

A dry scan of the 464 extracted formulas against the guide's strict parser shows these problems:

| Problem | Count | Example | Changes meaning? |
|---|---:|---|---|
| Power with spaces, `x ** 2` | 47 | `rpm ** 2 * torque_Nm` | No; the guide's parser only accepts `**2` without spaces, a parser artifact |
| Lower-case function names | 10 | `abs(process_temp_K - air_temp_K)` | No for `abs`, `log`, `sqrt`; `max(rpm)` with one argument is a column aggregate, not a row feature |
| Other powers | 6 | `tool_wear_min ** 0.5` | Allowed operations did not include them |
| Python syntax | ≈ 25 | `1 if type_ord == 1 else 0`, `(a < 30) AND (b > 50)` | Not in the allowed grammar |
| Invalid JSON answer | 1 answer | qwen3.5:9b L3 g104 | Formulas readable |

Under the strict parser these alone could have pushed some cells above the 10 % invalid limit of prereg §8 and triggered a full regeneration, although the formulas are valid.

## Second generation (prompt v2, prereg amendment A5)

After Step 1.7 the prompt was revised once under prereg §8 (rules block only; see the Step 1.5 decisions, revision section). All 60 samples were regenerated with the same models, digests, seeds and options. The first-generation answers are kept in `archive/prompt-v1/llm_cache/`.

| | qwen3.5:9b | gemma4:latest | gemma3:4b |
|---|---:|---:|---:|
| Answers | 20 | 20 | 20 |
| Valid JSON | 20 | 20 | 20 |
| Truncated | 0 | 0 | 0 |

472 formulas; generation time 14.6 min. This generation is the one used in the main run.
