# Step 1.5: Decisions for the feature-engineering prompts

Related files: [`prompts/build.py`](../prompts/build.py), [`prompts/templates/`](../prompts/templates/) → `prompts/rendered/*.json`, [`prompts/manifest.json`](../prompts/manifest.json), [`reports/prompts.md`](../reports/prompts.md)

This document lists the decisions taken on points that the guide (§10.3) and the pre-registration (§3–4) did not fix. No files from earlier steps were changed.

## Decisions

### D1. Language
- **Decision:** All prompts are in English.
- **Rationale:** The probe (Step 1.4) was run in English, and the probe has to match what the feature-generating prompts leak. A Turkish version is the planned E10 experiment, not part of the main run.

### D2. Templates and rendering
- **Decision:** One template per condition (`prompts/templates/L1.txt` … `L4.txt`) with `[SYSTEM]` and `[USER]` parts, plus a shared `rules.txt`. `build.py` renders one prompt per condition and generation seed (101–105): 20 prompts.
- **Rationale:** The shared rules block guarantees that the output format and the allowed operations are identical in every condition.

### D3. Wording, adapted from the guide's drafts
- **L1:** the guide's draft, translated. Type is described as "product quality variant (1 = low, 2 = medium, 3 = high)" (prereg §2; same encoding as the baselines). Failure modes and thresholds are never mentioned.
- **L2:** exactly L1 plus a block "10 rows from the training data". `build.py` checks on the templates that L2 minus that block equals L1, so L1 → L2 isolates the effect of the rows.
- **L3:** role "You are a data scientist."; columns `x1 … x6` and target `y`, in the same order as L1; the same rows as L2 for the same generation seed. Only names, units and the domain story differ from L2.
- **L4:** the guide's greenhouse story. The column identifiers stay the same as L1 (only the descriptions change), so Step 1.7 parses all named conditions with one column map.
- **L4 system role (not in the guide):** "experienced climate-control engineer and data scientist". Keeping the manufacturing role would contradict the misleading story.

### D4. Allowed operations
- **Decision:** `+ - * / ( ) log Abs sqrt Min Max`, the comparisons `<` and `>`, and powers written only as `**2` or `**3`.
- **Rationale:** The guide's list says `**` in general, but its parser only accepts `**2` and `**3`; telling the model the actual rule lowers the invalid-formula rate. Comparisons stay allowed on purpose: they are how a model embeds a threshold, which the fingerprint rate has to be able to see.

### D5. Example rows (L2, L3)
- **Decision:** For generation seed g, 5 failures and 5 non-failures are drawn with `default_rng([5, g])` from the n = 512 few-shot subset of seed g − 101, then shuffled. Values are rounded to 1 decimal; Type is shown as 1/2/3, the label as 0/1.
- **Rationale:** Prereg §4. The known confound (at small n the model has seen labelled rows outside the cell's training subset) is recorded there.
- **Checks:** no row is a test row; all rows lie in that seed's n = 512 subset; exactly 10 rows with 5 failures are rendered; L2 and L3 show the same rows for the same seed.

### D6. Leak checks
Every rendered prompt is checked; the script stops on any failure:
- none of the 7 generator constants (same counter as the probe);
- no dataset name (AI4I, Matzka, UCI, Kaggle) and no failure-mode name or code;
- in L3, no column name, unit or domain word (type, temp, rpm, torque, tool, wear, K, Nm, machine, milling, spindle, failure, …);
- L1, L2 and L4 list exactly the six identifiers that Step 1.7 parses.

The checks were also run against deliberately broken prompts (a domain word in L3, "3500 W" in L1, "AI4I" in L1, 9 rows, a damaged row block); each was caught.

### D7. Prompt length and context window
- **Measured** in each model with Ollama's `prompt_eval_count`, for the longest prompt of each condition, with the server's default context and with `num_ctx = 16384`. The counts are equal, so nothing is cut.
- **Longest prompt:** qwen3.5:9b L2, 717 tokens. With the 3072-token answer limit this is about 3,800 tokens.
- **Decision for Step 1.6:** set `num_ctx = 8192` explicitly. Ollama's default context can be 4096 depending on the server setting, which would leave little margin; a cut context would silently drop the rows or the rules.

### D8. Sampling defaults of the models
The models' Ollama Modelfiles set their own sampling defaults, which apply to every parameter the request does not override:

| Model | Modelfile defaults |
|---|---|
| qwen3.5:9b | top_k 20, top_p 0.95, presence_penalty 1.5 |
| gemma4:latest | top_k 64, top_p 0.95 |
| gemma3:4b | top_k 64, top_p 0.95 |

Step 1.6 overrides only `temperature` (0.7), `seed`, `num_predict` and `num_ctx`; the rest stay at these defaults and are recorded as such (the probe ran the same way).

### D9. Optional L5 (rules given in the prompt)
- **Decision:** not added. Per prereg §10, L5 is run only if it is added before Step 1.6.

## Result

- 20 prompts rendered, all checks passed.
- Manifest SHA-256: `36b809cded33bd8d4e130b87464975c198a186a21b9707833b4035b90600a346` (covers every template, every rendered prompt and `build.py`).
- Prompt lengths (tokens): L1 ≈ 260–268, L2 ≈ 659–717, L3 ≈ 546–619, L4 ≈ 252–263, depending on the model.

## Revision after Step 1.7 (prereg amendment A5, 25 Nov 2026)

The first generation had 6 of 12 (model, condition) cells above the 10 % invalid limit of prereg §8. §8 allows one revision of the prompt for all conditions together; the user decided to use it.

- **Changed:** only the shared `rules.txt`. Three lines were added: (1) formulas are computed row by row, with no column statistics (mean, average, sum, one-argument Min/Max); (2) a comparison gives 1/0 and conditions are combined by multiplication, with no `if/else`, `and`, `or`, `==`, `&`, `?:`; (3) square root is written `sqrt(...)`, no other powers.
- **Unchanged:** templates L1–L4, example rows, models, seeds, options.
- **Checks:** all D6 leak checks pass on the new prompts (the new lines contain no L3 domain word).
- **Lengths (tokens):** L1 ≈ 396–415, L2 ≈ 806–861, L3 ≈ 693–763, L4 ≈ 396–410. Longest: qwen3.5:9b L2, 861 + 3072 answer tokens, well below `num_ctx = 8192`.
- **New manifest SHA-256:** `ba0e90a8db9ae9ab3bd1b2f9b9e1c3bfb55a15eee5e19d8e06f1cfeaa905157b`. The first-generation prompts and manifest are kept in `archive/prompt-v1/prompts/`.
- **Possible side effect, recorded in advance:** the example `(a > 5) * (b < 3)` shows how to write a threshold feature. It is the same in every condition, so it cannot explain a difference between conditions. It may raise the share of indicator features compared with the first generation.
