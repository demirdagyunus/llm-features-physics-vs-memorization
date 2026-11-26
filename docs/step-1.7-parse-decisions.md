# Step 1.7: Decisions for formula parsing and feature computation

Related files: [`parse_features.py`](../parse_features.py) → `features/<model>_<cond>_g<seed>.csv`, [`features/parsed.json`](../features/parsed.json), [`results/parse_formulas.csv`](../results/parse_formulas.csv), [`results/parse_quality.csv`](../results/parse_quality.csv), [`reports/parse_quality.md`](../reports/parse_quality.md)

Rules come from the pre-registration (§4, §8, amendment A4) and the guide (§10.4, §11.2). This document lists how they were implemented and what they did not fix. No files from earlier steps were changed. No model was trained and no score was computed in this step.

## Decisions

### D1. Safety layers (guide §11.2, extended)
Text written by a model is never executed. A formula passes, in order:
1. length ≤ 200 and the guide's character whitelist (`A–Z a–z 0–9 _ space . + - * / ( ) , < > =`), no `__`;
2. powers only `**2` / `**3`;
3. identifier whitelist: the six column names the model was shown (x1–x6 in L3) and `log Abs sqrt Min Max`;
4. **added:** a Python `ast` node whitelist (arithmetic, whitelisted calls, names, numbers, single comparisons). `ast.parse` only builds a tree; nothing is evaluated;
5. `sympy.parse_expr` with the guide's restricted namespace.
`log`, `Abs`, `sqrt` must have exactly one argument; `Min`/`Max` two or more.

### D2. Normalization (amendment A4)
N1 spaced powers, N2 case-insensitive function names (one-argument min/max rejected), N3 `<=`/`>=`, N4 regex recovery of broken JSON answers. First generation: N1 × 54, N2 × 6, N4 × 8 (the one broken answer, `qwen3.5:9b` L3 g104). Second generation: N1 × 53, N2 × 10, no N4 needed.

### D3. Three points where the guide's printed code contradicts its own rules
The guide's reference parser (§11.2) is kept in the script verbatim and used only for the "before" rate. The features are computed by the parser of D1, which differs in three places. Each follows a rule that was written down before Step 1.6:

| Point | Guide code as printed | This step | Basis | Formulas affected |
|---|---|---|---|---|
| Number literals such as `1e-6` | the `e` is read as an unknown name → rejected | number literals are removed before the identifier check | prompt rules: "use only the column names above and numbers" | 12 (gen 1) |
| Comparison inside arithmetic, `(rpm > 1600) * (rpm < 3000)` | sympy raises TypeError → rejected | `a > b` becomes an unevaluated indicator function (1/0), so it can be multiplied or added | prompt rules allow comparisons; prereg §5 needs them for the fingerprint rate | 7 (gen 1) |
| Division by a column that is 0 (tool wear = 0 on some rows) | inf → the whole column rejected | `a / 0 = 0`, the rule of the B2/B3 baselines | guide §10.4: "safe version for division by zero and log(≤0)" | 16 (gen 1) |

`log(|x| + 1e-9)` and `sqrt(|x|)` are the guide's own safe versions and are unchanged.

### D4. What stays invalid
As A4 and §8 state: Python syntax (`if … else`, `and/or/AND`, `&`, `?:`, `==`), powers other than 2/3 (`** 0.5`, `**(1/2)`), unknown names (`Avg`, `mean`, `torque_nm`, `air_temp_K_diff`), one-argument `Min`/`Max`, and columns that are NaN/inf or constant.

### D5. Constant column: checked on all 10,000 rows
A column is constant if its standard deviation over all 10,000 rows is 0 (this uses no labels). It is not checked per training subset; an indicator that never fires in a small training cell is left to the learner, and this is the same for every condition.
- In the first generation all 9 constant columns were thresholds on the wrong scale, e.g. `air_temp_K < 273.15` (air temperature is never below 295 K), `(torque_Nm * rpm) > 10000` (always true), and in L3 `(x3 > 2000)` where x3 is a process temperature of about 310.

### D6. Features file
- One CSV per sample, 10,000 rows in the order of `data/modeling.csv`, a column `f<i>` per valid formula, where `i` is the formula's position in the model's answer, so every column can be traced back to `parsed.json`.
- Duplicate formulas within a sample are kept as the model wrote them (prereg says nothing about them).
- Numeric constants of every formula are recorded for the fingerprint rate of Step 2.2.

## Result, first generation (prompt v1, archived)

472 formulas (464 + 8 recovered by N4); 420 valid (89.0 %), 339 under the guide's code as printed (71.8 %). Six cells were above the 10 % limit:

| Model | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| qwen3.5:9b | **15.8 %** | 8.1 % | **10.3 %** | **15.8 %** |
| gemma4:latest | 5.0 % | 5.0 % | 0.0 % | 2.5 % |
| gemma3:4b | **22.5 %** | **17.5 %** | 0.0 % | **30.0 %** |

Main causes: column aggregates (gemma3:4b, 25 of 28 invalid), Python conditionals (qwen3.5:9b, 7), thresholds on the wrong scale (9 constant columns). Following prereg §8 the user decided to revise the prompt once (amendment A5); all outputs of this generation are in `archive/prompt-v1/` and are not used further.

## Result, second generation (prompt v2, A5): used for the main run

All 60 answers valid JSON, none cut; 472 formulas; generation time 14.6 min.

| | Valid after A4 | Guide code as printed |
|---|---:|---:|
| All | 395 (83.7 %) | 276 (58.5 %) |

| Model | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| qwen3.5:9b | **28.9 %** | **13.9 %** | **17.5 %** | **34.2 %** |
| gemma4:latest | **17.5 %** | 5.0 % | **12.5 %** | **15.0 %** |
| gemma3:4b | **15.0 %** | 5.0 % | **12.5 %** | **20.0 %** |

Invalid rate after A4; bold = above 10 %.

- **The revision fixed the errors it targeted.** No column aggregates remain (0, was 25), non-integer or negative powers remain only in qwen3.5:9b (8, e.g. `tool_wear_min ** -1`). Python syntax is still written, but now almost only as `type_ord == 1` inside a product (11 formulas).
- **It created a new failure.** Indicator products became frequent (39 valid formulas with a comparison, was 16), and many of their thresholds lie outside the data range, so the column is constant: 43 constant columns (was 9). Examples: `(air_temp_K < 273.15) * (rpm > 6000)`, `(rpm < 50) * (torque_Nm > 0)` in the greenhouse story (L4), and in L3 `(x1 > 297) * (x3 > 1400)`, where x1 is the product type 1–3.
- **Other errors:** gemma3:4b L1 wrote an unbalanced bracket five times (`log(... / process_temp_K))`). gemma3:4b used a column it had invented itself (`temp_diff_K`, 6 times in L2 and L4).
- No valid formula contains a generator constant. Every sample keeps at least one valid feature.

## Consequence (prereg §8 and A5)

§8 allows only one revision, and A5 fixes in advance that the second generation is used whatever its invalid rate. Ten of 12 cells are now above 10 %; this is reported and nothing further is regenerated. Invalid formulas are dropped and counted (§8). The analysis runs on the valid features in `features/*.csv`.

**For the write-up:** most invalid formulas in generation 2 are thresholds outside the observed range. This happens even in L2/L3, where 10 rows show the real values. It fits the probe result (Step 1.4): the models do not know the dataset's value ranges.
