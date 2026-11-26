# Feature-engineering prompts (Step 1.5)

Templates: `prompts/templates/`. Rendered prompts: `prompts/rendered/`. Manifest SHA-256: `36b809cded33bd8d4e130b87464975c198a186a21b9707833b4035b90600a346`.

## Checks (all passed)

- No example row is a test row; every row comes from the n = 512 few-shot subset of seed (generation seed − 101).
- Each L2/L3 prompt has 10 rendered rows, 5 of them failures.
- No prompt contains any of the 7 generator constants, names the dataset, or names a failure mode.
- L3 contains no column name, unit or domain word.
- The column tables of L1, L2 and L4 list exactly the identifiers Step 1.7 will parse.
- L2 equals L1 plus the row block (checked on the templates).
- L1 and L4 are identical across the five generation seeds (no rows).
- Distinct row sets: L2 5, L3 5 (one per generation seed).
- L2 and L3 show the same rows for the same generation seed (only names differ).

## Example rows (row positions in `data/modeling.csv`)

| Generation seed | Drawn from | Rows (L2 and L3) |
|---:|---|---|
| 101 | 512 / seed 0 | 4164, 7879, 4071, 9026, 9156, 3684, 6239, 194, 4997, 6436 |
| 102 | 512 / seed 1 | 4632, 693, 8444, 9174, 4117, 2832, 4030, 4510, 4770, 1488 |
| 103 | 512 / seed 2 | 9309, 2923, 9700, 4323, 3739, 4355, 1162, 3457, 4855, 4435 |
| 104 | 512 / seed 3 | 9407, 2051, 6255, 5777, 6078, 7953, 3793, 4326, 7968, 194 |
| 105 | 512 / seed 4 | 8679, 168, 4611, 3760, 1162, 6160, 1437, 9024, 1222, 7662 |

## Prompt length

| model | condition | gen_seed | tokens_default_ctx | tokens_ctx_16384 | cut_by_default_ctx |
|---|---|---|---|---|---|
| qwen3.5:9b | L1 | 101 | 260 | 260 | False |
| qwen3.5:9b | L2 | 101 | 717 | 717 | False |
| qwen3.5:9b | L3 | 101 | 619 | 619 | False |
| qwen3.5:9b | L4 | 101 | 252 | 252 | False |
| gemma4:latest | L1 | 101 | 266 | 266 | False |
| gemma4:latest | L2 | 101 | 659 | 659 | False |
| gemma4:latest | L3 | 101 | 546 | 546 | False |
| gemma4:latest | L4 | 101 | 261 | 261 | False |
| gemma3:4b | L1 | 101 | 268 | 268 | False |
| gemma3:4b | L2 | 101 | 661 | 661 | False |
| gemma3:4b | L3 | 101 | 548 | 548 | False |
| gemma3:4b | L4 | 101 | 263 | 263 | False |

## Prompts

### L1 (g101)

```text
[SYSTEM]
You are an experienced manufacturing and maintenance engineer and data scientist.

[USER]
We are building a model that predicts, from the process records of a CNC milling machine, whether the machine will fail in the next operation. Very little labelled data is available.

Columns:
  type_ord        product quality variant (1 = low, 2 = medium, 3 = high)
  air_temp_K      ambient air temperature [K]
  process_temp_K  process temperature [K]
  rpm             spindle rotational speed [rev/min]
  torque_Nm       spindle torque [Nm]
  tool_wear_min   total usage time of the cutting tool [min]

Task: propose AT MOST 8 new features, derived from these columns, that will help separate failures from normal operations.

Rules:
- Use only these operations: + - * / ( ) log Abs sqrt Min Max, the comparisons < and >, and powers written as **2 or **3
- Use only the column names above and numbers
- Your answer must be ONLY a JSON array, with no other text:
  [{"name": "...", "formula": "...", "reason": "one sentence"}]
```
### L2 (g101)

```text
[SYSTEM]
You are an experienced manufacturing and maintenance engineer and data scientist.

[USER]
We are building a model that predicts, from the process records of a CNC milling machine, whether the machine will fail in the next operation. Very little labelled data is available.

Columns:
  type_ord        product quality variant (1 = low, 2 = medium, 3 = high)
  air_temp_K      ambient air temperature [K]
  process_temp_K  process temperature [K]
  rpm             spindle rotational speed [rev/min]
  torque_Nm       spindle torque [Nm]
  tool_wear_min   total usage time of the cutting tool [min]

10 rows from the training data (failure = 1 means the machine failed):
  type_ord  air_temp_K  process_temp_K       rpm  torque_Nm  tool_wear_min   failure
         1       302.2           310.6    1346.0       47.5          109.0         1
         2       300.8           312.3    1535.0       40.3           71.0         0
         1       301.9           310.6    1331.0       68.6           85.0         1
         2       297.5           308.4    1685.0       28.1           15.0         0
         2       297.5           308.4    1369.0       54.8          145.0         0
         1       302.0           311.2    1270.0       65.3          182.0         1
         1       301.2           310.7    1644.0       31.6          166.0         0
         2       298.2           308.5    2678.0       10.7           86.0         1
         2       303.6           312.8    2659.0       11.4           26.0         1
         1       300.4           310.0    1769.0       26.1           38.0         0

Task: propose AT MOST 8 new features, derived from these columns, that will help separate failures from normal operations.

Rules:
- Use only these operations: + - * / ( ) log Abs sqrt Min Max, the comparisons < and >, and powers written as **2 or **3
- Use only the column names above and numbers
- Your answer must be ONLY a JSON array, with no other text:
  [{"name": "...", "formula": "...", "reason": "one sentence"}]
```
### L3 (g101)

```text
[SYSTEM]
You are a data scientist.

[USER]
Binary classification problem. Columns: x1, x2, x3, x4, x5, x6. Target: y (0/1). Very little labelled data is available.

10 rows from the training data:
        x1        x2        x3        x4        x5        x6         y
         1     302.2     310.6    1346.0      47.5     109.0         1
         2     300.8     312.3    1535.0      40.3      71.0         0
         1     301.9     310.6    1331.0      68.6      85.0         1
         2     297.5     308.4    1685.0      28.1      15.0         0
         2     297.5     308.4    1369.0      54.8     145.0         0
         1     302.0     311.2    1270.0      65.3     182.0         1
         1     301.2     310.7    1644.0      31.6     166.0         0
         2     298.2     308.5    2678.0      10.7      86.0         1
         2     303.6     312.8    2659.0      11.4      26.0         1
         1     300.4     310.0    1769.0      26.1      38.0         0

Task: propose AT MOST 8 new features, derived from these columns, that will help separate y = 1 from y = 0.

Rules:
- Use only these operations: + - * / ( ) log Abs sqrt Min Max, the comparisons < and >, and powers written as **2 or **3
- Use only the column names above and numbers
- Your answer must be ONLY a JSON array, with no other text:
  [{"name": "...", "formula": "...", "reason": "one sentence"}]
```
### L4 (g101)

```text
[SYSTEM]
You are an experienced climate-control engineer and data scientist.

[USER]
We are building a model that predicts, from the records of a greenhouse climate-control system, whether the system will fail in the next cycle. Very little labelled data is available.

Columns:
  type_ord        greenhouse class (1, 2, 3)
  air_temp_K      outside air temperature [K]
  process_temp_K  greenhouse interior temperature [K]
  rpm             ventilation fan speed [rev/min]
  torque_Nm       fan motor torque [Nm]
  tool_wear_min   age of the air filter [min]

Task: propose AT MOST 8 new features, derived from these columns, that will help separate failures from normal cycles.

Rules:
- Use only these operations: + - * / ( ) log Abs sqrt Min Max, the comparisons < and >, and powers written as **2 or **3
- Use only the column names above and numbers
- Your answer must be ONLY a JSON array, with no other text:
  [{"name": "...", "formula": "...", "reason": "one sentence"}]
```
