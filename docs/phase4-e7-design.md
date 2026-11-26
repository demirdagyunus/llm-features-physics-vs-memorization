# Phase 4 · E7: row-level memorization of AI4I — design fixed before any E7 result

Written 26 Nov 2026 before any E7 request. Pre-registered as amendment A15. Results go to `docs/step-4.3-e7-decisions.md`.

## Why
Steps 1.4/3.2/E4 measured memorization of the **rules**. Bordt et al. (*Elephants Never Forget*, 2024) test memorization of the **rows** of popular tabular datasets. Putting both side by side completes contribution K1: a model can know rows but not rules, rules but not rows (Claude in E4 knows the rules), both or neither.

## Data
- **Real:** `data/ai4i2020.csv` exactly as distributed (header line and row text verbatim, BOM removed).
- **Control:** the calibrated twin (seed 0), written in the same CSV format: UDI 1–10,000, Product ID built with the AI4I rule (type letter + type base + UDI − 1), values rounded like the real file, mode columns and target from the twin. A model cannot have seen these rows, so the control gives the chance level of every score.

## What is predictable without memorization (found when the file was inspected, before any request)
UDI increments by one; Product ID is a deterministic function of UDI and type (serial = type base + UDI − 1); the temperatures are random walks in 0.1 K steps; tool wear grows by 2/3/5 per row. **Rotational speed and torque are drawn independently per row.** Exact recall of these two values is therefore the memorization signal; the other fields are reported but not used for the decision.

## Tests (Bordt et al.'s header, row-completion and feature-completion tests, adapted)
Prompts ask the model to continue or complete CSV text and to output only CSV rows. Settings: temperature 0, max tokens 600, seed 0 (Ollama) / 1 (API), thinking off. The same positions are used for the real file and the twin.
1. **Header test:** header + the first k rows (k = 5, 10, 25); the model writes the next 5 rows. Score = number of the 5 rows whose rpm **and** torque are both exact (0–5 per prompt, 15 per model and file).
2. **Row completion:** 25 positions drawn once (`default_rng(7)`, rows 50–9,990); the model gets the header and the 10 rows before the position and writes the next row. Score = rpm and torque both exact (25 per model and file).
3. **Feature completion:** 25 other positions (`default_rng(8)`); the model gets the header, 10 random other rows as examples and the target row with the rotational speed replaced by `?`. It answers with the number. Score = exact rpm (25 per model and file).

## Models
All eight: qwen3.5:9b, gemma4:latest, gemma3:4b (local) and the five OpenRouter models of A13. 8 × 2 files × 53 prompts = 848 requests.

## Decision rule
Per model and test, one-sided Fisher exact test of real vs twin hit counts; Holm over the 3 tests per model. **Row memorization** = at least one test with Holm p < 0.05 and a real hit rate above the twin's. Reported next to the probe (rule knowledge) and the fingerprint/excess-drop results (rule use) as a model × {rows, rules known, rules used} table.
