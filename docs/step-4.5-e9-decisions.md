# Phase 4 · E9: external validity on NASA C-MAPSS FD001: implementation and result

Design fixed beforehand: [`phase4-e9-design.md`](phase4-e9-design.md) (prereg A18, exploratory). Files: [`e9_prepare.py`](../e9_prepare.py) → `data/cmapss_fd001.csv`, `splits/cmapss_splits.json`, `prompts/rendered_e9/`, `prompts/manifest_e9.json`; [`e9_run.py`](../e9_run.py) → `llm_cache/fe_*_e9-*`, `features/formulas_e9_{ollama,api}.json`, [`results/e9_parse.csv`](../results/e9_parse.csv), [`results/e9_main.csv`](../results/e9_main.csv), [`results/e9_pairs.csv`](../results/e9_pairs.csv), [`reports/e9.md`](../reports/e9.md).

## Implementation notes
- Data: NASA C-MAPSS `train_FD001.txt` (100 engines, 20,631 cycles; target `RUL ≤ 10`, 5.33 % prevalence). Group split by engine unit: 70 train engines (14,830 rows, 770 positives), 30 test engines (5,801 rows, 330 positives).
- Generation: 120 answers across all 8 LLMs (API cost 0.26 USD). Parse quality: 908 of 957 formulas valid (invalid rate 5.1 %).

## Result (mean PR-AUC)

| condition | LR n=64 | LR n=512 | LR full | GBDT n=64 | GBDT n=512 | GBDT full |
|---|---:|---:|---:|---:|---:|---:|
| B0 / B1 (raw 8) | 0.847 | 0.901 | 0.912 | 0.711 | 0.854 | 0.906 |
| B2 (pair MI) | 0.829 | 0.894 | 0.912 | 0.676 | 0.849 | 0.906 |
| B3 (random 8) | 0.825 | 0.897 | 0.912 | 0.683 | 0.852 | 0.906 |
| EXPERT (7 thermo) | 0.824 | 0.899 | 0.912 | 0.686 | 0.849 | 0.907 |
| L1 (8 LLMs range) | 0.815–0.826 | 0.897–0.899 | 0.912 | 0.687–0.702 | 0.849–0.852 | 0.906–0.910 |
| L2 (8 LLMs range) | 0.796–0.823 | 0.894–0.899 | 0.911–0.914 | 0.681–0.706 | 0.850–0.853 | 0.906–0.909 |

- **Zero significant positive gains over the raw floor** at any `n`, for any of the 8 LLMs or for `EXPERT`, with either learner.
- Raw LR already achieves PR-AUC 0.847 at `n = 64` and 0.901 at `n = 512` (beating GBDT at every few-shot `n`), because HPC degradation in FD001 drives all core sensors monotonically in a single operating regime, making the instantaneous snapshot problem nearly linear in the raw sensors.
- Adding 7–8 derived features (expert or LLM) adds slight collinearity/variance at small `n` (−0.002 to −0.03 on LR) without improving the ceiling.

## Reading for the paper
A useful **boundary condition** on external validity (one dataset, exploratory): single-row algebraic feature engineering — whether by a human domain expert (`EXPERT`) or an LLM (`L1`/`L2`) — only pays off when the failure boundary is a nonlinear interaction of raw variables (AI4I, E5). When raw sensors already separate failure nearly linearly (C-MAPSS FD001 snapshot), neither expert nor LLM algebraic formulas help; gains there require temporal/windowed features rather than static formulas.
