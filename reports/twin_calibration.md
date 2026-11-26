# Synthetic twin: calibration against the real AI4I file (Step 1.2b)

Produced by `twin.py`. Guide §7.4 and §11.1; implementation plan Step 1.2 ("calibrate the generator to the real data").

## Calibration constants (from the real file)

- Product type shares L/M/H: 0.6000, 0.2997, 0.1003 (guide: 0.5/0.3/0.2).
- (torque, rpm): pairs resampled from the 10,000 real rows (guide: torque N(40, 10), rpm = 1000 + 21600 / torque + N(0, 60)). A least-squares fit rpm = a + b / torque + noise was tried first and gave about twice the real PWF count (docs/step-2.3-counterfactual-decisions.md).
- Wear: increments 2/3/5 min with shares 0.5999, 0.2999, 0.1002, independent of the row's type (in the real file the increment does not depend on the row's type; guide: tied to type); tool change at a wear drawn from the 119 real pre-change values; the next row has wear 0.
- TWF probability at a tool change: 0.3866 (= 46 TWF / 119 changes in the real file; guide: 0.4).
- Air temperature and dT: standardized random walks (guide), mapped rank-wise onto the real marginals, so the time structure is synthetic and the marginal is the real one.
- RNF 0.1 % per row (guide, UCI).
- Target = OR of the five modes (the twin has no label inconsistency; the real file has 27).

## Marginals, failure rate and mode counts

| statistic | real | guide (20 seeds, mean ± sd) | calibrated (20 seeds, mean ± sd) | calibrated seed 0 (used) |
|---|---|---|---|---|
| failure_rate | 0.034 | 0.035 ± 0.004 | 0.033 ± 0.002 | 0.031 |
| failures | 339.000 | 346.200 ± 37.118 | 331.650 ± 17.485 | 313.000 |
| TWF | 46.000 | 52.700 ± 7.064 | 48.050 ± 5.346 | 51.000 |
| HDF | 115.000 | 76.350 ± 35.635 | 101.000 ± 11.041 | 94.000 |
| PWF | 95.000 | 130.050 ± 11.180 | 96.950 ± 9.000 | 91.000 |
| OSF | 98.000 | 109.800 ± 14.307 | 103.100 ± 10.366 | 94.000 |
| RNF | 19.000 | 10.500 ± 2.893 | 10.450 ± 2.946 | 10.000 |
| share_rpm<1380 | 0.136 | 0.086 ± 0.003 | 0.136 ± 0.003 | 0.138 |
| share_dT<8.6 | 0.072 | 0.089 ± 0.043 | 0.073 ± 0.001 | 0.072 |
| corr_rpm_torque | -0.875 | -0.816 ± 0.021 | -0.874 ± 0.002 | -0.877 |
| corr_wear_type | -0.007 | 0.013 ± 0.009 | 0.000 ± 0.009 | -0.005 |
| air_mean | 300.005 | 300.000 ± 0.000 | 300.005 ± 0.000 | 300.005 |
| air_sd | 2.000 | 2.000 ± 0.000 | 2.000 ± 0.000 | 2.000 |
| dT_mean | 10.001 | 10.000 ± 0.000 | 10.001 ± 0.000 | 10.001 |
| dT_sd | 1.001 | 1.000 ± 0.000 | 1.001 ± 0.000 | 1.001 |
| rpm_mean | 1538.776 | 1583.251 ± 1.566 | 1538.650 ± 1.357 | 1538.641 |
| rpm_sd | 179.275 | 213.747 ± 9.949 | 179.519 ± 2.361 | 181.601 |
| torque_mean | 39.987 | 40.002 ± 0.100 | 39.994 ± 0.076 | 40.037 |
| torque_sd | 9.968 | 9.972 ± 0.084 | 9.981 ± 0.063 | 10.049 |
| wear_mean | 107.951 | 112.330 ± 0.854 | 108.256 ± 0.472 | 107.756 |
| wear_sd | 63.651 | 64.451 ± 0.522 | 63.711 ± 0.265 | 63.466 |
| P_W_mean | 6279.745 | 6450.128 ± 10.817 | 6280.070 ± 8.460 | 6283.431 |
| P_W_sd | 1067.365 | 1075.526 ± 8.750 | 1069.240 ± 5.967 | 1073.980 |

## Models on the twin (seed 0, original thresholds) vs the real file

Mean PR-AUC; few-shot cells: 20 seeds, n = 7000 is the full training pool. Twin splits use the same procedure as `check-data.py`.

| condition | model | real n=64 | real n=128 | real n=256 | real n=512 | real n=7000 | twin n=64 | twin n=128 | twin n=256 | twin n=512 | twin n=7000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | LR | 0.297 | 0.312 | 0.399 | 0.445 | 0.504 | 0.254 | 0.226 | 0.316 | 0.375 | 0.433 |
| B1 | GBDT | 0.218 | 0.266 | 0.340 | 0.462 | 0.790 | 0.194 | 0.213 | 0.287 | 0.413 | 0.723 |
| oracle | GBDT | 0.121 | 0.147 | 0.449 | 0.753 | 0.839 | 0.044 | 0.120 | 0.339 | 0.674 | 0.753 |
| oracle | LR | 0.525 | 0.637 | 0.802 | 0.839 | 0.839 | 0.455 | 0.581 | 0.698 | 0.742 | 0.753 |

## Checkpoint (plan Step 1.2)

- Failure rate of the used twin: 0.0313 (real 0.0339).
- Ranking oracle > B0/B1 at n = 512 and on full data: twin holds.
