# Oracle features

`P` is mechanical power in kW, `torque * speed * pi / 30000`.
`P0` is `sqrt(3.5 * 9.0) = 5.612486` kW, the log-center of the power-failure band.
`|log(P/P0)|` is the absolute natural log of that ratio.
Normalized strain is `wear * torque / limit(type)` with limits L 11000, M 12000, H 13000 min·Nm.
`delta_T` is process temperature minus air temperature, in kelvin.
The heat-dissipation margin is `min(8.6 - delta_T, 1380 - speed)`.
Tool wear is the recorded wear in minutes.

Power, strain, and heat enter the model as the excess past the failure limit:
`max(|log(P/P0)| - log(9/P0), 0)`, `max(strain - 1, 0)`, and `max(hdf_margin, 0)`.
A positive excess matches PWF, OSF, and HDF exactly. Tool wear stays in the feature file and out of this linear score.

## Hand checks

| Case | Value | Reference |
|---|---:|---:|
| n = 1500 rpm, torque = 40 Nm | 6.283185 kW | 6.283 |
| wear = 200 min, torque = 56 Nm, type L | 1.018182 | 1.018 |

## Held-out test

The test is the fixed stratified 30% split (3000 rows, 102 failures).

A logistic regression on the six signed features reaches PR-AUC **0.534**. Large negative margins cancel real failures, so that score is not the oracle.

The same regression on the three excesses reaches PR-AUC **0.839**.

## Few-shot excess model

| n | Mean PR-AUC | Min | Max |
|---:|---:|---:|---:|
| 64 | 0.525 | 0.034 | 0.839 |
| 128 | 0.637 | 0.318 | 0.839 |
| 256 | 0.802 | 0.574 | 0.839 |
| 512 | 0.839 | 0.839 | 0.839 |

The full-data score and every n = 512 seed are above 0.8.
