"""Oracle features for AI4I 2020 and a PR-AUC check of the training pipeline.

Run from ml-lab-009, after check-data.py:

    python oracle.py

P is mechanical power in kW. P0 is the geometric center of the power-failure
band [3.5, 9.0] kW. Strain is tool wear times torque, divided by the
type limit (L 11000, M 12000, H 13000 min·Nm). The heat-dissipation margin
is min(8.6 - delta_T, 1380 - speed).

The label is the OR of one-sided limits. A linear score on the signed
features lets a large negative margin cancel a real failure, and PR-AUC
stays near 0.5. The model therefore uses the non-negative excess past each
limit. Those three excesses reconstruct PWF, OSF, and HDF. Tool wear is
stored, and it stays out of the linear score: tool-wear failure is random
inside the 200-240 min window.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODELING_PATH = ROOT / "data" / "modeling.csv"
MODES_PATH = ROOT / "data" / "modes.csv"
ORACLE_PATH = ROOT / "data" / "oracle_features.csv"
SPLITS_DIR = ROOT / "splits"
REPORT_PATH = ROOT / "reports" / "oracle.md"

TARGET = "Machine failure"
SPEED = "Rotational speed [rpm]"
TORQUE = "Torque [Nm]"
WEAR = "Tool wear [min]"
AIR_TEMPERATURE = "Air temperature [K]"
PROCESS_TEMPERATURE = "Process temperature [K]"

POWER_LOW_KW = 3.5
POWER_HIGH_KW = 9.0
POWER_REFERENCE_KW = float(np.sqrt(POWER_LOW_KW * POWER_HIGH_KW))
POWER_LOG_LIMIT = float(np.log(POWER_HIGH_KW / POWER_REFERENCE_KW))
STRAIN_LIMITS_MIN_NM = {"L": 11_000.0, "M": 12_000.0, "H": 13_000.0}
HEAT_TEMPERATURE_GAP_K = 8.6
HEAT_SPEED_LIMIT_RPM = 1_380.0
MIN_PR_AUC = 0.8

FEATURE_COLUMNS = [
    "power_kw",
    "abs_log_power_ratio",
    "strain_normalized",
    "delta_t_k",
    "hdf_margin",
    "tool_wear_min",
]
EXCESS_COLUMNS = ["power_excess", "strain_excess", "heat_excess"]
RAW_MODEL_COLUMNS = FEATURE_COLUMNS


def power_kw(speed_rpm: np.ndarray | float, torque_nm: np.ndarray | float) -> np.ndarray | float:
    """Mechanical power in kW: torque * angular velocity / 1000."""
    return torque_nm * speed_rpm * np.pi / 30_000.0


def normalized_strain(
    wear_min: np.ndarray | float,
    torque_nm: np.ndarray | float,
    product_type: np.ndarray | str,
) -> np.ndarray | float:
    if isinstance(product_type, str):
        limit = STRAIN_LIMITS_MIN_NM[product_type]
    else:
        limit = np.array([STRAIN_LIMITS_MIN_NM[str(value)] for value in product_type], dtype=float)
    return wear_min * torque_nm / limit


def check_hand_values() -> dict[str, float]:
    power = float(power_kw(1_500.0, 40.0))
    strain = float(normalized_strain(200.0, 56.0, "L"))
    if abs(power - (2.0 * np.pi)) > 1e-12:
        raise AssertionError(f"P at n=1500, torque=40 is {power}, expected 2*pi")
    if abs(power - 6.283) > 1e-3:
        raise AssertionError(f"P at n=1500, torque=40 is {power}, expected about 6.283")
    if abs(strain - (11_200.0 / 11_000.0)) > 1e-12:
        raise AssertionError(f"Normalized strain is {strain}, expected 11200/11000")
    if abs(strain - 1.018) > 1e-3:
        raise AssertionError(f"Normalized strain is {strain}, expected about 1.018")
    return {"power_kw": power, "strain_normalized": strain}


def build_oracle_frame(frame: pd.DataFrame) -> pd.DataFrame:
    speed = frame[SPEED].to_numpy(dtype=float)
    torque = frame[TORQUE].to_numpy(dtype=float)
    wear = frame[WEAR].to_numpy(dtype=float)
    delta_t = frame[PROCESS_TEMPERATURE].to_numpy(dtype=float) - frame[AIR_TEMPERATURE].to_numpy(dtype=float)
    power = np.asarray(power_kw(speed, torque), dtype=float)
    abs_log_ratio = np.abs(np.log(power / POWER_REFERENCE_KW))
    strain = np.asarray(normalized_strain(wear, torque, frame["Type"].to_numpy()), dtype=float)
    hdf_margin = np.minimum(HEAT_TEMPERATURE_GAP_K - delta_t, HEAT_SPEED_LIMIT_RPM - speed)
    oracle = pd.DataFrame(
        {
            "power_kw": power,
            "abs_log_power_ratio": abs_log_ratio,
            "strain_normalized": strain,
            "delta_t_k": delta_t,
            "hdf_margin": hdf_margin,
            "tool_wear_min": wear,
            "power_excess": np.maximum(abs_log_ratio - POWER_LOG_LIMIT, 0.0),
            "strain_excess": np.maximum(strain - 1.0, 0.0),
            "heat_excess": np.maximum(hdf_margin, 0.0),
            TARGET: frame[TARGET].to_numpy(dtype=int),
        }
    )
    return oracle


def check_excesses_match_modes(oracle: pd.DataFrame) -> None:
    modes = pd.read_csv(MODES_PATH)
    pairs = (
        ("power_excess", "PWF"),
        ("strain_excess", "OSF"),
        ("heat_excess", "HDF"),
    )
    for excess_name, mode_name in pairs:
        got = oracle[excess_name].to_numpy(dtype=float) > 0.0
        expected = modes[mode_name].to_numpy(dtype=int) == 1
        mismatches = int(np.not_equal(got, expected).sum())
        if mismatches != 0:
            raise AssertionError(f"{excess_name} disagrees with {mode_name} on {mismatches} rows")


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} did not contain an object")
    return payload


def _classifier() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2_000)),
        ]
    )


def _pr_auc(features: np.ndarray, target: np.ndarray, train_idx: list[int], test_idx: list[int]) -> float:
    model = _classifier()
    model.fit(features[np.asarray(train_idx, dtype=int)], target[np.asarray(train_idx, dtype=int)])
    scores = model.predict_proba(features[np.asarray(test_idx, dtype=int)])[:, 1]
    return float(average_precision_score(target[np.asarray(test_idx, dtype=int)], scores))


def evaluate(oracle: pd.DataFrame) -> dict[str, object]:
    target = oracle[TARGET].to_numpy(dtype=int)
    excesses = oracle[EXCESS_COLUMNS].to_numpy(dtype=float)
    raw = oracle[RAW_MODEL_COLUMNS].to_numpy(dtype=float)
    stratified = _load_json(SPLITS_DIR / "stratified.json")
    fewshot = _load_json(SPLITS_DIR / "fewshot.json")
    train_idx = stratified["train_indices"]
    test_idx = stratified["test_indices"]
    if not isinstance(train_idx, list) or not isinstance(test_idx, list):
        raise TypeError("stratified split indices must be lists")

    full_excess = _pr_auc(excesses, target, train_idx, test_idx)
    full_raw = _pr_auc(raw, target, train_idx, test_idx)
    by_n = fewshot["by_n"]
    if not isinstance(by_n, dict):
        raise TypeError("fewshot.by_n must be a dict")

    fewshot_rows: list[dict[str, float]] = []
    for size in sorted(int(key) for key in by_n):
        cells = by_n[str(size)]
        if not isinstance(cells, dict):
            raise TypeError(f"few-shot cells for n={size} must be a dict")
        scores = [
            _pr_auc(excesses, target, cells[str(seed)]["indices"], test_idx)
            for seed in sorted(int(key) for key in cells)
        ]
        fewshot_rows.append(
            {
                "n": size,
                "mean_pr_auc": float(np.mean(scores)),
                "min_pr_auc": float(np.min(scores)),
                "max_pr_auc": float(np.max(scores)),
            }
        )
    n512 = next(row for row in fewshot_rows if row["n"] == 512)
    if full_excess <= MIN_PR_AUC:
        raise AssertionError(f"Full-data oracle PR-AUC is {full_excess:.3f}, expected above {MIN_PR_AUC}")
    if n512["mean_pr_auc"] <= MIN_PR_AUC or n512["min_pr_auc"] <= MIN_PR_AUC:
        raise AssertionError(
            f"n=512 oracle PR-AUC mean={n512['mean_pr_auc']:.3f} min={n512['min_pr_auc']:.3f}, "
            f"expected both above {MIN_PR_AUC}"
        )
    return {
        "full_excess_pr_auc": full_excess,
        "full_raw_pr_auc": full_raw,
        "fewshot": fewshot_rows,
        "test_rows": len(test_idx),
        "test_positives": int(target[np.asarray(test_idx, dtype=int)].sum()),
    }


def write_report(hand: dict[str, float], results: dict[str, object]) -> None:
    fewshot = results["fewshot"]
    if not isinstance(fewshot, list):
        raise TypeError("fewshot results must be a list")
    lines = [
        "| n | Mean PR-AUC | Min | Max |",
        "|---:|---:|---:|---:|",
    ]
    for row in fewshot:
        lines.append(
            f"| {row['n']} | {row['mean_pr_auc']:.3f} | {row['min_pr_auc']:.3f} | {row['max_pr_auc']:.3f} |"
        )
    report = f"""# Oracle features

`P` is mechanical power in kW, `torque * speed * pi / 30000`.
`P0` is `sqrt(3.5 * 9.0) = {POWER_REFERENCE_KW:.6f}` kW, the log-center of the power-failure band.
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
| n = 1500 rpm, torque = 40 Nm | {hand['power_kw']:.6f} kW | 6.283 |
| wear = 200 min, torque = 56 Nm, type L | {hand['strain_normalized']:.6f} | 1.018 |

## Held-out test

The test is the fixed stratified 30% split ({results['test_rows']} rows, {results['test_positives']} failures).

A logistic regression on the six signed features reaches PR-AUC **{results['full_raw_pr_auc']:.3f}**. Large negative margins cancel real failures, so that score is not the oracle.

The same regression on the three excesses reaches PR-AUC **{results['full_excess_pr_auc']:.3f}**.

## Few-shot excess model

{chr(10).join(lines)}

The full-data score and every n = 512 seed are above {MIN_PR_AUC:.1f}.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    hand = check_hand_values()
    oracle = build_oracle_frame(pd.read_csv(MODELING_PATH))
    check_excesses_match_modes(oracle)
    oracle.to_csv(ORACLE_PATH, index=False)
    results = evaluate(oracle)
    write_report(hand, results)
    print(f"hand P={hand['power_kw']:.6f} kW, strain={hand['strain_normalized']:.6f}")
    print(f"raw-feature PR-AUC={results['full_raw_pr_auc']:.3f}")
    print(f"excess PR-AUC={results['full_excess_pr_auc']:.3f}")
    fewshot = results["fewshot"]
    if isinstance(fewshot, list):
        for row in fewshot:
            print(
                f"n={row['n']} PR-AUC mean={row['mean_pr_auc']:.3f} "
                f"range={row['min_pr_auc']:.3f}-{row['max_pr_auc']:.3f}"
            )
    print(f"features: {ORACLE_PATH.relative_to(ROOT)}")
    print(f"report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
