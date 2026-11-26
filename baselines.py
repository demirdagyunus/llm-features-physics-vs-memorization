"""Few-shot baselines for AI4I 2020 on the fixed stratified test split.

Run from ml-lab-009, after check-data.py and oracle.py:

    python baselines.py

Feature sets (all built from the six raw model columns only):

    raw      Type (ordinal L=1, M=2, H=3) and the five sensor columns.
    pair_mi  raw + the 8 best of the 45 pairwise features (15 products a*b,
             30 ordered ratios a/b), ranked by mutual information on the
             training subset only.
    random8  raw + 8 random arithmetic features (a+b, a-b, a*b, a/b on a
             random pair). The recipe depends only on the seed, not on data.

Baselines:

    B0  raw + LR          B1  raw + GBDT
    B2  pair_mi + LR/GBDT B3  random8 + LR/GBDT

LR is StandardScaler + LogisticRegression in one pipeline, so the scaler is
fit on the training subset only. GBDT is LightGBM with max_depth 3,
200 trees, learning_rate 0.05 and min_child_samples 3 (rehber §11.4). Every
cell is n in {64, 128, 256, 512} x 20 seeds, scored by PR-AUC, ROC-AUC and
Brier on the same 3000-row test set. Each row also stores how many training
positives come from each failure mode (pos_TWF ... pos_RNF).

The GBDT rows are rerun with LightGBM defaults (learning_rate 0.1,
min_child_samples 20) and written to results/baselines_gbdt_sensitivity.csv.
That file is a sensitivity check; the main results use the settings above.

Two reference rows are written next to the baselines: "random" (uniform
random scores, PR-AUC should sit at the test prevalence, about 0.034) and
"oracle" (LR on the three oracle excesses, same pipeline as oracle.py).

Checkpoints enforced at the end:
    * mean random PR-AUC is about 0.034;
    * the oracle mean is above every baseline mean at every n;
    * B2 selection never sees test rows: the selection function only gets
      training rows, and every training subset is disjoint from the test set.
"""

from __future__ import annotations

import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODELING_PATH = ROOT / "data" / "modeling.csv"
ORACLE_PATH = ROOT / "data" / "oracle_features.csv"
SPLITS_DIR = ROOT / "splits"
RESULTS_PATH = ROOT / "results" / "baselines.csv"

TARGET = "Machine failure"
TYPE_ORDINAL = {"L": 1.0, "M": 2.0, "H": 3.0}
RAW_SOURCE_COLUMNS = {
    "type": "Type",
    "air_k": "Air temperature [K]",
    "process_k": "Process temperature [K]",
    "speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "wear_min": "Tool wear [min]",
}
RAW_NAMES = list(RAW_SOURCE_COLUMNS)
ORACLE_EXCESS_COLUMNS = ["power_excess", "strain_excess", "heat_excess"]

SIZES = (64, 128, 256, 512)
N_SELECTED = 8
N_RANDOM = 8
RANDOM_OPS = ("add", "sub", "mul", "div")
GBDT_TREES = 200
GBDT_DEPTH = 3
# Locked before any LLM condition is run (rehber §11.4). With ~3 positives at
# n=64, LightGBM's default min_child_samples=20 blocks most threshold splits.
GBDT_LEARNING_RATE = 0.05
GBDT_MIN_CHILD_SAMPLES = 3
# The first run used LightGBM defaults; kept as a sensitivity check only.
GBDT_SENSITIVITY = {"learning_rate": 0.1, "min_child_samples": 20}
RANDOM_PR_AUC_TOLERANCE = 0.01
MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
MODES_PATH = ROOT / "data" / "modes.csv"
SENSITIVITY_PATH = ROOT / "results" / "baselines_gbdt_sensitivity.csv"

BASELINES = (
    # (label, feature set, model)
    ("B0", "raw", "LR"),
    ("B1", "raw", "GBDT"),
    ("B2", "pair_mi", "LR"),
    ("B2", "pair_mi", "GBDT"),
    ("B3", "random8", "LR"),
    ("B3", "random8", "GBDT"),
)


# --------------------------------------------------------------------------- data


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} did not contain an object")
    return payload


def load_raw(frame: pd.DataFrame) -> np.ndarray:
    columns = []
    for name, source in RAW_SOURCE_COLUMNS.items():
        if name == "type":
            values = frame[source].map(TYPE_ORDINAL)
            if values.isna().any():
                raise ValueError("unknown product type in modeling.csv")
            columns.append(values.to_numpy(dtype=float))
        else:
            columns.append(frame[source].to_numpy(dtype=float))
    return np.column_stack(columns)


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """a / b, and 0 where b == 0 (tool wear can be 0)."""
    out = np.zeros_like(numerator, dtype=float)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


def apply_op(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return safe_divide(a, b)
    raise ValueError(f"unknown op {op}")


# ----------------------------------------------------------------- feature sets


def pairwise_candidates(raw: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """15 unordered products and 30 ordered ratios of the six raw columns."""
    columns: list[np.ndarray] = []
    names: list[str] = []
    for i, j in combinations(range(len(RAW_NAMES)), 2):
        columns.append(raw[:, i] * raw[:, j])
        names.append(f"{RAW_NAMES[i]}*{RAW_NAMES[j]}")
    for i, j in permutations(range(len(RAW_NAMES)), 2):
        columns.append(safe_divide(raw[:, i], raw[:, j]))
        names.append(f"{RAW_NAMES[i]}/{RAW_NAMES[j]}")
    if len(names) != 45:
        raise AssertionError(f"expected 15 + 30 candidates, got {len(names)}")
    return np.column_stack(columns), names


def select_by_mutual_information(
    candidates_train: np.ndarray, target_train: np.ndarray, seed: int
) -> np.ndarray:
    """Indices of the top-N candidates by MI. Sees training rows only."""
    scores = mutual_info_classif(candidates_train, target_train, random_state=seed)
    # Stable sort, ties broken by candidate order.
    order = np.argsort(-scores, kind="stable")
    return np.sort(order[:N_SELECTED])


def random_recipe(seed: int) -> list[tuple[str, int, int]]:
    """Eight (op, i, j) triples. Seed-only stream, independent of data and n."""
    rng = np.random.default_rng([3, seed])
    recipe = []
    for _ in range(N_RANDOM):
        i, j = rng.choice(len(RAW_NAMES), size=2, replace=False)
        op = RANDOM_OPS[int(rng.integers(len(RANDOM_OPS)))]
        recipe.append((op, int(i), int(j)))
    return recipe


def random_features(raw: np.ndarray, recipe: list[tuple[str, int, int]]) -> tuple[np.ndarray, list[str]]:
    symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
    columns = [apply_op(op, raw[:, i], raw[:, j]) for op, i, j in recipe]
    names = [f"{RAW_NAMES[i]}{symbols[op]}{RAW_NAMES[j]}" for op, i, j in recipe]
    return np.column_stack(columns), names


# ----------------------------------------------------------------------- models


def make_model(kind: str, seed: int, gbdt_params: dict | None = None):
    if kind == "LR":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5_000)),
            ]
        )
    if kind == "GBDT":
        params = {"learning_rate": GBDT_LEARNING_RATE, "min_child_samples": GBDT_MIN_CHILD_SAMPLES}
        params.update(gbdt_params or {})
        return LGBMClassifier(
            n_estimators=GBDT_TREES,
            max_depth=GBDT_DEPTH,
            num_leaves=2**GBDT_DEPTH,
            subsample=1.0,
            random_state=seed,
            deterministic=True,
            n_jobs=1,
            verbose=-1,
            **params,
        )
    raise ValueError(f"unknown model {kind}")


def metrics(y_test, proba) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "brier": float(brier_score_loss(y_test, proba)),
    }


def score(model_kind: str, seed: int, x_train, y_train, x_test, y_test, gbdt_params=None) -> dict[str, float]:
    model = make_model(model_kind, seed, gbdt_params)
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    return metrics(y_test, proba)


# ------------------------------------------------------------------------- main


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main baselines, and the B1/B2/B3 GBDT rows rerun with LightGBM defaults."""
    frame = pd.read_csv(MODELING_PATH)
    raw = load_raw(frame)
    target = frame[TARGET].to_numpy(dtype=int)
    modes = pd.read_csv(MODES_PATH)[MODE_COLUMNS].to_numpy(dtype=int)
    if len(modes) != len(target):
        raise AssertionError("modes.csv and modeling.csv have different row counts")
    oracle_x = pd.read_csv(ORACLE_PATH)[ORACLE_EXCESS_COLUMNS].to_numpy(dtype=float)
    candidates, candidate_names = pairwise_candidates(raw)

    stratified = load_json(SPLITS_DIR / "stratified.json")
    fewshot = load_json(SPLITS_DIR / "fewshot.json")
    test_idx = np.asarray(stratified["test_indices"], dtype=int)
    test_set = set(test_idx.tolist())
    y_test = target[test_idx]
    prevalence = float(y_test.mean())

    rows: list[dict] = []
    sensitivity_rows: list[dict] = []
    for n in SIZES:
        cells = fewshot["by_n"][str(n)]
        for seed in sorted(int(key) for key in cells):
            train_idx = np.asarray(cells[str(seed)]["indices"], dtype=int)
            if len(train_idx) != n:
                raise AssertionError(f"n={n} seed={seed} has {len(train_idx)} rows")
            if test_set.intersection(train_idx.tolist()):
                raise AssertionError(f"n={n} seed={seed}: train rows overlap the test set")
            y_train = target[train_idx]
            # Failure-mode makeup of the training positives. At small n the
            # oracle score depends on it (e.g. two TWF-only positives give no
            # learnable signal), so it is stored for later analysis.
            pos_modes = modes[train_idx][y_train == 1].sum(axis=0)
            base = {
                "n": n,
                "seed": seed,
                "train_positives": int(y_train.sum()),
                **{f"pos_{name}": int(count) for name, count in zip(MODE_COLUMNS, pos_modes)},
                "test_prevalence": prevalence,
            }

            # B2 selection: the function only receives training rows, and the
            # overlap check above guarantees those rows are not test rows.
            selected = select_by_mutual_information(candidates[train_idx], y_train, seed)

            recipe = random_recipe(seed)
            random_x, random_names = random_features(raw, recipe)
            feature_sets = {
                "raw": (raw, ""),
                "pair_mi": (
                    np.column_stack([raw, candidates[:, selected]]),
                    ";".join(candidate_names[k] for k in selected),
                ),
                "random8": (np.column_stack([raw, random_x]), ";".join(random_names)),
            }

            for label, set_name, model_kind in BASELINES:
                x_all, extra = feature_sets[set_name]
                x_train, x_test = x_all[train_idx], x_all[test_idx]
                row = {
                    "baseline": label,
                    "feature_set": set_name,
                    "model": model_kind,
                    **base,
                    "n_features": x_all.shape[1],
                    "extra_features": extra,
                }
                rows.append({**row, **score(model_kind, seed, x_train, y_train, x_test, y_test)})
                if model_kind == "GBDT":
                    sensitivity_rows.append(
                        {**row, **score(model_kind, seed, x_train, y_train, x_test, y_test, GBDT_SENSITIVITY)}
                    )

            # References.
            random_scores = np.random.default_rng([7, n, seed]).random(len(test_idx))
            rows.append(
                {
                    "baseline": "random",
                    "feature_set": "none",
                    "model": "uniform",
                    **base,
                    "n_features": 0,
                    "extra_features": "",
                    **metrics(y_test, random_scores),
                }
            )
            rows.append(
                {
                    "baseline": "oracle",
                    "feature_set": "oracle_excess",
                    "model": "LR",
                    **base,
                    "n_features": oracle_x.shape[1],
                    "extra_features": ";".join(ORACLE_EXCESS_COLUMNS),
                    **score("LR", seed, oracle_x[train_idx], y_train, oracle_x[test_idx], y_test),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(sensitivity_rows)


def check(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results.groupby(["baseline", "model", "n"])["pr_auc"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    prevalence = float(results["test_prevalence"].iloc[0])

    random_mean = float(results.loc[results["baseline"] == "random", "pr_auc"].mean())
    if abs(random_mean - prevalence) > RANDOM_PR_AUC_TOLERANCE:
        raise AssertionError(f"random PR-AUC {random_mean:.3f} is far from prevalence {prevalence:.3f}")

    means = summary.set_index(["baseline", "model", "n"])["mean"]
    for n in SIZES:
        oracle = float(means[("oracle", "LR", n)])
        for label, _, model_kind in BASELINES:
            value = float(means[(label, model_kind, n)])
            if not oracle > value:
                raise AssertionError(
                    f"n={n}: oracle mean {oracle:.3f} is not above {label}-{model_kind} mean {value:.3f}"
                )
    print(f"test prevalence={prevalence:.4f}, random PR-AUC mean={random_mean:.4f}")
    return summary


def main() -> None:
    results, sensitivity = run()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    sensitivity.to_csv(SENSITIVITY_PATH, index=False)
    summary = check(results)
    for metric in ("pr_auc", "brier"):
        table = results.pivot_table(index=["baseline", "model"], columns="n", values=metric, aggfunc="mean")
        print(f"mean {metric} by n:")
        print(table.round(3).to_string())
    old = sensitivity.pivot_table(index=["baseline", "model"], columns="n", values="pr_auc", aggfunc="mean")
    print(f"GBDT sensitivity, LightGBM defaults {GBDT_SENSITIVITY} (mean pr_auc):")
    print(old.round(3).to_string())
    print("checks passed: random ~ prevalence, oracle above all baselines, train/test disjoint")
    print(f"results: {RESULTS_PATH.relative_to(ROOT)} ({len(results)} rows)")
    print(f"sensitivity: {SENSITIVITY_PATH.relative_to(ROOT)} ({len(sensitivity)} rows)")


if __name__ == "__main__":
    main()
