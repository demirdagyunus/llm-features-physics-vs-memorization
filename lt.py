"""Learned-threshold features (Step 3.1, prereg §3 "LT" and amendment A11 "LTf").

Imported by learned_threshold.py (real data) and dose_response.py (twin).

    LT   forms P, |log(P/P0)|, S_norm (published P0 and type limits), dT
    LTf  forms P, wear*torque, dT; no published constant

GBDT gets raw + forms (it learns the thresholds itself). LR gets raw + one hinge
per slot; each slot's threshold c (19 training quantiles, 5 %..95 %) and, where
free, its direction are chosen by inner stratified CV on the training cell only
(folds = min(5, positives)), maximizing the mean PR-AUC of LR on raw + that hinge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lab009 as L

QUANTILES = np.linspace(0.05, 0.95, 19)


def forms(table: pd.DataFrame, variant: str) -> tuple[np.ndarray, list[tuple[int, str]], list[str]]:
    """Form matrix, hinge slots (form index, direction rule) and form names."""
    lat = L.latent(table, L.ORIGINAL_RULES)  # LT uses the published P0 and limits by design
    if variant == "LT":
        f = lat[["P", "abs_log_P_P0", "S_norm", "dT"]].to_numpy(float)
        return f, [(0, "free"), (1, "free"), (2, "free"), (3, "free")], ["P", "abs_log_P_P0", "S_norm", "dT"]
    if variant == "LTf":
        s_raw = table["tool_wear_min"].to_numpy(float) * table["torque_Nm"].to_numpy(float)
        f = np.column_stack([lat["P"].to_numpy(float), s_raw, lat["dT"].to_numpy(float)])
        return f, [(0, "lo"), (0, "hi"), (1, "free"), (2, "free")], ["P", "S_raw", "dT"]
    raise ValueError(variant)


def _hinge(f, c, direction):
    return np.maximum(f - c, 0.0) if direction == "hi" else np.maximum(c - f, 0.0)


def _cv(x, y, splits) -> float:
    vals = []
    for tr, va in splits:
        m = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5_000))])
        m.fit(x[tr], y[tr])
        vals.append(average_precision_score(y[va], m.predict_proba(x[va])[:, 1]))
    return float(np.mean(vals))


def learn_hinges(f: np.ndarray, slots, raw: np.ndarray, train_idx: np.ndarray, y_train: np.ndarray,
                 seed: int) -> tuple[np.ndarray, list[str]]:
    """Hinge columns for all rows, thresholds learned on train_idx only."""
    folds = min(5, int(y_train.sum()), int((1 - y_train).sum()))
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(train_idx, y_train))
    raw_tr = raw[train_idx]
    cols, chosen = [], []
    for j, rule in slots:
        ftr = f[train_idx, j]
        cands = np.unique(np.quantile(ftr, QUANTILES))
        dirs = ("lo", "hi") if rule == "free" else (rule,)
        best = (-np.inf, None, None)
        for d in dirs:
            for c in cands:
                h = _hinge(ftr, c, d)
                if np.std(h) == 0:
                    continue
                score = _cv(np.column_stack([raw_tr, h]), y_train, splits)
                if score > best[0]:
                    best = (score, c, d)
        if best[1] is None:  # degenerate cell: fall back to the median, direction 'hi'
            best = (np.nan, float(np.median(ftr)), "hi")
        cols.append(_hinge(f[:, j], best[1], best[2]))
        chosen.append(f"{j}:{best[2]}:{best[1]:.6g}")
    return np.column_stack(cols), chosen


def evaluate_lt(variant: str, table: pd.DataFrame, raw: np.ndarray, y: np.ndarray, test_idx: np.ndarray,
                n: int, seed: int, train_idx: np.ndarray, modes_test=None) -> list[dict]:
    import warnings
    warnings.filterwarnings("ignore")
    f, slots, _ = forms(table, variant)
    rows = []
    y_tr = y[train_idx]
    hinges, chosen = learn_hinges(f, slots, raw, train_idx, y_tr, seed)
    for kind, x in (("LR", np.column_stack([raw, hinges])), ("GBDT", np.column_stack([raw, f]))):
        r, _ = L.fit_score(kind, seed, x[train_idx], y_tr, x[test_idx], y[test_idx], modes_test)
        rows.append({"condition": variant, "model": kind, "n": n, "seed": seed,
                     "train_positives": int(y_tr.sum()), "n_features": x.shape[1],
                     "thresholds": ";".join(chosen) if kind == "LR" else "", **r})
    return rows
