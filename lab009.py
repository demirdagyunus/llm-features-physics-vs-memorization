"""Shared helpers for the Phase 2 scripts (plan Step 0.3, guide §11).

Used by run_main.py, mechanism.py, twin.py, counterfactual.py, shift.py and
stats_report.py. The model settings, the B2/B3 feature recipes and the formula
parser are imported from baselines.py and parse_features.py, so every phase
uses exactly the same code.

    python3 lab009.py      runs the unit tests (guide §6 worked examples)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning

import baselines as bl
import parse_features as pf

ROOT = Path(__file__).resolve().parent
SPLITS_DIR = ROOT / "splits"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "figures"

LLM_MODELS = pf.MODELS
LLM_CONDITIONS = pf.CONDITIONS
GEN_SEEDS = pf.GEN_SEEDS
SIZES = bl.SIZES
N_FULL = 7_000
MODE_COLUMNS = bl.MODE_COLUMNS
IDENTIFIERS = list(pf.IDENTIFIERS)  # type_ord, air_temp_K, process_temp_K, rpm, torque_Nm, tool_wear_min

ORIGINAL_RULES = {
    "p_lo_w": 3500.0,
    "p_hi_w": 9000.0,
    "osf": (11000.0, 12000.0, 13000.0),  # L, M, H in min*Nm
    "dt_k": 8.6,
    "rpm": 1380.0,
}


# ------------------------------------------------------------------ data


def load_json(path: Path) -> dict:
    return bl.load_json(path)


def load_real() -> dict:
    """Real AI4I: identifier table (type 1/2/3), raw matrix, target, modes, splits."""
    frame = pd.read_csv(bl.MODELING_PATH)
    table = pf.load_table()
    raw = table[IDENTIFIERS].to_numpy(dtype=float)
    if not np.allclose(raw, bl.load_raw(frame)):
        raise AssertionError("parse_features.load_table and baselines.load_raw disagree")
    stratified = load_json(SPLITS_DIR / "stratified.json")
    fewshot = load_json(SPLITS_DIR / "fewshot.json")
    return {
        "table": table,
        "raw": raw,
        "target": frame[bl.TARGET].to_numpy(dtype=int),
        "modes": pd.read_csv(bl.MODES_PATH)[MODE_COLUMNS].to_numpy(dtype=int),
        "oracle": pd.read_csv(bl.ORACLE_PATH),
        "train_idx": np.asarray(stratified["train_indices"], dtype=int),
        "test_idx": np.asarray(stratified["test_indices"], dtype=int),
        "cells": {
            (int(n), int(s)): np.asarray(c["indices"], dtype=int)
            for n, by_seed in fewshot["by_n"].items()
            for s, c in by_seed.items()
        },
    }


def parsed_samples() -> list[dict]:
    return json.loads(pf.PARSED_PATH.read_text("utf-8"))


def sample_key(model: str, cond: str, seed: int) -> str:
    return f"{model}|{cond}|{seed}"


def load_llm_features() -> dict[str, tuple[np.ndarray, list[str]]]:
    """Valid LLM features of the 60 samples on the real data: key -> (matrix, formulas)."""
    out = {}
    for s in parsed_samples():
        frame = pd.read_csv(ROOT / s["feature_file"])
        valid = [f for f in s["formulas"] if f["valid"]]
        cols = [f"f{f['index']}" for f in valid]
        if list(frame.columns) != cols:
            raise AssertionError(f"{s['feature_file']}: columns {list(frame.columns)} != {cols}")
        out[sample_key(s["model"], s["condition"], s["gen_seed"])] = (
            frame.to_numpy(dtype=float).reshape(len(frame), len(cols)),
            [f["normalized"] for f in valid],
        )
    return out


def compute_llm_features(sample: dict, table: pd.DataFrame) -> tuple[np.ndarray, list[str], list[dict]]:
    """Recompute a sample's valid formulas on another identifier table (e.g. the twin).

    Uses the Step 1.7 parser and evaluator. A formula that is constant or
    NaN/inf on the new table is dropped and returned in `dropped`.
    """
    shown_to_ident = {shown: ident for ident, shown in sample["column_map"].items()}
    columns = list(shown_to_ident)
    env = {shown: table[ident].to_numpy(dtype=float) for shown, ident in shown_to_ident.items()}
    values, formulas, dropped = [], [], []
    for f in sample["formulas"]:
        if not f["valid"]:
            continue
        expr = pf.parse_formula(f["normalized"], columns)
        try:
            values.append(pf.compute_column(expr, env, len(table)))
            formulas.append(f["normalized"])
        except pf.Reject as exc:
            dropped.append({"index": f["index"], "formula": f["normalized"], "reason": exc.code})
    matrix = np.column_stack(values) if values else np.empty((len(table), 0))
    return matrix, formulas, dropped


# ------------------------------------------------------------- physics


def power_w(rpm, torque):
    return torque * rpm * 2.0 * np.pi / 60.0


def latent(table: pd.DataFrame, rules: dict = ORIGINAL_RULES) -> pd.DataFrame:
    """The four latent quantities of prereg §5 (P in W; Spearman ignores the unit)."""
    rpm = table["rpm"].to_numpy(float)
    torque = table["torque_Nm"].to_numpy(float)
    p = power_w(rpm, torque)
    p0 = np.sqrt(rules["p_lo_w"] * rules["p_hi_w"])
    limit = np.asarray(rules["osf"])[table["type_ord"].to_numpy(int) - 1]
    return pd.DataFrame({
        "P": p,
        "abs_log_P_P0": np.abs(np.log(p / p0)),
        "S_norm": table["tool_wear_min"].to_numpy(float) * torque / limit,
        "dT": table["process_temp_K"].to_numpy(float) - table["air_temp_K"].to_numpy(float),
    })


def oracle_excess(table: pd.DataFrame, rules: dict = ORIGINAL_RULES) -> np.ndarray:
    """Hinge excesses of oracle.py for arbitrary thresholds (columns power, strain, heat)."""
    lat = latent(table, rules)
    p0 = np.sqrt(rules["p_lo_w"] * rules["p_hi_w"])
    edge = np.log(rules["p_hi_w"] / p0)
    margin = np.minimum(rules["dt_k"] - lat["dT"].to_numpy(), rules["rpm"] - table["rpm"].to_numpy(float))
    return np.column_stack([
        np.maximum(lat["abs_log_P_P0"].to_numpy() - edge, 0.0),
        np.maximum(lat["S_norm"].to_numpy() - 1.0, 0.0),
        np.maximum(margin, 0.0),
    ])


def rule_modes(table: pd.DataFrame, rules: dict) -> dict[str, np.ndarray]:
    """PWF, OSF, HDF flags of the published rules with the given thresholds."""
    lat = latent(table, rules)
    p = lat["P"].to_numpy()
    return {
        "PWF": (p < rules["p_lo_w"]) | (p > rules["p_hi_w"]),
        "OSF": lat["S_norm"].to_numpy() > 1.0,
        "HDF": (lat["dT"].to_numpy() < rules["dt_k"]) & (table["rpm"].to_numpy(float) < rules["rpm"]),
    }


# ------------------------------------------------------------- fitting


def mode_recall(y_test: np.ndarray, modes_test: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Recall per failure mode when the top-k scores are flagged, k = test positives."""
    k = int(y_test.sum())
    flagged = np.zeros(len(proba), dtype=bool)
    flagged[np.argsort(-proba, kind="stable")[:k]] = True
    out = {}
    for j, name in enumerate(MODE_COLUMNS):
        has = modes_test[:, j] == 1
        out[f"recall_{name}"] = float(flagged[has].mean()) if has.any() else np.nan
    return out


def fit_score(kind: str, seed: int, x_train, y_train, x_test, y_test, modes_test=None) -> tuple[dict, np.ndarray]:
    """Fit one learner with the locked settings (baselines.make_model) and score it."""
    model = bl.make_model(kind, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    row = bl.metrics(y_test, proba)
    row["converged"] = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    if modes_test is not None:
        row.update(mode_recall(y_test, modes_test, proba))
    return row, proba


# ------------------------------------------------------------ statistics


def mechanism_score(features: np.ndarray, latent_frame: pd.DataFrame) -> dict[str, tuple[float, int]]:
    """R(g) = max_f |Spearman(f, g)| and the index of the best feature (guide §11.5)."""
    out = {}
    if features.shape[1] == 0:
        return {g: (np.nan, -1) for g in latent_frame.columns}
    franks = np.column_stack([stats.rankdata(features[:, j]) for j in range(features.shape[1])])
    for g in latent_frame.columns:
        grank = stats.rankdata(latent_frame[g].to_numpy())
        rho = np.array([abs(np.corrcoef(franks[:, j], grank)[0, 1]) for j in range(franks.shape[1])])
        best = int(np.nanargmax(rho))
        out[g] = (float(rho[best]), best)
    return out


def paired_summary(a, b) -> dict[str, float]:
    """Paired comparison on the same seeds: mean, paired-t 95% CI, Wilcoxon p (guide §11.5)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    sd = d.std(ddof=1)
    half = stats.t.ppf(0.975, k - 1) * sd / np.sqrt(k) if k > 1 else np.nan
    p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"mean": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
            "p_wilcoxon": p, "k": k}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bootstrap_p(draws: np.ndarray) -> float:
    """Two-sided bootstrap p for 'the effect is 0'."""
    draws = np.asarray(draws, float)
    return float(min(1.0, 2.0 * min((draws <= 0).mean(), (draws >= 0).mean())))


def hierarchical_bootstrap(matrix: np.ndarray, floor: np.ndarray, n_boot: int = 2000, seed: int = 0,
                           design: str = "crossed") -> np.ndarray:
    """Mean paired difference under a two-level bootstrap.

    matrix: (seeds, samples) scores of the LLM condition; floor: (seeds,) scores.
    design "crossed" (default, prereg amendment A10): seeds and LLM samples are
    resampled independently, the samples once per draw for all seeds, because the
    same 5 feature lists are evaluated on every seed. "nested" (the wording of
    prereg §7.4): samples resampled again within each seed; kept for comparison,
    it understates the between-list variance.
    """
    rng = np.random.default_rng(seed)
    k, m = matrix.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, k, k)
        if design == "crossed":
            j = rng.integers(0, m, m)
            out[b] = (matrix[s][:, j].mean(axis=1) - floor[s]).mean()
        elif design == "nested":
            j = rng.integers(0, m, (k, m))
            out[b] = (matrix[s[:, None], j].mean(axis=1) - floor[s]).mean()
        else:
            raise ValueError(design)
    return out


# ------------------------------------------------------------- unit tests


def self_test() -> None:
    # guide §6.1 / §6.2
    assert abs(power_w(1500.0, 40.0) - 6283.185) < 1e-2
    tab = pd.DataFrame({"type_ord": [1.0], "air_temp_K": [300.0], "process_temp_K": [310.0],
                        "rpm": [1500.0], "torque_Nm": [56.0], "tool_wear_min": [200.0]})
    assert abs(latent(tab)["S_norm"].iloc[0] - 1.01818) < 1e-4
    # §6.5 AP: positives ranked 1, 3, 6
    y = np.array([1, 0, 1, 0, 0, 1])
    assert abs(bl.average_precision_score(y, -np.arange(6)) - 0.7222) < 1e-3
    # §6.7 Spearman
    assert abs(stats.spearmanr([3, 1, 4, 5, 2], [2, 1, 5, 4, 3]).statistic - 0.80) < 1e-9
    # §12.2 Holm
    assert np.allclose(holm([0.004, 0.02, 0.03, 0.2]), [0.016, 0.06, 0.06, 0.2])
    # §12.2 paired-t example
    d = [0.04, 0.02, 0.05, -0.01, 0.03, 0.06, 0.02, 0.04, 0.01, 0.03]
    s = paired_summary(d, np.zeros(10))
    assert abs(s["mean"] - 0.029) < 1e-9 and abs(s["lo"] - 0.015) < 1e-3 and abs(s["hi"] - 0.043) < 1e-3
    # parser rejects code injection
    try:
        pf.parse_formula("__import__('os').system('ls')", IDENTIFIERS)
        raise AssertionError("parser accepted __import__")
    except pf.Reject:
        pass
    # oracle excesses for the original rules equal data/oracle_features.csv; rules reproduce modes
    real = load_real()
    ex = oracle_excess(real["table"])
    ref = real["oracle"][bl.ORACLE_EXCESS_COLUMNS].to_numpy(float)
    assert np.allclose(ex, ref, atol=1e-9), np.abs(ex - ref).max()
    flags = rule_modes(real["table"], ORIGINAL_RULES)
    for j, name in enumerate(MODE_COLUMNS):
        if name in flags:
            assert np.array_equal(flags[name], real["modes"][:, j] == 1), name
    print("lab009 self-test passed")


if __name__ == "__main__":
    self_test()
