"""Step 2.1: main comparison of the LLM conditions (guide §9 Day 2 step 1, prereg §3, §7).

Run from ml-lab-009 after parse_features.py:

    python3 run_main.py

For each of the 60 LLM samples (3 models x L1-L4 x generation seeds 101-105) the
valid features are appended to the 6 raw columns without selection ("pure
proposal quality") and evaluated with LR and GBDT on every few-shot cell
(n in {64, 128, 256, 512} x seeds 0-19) and on the full 7,000-row pool, always on
the same 3,000-row test set.

Reference rows are recomputed with the same code in the same file: B0, B1, B2,
B3, the LR oracle (these must equal results/baselines.csv), the GBDT oracle
(prereg §3: "the oracle is run with both models") and all of them on full data.

Secondary variant (prereg §7.6, guide §6.8): inner CV on the training cell
picks the best 4 of a sample's features; written to results/main_select.csv.

Every row carries the mode-wise recall at the threshold that flags as many test
rows as there are test failures (prereg §5).

Checkpoints:
    * no PR-AUC is undefined (NaN);
    * recomputed references equal results/baselines.csv;
    * any LLM condition whose mean is above the oracle at some n is reported.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import baselines as bl
import lab009 as L

MAIN_PATH = L.RESULTS_DIR / "main.csv"
SELECT_PATH = L.RESULTS_DIR / "main_select.csv"
N_SELECT = 4
INNER_FOLDS = 5


def cells_with_full(data: dict) -> list[tuple[int, int, np.ndarray]]:
    out = [(n, s, idx) for (n, s), idx in sorted(data["cells"].items())]
    out.append((L.N_FULL, 0, data["train_idx"]))
    return out


def base_info(data, n, seed, train_idx) -> dict:
    y = data["target"][train_idx]
    return {"n": n, "seed": seed, "train_positives": int(y.sum())}


def evaluate_set(data, x_all, kind, seed, train_idx) -> dict:
    test_idx = data["test_idx"]
    row, _ = L.fit_score(kind, seed, x_all[train_idx], data["target"][train_idx],
                         x_all[test_idx], data["target"][test_idx], data["modes"][test_idx])
    return row


# ------------------------------------------------------------- LLM samples


def inner_cv_rank(x_raw, x_feat, y, seed) -> tuple[np.ndarray, np.ndarray]:
    """Inner stratified CV PR-AUC of LR on raw + one feature, for each feature."""
    folds = min(INNER_FOLDS, int(y.sum()), int((1 - y).sum()))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(skf.split(x_raw, y))
    scores = np.zeros(x_feat.shape[1])
    for j in range(x_feat.shape[1]):
        x = np.column_stack([x_raw, x_feat[:, j]])
        vals = []
        for tr, va in splits:
            m = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5_000))])
            m.fit(x[tr], y[tr])
            vals.append(average_precision_score(y[va], m.predict_proba(x[va])[:, 1]))
        scores[j] = np.mean(vals)
    return scores, splits


def cv_score_set(x, y, splits) -> float:
    vals = []
    for tr, va in splits:
        m = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5_000))])
        m.fit(x[tr], y[tr])
        vals.append(average_precision_score(y[va], m.predict_proba(x[va])[:, 1]))
    return float(np.mean(vals))


def run_sample(key: str, feats: np.ndarray, data: dict) -> tuple[list[dict], list[dict]]:
    import warnings
    warnings.filterwarnings("ignore")
    model, cond, gen = key.split("|")
    raw = data["raw"]
    x_all = np.column_stack([raw, feats])
    rows, sel_rows = [], []
    for n, seed, train_idx in cells_with_full(data):
        info = {"condition": cond, "llm_model": model, "gen_seed": int(gen), **base_info(data, n, seed, train_idx),
                "n_features": x_all.shape[1], "n_llm_features": feats.shape[1]}
        for kind in ("LR", "GBDT"):
            rows.append({**info, "model": kind, **evaluate_set(data, x_all, kind, seed, train_idx)})
        if n == L.N_FULL:
            continue
        # Selection variant: best 4 by inner CV on the training cell only.
        y_tr = data["target"][train_idx]
        if feats.shape[1] > N_SELECT:
            scores, splits = inner_cv_rank(raw[train_idx], feats[train_idx], y_tr, seed)
            chosen = np.sort(np.argsort(-scores, kind="stable")[:N_SELECT])
        else:
            chosen = np.arange(feats.shape[1])
            folds = min(INNER_FOLDS, int(y_tr.sum()))
            splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(raw[train_idx], y_tr))
        x_sel = np.column_stack([raw, feats[:, chosen]])
        cv_sel = cv_score_set(x_sel[train_idx], y_tr, splits)
        for kind in ("LR", "GBDT"):
            sel_rows.append({**info, "model": kind, "n_features": x_sel.shape[1],
                             "selected": ";".join(map(str, chosen)), "inner_cv_pr_auc_lr": cv_sel,
                             **evaluate_set(data, x_sel, kind, seed, train_idx)})
    return rows, sel_rows


# ------------------------------------------------------------- references


def run_references(data: dict) -> list[dict]:
    import warnings
    warnings.filterwarnings("ignore")
    raw = data["raw"]
    candidates, _ = bl.pairwise_candidates(raw)
    oracle_x = data["oracle"][bl.ORACLE_EXCESS_COLUMNS].to_numpy(float)
    rows = []
    for n, seed, train_idx in cells_with_full(data):
        y_tr = data["target"][train_idx]
        selected = bl.select_by_mutual_information(candidates[train_idx], y_tr, seed)
        random_x, _ = bl.random_features(raw, bl.random_recipe(seed))
        sets = {
            "raw": raw,
            "pair_mi": np.column_stack([raw, candidates[:, selected]]),
            "random8": np.column_stack([raw, random_x]),
            "oracle_excess": oracle_x,
        }
        plan = list(bl.BASELINES) + [("oracle", "oracle_excess", "LR"), ("oracle", "oracle_excess", "GBDT")]
        for label, set_name, kind in plan:
            x_all = sets[set_name]
            rows.append({"condition": label, "llm_model": "", "gen_seed": np.nan,
                         **base_info(data, n, seed, train_idx), "n_features": x_all.shape[1],
                         "n_llm_features": 0, "model": kind,
                         **evaluate_set(data, x_all, kind, seed, train_idx)})
    return rows


# ------------------------------------------------------------------- main


def check(main: pd.DataFrame) -> list[str]:
    notes = []
    if main["pr_auc"].isna().any():
        raise AssertionError("undefined PR-AUC in main.csv")
    ref = pd.read_csv(bl.RESULTS_PATH)
    ref = ref[ref["baseline"] != "random"].rename(columns={"baseline": "condition"})
    mine = main[main["llm_model"].fillna("") == ""]
    merged = ref.merge(mine, on=["condition", "model", "n", "seed"], suffixes=("_ref", ""))
    if len(merged) != len(ref):
        raise AssertionError(f"only {len(merged)} of {len(ref)} baseline rows matched")
    diff = float((merged["pr_auc"] - merged["pr_auc_ref"]).abs().max())
    if diff > 1e-9:
        raise AssertionError(f"recomputed baselines differ from baselines.csv by {diff}")
    notes.append(f"references reproduce results/baselines.csv ({len(merged)} rows, max |diff| = {diff:.1e})")
    means = main.groupby(["condition", "llm_model", "model", "n"])["pr_auc"].mean()
    for (cond, llm, kind, n), value in means.items():
        if llm and value > means[("oracle", "", kind, n)]:
            notes.append(f"ABOVE ORACLE: {llm} {cond} {kind} n={n}: {value:.3f} > {means[('oracle', '', kind, n)]:.3f}")
    return notes


def main() -> None:
    start = time.time()
    data = L.load_real()
    feats = L.load_llm_features()
    jobs = [delayed(run_sample)(k, v[0], data) for k, v in sorted(feats.items())]
    jobs.append(delayed(run_references)(data))
    out = Parallel(n_jobs=-1, verbose=5)(jobs)
    refs = out.pop()
    rows = [r for rows, _ in out for r in rows] + refs
    sel = [r for _, s in out for r in s]
    main_df = pd.DataFrame(rows)
    main_df.to_csv(MAIN_PATH, index=False)
    pd.DataFrame(sel).to_csv(SELECT_PATH, index=False)
    notes = check(main_df)
    print("\n".join(notes))
    table = main_df.pivot_table(index=["condition", "model"], columns="n", values="pr_auc", aggfunc="mean")
    print(table.round(3).to_string())
    print(f"LR not converged: {int((~main_df['converged']).sum())} of {len(main_df)} rows")
    print(f"rows: main {len(main_df)}, select {len(sel)}; {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
