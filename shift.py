"""Step 2.4: distribution shift L+M -> H (H4) and the block-split control (prereg §6 H4; guide §7.3, §9 Day 2 step 4).

Run from ml-lab-009 after parse_features.py:

    python3 shift.py

Three training/test splits, all with the full training set of the split:

    stratified  7,000-row pool -> fixed 3,000-row test (the main test; reference)
    shift       L + M types (8,997 rows) -> H type (1,003 rows, 21 failures)
    block       first 70 % of UDI -> last 30 % (3,000 rows, 61 failures)

Conditions: B0 (LR), B1 (GBDT), B2 (LR, GBDT; MI on the split's training rows),
L1-L4 x 3 LLM models x 5 samples (LR, GBDT), oracle (LR, GBDT).

H4 (prereg, two-sided): retention r = PR-AUC on H / PR-AUC on the main test.
Effect = r(L2) - r(floor), floor B0 for LR and B1 for GBDT; L2 is the mean over
its 5 samples. 95 % CI and p from 2,000 bootstrap draws (H test rows and main test
rows resampled independently, LLM samples resampled). Holm over the 2 learners per
LLM model. A CI that includes 0 is "inconclusive".

Block control: PR-AUC(block) - PR-AUC(stratified) per condition, same bootstrap.

Outputs: results/shift_fits.csv, results/shift.csv, results/block.csv, reports/shift.md
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import baselines as bl
import lab009 as L
from counterfactual import ap_groups, weighted_ap

FITS_PATH = L.RESULTS_DIR / "shift_fits.csv"
SHIFT_PATH = L.RESULTS_DIR / "shift.csv"
BLOCK_PATH = L.RESULTS_DIR / "block.csv"
REPORT_PATH = L.REPORTS_DIR / "shift.md"
N_BOOT = 2000
FLOOR = {"LR": "B0", "GBDT": "B1"}


def splits(data) -> dict:
    sh = L.load_json(L.SPLITS_DIR / "shift_lm_to_h.json")
    bk = L.load_json(L.SPLITS_DIR / "block_udi.json")
    return {
        "stratified": (data["train_idx"], data["test_idx"]),
        "shift": (np.asarray(sh["train_indices"]), np.asarray(sh["test_indices"])),
        "block": (np.asarray(bk["train_indices"]), np.asarray(bk["test_indices"])),
    }


def run_split(name, tr, te, data, feats):
    import warnings
    warnings.filterwarnings("ignore")
    raw, y, modes = data["raw"], data["target"], data["modes"]
    cand, _ = bl.pairwise_candidates(raw)
    sel = bl.select_by_mutual_information(cand[tr], y[tr], 0)
    ox = data["oracle"][bl.ORACLE_EXCESS_COLUMNS].to_numpy(float)
    jobs = [("B0", "", -1, raw, "LR"), ("B1", "", -1, raw, "GBDT"),
            ("B2", "", -1, np.column_stack([raw, cand[:, sel]]), "LR"),
            ("B2", "", -1, np.column_stack([raw, cand[:, sel]]), "GBDT"),
            ("oracle", "", -1, ox, "LR"), ("oracle", "", -1, ox, "GBDT")]
    for (m, c, g), x in feats.items():
        for kind in ("LR", "GBDT"):
            jobs.append((c, m, g, np.column_stack([raw, x]), kind))
    rows, preds = [], {}
    for cond, llm, gen, x, kind in jobs:
        r, p = L.fit_score(kind, 0, x[tr], y[tr], x[te], y[te], modes[te])
        rows.append({"split": name, "condition": cond, "llm_model": llm, "gen_seed": gen, "model": kind,
                     "train_rows": len(tr), "test_rows": len(te), "test_positives": int(y[te].sum()), **r})
        preds[(cond, llm, gen, kind)] = p
    return name, rows, preds


def keys_for(cond, llm, kind):
    if cond in ("B0", "B1", "B2", "oracle"):
        return [(cond, "", -1, kind)]
    return [(cond, llm, g, kind) for g in L.GEN_SEEDS]


def boot_ap(pre, y, w, js=None):
    groups = pre if js is None else [pre[j] for j in js]
    return float(np.mean([weighted_ap(o, g, y, w) for o, g in groups]))


def main() -> None:
    data = L.load_real()
    feats = {k: v[0] for k, v in L.load_llm_features().items()}
    feats = {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): v for k, v in feats.items()}
    sp = splits(data)
    out = Parallel(n_jobs=3)(delayed(run_split)(n, tr, te, data, feats) for n, (tr, te) in sp.items())
    fits = pd.DataFrame([r for _, rows, _ in out for r in rows])
    fits.to_csv(FITS_PATH, index=False)
    preds = {name: p for name, _, p in out}
    y_test = {name: data["target"][te] for name, (tr, te) in sp.items()}
    pre = {name: {k: ap_groups(v) for k, v in p.items()} for name, p in preds.items()}

    rng = np.random.default_rng(0)
    w_draws = {name: [np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
                      for _ in range(N_BOOT)] for name, y in y_test.items()}
    j_draws = [rng.integers(0, 5, 5) for _ in range(N_BOOT)]
    ones = {name: np.ones(len(y)) for name, y in y_test.items()}

    conds = [("B0", "", "LR"), ("B1", "", "GBDT"), ("B2", "", "LR"), ("B2", "", "GBDT"),
             ("oracle", "", "LR"), ("oracle", "", "GBDT")]
    conds += [(c, m, k) for m in L.LLM_MODELS for c in L.LLM_CONDITIONS for k in ("LR", "GBDT")]

    def ap_of(split, cond, llm, kind, b=None):
        groups = [pre[split][key] for key in keys_for(cond, llm, kind)]
        if b is None:
            return float(np.mean([weighted_ap(o, g, y_test[split], ones[split]) for o, g in groups]))
        js = j_draws[b] if len(groups) == 5 else [0]
        return float(np.mean([weighted_ap(*groups[j], y_test[split], w_draws[split][b]) for j in js]))

    # bootstrap distributions per condition: AP on each split
    dist, point = {}, {}
    for cond, llm, kind in conds:
        for split in sp:
            point[(cond, llm, kind, split)] = ap_of(split, cond, llm, kind)
            dist[(cond, llm, kind, split)] = np.array([ap_of(split, cond, llm, kind, b) for b in range(N_BOOT)])

    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    shift_rows, block_rows = [], []
    for cond, llm, kind in conds:
        p_main, p_h, p_blk = (point[(cond, llm, kind, s)] for s in ("stratified", "shift", "block"))
        d_main, d_h, d_blk = (dist[(cond, llm, kind, s)] for s in ("stratified", "shift", "block"))
        r_point, r_dist = p_h / p_main, d_h / d_main
        fl = FLOOR[kind]
        fr_point = point[(fl, "", kind, "shift")] / point[(fl, "", kind, "stratified")]
        fr_dist = dist[(fl, "", kind, "shift")] / dist[(fl, "", kind, "stratified")]
        eff = r_dist - fr_dist
        shift_rows.append({"condition": cond, "llm_model": llm, "model": kind,
                           "pr_main": p_main, "pr_H": p_h, "pr_H_lo": q(d_h)[0], "pr_H_hi": q(d_h)[1],
                           "retention": r_point, "retention_lo": q(r_dist)[0], "retention_hi": q(r_dist)[1],
                           "effect_vs_floor": r_point - fr_point, "effect_lo": q(eff)[0], "effect_hi": q(eff)[1],
                           "p_boot": L.bootstrap_p(eff) if cond != fl else np.nan})
        dif = d_blk - d_main
        block_rows.append({"condition": cond, "llm_model": llm, "model": kind, "pr_stratified": p_main,
                           "pr_block": p_blk, "diff": p_blk - p_main, "diff_lo": q(dif)[0], "diff_hi": q(dif)[1],
                           "p_boot": L.bootstrap_p(dif)})
    shift_df = pd.DataFrame(shift_rows)
    # Holm over the 2 learners per LLM model, for L2 (H4) and separately for oracle
    shift_df["p_holm"] = np.nan
    for llm in L.LLM_MODELS:
        idx = shift_df[(shift_df["condition"] == "L2") & (shift_df["llm_model"] == llm)].index
        shift_df.loc[idx, "p_holm"] = L.holm(shift_df.loc[idx, "p_boot"])
    idx = shift_df[shift_df["condition"] == "oracle"].index
    shift_df.loc[idx, "p_holm"] = L.holm(shift_df.loc[idx, "p_boot"])
    block_df = pd.DataFrame(block_rows)
    shift_df.to_csv(SHIFT_PATH, index=False)
    block_df.to_csv(BLOCK_PATH, index=False)

    def md(frame):
        cols = [str(c) for c in frame.columns]
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in frame.iterrows():
            lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    info = {n: (len(tr), len(te), int(data["target"][te].sum())) for n, (tr, te) in sp.items()}
    text = f"""# Step 2.4: Distribution shift (H4) and block-split control

Produced by `shift.py`. Prereg §6 H4 (two-sided); guide §7.3, §9 Day 2 step 4.

Splits (train rows, test rows, test failures): {", ".join(f"{k} {v}" for k, v in info.items())}.
One fit per condition on the split's full training set (model seed 0); L conditions are the mean over 5 samples.
CIs: {N_BOOT} bootstrap draws of the test rows (and of the 5 LLM samples).

## H4: retention on H (PR-AUC on H / PR-AUC on the main test)

Effect = retention(condition) − retention(floor), floor B0 (LR) / B1 (GBDT). Holm over the 2 learners per LLM model (L2) and over the 2 oracle learners.

{md(shift_df)}

## Block split (UDI order) vs stratified

{md(block_df)}

Per fit (with mode-wise recall): `results/shift_fits.csv`.
"""
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(shift_df[shift_df["condition"].isin(["B0", "B1", "B2", "L2", "oracle"])].round(3).to_string())
    print(block_df[block_df["condition"].isin(["B0", "B1", "B2", "L2", "oracle"])].round(3).to_string())


if __name__ == "__main__":
    main()
