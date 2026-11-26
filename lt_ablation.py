"""Step 3.1 add-on (post hoc, not preregistered): where does the LTf - L2 gap come from?

Run from ml-lab-009 after learned_threshold.py:   python3 lt_ablation.py

LTf beats every L2 at n >= 256 with both learners. Three checks, real data,
n = 256 and 512 x seeds 0-19, same test set:

    LR   raw + LTf forms as plain columns (P, wear*torque, dT; no hinge)
         -> is the LR gain in the forms or in the learned thresholds?
    GBDT raw + P + dT (LTf without wear*torque)
    GBDT raw + L2 features + the 3 LTf forms, per LLM sample
         -> does adding the exact forms close the GBDT gap (missing forms)
            or not (the LLM features dilute the set)?
Also counts the L1/L2 samples that contain each exact form (|Spearman| >= 0.999).

Outputs: results/lt_ablation.csv, results/lt_ablation_pairs.csv, section appended to
reports/learned_threshold.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

import lab009 as L
import lt
from learned_threshold import REPORT, md

OUT = L.RESULTS_DIR / "lt_ablation.csv"
PAIRS = L.RESULTS_DIR / "lt_ablation_pairs.csv"
SIZES = (256, 512)


def job(data, forms, feats, n, seed, tr):
    import warnings
    warnings.filterwarnings("ignore")
    raw, y, te = data["raw"], data["target"], data["test_idx"]
    sets = [("forms-linear", "", "LR", np.column_stack([raw, forms])),
            ("P+dT", "", "GBDT", np.column_stack([raw, forms[:, [0, 2]]]))]
    sets += [("L2+forms", key.split("|")[0], "GBDT", np.column_stack([raw, x, forms]))
             for key, (x, _) in feats.items() if key.split("|")[1] == "L2"]
    out = []
    for name, llm, kind, x in sets:
        r, _ = L.fit_score(kind, seed, x[tr], y[tr], x[te], y[te])
        out.append({"condition": name, "llm_model": llm, "model": kind, "n": n, "seed": seed, "pr_auc": r["pr_auc"]})
    return out


def main() -> None:
    data = L.load_real()
    forms, _, _ = lt.forms(data["table"], "LTf")  # P, wear*torque, dT
    feats = L.load_llm_features()
    cells = [(n, s, idx) for (n, s), idx in sorted(data["cells"].items()) if n in SIZES]
    rows = [r for o in Parallel(n_jobs=-1)(delayed(job)(data, forms, feats, *c) for c in cells) for r in o]
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)

    main_df = pd.read_csv(L.RESULTS_DIR / "main.csv")
    main_df["llm_model"] = main_df["llm_model"].fillna("")
    lt_df = pd.read_csv(L.RESULTS_DIR / "lt.csv").assign(llm_model="")
    allm = pd.concat([main_df, lt_df, res], ignore_index=True)
    sl = allm.groupby(["llm_model", "condition", "model", "n", "seed"], as_index=False)["pr_auc"].mean()

    def vec(llm, cond, kind, n):
        s = sl[(sl["llm_model"] == llm) & (sl["condition"] == cond) & (sl["model"] == kind) & (sl["n"] == n)]
        return s.sort_values("seed")["pr_auc"].to_numpy()

    comps = [("forms-linear - B0", "", "forms-linear", "", "B0", "LR"),
             ("LTf - forms-linear", "", "LTf", "", "forms-linear", "LR"),
             ("LTf - P+dT", "", "LTf", "", "P+dT", "GBDT")]
    for m in L.LLM_MODELS:
        comps += [(f"L2+forms - L2 ({m})", m, "L2+forms", m, "L2", "GBDT"),
                  (f"LTf - L2+forms ({m})", "", "LTf", m, "L2+forms", "GBDT")]
    pairs = []
    for name, la, ca, lb, cb, kind in comps:
        for n in SIZES:
            pairs.append({"comparison": name, "model": kind, "n": n,
                          **L.paired_summary(vec(la, ca, kind, n), vec(lb, cb, kind, n))})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = L.holm(pairs["p_wilcoxon"])
    pairs.to_csv(PAIRS, index=False)

    cov = []
    for key, (x, _) in feats.items():
        m, c, g = key.split("|")
        if c in ("L1", "L2"):
            best = [max(abs(spearmanr(x[:, i], forms[:, j])[0]) for i in range(x.shape[1])) for j in range(3)]
            cov.append({"llm_model": m, "condition": c, **{f: b >= 0.999 for f, b in zip(("P", "wear*torque", "dT"), best)}})
    cov = pd.DataFrame(cov)
    cov["all three"] = cov[["P", "wear*torque", "dT"]].all(axis=1)
    cov = cov.groupby(["llm_model", "condition"])[["P", "wear*torque", "dT", "all three"]].sum().reset_index()

    curve = allm[allm["n"].isin(SIZES) & allm["condition"].isin(["B0", "B1", "L2", "LTf", "forms-linear", "P+dT", "L2+forms"])]
    curve = curve.groupby(["model", "condition", "llm_model", "n"])["pr_auc"].mean().unstack("n").reset_index()
    text = REPORT.read_text("utf-8").split("\n## Post hoc")[0]
    text += f"""
## Post hoc (not preregistered): source of the LTf − L2 gap (`lt_ablation.py`)

forms-linear = LR on raw + P, wear·torque, ΔT as plain columns (no hinge). P+dT = GBDT on raw + P + ΔT.
L2+forms = GBDT on raw + the L2 sample's features + the 3 LTf forms (averaged over the 5 samples).

### Mean PR-AUC

{md(curve)}

### Paired comparisons (20 seeds; Holm over all rows)

{md(pairs[['comparison', 'model', 'n', 'mean', 'lo', 'hi', 'p_wilcoxon', 'p_holm']])}

### L1/L2 samples (of 5) that contain each exact LTf form (|Spearman| ≥ 0.999)

{md(cov)}
"""
    REPORT.write_text(text, encoding="utf-8")
    print(curve.round(3).to_string())
    print(pairs.round(4).to_string())
    print(cov.to_string())


if __name__ == "__main__":
    main()
