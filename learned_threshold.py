"""Step 3.1: learned-threshold conditions LT and LTf on the real data (prereg §3, A11).

Run from ml-lab-009 after run_main.py:   python3 learned_threshold.py

Every few-shot cell (n = 64..512 x seeds 0-19) and the full pool, same test set.
Comparisons (paired over seeds, Wilcoxon, Holm within each family of 4 n x 2 learners):
    LT - floor, LTf - floor        (floor B0 for LR, B1 for GBDT)
    L2 - LT, L2 - LTf, per LLM model (L2 averaged over its 5 samples first)

Outputs: results/lt.csv, results/lt_pairs.csv, reports/learned_threshold.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import lab009 as L
import lt

OUT = L.RESULTS_DIR / "lt.csv"
PAIRS = L.RESULTS_DIR / "lt_pairs.csv"
REPORT = L.REPORTS_DIR / "learned_threshold.md"
FLOOR = {"LR": "B0", "GBDT": "B1"}


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}") if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    data = L.load_real()
    cells = [(n, s, idx) for (n, s), idx in sorted(data["cells"].items())] + [(L.N_FULL, 0, data["train_idx"])]
    jobs = [delayed(lt.evaluate_lt)(v, data["table"], data["raw"], data["target"], data["test_idx"], n, s, idx,
                                    data["modes"][data["test_idx"]])
            for v in ("LT", "LTf") for n, s, idx in cells]
    rows = [r for out in Parallel(n_jobs=-1, verbose=2)(jobs) for r in out]
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)

    main_df = pd.read_csv(L.RESULTS_DIR / "main.csv")
    main_df["llm_model"] = main_df["llm_model"].fillna("")
    sl = main_df.groupby(["llm_model", "condition", "model", "n", "seed"], as_index=False)["pr_auc"].mean()
    lt_sl = res.assign(llm_model="")[["llm_model", "condition", "model", "n", "seed", "pr_auc"]]
    sl = pd.concat([sl, lt_sl], ignore_index=True)

    def vec(llm, cond, kind, n):
        s = sl[(sl["llm_model"] == llm) & (sl["condition"] == cond) & (sl["model"] == kind) & (sl["n"] == n)]
        return s.sort_values("seed")["pr_auc"].to_numpy()

    pairs = []
    fams = [(f"{v} - floor", "", v, None) for v in ("LT", "LTf")]
    fams += [(f"L2 - {v} ({m})", m, "L2", v) for m in L.LLM_MODELS for v in ("LT", "LTf")]
    for fam, llm, cond, against in fams:
        rows_f = []
        for kind in ("LR", "GBDT"):
            for n in L.SIZES:
                a = vec(llm, cond, kind, n)
                b = vec("", FLOOR[kind] if against is None else against, kind, n)
                rows_f.append({"family": fam, "model": kind, "n": n, **L.paired_summary(a, b)})
        for r, p in zip(rows_f, L.holm([r["p_wilcoxon"] for r in rows_f])):
            r["p_holm"] = p
        pairs += rows_f
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(PAIRS, index=False)

    allm = pd.concat([main_df[["llm_model", "condition", "model", "n", "pr_auc"]],
                      res.assign(llm_model="")[["llm_model", "condition", "model", "n", "pr_auc"]]])
    keep = allm[(allm["llm_model"] == "") | (allm["condition"] == "L2")]
    curve = keep.groupby(["model", "condition", "llm_model", "n"])["pr_auc"].mean().unstack("n").reset_index()
    thr = res[(res["model"] == "LR") & (res["n"] == L.N_FULL)][["condition", "thresholds"]]
    REPORT.write_text(f"""# Step 3.1: Learned-threshold conditions (LT, LTf)

Produced by `learned_threshold.py` (design: `docs/phase3-design.md`, prereg §3 and A11).

LT: forms P, |log(P/P0)|, S_norm (published P0 and type limits), ΔT. LTf: P (two hinges), wear·torque, ΔT; no published constant.
LR uses one hinge per slot with threshold/direction chosen by inner CV on the training cell; GBDT uses raw + forms.

## Mean PR-AUC

{md(curve)}

## Paired comparisons (20 seeds; Holm within each family of 8)

{md(pairs[['family', 'model', 'n', 'mean', 'lo', 'hi', 'p_wilcoxon', 'p_holm']])}

## Thresholds learned on the full pool (LR; slot:direction:value)

{md(thr)}

Slots: LT 0 = P [W], 1 = |log(P/P0)|, 2 = S_norm, 3 = ΔT; LTf 0 = P (lo and hi), 1 = wear·torque, 2 = ΔT.
Published values for comparison: P 3500 / 9000 W, |log(P/P0)| edge {np.log(9000 / np.sqrt(3500 * 9000)):.4f}, S_norm 1, ΔT 8.6 K.
""", encoding="utf-8")
    print(REPORT.read_text("utf-8")[:6000])


if __name__ == "__main__":
    main()
