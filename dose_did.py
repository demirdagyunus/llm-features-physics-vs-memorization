"""Step 3.2 add-on (post hoc, not preregistered): ratio drop relative to the negative control.

Run from ml-lab-009 after dose_response.py:   python3 dose_did.py

The dose-response showed that the shifted labellings are easier for raw learners
(B1 rises from 0.41 to 0.60 at n = 512), so every threshold-free feature set
gains ratio as s grows. The positive control (published thresholds) drops; the
negative control (threshold-free physics, guide §11.7) rises. A feature set that
behaves like threshold-free physics should have the same drop as CTRL-phys.

    excess drop = [ratio(0) - ratio(0.4)]_condition - [ratio(0) - ratio(0.4)]_CTRL-phys

n = 512, same crossed bootstrap as dose_response.py (seeds paired across s and
conditions; LLM samples resampled once per draw; 2,000 draws). Positive = the
condition loses more than threshold-free physics (memorization-like).

Outputs: results/dose_did.csv (appended to reports/dose_response.md)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import lab009 as L
from dose_response import N_BOOT, REPORT, SHIFTS, md

OUT = L.RESULTS_DIR / "dose_did.csv"


def main() -> None:
    df = pd.read_csv(L.RESULTS_DIR / "dose.csv")
    df["llm_model"] = df["llm_model"].fillna("")
    e = df[df["n"] == 512]
    rng = np.random.default_rng(1)

    def arr(s, cond, kind, llm=""):
        sub = e[(e["shift"] == s) & (e["condition"] == cond) & (e["model"] == kind) & (e["llm_model"] == llm)]
        return sub.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()

    groups = [("", c) for c in ("B2", "LT", "LTf", "CTRL-thr")] + [(m, c) for m in L.LLM_MODELS for c in L.LLM_CONDITIONS]
    rows = []
    for kind in ("LR", "GBDT"):
        ceil = {s: [arr(s, c, k)[:, 0] for c, k in (("oracle", "LR"), ("oracle", "GBDT"), ("CEIL", "GBDT"))] for s in (0.0, 0.4)}
        neg = {s: arr(s, "CTRL-phys", kind)[:, 0] for s in (0.0, 0.4)}
        for llm, cond in groups:
            mats = {s: arr(s, cond, kind, llm) for s in (0.0, 0.4)}
            k, m = mats[0.0].shape

            def did(si, ji):
                out = []
                for s in (0.0, 0.4):
                    ce = max(c[si].mean() for c in ceil[s])
                    out.append((mats[s][si][:, ji].mean() - neg[s][si].mean()) / ce)
                return out[0] - out[1]

            point = did(np.arange(k), np.arange(m))
            draws = np.array([did(rng.integers(0, k, k), rng.integers(0, m, m)) for _ in range(N_BOOT)])
            rows.append({"model": kind, "llm_model": llm, "condition": cond, "excess_drop": point,
                         "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)),
                         "p_boot": L.bootstrap_p(draws)})
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for llm in L.LLM_MODELS:
        idx = res[res["llm_model"] == llm].index
        res.loc[idx, "p_holm"] = L.holm(res.loc[idx, "p_boot"])
    res.to_csv(OUT, index=False)
    text = REPORT.read_text("utf-8").split("\n## Post hoc")[0]
    text += f"""
## Post hoc (not preregistered): drop relative to the negative control

The shifted labellings are easier for raw learners (B1, n = 512: {SHIFTS[0]} → 0.41, 0.40 → 0.60), so threshold-free feature sets gain ratio as s grows.
Excess drop = drop(condition) − drop(CTRL-phys), n = 512, crossed bootstrap ({N_BOOT} draws). Positive = loses more than threshold-free physics
(memorization-like); the positive control CTRL-thr shows what a memorized-threshold feature set does. Holm over L1–L4 × 2 learners per LLM model.

{md(res)}
"""
    REPORT.write_text(text, encoding="utf-8")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
