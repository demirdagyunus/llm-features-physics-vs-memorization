"""Steps 3.3 and 3.4: parse and evaluate L3b and the v2 wording of L1-L4 (prereg A11).

Run from ml-lab-009 after llm_generate_phase3.py and run_main.py:

    python3 phase3_eval.py

1. Parse (Step 1.7 parser, same normalization A4, no change): L3b formulas are
   computed on the scaled columns (each column times its prompt constant), the
   others on the raw identifier table. Writes features/<model>_<cond>_g<seed>.csv,
   features/parsed_phase3.json, results/parse_quality_phase3.csv.
2. Evaluate exactly as run_main.py (raw + valid features, no selection; LR and
   GBDT; n = 64..512 x 20 seeds and the full pool): results/phase3_main.csv.
3. Mechanism R(g) for the new samples: results/mechanism_phase3.csv.
4. Comparisons (paired over seeds, LLM samples averaged first, Wilcoxon, Holm
   within each family of 4 n x 2 learners per LLM model):
       L3b - L3, L3b - floor                          (Step 3.3)
       Lkv2 - Lk for k = 1..4                         (Step 3.4)
   Variance shares at n = 512 (wording, generation sample, training seed).
Outputs also reports/phase3_prompts.md.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import lab009 as L
import parse_features as pf
import run_main

FORMULAS = L.ROOT / "features" / "formulas_phase3.json"
PARSED = L.ROOT / "features" / "parsed_phase3.json"
QUALITY = L.RESULTS_DIR / "parse_quality_phase3.csv"
MAIN = L.RESULTS_DIR / "phase3_main.csv"
MECH = L.RESULTS_DIR / "mechanism_phase3.csv"
PAIRS = L.RESULTS_DIR / "phase3_pairs.csv"
VAR = L.RESULTS_DIR / "phase3_variance.csv"
REPORT = L.REPORTS_DIR / "phase3_prompts.md"
NEW_CONDS = ("L3b", "L1v2", "L2v2", "L3v2", "L4v2")
FLOOR = {"LR": "B0", "GBDT": "B1"}
Q = ["P", "abs_log_P_P0", "S_norm", "dT"]


def parse_all(table: pd.DataFrame) -> list[dict]:
    samples = json.loads(FORMULAS.read_text("utf-8"))
    results = []
    for key in sorted(samples):
        s = samples[key]
        tab = table
        if s["condition"] == "L3b":
            tab = table.copy()
            for ident, c in s["scale"].items():
                tab[ident] = table[ident] * c
        result, frame = pf.process_sample(key, s, tab)
        result["scale"] = s.get("scale")
        frame.to_csv(L.ROOT / result["feature_file"], index=False, float_format="%.10g")
        results.append(result)
    PARSED.write_text(json.dumps(results, indent=1), encoding="utf-8")
    old = pf.CONDITIONS
    pf.CONDITIONS = NEW_CONDS
    try:
        q = pf.summarize(results)
    finally:
        pf.CONDITIONS = old
    q.to_csv(QUALITY, index=False)
    return results


def load_feats(results) -> dict:
    out = {}
    for r in results:
        frame = pd.read_csv(L.ROOT / r["feature_file"])
        out[L.sample_key(r["model"], r["condition"], r["gen_seed"])] = frame.to_numpy(float).reshape(len(frame), frame.shape[1])
    return out


def md(frame):
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}")) if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    data = L.load_real()
    results = parse_all(data["table"])
    feats = load_feats(results)
    out = Parallel(n_jobs=-1, verbose=2)(delayed(run_main.run_sample)(k, v, data) for k, v in sorted(feats.items()))
    new = pd.DataFrame([r for rows, _ in out for r in rows])
    new.to_csv(MAIN, index=False)

    # mechanism (latent quantities of the raw rows; Spearman is invariant to the L3b scaling)
    lat = L.latent(data["table"])
    mrows = []
    for r in results:
        x = feats[L.sample_key(r["model"], r["condition"], r["gen_seed"])]
        sc = L.mechanism_score(x, lat)
        mrows.append({"llm_model": r["model"], "condition": r["condition"], "gen_seed": r["gen_seed"],
                      "n_features": x.shape[1], **{f"R_{g}": sc[g][0] for g in Q}})
    mech = pd.DataFrame(mrows)
    old_mech = pd.read_csv(L.RESULTS_DIR / "mechanism.csv")
    old_mech = old_mech[old_mech["source"] == "LLM"][["llm_model", "condition", "gen_seed", "n_features"] + [f"R_{g}" for g in Q]]
    mech = pd.concat([old_mech, mech], ignore_index=True)
    mech.to_csv(MECH, index=False)

    # seed-level table: old + new
    old = pd.read_csv(L.RESULTS_DIR / "main.csv")
    allm = pd.concat([old, new], ignore_index=True)
    allm["llm_model"] = allm["llm_model"].fillna("")
    sl = allm.groupby(["llm_model", "condition", "model", "n", "seed"], as_index=False)["pr_auc"].mean()

    def vec(llm, cond, kind, n):
        s = sl[(sl["llm_model"] == llm) & (sl["condition"] == cond) & (sl["model"] == kind) & (sl["n"] == n)]
        return s.sort_values("seed")["pr_auc"].to_numpy()

    def mat(llm, cond, kind, n):
        s = allm[(allm["llm_model"] == llm) & (allm["condition"] == cond) & (allm["model"] == kind) & (allm["n"] == n)]
        return s.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()

    pairs = []
    for llm in L.LLM_MODELS:
        fams = [("L3b - L3", "L3b", "L3"), ("L3b - floor", "L3b", None)] + \
               [(f"L{k}v2 - L{k}", f"L{k}v2", f"L{k}") for k in range(1, 5)]
        for fam, a_c, b_c in fams:
            rows_f = []
            for kind in ("LR", "GBDT"):
                for n in L.SIZES:
                    a = vec(llm, a_c, kind, n)
                    b = vec("" if b_c is None else llm, FLOOR[kind] if b_c is None else b_c, kind, n)
                    s = L.paired_summary(a, b)
                    if b_c is None:
                        boot = L.hierarchical_bootstrap(mat(llm, a_c, kind, n), b)
                    else:  # both LLM: crossed bootstrap of both sample sets
                        rng = np.random.default_rng(0)
                        ma, mb = mat(llm, a_c, kind, n), mat(llm, b_c, kind, n)
                        boot = []
                        for _ in range(2000):
                            si = rng.integers(0, 20, 20)
                            boot.append((ma[si][:, rng.integers(0, 5, 5)].mean(axis=1) - mb[si][:, rng.integers(0, 5, 5)].mean(axis=1)).mean())
                    rows_f.append({"family": fam, "llm_model": llm, "model": kind, "n": n, **s,
                                   "boot_lo": float(np.percentile(boot, 2.5)), "boot_hi": float(np.percentile(boot, 97.5)),
                                   "p_boot": L.bootstrap_p(boot)})
            for r, p, pb in zip(rows_f, L.holm([r["p_wilcoxon"] for r in rows_f]), L.holm([r["p_boot"] for r in rows_f])):
                r["p_holm"], r["p_boot_holm"] = p, pb
            pairs += rows_f
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(PAIRS, index=False)

    # variance shares at n = 512 (wording v1/v2 x 5 samples x 20 seeds)
    vrows = []
    for llm in L.LLM_MODELS:
        for k in range(1, 5):
            for kind in ("LR", "GBDT"):
                y = np.stack([mat(llm, c, kind, 512) for c in (f"L{k}", f"L{k}v2")])  # (2, 20, 5)
                y = np.transpose(y, (0, 2, 1))  # (wording, sample, seed)
                grand = y.mean()
                w_eff = y.mean(axis=(1, 2)) - grand
                g_eff = y.mean(axis=2) - y.mean(axis=(1, 2))[:, None]
                s_eff = y.mean(axis=(0, 1)) - grand
                resid = y - grand - w_eff[:, None, None] - g_eff[:, :, None] - s_eff[None, None, :]
                comp = {"wording": np.mean(w_eff ** 2), "sample (within wording)": np.mean(g_eff ** 2),
                        "training seed": np.mean(s_eff ** 2), "residual": np.mean(resid ** 2)}
                tot = sum(comp.values())
                vrows.append({"llm_model": llm, "condition": f"L{k}", "model": kind,
                              "v1 mean": y[0].mean(), "v2 mean": y[1].mean(),
                              **{f"share {c}": v / tot for c, v in comp.items()}})
    var = pd.DataFrame(vrows)
    var.to_csv(VAR, index=False)

    q = pd.read_csv(QUALITY)
    curve = allm[allm["llm_model"] != ""].groupby(["model", "llm_model", "condition", "n"])["pr_auc"].mean().unstack("n").reset_index()
    curve = curve[curve["condition"].isin(["L1", "L1v2", "L2", "L2v2", "L3", "L3v2", "L3b", "L4", "L4v2"])]
    mt = mech.groupby(["llm_model", "condition"])[[f"R_{g}" for g in Q]].mean().reset_index()
    summ = pairs.assign(sig=pairs["p_holm"] < 0.05).groupby(["family", "llm_model", "model"]).apply(
        lambda s: pd.Series({"diff n=64/128/256/512": " / ".join(f"{v:+.3f}" for v in s.sort_values("n")["mean"]),
                             "Holm-sig n (Wilcoxon)": ",".join(map(str, s[s["sig"]]["n"])) or "-",
                             "Holm-sig n (bootstrap)": ",".join(map(str, s[s["p_boot_holm"] < 0.05]["n"])) or "-"}),
        include_groups=False).reset_index()
    REPORT.write_text(f"""# Steps 3.3–3.4: Strong anonymization (L3b) and prompt sensitivity (v2)

Produced by `phase3_eval.py`. Design: `docs/phase3-design.md` (prereg A11). Generation: `llm_generate_phase3.py`.

## Parse quality (Step 1.7 parser, unchanged)

{md(q[['model', 'condition', 'formulas', 'valid', 'invalid_rate', 'samples_no_valid', 'fingerprint_formulas', 'with_comparison', 'reasons']])}

## Mean PR-AUC (20 seeds, 5 samples)

{md(curve)}

## Paired comparisons (Holm within each family of 8; bootstrap = crossed seeds × samples)

{md(summ)}

## Mechanism recovery (mean R over 5 samples)

{md(mt)}

## Variance shares of PR-AUC at n = 512 (two wordings × 5 samples × 20 seeds; descriptive ANOVA decomposition)

{md(var)}

Per row: `results/phase3_main.csv`, `results/phase3_pairs.csv`, `results/mechanism_phase3.csv`.
""", encoding="utf-8")
    print(REPORT.read_text("utf-8"))


if __name__ == "__main__":
    main()
