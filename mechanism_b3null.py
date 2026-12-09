"""Sensitivity analysis (prereg A7): B3 null of mechanism recovery with 1,000 random recipes instead of 20.

Recipes are exactly those of baselines.random_recipe(seed) for seeds 0-999; seeds 0-19 must reproduce the
B3 rows of results/mechanism.csv. LLM recovery scores are taken unchanged from results/mechanism.csv
(local models) and results/e4_mechanism.csv (API models), confirmatory prompts L1-L4.
Outputs: results/mechanism_b3null1000.csv, results/mechanism_b3null1000_found.csv, reports/mechanism_b3null1000.md
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
import baselines as bl
import lab009 as L

Q = ["P", "abs_log_P_P0", "S_norm", "dT"]
LABEL = {"P": "P", "abs_log_P_P0": "|log(P/P0)|", "S_norm": "S_norm", "dT": "ΔT"}
N_REC, FOUND_R = 1000, 0.95


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    data = L.load_real(); lat = L.latent(data["table"])
    rows = []
    for seed in range(N_REC):
        x, names = bl.random_features(data["raw"], bl.random_recipe(seed))
        keep = [j for j in range(x.shape[1]) if np.std(x[:, j]) > 0]
        r = L.mechanism_score(x[:, keep], lat)
        rows.append({"seed": seed, **{f"R_{g}": r[g][0] for g in Q},
                     "has_dT": any(n in ("process_k-air_k", "air_k-process_k") for n in names)})
    b3 = pd.DataFrame(rows)
    b3.to_csv(L.RESULTS_DIR / "mechanism_b3null1000.csv", index=False)

    old = pd.read_csv(L.RESULTS_DIR / "mechanism.csv")
    old_b3 = old[old.source == "B3"].sort_values("gen_seed")
    dev = max(float(np.max(np.abs(old_b3[f"R_{g}"].to_numpy() - b3[f"R_{g}"].iloc[:20].to_numpy()))) for g in Q)
    assert dev < 1e-12, f"seeds 0-19 do not reproduce mechanism.csv (max diff {dev})"

    p20 = {g: float(np.percentile(b3[f"R_{g}"].iloc[:20], 95)) for g in Q}
    p1k = {g: float(np.percentile(b3[f"R_{g}"], 95)) for g in Q}
    exact_share = {g: float((b3[f"R_{g}"] >= 1 - 1e-9).mean()) for g in Q}

    loc = old[(old.source == "LLM") & old.condition.isin(["L1", "L2", "L3", "L4"])][["llm_model", "condition", "gen_seed"] + [f"R_{g}" for g in Q]]
    api = pd.read_csv(L.RESULTS_DIR / "e4_mechanism.csv")
    api = api[api.condition.isin(["L1", "L2", "L3", "L4"])][["llm_model", "condition", "gen_seed"] + [f"R_{g}" for g in Q]]
    llm = pd.concat([loc, api], ignore_index=True)
    assert len(llm) == 160, len(llm)

    found = []
    for (m, c), sub in llm.groupby(["llm_model", "condition"], sort=False):
        row = {"llm_model": m, "condition": c, "n": len(sub)}
        for g in Q:
            R = sub[f"R_{g}"]
            row[f"{g}_strict20"] = int(((R >= FOUND_R) & (R > p20[g])).sum())
            row[f"{g}_strict1000"] = int(((R >= FOUND_R) & (R > p1k[g])).sum())
            row[f"{g}_ge1000"] = int(((R >= FOUND_R) & (R >= p1k[g] - 1e-9)).sum())
            row[f"{g}_margin1000"] = float((R - p1k[g]).mean())
        found.append(row)
    found = pd.DataFrame(found)

    h2 = []
    for m, sub in llm[llm.condition == "L1"].groupby("llm_model", sort=False):
        ps = [stats.mannwhitneyu(sub[f"R_{g}"], b3[f"R_{g}"], alternative="greater").pvalue for g in Q]
        ps20 = [stats.mannwhitneyu(sub[f"R_{g}"], b3[f"R_{g}"].iloc[:20], alternative="greater").pvalue for g in Q]
        for g, p, ph, p_20, ph20 in zip(Q, ps, holm(ps), ps20, holm(ps20)):
            h2.append({"llm_model": m, "quantity": g, "L1_mean_R": sub[f"R_{g}"].mean(),
                       "B3_1000_mean_R": b3[f"R_{g}"].mean(), "p_holm_null20": ph20, "p_holm_null1000": ph})
    h2 = pd.DataFrame(h2)
    ref = pd.read_csv(L.RESULTS_DIR / "mechanism_h2.csv")
    chk = h2.merge(ref[["llm_model", "quantity", "p_holm"]], on=["llm_model", "quantity"])
    assert len(chk) == 12 and np.allclose(chk.p_holm_null20, chk.p_holm), "20-recipe H2 p-values differ from mechanism_h2.csv"
    found.to_csv(L.RESULTS_DIR / "mechanism_b3null1000_found.csv", index=False)
    h2.to_csv(L.RESULTS_DIR / "mechanism_b3null1000_h2.csv", index=False)

    tot = {g: (int(found[f"{g}_strict20"].sum()), int(found[f"{g}_strict1000"].sum()), int(found[f"{g}_ge1000"].sum())) for g in Q}
    lines = ["# Mechanism recovery: B3 null with 1,000 recipes (prereg A7 sensitivity)", "",
             "Produced by `mechanism_b3null.py`. Sensitivity analysis; the 20-recipe rule stays confirmatory.",
             f"Seeds 0–19 reproduce the B3 rows of `results/mechanism.csv` (max |ΔR| = {dev:.1e}); the 20-recipe H2 p-values reproduce `results/mechanism_h2.csv` for the three local models.",
             "Run with numpy 2.4.4, pandas 3.0.2, scipy 1.16.1, scikit-learn 1.9.0 (the pinned versions of requirements.txt).", "",
             "| quantity | p95, 20 recipes | p95, 1,000 recipes | recipes with R = 1 (1,000) | mean R of B3 (1,000) |",
             "|---|---|---|---|---|"]
    for g in Q:
        lines.append(f"| {LABEL[g]} | {p20[g]:.3f} | {p1k[g]:.3f} | {exact_share[g]:.1%} | {b3[f'R_{g}'].mean():.3f} |")
    lines += ["", f"Recipes containing `process − air` or `air − process`: {int(b3.has_dT.sum())} of 1,000.", "",
              "## Samples marked found (160 answers: 8 LLMs × L1–L4 × 5)", "",
              "| quantity | strict, 20-recipe null | strict, 1,000-recipe null | tie-inclusive, 1,000-recipe null |",
              "|---|---|---|---|"]
    for g in Q:
        lines.append(f"| {LABEL[g]} | {tot[g][0]} | {tot[g][1]} | {tot[g][2]} |")
    lines += ["", "## Per model and condition (found counts out of 5: strict 20 / strict 1,000 / ≥ 1,000; mean margin R − p95₁₀₀₀)", "",
              "| model | cond | " + " | ".join(LABEL[g] for g in Q) + " |", "|---|---|" + "---|" * len(Q)]
    for _, r in found.iterrows():
        lines.append(f"| {r.llm_model} | {r.condition} | " + " | ".join(
            f"{r[f'{g}_strict20']}/{r[f'{g}_strict1000']}/{r[f'{g}_ge1000']} ({r[f'{g}_margin1000']:+.3f})" for g in Q) + " |")
    lines += ["", "## H2 test, L1 vs B3 (one-sided Mann–Whitney, Holm over 4 quantities)", "",
              "| model | quantity | L1 mean R | Holm p, 20-recipe null | Holm p, 1,000-recipe null |", "|---|---|---|---|---|"]
    for _, r in h2.iterrows():
        lines.append(f"| {r.llm_model} | {LABEL[r.quantity]} | {r.L1_mean_R:.3f} | {r.p_holm_null20:.3g} | {r.p_holm_null1000:.3g} |")
    (L.REPORTS_DIR / "mechanism_b3null1000.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
