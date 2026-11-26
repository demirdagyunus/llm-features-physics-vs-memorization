"""Step 2.2: mechanism recovery R(g) and threshold fingerprint rate (prereg §5, §6 H2; guide §6.7, §12).

Run from ml-lab-009 after parse_features.py:

    python3 mechanism.py

R(g) = max over a sample's valid features of |Spearman(f, g)|, for
g in {P, |log(P/P0)|, S_norm, dT}, on all 10,000 rows (no labels are used).
The same score is computed for the 20 B3 random-arithmetic recipes (seeds 0-19)
and for the oracle quantities themselves (R must be 1).

A quantity is "found" by a sample if R >= 0.95 AND R is above the 95th
percentile of R over the 20 B3 recipes (prereg §6 H2, deviation 9).
"Close proxy": 0.80 <= R < 0.95 (guide §6.7).

H2 test (implementation choice, docs/step-2.2-mechanism-decisions.md): per
LLM model and quantity, one-sided Mann-Whitney U of the 5 L1 samples against the
20 B3 recipes, Holm over the 4 quantities.

Fingerprint rate: share of a sample's formulas that contain one of
3500, 9000, 11000, 12000, 13000, 8.6, 1380, 3.5, 9.0 (prereg §5). Reported for
valid formulas (prereg) and for all formulas (including invalid ones).

Outputs: results/mechanism.csv, results/fingerprint.csv, reports/mechanism.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import baselines as bl
import lab009 as L

MECH_PATH = L.RESULTS_DIR / "mechanism.csv"
FP_PATH = L.RESULTS_DIR / "fingerprint.csv"
REPORT_PATH = L.REPORTS_DIR / "mechanism.md"
FOUND_R = 0.95
PROXY_R = 0.80
QUANTITIES = ["P", "abs_log_P_P0", "S_norm", "dT"]
LABEL = {"P": "P", "abs_log_P_P0": "|log(P/P0)|", "S_norm": "S_norm", "dT": "ΔT"}


def compute() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = L.load_real()
    lat = L.latent(data["table"])
    rows = []
    # oracle check
    r = L.mechanism_score(lat.to_numpy(), lat)
    rows.append({"source": "oracle", "llm_model": "", "condition": "oracle", "gen_seed": np.nan,
                 "n_features": 4, **{f"R_{g}": r[g][0] for g in QUANTITIES}})
    # B3 recipes
    for seed in range(20):
        recipe = bl.random_recipe(seed)
        x, names = bl.random_features(data["raw"], recipe)
        keep = [j for j in range(x.shape[1]) if np.std(x[:, j]) > 0]
        r = L.mechanism_score(x[:, keep], lat)
        rows.append({"source": "B3", "llm_model": "", "condition": "B3", "gen_seed": seed,
                     "n_features": len(keep),
                     **{f"R_{g}": r[g][0] for g in QUANTITIES},
                     **{f"best_{g}": names[keep[r[g][1]]] for g in QUANTITIES}})
    # LLM samples
    feats = L.load_llm_features()
    fp_rows = []
    for s in L.parsed_samples():
        key = L.sample_key(s["model"], s["condition"], s["gen_seed"])
        x, formulas = feats[key]
        r = L.mechanism_score(x, lat)
        n_ind = sum(any(op in f for op in ("<", ">")) for f in formulas)
        rows.append({"source": "LLM", "llm_model": s["model"], "condition": s["condition"],
                     "gen_seed": s["gen_seed"], "n_features": x.shape[1], "n_indicator": n_ind,
                     **{f"R_{g}": r[g][0] for g in QUANTITIES},
                     **{f"best_{g}": formulas[r[g][1]] if r[g][1] >= 0 else "" for g in QUANTITIES}})
        allf = s["formulas"]
        valid = [f for f in allf if f["valid"]]
        fp_rows.append({
            "llm_model": s["model"], "condition": s["condition"], "gen_seed": s["gen_seed"],
            "formulas": len(allf), "valid": len(valid),
            "fp_valid": sum(f["fingerprint"] for f in valid),
            "fp_all": sum(f["fingerprint"] for f in allf),
            "with_constant_valid": sum(bool(f["constants"]) for f in valid),
            "constants_valid": ";".join(f"{c:g}" for f in valid for c in f["constants"]),
            "fp_formulas": " | ".join(f["raw"] for f in allf if f["fingerprint"]),
        })
    mech = pd.DataFrame(rows)
    fp = pd.DataFrame(fp_rows)
    fp["fp_rate_valid"] = fp["fp_valid"] / fp["valid"].where(fp["valid"] > 0)
    fp["fp_rate_all"] = fp["fp_all"] / fp["formulas"].where(fp["formulas"] > 0)
    # found / proxy flags
    b3 = mech[mech["source"] == "B3"]
    p95 = {g: float(np.percentile(b3[f"R_{g}"], 95)) for g in QUANTITIES}
    for g in QUANTITIES:
        mech[f"p95_B3_{g}"] = p95[g]
        mech[f"found_{g}"] = (mech[f"R_{g}"] >= FOUND_R) & (mech[f"R_{g}"] > p95[g])
        mech[f"proxy_{g}"] = (mech[f"R_{g}"] >= PROXY_R) & (mech[f"R_{g}"] < FOUND_R)
        # Sensitivity (not preregistered): ties with the B3 percentile count as found.
        # Needed because a B3 recipe can contain the exact quantity (e.g. process - air),
        # which puts the percentile at 1.0 and makes the strict rule unreachable.
        mech[f"found_ge_{g}"] = (mech[f"R_{g}"] >= FOUND_R) & (mech[f"R_{g}"] >= p95[g] - 1e-9)
    if not np.allclose(mech.loc[mech["source"] == "oracle", [f"R_{g}" for g in QUANTITIES]], 1.0):
        raise AssertionError("oracle R is not 1")
    return mech, fp


def h2_tests(mech: pd.DataFrame) -> pd.DataFrame:
    b3 = mech[mech["source"] == "B3"]
    rows = []
    for model in L.LLM_MODELS:
        sub = mech[(mech["llm_model"] == model) & (mech["condition"] == "L1")]
        ps = []
        for g in QUANTITIES:
            p = stats.mannwhitneyu(sub[f"R_{g}"], b3[f"R_{g}"], alternative="greater").pvalue
            ps.append(p)
            rows.append({"llm_model": model, "quantity": g, "L1_mean_R": sub[f"R_{g}"].mean(),
                         "B3_mean_R": b3[f"R_{g}"].mean(), "L1_found": int(sub[f"found_{g}"].sum()),
                         "L1_found_ge": int(sub[f"found_ge_{g}"].sum()),
                         "p_mwu": p})
        for row, adj in zip(rows[-4:], L.holm(ps)):
            row["p_holm"] = adj
    out = pd.DataFrame(rows)
    # prereg prediction: P and dT found in >= 3 of 5 L1 samples; S_norm and |log| found less often than P
    pred = []
    for model in L.LLM_MODELS:
        t = out[out["llm_model"] == model].set_index("quantity")["L1_found"]
        pred.append({"llm_model": model, "P_found>=3": t["P"] >= 3, "dT_found>=3": t["dT"] >= 3,
                     "S_norm<P": t["S_norm"] < t["P"], "abslog<P": t["abs_log_P_P0"] < t["P"]})
    return out, pd.DataFrame(pred)


def md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_report(mech: pd.DataFrame, fp: pd.DataFrame, h2: pd.DataFrame, pred: pd.DataFrame) -> None:
    llm = mech[mech["source"] == "LLM"]
    cells = []
    for (model, cond), g in llm.groupby(["llm_model", "condition"], sort=False):
        row = {"model": model, "cond": cond}
        for q in QUANTITIES:
            row[LABEL[q]] = (f"{g[f'R_{q}'].mean():.2f} ± {g[f'R_{q}'].std(ddof=1):.2f} "
                             f"({int(g[f'found_{q}'].sum())}/5; ≥: {int(g[f'found_ge_{q}'].sum())}/5)")
        cells.append(row)
    b3 = mech[mech["source"] == "B3"]
    row = {"model": "B3 (20 recipes)", "cond": "-"}
    for q in QUANTITIES:
        row[LABEL[q]] = f"{b3[f'R_{q}'].mean():.2f} ± {b3[f'R_{q}'].std(ddof=1):.2f} ({int((b3[f'R_{q}'] >= FOUND_R).sum())}/20 ≥ 0.95)"
    cells.append(row)
    p95 = ", ".join(f"{LABEL[q]} {mech[f'p95_B3_{q}'].iloc[0]:.3f}" for q in QUANTITIES)
    fpc = fp.groupby(["llm_model", "condition"], sort=False)[["formulas", "valid", "fp_valid", "fp_all", "with_constant_valid"]].sum().reset_index()
    fpc["fp_rate_valid"] = fpc["fp_valid"] / fpc["valid"]
    consts = pd.Series([c for s in fp["constants_valid"] if s for c in s.split(";")]).value_counts().head(15)
    text = f"""# Step 2.2: Mechanism recovery and threshold fingerprint

Produced by `mechanism.py`. Rules: prereg §5, §6 (H2) and deviation 9; guide §6.7, §12.

R(g) = max over a sample's valid features of |Spearman(f, g)| on all 10,000 rows (no labels).
Oracle check: R = 1 for all four quantities (passed).

B3 95th percentiles (20 recipes): {p95}.
A quantity is **found** if R ≥ 0.95 and R > the B3 95th percentile (prereg rule, strict).

**Property of the rule:** {int((b3['R_dT'] >= 1 - 1e-9).sum())} of the 20 B3 recipes contain `process - air` itself, so the B3 95th percentile for ΔT is 1.000 and the strict rule can never mark ΔT as found, even for a sample with R = 1. The column "≥" is a sensitivity count (not preregistered) in which a tie with the percentile counts as found.

## R by model and condition (mean ± sd over 5 samples; found count, strict rule; found count with ≥)

{md(pd.DataFrame(cells))}

## H2 test: L1 vs B3 (one-sided Mann-Whitney, Holm over 4 quantities per model)

{md(h2)}

## Prereg prediction (H2)

P and ΔT found in ≥ 3 of 5 L1 samples; S_norm and |log(P/P0)| found less often than P.

{md(pred)}

## Threshold fingerprint (prereg §5)

{md(fpc)}

Overall: {int(fp['fp_valid'].sum())} of {int(fp['valid'].sum())} valid formulas and {int(fp['fp_all'].sum())} of {int(fp['formulas'].sum())} formulas (valid or not) contain a generator constant.

Most frequent constants in valid formulas: {", ".join(f"{k} ({v})" for k, v in consts.items())}.

## How to read

- Low R together with a high fingerprint rate would mean "physics found, but turned into a threshold" (guide §6.7 blind spot).
- Low R with a fingerprint rate near zero means the quantity was not proposed.

Per sample: `results/mechanism.csv` (best feature per quantity), `results/fingerprint.csv`.
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    mech, fp = compute()
    h2, pred = h2_tests(mech)
    mech.to_csv(MECH_PATH, index=False)
    fp.to_csv(FP_PATH, index=False)
    h2.to_csv(L.RESULTS_DIR / "mechanism_h2.csv", index=False)
    write_report(mech, fp, h2, pred)
    print(REPORT_PATH.read_text("utf-8"))


if __name__ == "__main__":
    main()
