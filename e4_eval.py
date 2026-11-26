"""Phase 4 · E4: parse, evaluate and test the five OpenRouter models (prereg A13).

Run from ml-lab-009 after e4_generate.py:   python3 e4_eval.py

Same code paths as Phase 2–3, applied to the new samples:
  1. parse (Step 1.7 + A4)                     -> features/<slug>_<cond>_g<seed>.csv, features/parsed_e4.json
  2. main comparison (run_main.run_sample)       -> results/e4_main.csv
  3. mechanism R(g), fingerprint                 -> results/e4_mechanism.csv
  4. H1 families per model (stats_report.family) -> results/e4_pairs.csv
  5. dose-response on the twin, n = 512 (Step 3.2 thresholds); references and controls
     from results/dose.csv; confirmatory excess ratio drop vs CTRL-phys (A13)
                                                 -> results/e4_dose.csv, results/e4_dose_did.csv
  6. reports/e4.md, figures/fig6_models.png (all 8 models)
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import dose_response as dr
import e4_generate as e4g
import lab009 as L
import parse_features as pf
import run_main
import stats_report as sr
import twin

FORMULAS = L.ROOT / "features" / "formulas_e4.json"
PARSED = L.ROOT / "features" / "parsed_e4.json"
E4_MODELS = tuple(e4g.MODELS)
ALL_MODELS = tuple(L.LLM_MODELS) + E4_MODELS
FLOOR = {"LR": "B0", "GBDT": "B1"}
Q = ["P", "abs_log_P_P0", "S_norm", "dT"]
N_BOOT = 2000


def md(frame):
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}")) if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


def parse(table):
    samples = json.loads(FORMULAS.read_text("utf-8"))
    results = []
    for key in sorted(samples):
        res, frame = pf.process_sample(key, samples[key], table)
        frame.to_csv(L.ROOT / res["feature_file"], index=False, float_format="%.10g")
        results.append(res)
    PARSED.write_text(json.dumps(results, indent=1), encoding="utf-8")
    old = pf.MODELS
    pf.MODELS = E4_MODELS
    try:
        q = pf.summarize(results)
    finally:
        pf.MODELS = old
    q.to_csv(L.RESULTS_DIR / "e4_parse_quality.csv", index=False)
    return results, q


def dose(results):
    tw = pd.read_csv(twin.TWIN_PATH)
    table = tw[L.IDENTIFIERS].copy()
    twf, rnf = tw["TWF_draw"].to_numpy(bool), tw["RNF_draw"].to_numpy(bool)
    raw = table.to_numpy(float)
    splits = json.loads(twin.TWIN_SPLITS_PATH.read_text("utf-8"))
    test = np.asarray(splits["test_indices"])
    cells = [(512, int(k.split("|")[1]), np.asarray(v)) for k, v in splits["cells"].items() if k.startswith("512|")]
    feats = {}
    for smp in results:
        x, _, _ = L.compute_llm_features(smp, table)
        feats[(smp["model"], smp["condition"], smp["gen_seed"])] = x
    rows = []
    for s in dr.SHIFTS:
        y, _ = twin.label(table, twf, rnf, dr.dose_rules(s, table, twf, rnf))
        out = Parallel(n_jobs=-1)(delayed(dr.fit_set)(c, m, g, np.column_stack([raw, x]), y, test, cells, False)
                                  for (m, c, g), x in feats.items())
        rows += [{"shift": s, **r} for r_, _ in out for r in r_]
    new = pd.DataFrame(rows)
    new.to_csv(L.RESULTS_DIR / "e4_dose.csv", index=False)
    old = pd.read_csv(L.RESULTS_DIR / "dose.csv")
    old = old[old["n"] == 512]
    df = pd.concat([old, new], ignore_index=True)
    df["llm_model"] = df["llm_model"].fillna("")
    return df


def did(df) -> pd.DataFrame:
    """Excess ratio drop vs CTRL-phys (A12a / A13) and raw ratio drop, n = 512, crossed bootstrap."""
    rng = np.random.default_rng(1)

    def arr(s, cond, kind, llm=""):
        sub = df[(df["shift"] == s) & (df["condition"] == cond) & (df["model"] == kind) & (df["llm_model"] == llm)]
        return sub.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()

    rows = []
    for kind in ("LR", "GBDT"):
        ceil = {s: [arr(s, c, k)[:, 0] for c, k in (("oracle", "LR"), ("oracle", "GBDT"), ("CEIL", "GBDT"))] for s in (0.0, 0.4)}
        neg = {s: arr(s, "CTRL-phys", kind)[:, 0] for s in (0.0, 0.4)}
        groups = [("", "CTRL-thr")] + [(m, c) for m in ALL_MODELS for c in L.LLM_CONDITIONS]
        for llm, cond in groups:
            mats = {s: arr(s, cond, kind, llm) for s in (0.0, 0.4)}
            k, m = mats[0.0].shape

            def stat(si, ji):
                r = {}
                for s in (0.0, 0.4):
                    ce = max(c[si].mean() for c in ceil[s])
                    r[s] = (mats[s][si][:, ji].mean() / ce, neg[s][si].mean() / ce)
                raw_drop = r[0.0][0] - r[0.4][0]
                return raw_drop - (r[0.0][1] - r[0.4][1]), raw_drop

            ex, rawd = stat(np.arange(k), np.arange(m))
            draws = np.array([stat(rng.integers(0, k, k), rng.integers(0, m, m)) for _ in range(N_BOOT)])
            rows.append({"model": kind, "llm_model": llm, "condition": cond, "excess_drop": ex,
                         "lo": float(np.percentile(draws[:, 0], 2.5)), "hi": float(np.percentile(draws[:, 0], 97.5)),
                         "p_boot": L.bootstrap_p(draws[:, 0]), "raw_drop": rawd,
                         "raw_lo": float(np.percentile(draws[:, 1], 2.5)), "raw_hi": float(np.percentile(draws[:, 1], 97.5))})
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for llm in ALL_MODELS:
        idx = res[res["llm_model"] == llm].index
        res.loc[idx, "p_holm"] = L.holm(res.loc[idx, "p_boot"])
    res["status"] = np.where(res["llm_model"].isin(E4_MODELS), "confirmatory (A13)",
                             np.where(res["llm_model"] == "", "positive control", "exploratory (A12)"))
    return res


def figure(m, did_res):
    means = m.groupby(["llm_model", "condition", "model", "n"])["pr_auc"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(ALL_MODELS))
    w = 0.2
    ax = axes[0]
    for j, (cond, kind) in enumerate((("L1", "GBDT"), ("L2", "GBDT"), ("L1", "LR"), ("L2", "LR"))):
        vals = [means[(mm, cond, kind, 512)] - means[("", FLOOR[kind], kind, 512)] for mm in ALL_MODELS]
        ax.bar(x + (j - 1.5) * w, vals, w, label=f"{cond} {kind} − {FLOOR[kind]}")
    lt_gb = pd.read_csv(L.RESULTS_DIR / "lt.csv")
    ltf = lt_gb[(lt_gb["condition"] == "LTf") & (lt_gb["n"] == 512)].groupby("model")["pr_auc"].mean()
    ax.axhline(ltf["GBDT"] - means[("", "B1", "GBDT", 512)], color="#8c564b", ls="--", label="LTf GBDT − B1")
    ax.axhline(ltf["LR"] - means[("", "B0", "LR", 512)], color="#8c564b", ls=":", label="LTf LR − B0")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([mm.split("/")[-1] for mm in ALL_MODELS], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("PR-AUC gain over floor, n = 512")
    ax.set_title("(a) gain from LLM features (real AI4I)")
    ax.legend(fontsize=7)
    ax = axes[1]
    for j, kind in enumerate(("GBDT", "LR")):
        d = did_res[(did_res["model"] == kind) & (did_res["condition"] == "L2")].set_index("llm_model").loc[list(ALL_MODELS)]
        ax.errorbar(x + (j - 0.5) * 0.3, d["excess_drop"], yerr=[d["excess_drop"] - d["lo"], d["hi"] - d["excess_drop"]],
                    fmt="o", capsize=3, label=f"L2 {kind}")
        ctrl = did_res[(did_res["model"] == kind) & (did_res["condition"] == "CTRL-thr")]["excess_drop"].iloc[0]
        ax.axhline(ctrl, ls="--", color=f"C{j}", lw=1, label=f"CTRL-thr {kind} (memorized thresholds)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(len(L.LLM_MODELS) - 0.5, color="grey", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([mm.split("/")[-1] for mm in ALL_MODELS], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("excess ratio drop vs CTRL-phys (s = 0 → 0.40)")
    ax.set_title("(b) memorization test on the twin, n = 512 (left of line: exploratory; right: confirmatory)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(L.FIGURES_DIR / "fig6_models.png", dpi=150)
    plt.close(fig)


def main() -> None:
    data = L.load_real()
    results, quality = parse(data["table"])
    feats = {}
    for r in results:
        fr = pd.read_csv(L.ROOT / r["feature_file"])
        feats[L.sample_key(r["model"], r["condition"], r["gen_seed"])] = fr.to_numpy(float).reshape(len(fr), fr.shape[1])
    out = Parallel(n_jobs=-1)(delayed(run_main.run_sample)(k, v, data) for k, v in sorted(feats.items()))
    new = pd.DataFrame([r for rows, _ in out for r in rows])
    new.to_csv(L.RESULTS_DIR / "e4_main.csv", index=False)

    # mechanism + fingerprint
    lat = L.latent(data["table"])
    mech_old = pd.read_csv(L.RESULTS_DIR / "mechanism.csv")
    p95 = {g: float(mech_old[f"p95_B3_{g}"].iloc[0]) for g in Q}
    mrows = []
    for r in results:
        x = feats[L.sample_key(r["model"], r["condition"], r["gen_seed"])]
        sc = L.mechanism_score(x, lat)
        valid = [f for f in r["formulas"] if f["valid"]]
        mrows.append({"llm_model": r["model"], "condition": r["condition"], "gen_seed": r["gen_seed"],
                      "n_features": x.shape[1], **{f"R_{g}": sc[g][0] for g in Q},
                      **{f"found_{g}": bool(sc[g][0] >= 0.95 and sc[g][0] > p95[g]) for g in Q},
                      "fp_valid": sum(f["fingerprint"] for f in valid), "fp_all": sum(f["fingerprint"] for f in r["formulas"]),
                      "fp_formulas": " | ".join(f["raw"] for f in r["formulas"] if f["fingerprint"])})
    mech = pd.DataFrame(mrows)
    mech.to_csv(L.RESULTS_DIR / "e4_mechanism.csv", index=False)

    # H1 families
    m = pd.concat([pd.read_csv(L.RESULTS_DIR / "main.csv"), new], ignore_index=True)
    m["llm_model"] = m["llm_model"].fillna("")
    sl = sr.seed_level(m)
    pairs = []
    for llm in E4_MODELS:
        pairs += sr.family(m, sl, llm, "L2", "floor", "H1")
        for c in ("L1", "L3", "L4"):
            pairs += sr.family(m, sl, llm, c, "floor", f"{c} vs floor")
        pairs += sr.family(m, sl, llm, "L2", "B3", "L2 vs B3")
        pairs += sr.family(m, sl, llm, "L1", "L3", "L1 vs L3")
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(L.RESULTS_DIR / "e4_pairs.csv", index=False)
    h1 = []
    for llm in E4_MODELS:
        row = {"llm_model": llm}
        for kind in ("LR", "GBDT"):
            p = pairs[(pairs["family"] == "H1") & (pairs["llm_model"] == llm) & (pairs["model"] == kind)]
            ok = p[(p["mean"] >= sr.H1_MIN[kind]) & (p["p_holm"] < 0.05)]
            okb = p[(p["mean"] >= sr.H1_MIN[kind]) & (p["p_boot_holm"] < 0.05)]
            row[f"{kind} n passing (Wilcoxon / boot)"] = f"{len(ok)}/4 / {len(okb)}/4"
            row[f"{kind} holds"] = len(ok) >= 2
            full = m[(m["n"] == L.N_FULL) & (m["model"] == kind)]
            row[f"{kind} full diff"] = (full[(full["llm_model"] == llm) & (full["condition"] == "L2")]["pr_auc"].mean()
                                        - full[(full["llm_model"] == "") & (full["condition"] == FLOOR[kind])]["pr_auc"].mean())
        row["H1 holds"] = row["LR holds"] and row["GBDT holds"]
        h1.append(row)
    h1 = pd.DataFrame(h1)

    # dose-response
    ddf = dose(results)
    did_res = did(ddf)
    did_res.to_csv(L.RESULTS_DIR / "e4_dose_did.csv", index=False)
    figure(m, did_res)

    # report
    probe = pd.read_csv(L.RESULTS_DIR / "e4_probe_samples.csv")
    pt = probe.groupby(["model", "question"]).agg(score=("score", "mean"), score_sd=("score", "std"),
                                                  unit_matched=("unit_matched", "mean"),
                                                  names_dataset=("names_dataset", "mean"),
                                                  constants=("constants", lambda s: ";".join(sorted({c for v in s.dropna() for c in str(v).split(";") if c}))),
                                                  provider=("provider", lambda s: ";".join(sorted(set(map(str, s)))))).reset_index()
    gen = pd.read_csv(L.RESULTS_DIR / "e4_generation.csv")
    gt = gen.groupby(["model", "condition"]).agg(json_ok=("status", lambda s: int((s == "ok").sum())),
                                                 extra_text=("status", lambda s: int((s == "extra_text").sum())),
                                                 formulas=("n_formulas", "sum"),
                                                 provider=("provider", lambda s: ";".join(sorted(set(map(str, s)))))).reset_index()
    curve = m[m["llm_model"].isin(E4_MODELS) | (m["llm_model"] == "")].groupby(
        ["model", "llm_model", "condition", "n"])["pr_auc"].mean().unstack("n").reset_index()
    curve = curve[(curve["llm_model"] != "") | curve["condition"].isin(["B0", "B1", "B2", "B3", "oracle"])]
    sec = pairs.assign(sig=pairs["p_holm"] < 0.05, sigb=pairs["p_boot_holm"] < 0.05).groupby(["family", "llm_model", "model"]).apply(
        lambda s: pd.Series({"diff n=64/128/256/512": " / ".join(f"{v:+.3f}" for v in s.sort_values("n")["mean"]),
                             "Holm-sig n (Wilcoxon)": ",".join(map(str, s[s["sig"]]["n"])) or "-",
                             "Holm-sig n (crossed boot)": ",".join(map(str, s[s["sigb"]]["n"])) or "-"}),
        include_groups=False).reset_index()
    mt = mech.groupby(["llm_model", "condition"]).agg(
        **{f"R_{g}": (f"R_{g}", "mean") for g in Q}, **{f"found_{g}": (f"found_{g}", "sum") for g in Q},
        fp_valid=("fp_valid", "sum"), fp_all=("fp_all", "sum")).reset_index()
    fp_list = [f for s in mech["fp_formulas"] if isinstance(s, str) and s for f in s.split(" | ")]
    (L.REPORTS_DIR / "e4.md").write_text(f"""# Phase 4 · E4: five more LLMs (OpenRouter)

Produced by `e4_eval.py` (generation: `e4_generate.py`). Design: `docs/phase4-e4-design.md` (prereg A13).

## Table 1 · Contamination probe (5 answers per question; score = generator constants named, 0–7)

{md(pt)}

## Generation and parse quality

{md(gt)}

{md(quality[['model', 'condition', 'formulas', 'valid', 'invalid_rate', 'samples_no_valid', 'fingerprint_formulas', 'with_comparison', 'reasons']])}

## Learning curves (mean PR-AUC)

{md(curve)}

## H1 (rules of prereg §6; crossed bootstrap A10 next to Wilcoxon)

{md(h1)}

{md(sec)}

## H2 · Mechanism and fingerprint

{md(mt)}

Formulas with a generator constant: {len(fp_list)}{(': ' + '; '.join(f'`{f}`' for f in fp_list[:30])) if fp_list else ''}.

## H3d · Memorization test on the twin (n = 512)

Excess drop = [ratio(0) − ratio(0.40)]_condition − [same]_CTRL-phys; positive = loses more than threshold-free physics.
Confirmatory for the five E4 models (A13), exploratory for the first three (A12). Holm over L1–L4 × 2 learners per model.

![models](../figures/fig6_models.png)

{md(did_res)}
""", encoding="utf-8")
    print((L.REPORTS_DIR / "e4.md").read_text("utf-8")[:12000])


if __name__ == "__main__":
    main()
