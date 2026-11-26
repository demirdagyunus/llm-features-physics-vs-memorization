"""Step 2.3: counterfactual test with shifted thresholds (guide §9 Day 2 step 3, §13 finding 3; prereg §5, §6 H3d).

Run from ml-lab-009 after twin.py and run_main.py:

    python3 counterfactual.py

The same rows are labelled twice: with the published thresholds ("original")
and with shifted thresholds ("shifted"), keeping the failure rate at the
original rate +- 0.3 points (prereg §6). Features that carry physical form keep
their value relative to the oracle of the same labelling; features that embed the
published thresholds lose it.

Shift of size s (fixed in docs/step-2.3-counterfactual-decisions.md before any
counterfactual result was seen): the power band and the three OSF limits are
multiplied by (1 + s); both HDF thresholds (dT and rpm) are multiplied by
(1 + t), where t is chosen on a grid so that the failure rate matches the
original labelling. Step 2.3 uses s = 0.10; Phase 3 (Step 3.2) reuses
`shifted_rules` for s in {0.05, 0.10, 0.20, 0.40}.

Worlds:
    twin          calibrated synthetic twin, seed 0 (prereg H3d, main result)
    real_relabel  real AI4I rows; TWF/RNF taken from the real mode columns and
                  PWF/OSF/HDF recomputed with each threshold set (sensitivity,
                  not preregistered)

Evaluated: B0 (LR), B1 (GBDT), B2 (LR, GBDT), oracle of the same labelling (LR,
GBDT), and the 60 LLM samples (LR, GBDT), on n = 512 x 20 seeds and on the full
training pool. LLM formulas are recomputed on the twin rows with the Step 1.7
parser; formulas that become constant are dropped and counted.

Measures (prereg §5):
    G = (PR_cond - PR_floor) / (PR_ceiling - PR_floor), floor B0 (LR) / B1 (GBDT),
        ceiling = the better of the two oracle learners at that n and labelling
    M = (G_original - G_shifted) / G_original
    ratio to oracle = PR_cond / PR_ceiling (guide Fig. 13)
CIs: two-level bootstrap, 2,000 draws (n = 512: seeds and LLM samples, crossed, prereg
amendment A10; full data: LLM samples and test rows).

Outputs: results/counterfactual.csv, results/counterfactual_summary.csv,
results/counterfactual_rules.json, reports/counterfactual.md
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import baselines as bl
import lab009 as L
import twin

OUT_PATH = L.RESULTS_DIR / "counterfactual.csv"
SUMMARY_PATH = L.RESULTS_DIR / "counterfactual_summary.csv"
RULES_PATH = L.RESULTS_DIR / "counterfactual_rules.json"
REPORT_PATH = L.REPORTS_DIR / "counterfactual.md"

SHIFT = 0.10
RATE_TOL = 0.003
T_GRID = np.round(np.linspace(-0.5, 0.5, 2001), 6)
N_BOOT = 2000
N_EVAL = 512


# ------------------------------------------------------------------ rules


def scaled_rules(s: float, t: float) -> dict:
    o = L.ORIGINAL_RULES
    return {"p_lo_w": o["p_lo_w"] * (1 + s), "p_hi_w": o["p_hi_w"] * (1 + s),
            "osf": tuple(v * (1 + s) for v in o["osf"]),
            "dt_k": o["dt_k"] * (1 + t), "rpm": o["rpm"] * (1 + t)}


def failure_rate(table, twf, rnf, rules) -> float:
    flags = L.rule_modes(table, rules)
    return float((twf | rnf | flags["PWF"] | flags["OSF"] | flags["HDF"]).mean())


def shifted_rules(s: float, table, twf, rnf) -> tuple[dict, float, float]:
    """Rules of shift size s with the HDF balance t that restores the original rate."""
    target = failure_rate(table, twf, rnf, L.ORIGINAL_RULES)
    rates = np.array([failure_rate(table, twf, rnf, scaled_rules(s, t)) for t in T_GRID])
    gap = np.abs(rates - target)
    best = np.flatnonzero(gap == gap.min())
    t = float(T_GRID[best[np.argmin(np.abs(T_GRID[best]))]])
    rules = scaled_rules(s, t)
    rate = failure_rate(table, twf, rnf, rules)
    if abs(rate - target) > RATE_TOL:
        raise AssertionError(f"s={s}: best rate {rate:.4f} vs original {target:.4f}")
    return rules, t, rate


# ------------------------------------------------------------------ worlds


def load_worlds() -> dict:
    worlds = {}
    tw = pd.read_csv(twin.TWIN_PATH)
    table = tw[L.IDENTIFIERS].copy()
    splits = json.loads(twin.TWIN_SPLITS_PATH.read_text("utf-8"))
    worlds["twin"] = {
        "table": table, "twf": tw["TWF_draw"].to_numpy(bool), "rnf": tw["RNF_draw"].to_numpy(bool),
        "train_idx": np.asarray(splits["train_indices"]), "test_idx": np.asarray(splits["test_indices"]),
        "cells": {int(k.split("|")[1]): np.asarray(v) for k, v in splits["cells"].items()
                  if int(k.split("|")[0]) == N_EVAL},
    }
    real = L.load_real()
    worlds["real_relabel"] = {
        "table": real["table"], "twf": real["modes"][:, 0] == 1, "rnf": real["modes"][:, 4] == 1,
        "train_idx": real["train_idx"], "test_idx": real["test_idx"],
        "cells": {s: idx for (n, s), idx in real["cells"].items() if n == N_EVAL},
    }
    return worlds


def labels_for(world: dict, rules: dict) -> tuple[np.ndarray, np.ndarray]:
    return twin.label(world["table"], world["twf"], world["rnf"], rules)


# ------------------------------------------------------------------ fitting


def cell_list(world):
    out = [(N_EVAL, s, idx) for s, idx in sorted(world["cells"].items())]
    out.append((L.N_FULL, 0, world["train_idx"]))
    return out


def eval_matrix(x_all, y, world, info) -> tuple[list[dict], dict]:
    rows, preds = [], {}
    test = world["test_idx"]
    for n, seed, tr in cell_list(world):
        for kind in ("LR", "GBDT"):
            r, p = L.fit_score(kind, seed, x_all[tr], y[tr], x_all[test], y[test])
            rows.append({**info, "model": kind, "n": n, "seed": seed, **r})
            if n == L.N_FULL:
                preds[(info["condition"], info["llm_model"], info["gen_seed"], kind)] = p
    return rows, preds


def run_refs(world, y, rules, info):
    import warnings
    warnings.filterwarnings("ignore")
    raw = world["table"][L.IDENTIFIERS].to_numpy(float)
    cand, _ = bl.pairwise_candidates(raw)
    ox = L.oracle_excess(world["table"], rules)
    rows, preds = [], {}
    test = world["test_idx"]
    for n, seed, tr in cell_list(world):
        sel = bl.select_by_mutual_information(cand[tr], y[tr], seed)
        b2 = np.column_stack([raw, cand[:, sel]])
        for cond, x, kind in (("B0", raw, "LR"), ("B1", raw, "GBDT"), ("B2", b2, "LR"), ("B2", b2, "GBDT"),
                              ("oracle", ox, "LR"), ("oracle", ox, "GBDT")):
            r, p = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
            rows.append({**info, "condition": cond, "llm_model": "", "gen_seed": -1, "model": kind,
                         "n": n, "seed": seed, **r})
            if n == L.N_FULL:
                preds[(cond, "", -1, kind)] = p
    return rows, preds


def run_sample(world, y, feats, info):
    import warnings
    warnings.filterwarnings("ignore")
    raw = world["table"][L.IDENTIFIERS].to_numpy(float)
    return eval_matrix(np.column_stack([raw, feats]), y, world, info)


# ------------------------------------------------------------- bootstrap


def ap_groups(score: np.ndarray):
    """Pre-sorting for weighted AP with sklearn's tie handling (one step per distinct score)."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    group = np.r_[0, np.cumsum(s[1:] != s[:-1])]
    return order, group


def weighted_ap(order, group, y, w) -> float:
    yo, wo = y[order], w[order]
    tp = np.bincount(group, weights=wo * yo)
    fp = np.bincount(group, weights=wo * (1 - yo))
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    total = ctp[-1]
    prec = np.divide(ctp, ctp + cfp, out=np.zeros_like(ctp), where=(ctp + cfp) > 0)
    return float(np.sum(tp * prec) / total) if total > 0 else np.nan


def g_value(cond, floor, ceil):
    return (cond - floor) / (ceil - floor)


def summarize(df: pd.DataFrame, preds: dict, y_by: dict, world_name: str) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    d = df[df["world"] == world_name]
    floors = {"LR": "B0", "GBDT": "B1"}
    for kind in ("LR", "GBDT"):
        for llm in L.LLM_MODELS:
            for cond in list(L.LLM_CONDITIONS) + ["B2"]:
                # ---- n = 512: hierarchical bootstrap over seeds, then samples
                res = {}
                for lab in ("original", "shifted"):
                    e = d[(d["labelling"] == lab) & (d["n"] == N_EVAL)]
                    fl = e[(e["condition"] == floors[kind]) & (e["model"] == kind)].sort_values("seed")["pr_auc"].to_numpy()
                    ce = np.maximum(
                        e[(e["condition"] == "oracle") & (e["model"] == "LR")].sort_values("seed")["pr_auc"].to_numpy().mean(),
                        e[(e["condition"] == "oracle") & (e["model"] == "GBDT")].sort_values("seed")["pr_auc"].to_numpy().mean())
                    ce_lr = e[(e["condition"] == "oracle") & (e["model"] == "LR")].sort_values("seed")["pr_auc"].to_numpy()
                    ce_gb = e[(e["condition"] == "oracle") & (e["model"] == "GBDT")].sort_values("seed")["pr_auc"].to_numpy()
                    if cond == "B2":
                        mat = e[(e["condition"] == "B2") & (e["model"] == kind)].sort_values("seed")["pr_auc"].to_numpy()[:, None]
                    else:
                        sub = e[(e["condition"] == cond) & (e["llm_model"] == llm) & (e["model"] == kind)]
                        mat = sub.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()
                    res[lab] = (mat, fl, ce_lr, ce_gb)
                k, m = res["original"][0].shape
                draws = np.empty((N_BOOT, 4))
                for b in range(N_BOOT):
                    si = rng.integers(0, k, k)
                    ji = rng.integers(0, m, m)  # crossed design (prereg A10): lists resampled once per draw
                    vals = []
                    for lab in ("original", "shifted"):
                        mat, fl, cl, cg = res[lab]
                        c = mat[si][:, ji].mean()
                        f = fl[si].mean()
                        ceil = max(cl[si].mean(), cg[si].mean())
                        vals += [g_value(c, f, ceil), c / ceil]
                    draws[b] = vals
                point = []
                for lab in ("original", "shifted"):
                    mat, fl, cl, cg = res[lab]
                    ceil = max(cl.mean(), cg.mean())
                    point += [g_value(mat.mean(), fl.mean(), ceil), mat.mean() / ceil, mat.mean(), fl.mean(), ceil]
                g_o, r_o, pr_o, fl_o, ce_o, g_s, r_s, pr_s, fl_s, ce_s = point
                m_draw = (draws[:, 0] - draws[:, 2]) / draws[:, 0]
                out.append(_row(world_name, kind, llm if cond != "B2" else "", cond, N_EVAL, g_o, g_s, r_o, r_s,
                                pr_o, pr_s, fl_o, fl_s, ce_o, ce_s, draws[:, 0], draws[:, 2], draws[:, 1], draws[:, 3], m_draw))
                if cond == "B2" and llm != L.LLM_MODELS[0]:
                    out.pop()  # B2 does not depend on the LLM model; keep one row
                    continue
                # ---- full data: bootstrap LLM samples and test rows (GBDT only, prereg H3d)
                if kind != "GBDT":
                    continue
                pre = {}
                for lab in ("original", "shifted"):
                    y = y_by[lab]
                    keyf = (lab, floors[kind], "", -1, kind)
                    keys = [(lab, cond, llm, g, kind) for g in L.GEN_SEEDS] if cond != "B2" else [(lab, "B2", "", -1, kind)]
                    vecs = {"floor": preds[keyf], "olr": preds[(lab, "oracle", "", -1, "LR")],
                            "ogb": preds[(lab, "oracle", "", -1, "GBDT")]}
                    pre[lab] = (y, {k2: ap_groups(v) for k2, v in vecs.items()}, [ap_groups(preds[kk]) for kk in keys])
                ntest = len(y_by["original"])
                fdraws = np.empty((N_BOOT, 4))
                for b in range(N_BOOT):
                    w = np.bincount(rng.integers(0, ntest, ntest), minlength=ntest).astype(float)
                    js = rng.integers(0, len(pre["original"][2]), len(pre["original"][2]))
                    vals = []
                    for lab in ("original", "shifted"):
                        y, refs, samples = pre[lab]
                        c = np.mean([weighted_ap(*samples[j], y, w) for j in js])
                        f = weighted_ap(*refs["floor"], y, w)
                        ceil = max(weighted_ap(*refs["olr"], y, w), weighted_ap(*refs["ogb"], y, w))
                        vals += [g_value(c, f, ceil), c / ceil]
                    fdraws[b] = vals
                ones = np.ones(ntest)
                point = []
                for lab in ("original", "shifted"):
                    y, refs, samples = pre[lab]
                    c = np.mean([weighted_ap(*s_, y, ones) for s_ in samples])
                    f = weighted_ap(*refs["floor"], y, ones)
                    ceil = max(weighted_ap(*refs["olr"], y, ones), weighted_ap(*refs["ogb"], y, ones))
                    point += [g_value(c, f, ceil), c / ceil, c, f, ceil]
                g_o, r_o, pr_o, fl_o, ce_o, g_s, r_s, pr_s, fl_s, ce_s = point
                m_draw = (fdraws[:, 0] - fdraws[:, 2]) / fdraws[:, 0]
                out.append(_row(world_name, kind, llm if cond != "B2" else "", cond, L.N_FULL, g_o, g_s, r_o, r_s,
                                pr_o, pr_s, fl_o, fl_s, ce_o, ce_s, fdraws[:, 0], fdraws[:, 2], fdraws[:, 1], fdraws[:, 3], m_draw))
    return out


def _row(world, kind, llm, cond, n, g_o, g_s, r_o, r_s, pr_o, pr_s, fl_o, fl_s, ce_o, ce_s, dg_o, dg_s, dr_o, dr_s, dm):
    q = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))
    m = (g_o - g_s) / g_o
    return {"world": world, "model": kind, "llm_model": llm, "condition": cond, "n": n,
            "pr_original": pr_o, "pr_shifted": pr_s, "floor_original": fl_o, "floor_shifted": fl_s,
            "ceiling_original": ce_o, "ceiling_shifted": ce_s,
            "G_original": g_o, "G_original_lo": q(dg_o)[0], "G_original_hi": q(dg_o)[1],
            "G_shifted": g_s, "G_shifted_lo": q(dg_s)[0], "G_shifted_hi": q(dg_s)[1],
            "ratio_original": r_o, "ratio_shifted": r_s,
            "ratio_drop": r_o - r_s, "ratio_drop_lo": q(dr_o - dr_s)[0], "ratio_drop_hi": q(dr_o - dr_s)[1],
            "M": m, "M_lo": q(dm)[0], "M_hi": q(dm)[1], "p_ratio_drop": L.bootstrap_p(dr_o - dr_s)}


# ------------------------------------------------------------------- main


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    worlds = load_worlds()
    samples = L.parsed_samples()
    rules_out, all_rows, all_preds, dropped, y_store = {}, [], {}, [], {}
    for wname, world in worlds.items():
        rules, t, rate = shifted_rules(SHIFT, world["table"], world["twf"], world["rnf"])
        y_o, _ = labels_for(world, L.ORIGINAL_RULES)
        y_s, modes_s = labels_for(world, rules)
        for lab, y in (("original", y_o), ("shifted", y_s)):
            for s_, idx in world["cells"].items():
                if y[idx].sum() < 2:
                    raise AssertionError(f"{wname} {lab} seed {s_}: fewer than 2 positives")
        flags_o = L.rule_modes(world["table"], L.ORIGINAL_RULES)
        flags_s = L.rule_modes(world["table"], rules)
        rules_out[wname] = {"shift_s": SHIFT, "hdf_balance_t": t, "rules": rules,
                            "rate_original": float(y_o.mean()), "rate_shifted": rate,
                            "modes_original": {k: int(v.sum()) for k, v in flags_o.items()},
                            "modes_shifted": {k: int(v.sum()) for k, v in flags_s.items()},
                            "rows_relabelled": int((y_o != y_s).sum())}
        feats = {}
        for s in samples:
            if wname == "real_relabel":
                x = L.load_llm_features()[L.sample_key(s["model"], s["condition"], s["gen_seed"])][0]
                drop = []
            else:
                x, _, drop = L.compute_llm_features(s, world["table"])
            feats[(s["model"], s["condition"], s["gen_seed"])] = x
            dropped += [{"world": wname, "llm_model": s["model"], "condition": s["condition"],
                         "gen_seed": s["gen_seed"], **d_} for d_ in drop]
        for lab, y in (("original", y_o), ("shifted", y_s)):
            y_store[(wname, lab)] = y[world["test_idx"]]
            info = {"world": wname, "labelling": lab}
            jobs = [delayed(run_refs)(world, y, L.ORIGINAL_RULES if lab == "original" else rules, info)]
            jobs += [delayed(run_sample)(world, y, x, {**info, "condition": c, "llm_model": m, "gen_seed": g})
                     for (m, c, g), x in feats.items()]
            for rows, preds in Parallel(n_jobs=-1)(jobs):
                all_rows += rows
                all_preds.update({(wname, lab, *k): v for k, v in preds.items()})
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_PATH, index=False)
    RULES_PATH.write_text(json.dumps(rules_out, indent=1), encoding="utf-8")

    summary = []
    for wname in worlds:
        preds = {k[1:]: v for k, v in all_preds.items() if k[0] == wname}
        y_by = {lab: y_store[(wname, lab)] for lab in ("original", "shifted")}
        summary += summarize(df, preds, y_by, wname)
    summ = pd.DataFrame(summary)
    summ.to_csv(SUMMARY_PATH, index=False)

    # report
    cols = ["model", "llm_model", "condition", "n", "pr_original", "pr_shifted", "ratio_original", "ratio_shifted",
            "ratio_drop", "ratio_drop_lo", "ratio_drop_hi", "G_original", "G_shifted", "M", "M_lo", "M_hi"]
    blocks = []
    for wname in worlds:
        for kind, n in (("GBDT", N_EVAL), ("GBDT", L.N_FULL), ("LR", N_EVAL)):
            s = summ[(summ["world"] == wname) & (summ["model"] == kind) & (summ["n"] == n)][cols]
            blocks.append(f"### {wname}, {kind}, n = {n}\n\n{md(s)}")
    ref = df[df["condition"].isin(["B0", "B1", "B2", "oracle"])].groupby(
        ["world", "labelling", "condition", "model", "n"])["pr_auc"].mean().unstack("labelling").reset_index()
    drop_txt = (f"{len(dropped)} formula evaluations dropped on the twin (constant or NaN/inf there): "
                + "; ".join(f"{d_['llm_model']} {d_['condition']} g{d_['gen_seed']}: `{d_['formula']}` ({d_['reason']})" for d_ in dropped[:20])
                if dropped else "No LLM formula became constant or NaN/inf on the twin.")
    rules_md = "\n".join(
        f"- **{w}**: power band {r['rules']['p_lo_w']:.0f}–{r['rules']['p_hi_w']:.0f} W, OSF limits "
        f"{', '.join(f'{v:.0f}' for v in r['rules']['osf'])} min·Nm, HDF dT < {r['rules']['dt_k']:.3f} K and rpm < {r['rules']['rpm']:.1f} "
        f"(t = {r['hdf_balance_t']:+.4f}); failure rate {r['rate_original']:.4f} → {r['rate_shifted']:.4f}; "
        f"modes original {r['modes_original']}, shifted {r['modes_shifted']}; {r['rows_relabelled']} rows change label."
        for w, r in rules_out.items())
    text = f"""# Step 2.3: Counterfactual test (shifted thresholds)

Produced by `counterfactual.py`. Prereg §5 (M, G), §6 H3d; guide §9 Day 2 step 3, §13 finding 3.
Decisions: `docs/step-2.3-counterfactual-decisions.md`.

## Threshold sets (shift s = {SHIFT:.2f})

{rules_md}

The guide's pilot set (3,900–9,400 W, 11,900/12,950/14,050, dT 9.0 K) gives 4.29 % on the calibrated twin (20-seed mean 4.29 % vs 3.32 %), outside the ±0.3-point tolerance of prereg §6, so it is not used.

## References (mean PR-AUC)

{md(ref)}

## Results

Ratio = PR-AUC / ceiling of the same labelling (ceiling = better oracle learner). M = (G_original − G_shifted) / G_original.
CI: 95 % two-level bootstrap ({N_BOOT} draws; n = 512: seeds × LLM samples, crossed, prereg A10). H3d is read on the **twin, GBDT, n = 512 and full data**; LR and the real-relabel world are sensitivity analyses.

{chr(10).join(blocks)}

## Dropped formulas

{drop_txt}
"""
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(rules_md)
    print(summ[(summ["model"] == "GBDT")][["world", "llm_model", "condition", "n", "ratio_original", "ratio_shifted", "G_original", "G_shifted", "M", "M_lo", "M_hi"]].round(3).to_string())


if __name__ == "__main__":
    main()
