"""Step 3.2: dose-response on the calibrated twin (prereg A8, A11; design in docs/phase3-design.md).

Run from ml-lab-009 after twin.py:   python3 dose_response.py

Shift sizes s in {0, 0.05, 0.10, 0.20, 0.40}. Each mode count (PWF, OSF, HDF) is
held at its original value; only the threshold locations move:
    PWF  p_hi' = 9000 (1+s); p_lo' solved (1-W grid in [2000, 7000))
    OSF  L' = 11000 (1+s); M', H' = (12000, 13000)(1-u), u solved (0.0005 grid in [0, 0.7))
    HDF  dT' = 8.6 (1+s); rpm' solved (0.5-rpm grid in [1000, 1800))
Stops if the failure rate leaves +-0.3 points or a mode count leaves +-5 %.

Conditions per labelling: B0, B1, B2 (LR, GBDT), oracle (LR, GBDT) of that
labelling, CEIL = GBDT on oracle excesses + raw (A8), the 60 LLM samples, LT and
LTf (lt.py), CTRL-thr and CTRL-phys (guide §11.7). n = 512 x 20 seeds and the
full pool. Ratio = PR-AUC / max(oracle LR, oracle GBDT, CEIL) of the same labelling.

Tests (GBDT and LR, n = 512): slope of ratio on s (OLS over the 5 sizes) and the
ratio drop s = 0 -> 0.40, two-level crossed bootstrap (seeds paired across s,
LLM samples resampled once per draw; 2,000 draws); Holm over L1-L4 x 2 learners
per LLM model. Full pool: bootstrap over test rows (and LLM samples).

Outputs: results/dose_rules.json, results/dose.csv, results/dose_summary.csv,
reports/dose_response.md, figures/fig5_dose_response.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import baselines as bl
import lab009 as L
import lt
import parse_features as pf
import twin
from counterfactual import ap_groups, weighted_ap

SHIFTS = (0.0, 0.05, 0.10, 0.20, 0.40)
N_EVAL = 512
N_BOOT = 2000
RATE_TOL = 0.003
COUNT_TOL = 0.05
RULES_PATH = L.RESULTS_DIR / "dose_rules.json"
OUT = L.RESULTS_DIR / "dose.csv"
SUMMARY = L.RESULTS_DIR / "dose_summary.csv"
REPORT = L.REPORTS_DIR / "dose_response.md"
FIG = L.FIGURES_DIR / "fig5_dose_response.png"
FLOOR = {"LR": "B0", "GBDT": "B1"}

# guide §11.7, verbatim
CTRL_PHYS = ["torque_Nm * rpm * 0.10472", "log(torque_Nm * rpm)", "(torque_Nm * rpm)**2",
             "tool_wear_min * torque_Nm", "tool_wear_min * torque_Nm / (1 + 0.09 * type_ord)",
             "process_temp_K - air_temp_K", "(process_temp_K - air_temp_K) * rpm", "torque_Nm / rpm"]
CTRL_THR = ["torque_Nm * rpm * 0.10472 < 3500", "torque_Nm * rpm * 0.10472 > 9000",
            "tool_wear_min * torque_Nm > 11000", "tool_wear_min * torque_Nm > 12000",
            "tool_wear_min * torque_Nm > 13000", "process_temp_K - air_temp_K < 8.6", "rpm < 1380",
            "Min(8.6 - (process_temp_K - air_temp_K), (1380 - rpm) / 100) > 0"]


# ------------------------------------------------------------------ rules


def mode_counts(table, rules):
    return {k: int(v.sum()) for k, v in L.rule_modes(table, rules).items()}


def dose_rules(s: float, table, twf, rnf) -> dict:
    o = L.ORIGINAL_RULES
    c0 = mode_counts(table, o)
    if s == 0:
        return dict(o)
    lat = L.latent(table)
    p = lat["P"].to_numpy()
    s_raw = table["tool_wear_min"].to_numpy(float) * table["torque_Nm"].to_numpy(float)
    typ = table["type_ord"].to_numpy(int)
    dT = lat["dT"].to_numpy()
    rpm = table["rpm"].to_numpy(float)
    # PWF
    p_hi = o["p_hi_w"] * (1 + s)
    need = c0["PWF"] - int((p > p_hi).sum())
    grid = np.arange(2000.0, 7000.0, 1.0)
    low = np.searchsorted(np.sort(p), grid, side="left")  # count of P < g
    gap = np.abs(low - need)
    cand = grid[gap == gap.min()]
    p_lo = float(cand[np.argmin(np.abs(cand - o["p_lo_w"] * (1 + s)))])
    # OSF
    l_lim = o["osf"][0] * (1 + s)
    us = np.round(np.arange(0.0, 0.7, 0.0005), 6)
    cnt = np.array([int((s_raw > np.array([l_lim, o["osf"][1] * (1 - u), o["osf"][2] * (1 - u)])[typ - 1]).sum()) for u in us])
    gap = np.abs(cnt - c0["OSF"])
    u = float(us[np.flatnonzero(gap == gap.min())[0]])
    # HDF
    dt = o["dt_k"] * (1 + s)
    rg = np.arange(1000.0, 1800.0, 0.5)
    cnt = np.array([int(((dT < dt) & (rpm < g)).sum()) for g in rg])
    gap = np.abs(cnt - c0["HDF"])
    cand = rg[gap == gap.min()]
    r_thr = float(cand[np.argmin(np.abs(cand - o["rpm"]))])
    return {"p_lo_w": p_lo, "p_hi_w": p_hi, "osf": (l_lim, o["osf"][1] * (1 - u), o["osf"][2] * (1 - u)),
            "dt_k": dt, "rpm": r_thr}


# ------------------------------------------------------------------ features


def control_matrix(formulas, table):
    env = {c: table[c].to_numpy(float) for c in L.IDENTIFIERS}
    cols = []
    for f in formulas:
        expr = pf.parse_formula(pf.normalize(f)[0], L.IDENTIFIERS)
        try:
            cols.append(pf.compute_column(expr, env, len(table)))
        except pf.Reject:
            pass
    return np.column_stack(cols)


# ------------------------------------------------------------------ fitting


def fit_set(label, llm, gen, x, y, test, cells, keep_pred):
    import warnings
    warnings.filterwarnings("ignore")
    rows, preds = [], {}
    for n, seed, tr in cells:
        for kind in (("GBDT",) if label == "CEIL" else ("LR", "GBDT")):
            r, p = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
            rows.append({"condition": label, "llm_model": llm, "gen_seed": gen, "model": kind, "n": n, "seed": seed, **r})
            if n == L.N_FULL and keep_pred:
                preds[(label, llm, gen, kind)] = p
    return rows, preds


def run_refs(table, raw, y, rules, test, cells):
    import warnings
    warnings.filterwarnings("ignore")
    cand, _ = bl.pairwise_candidates(raw)
    ox = L.oracle_excess(table, rules)
    rows, preds = [], {}
    for n, seed, tr in cells:
        sel = bl.select_by_mutual_information(cand[tr], y[tr], seed)
        b2 = np.column_stack([raw, cand[:, sel]])
        for cond, x, kind in (("B0", raw, "LR"), ("B1", raw, "GBDT"), ("B2", b2, "LR"), ("B2", b2, "GBDT"),
                              ("oracle", ox, "LR"), ("oracle", ox, "GBDT"),
                              ("CEIL", np.column_stack([ox, raw]), "GBDT")):
            r, p = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
            rows.append({"condition": cond, "llm_model": "", "gen_seed": -1, "model": kind, "n": n, "seed": seed, **r})
            if n == L.N_FULL:
                preds[(cond, "", -1, kind)] = p
    return rows, preds


def run_lt(variant, table, raw, y, test, cells):
    rows, preds = [], {}
    for n, seed, tr in cells:
        out = lt.evaluate_lt(variant, table, raw, y, test, n, seed, tr)
        for r in out:
            rows.append({"llm_model": "", "gen_seed": -1, **{k: v for k, v in r.items() if k != "thresholds"}})
    return rows, preds


# ------------------------------------------------------------------ summary


def summarize(df: pd.DataFrame, preds: dict, y_test: dict) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    s_arr = np.asarray(SHIFTS)
    groups = [("", c) for c in ("B2", "LT", "LTf", "CTRL-thr", "CTRL-phys")] + \
             [(m, c) for m in L.LLM_MODELS for c in L.LLM_CONDITIONS]
    out = []
    for kind in ("LR", "GBDT"):
        # ---------- n = 512
        e = df[df["n"] == N_EVAL]
        ceil = {s: np.max(np.column_stack([
            e[(e["shift"] == s) & (e["condition"] == c) & (e["model"] == k)].sort_values("seed")["pr_auc"].to_numpy()
            for c, k in (("oracle", "LR"), ("oracle", "GBDT"), ("CEIL", "GBDT"))]), axis=1) for s in SHIFTS}
        ceil_parts = {s: [e[(e["shift"] == s) & (e["condition"] == c) & (e["model"] == k)].sort_values("seed")["pr_auc"].to_numpy()
                          for c, k in (("oracle", "LR"), ("oracle", "GBDT"), ("CEIL", "GBDT"))] for s in SHIFTS}
        floor = {s: e[(e["shift"] == s) & (e["condition"] == FLOOR[kind]) & (e["model"] == kind)].sort_values("seed")["pr_auc"].to_numpy()
                 for s in SHIFTS}
        for llm, cond in groups:
            mats = {}
            for s in SHIFTS:
                sub = e[(e["shift"] == s) & (e["condition"] == cond) & (e["llm_model"] == llm) & (e["model"] == kind)]
                mats[s] = sub.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()
            k, m = mats[0.0].shape

            def stats_for(si, ji):
                ratio, g = [], []
                for s in SHIFTS:
                    c = mats[s][si][:, ji].mean()
                    ce = max(p[si].mean() for p in ceil_parts[s])
                    f = floor[s][si].mean()
                    ratio.append(c / ce)
                    g.append((c - f) / (ce - f))
                return np.array(ratio), np.array(g)

            ratio, g = stats_for(np.arange(k), np.arange(m))
            draws_slope, draws_drop, draws_m = [], [], []
            for _ in range(N_BOOT):
                r_b, g_b = stats_for(rng.integers(0, k, k), rng.integers(0, m, m))
                draws_slope.append(np.polyfit(s_arr, r_b, 1)[0])
                draws_drop.append(r_b[0] - r_b[-1])
                draws_m.append((g_b[0] - g_b[-1]) / g_b[0])
            q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
            denom_ok = all((max(p.mean() for p in ceil_parts[s]) - floor[s].mean()) > 0.05 for s in SHIFTS)
            row = {"model": kind, "n": N_EVAL, "llm_model": llm, "condition": cond,
                   **{f"ratio_s{s:g}": r for s, r in zip(SHIFTS, ratio)},
                   **{f"G_s{s:g}": v for s, v in zip(SHIFTS, g)},
                   "slope": float(np.polyfit(s_arr, ratio, 1)[0]), "slope_lo": q(draws_slope)[0], "slope_hi": q(draws_slope)[1],
                   "p_slope": L.bootstrap_p(draws_slope),
                   "drop": float(ratio[0] - ratio[-1]), "drop_lo": q(draws_drop)[0], "drop_hi": q(draws_drop)[1],
                   "p_drop": L.bootstrap_p(draws_drop),
                   "M": float((g[0] - g[-1]) / g[0]) if denom_ok else np.nan,
                   "M_lo": q(draws_m)[0] if denom_ok else np.nan, "M_hi": q(draws_m)[1] if denom_ok else np.nan}
            out.append(row)
        # ---------- full pool: test-row bootstrap (LLM samples resampled too)
        for llm, cond in groups:
            keys = [k_ for k_ in preds if k_[1] == cond and k_[2] == llm and k_[4] == kind and k_[0] == 0.0]
            if not keys:
                continue
            gens = sorted({k_[3] for k_ in keys})
            pre = {s: {"c": [ap_groups(preds[(s, cond, llm, gn, kind)]) for gn in gens],
                       "ceil": [ap_groups(preds[(s, c, "", -1, k2)]) for c, k2 in (("oracle", "LR"), ("oracle", "GBDT"), ("CEIL", "GBDT"))]}
                   for s in SHIFTS}
            ntest = len(y_test[0.0])

            def ratio_full(w, js):
                vals = []
                for s in SHIFTS:
                    y = y_test[s]
                    c = np.mean([weighted_ap(*pre[s]["c"][j], y, w) for j in js])
                    ce = max(weighted_ap(*g_, y, w) for g_ in pre[s]["ceil"])
                    vals.append(c / ce)
                return np.array(vals)

            ones = np.ones(ntest)
            ratio = ratio_full(ones, range(len(gens)))
            dd, ds = [], []
            for _ in range(N_BOOT // 4):  # 500 draws: AP on 3,000 rows is the cost here
                w = np.bincount(rng.integers(0, ntest, ntest), minlength=ntest).astype(float)
                js = rng.integers(0, len(gens), len(gens))
                r_b = ratio_full(w, js)
                dd.append(r_b[0] - r_b[-1])
                ds.append(np.polyfit(s_arr, r_b, 1)[0])
            out.append({"model": kind, "n": L.N_FULL, "llm_model": llm, "condition": cond,
                        **{f"ratio_s{s:g}": r for s, r in zip(SHIFTS, ratio)},
                        "slope": float(np.polyfit(s_arr, ratio, 1)[0]), "slope_lo": float(np.percentile(ds, 2.5)),
                        "slope_hi": float(np.percentile(ds, 97.5)), "p_slope": L.bootstrap_p(ds),
                        "drop": float(ratio[0] - ratio[-1]), "drop_lo": float(np.percentile(dd, 2.5)),
                        "drop_hi": float(np.percentile(dd, 97.5)), "p_drop": L.bootstrap_p(dd)})
    res = pd.DataFrame(out)
    res["p_slope_holm"] = np.nan
    res["p_drop_holm"] = np.nan
    for n in (N_EVAL, L.N_FULL):
        for llm in L.LLM_MODELS:
            idx = res[(res["n"] == n) & (res["llm_model"] == llm)].index
            if len(idx):
                res.loc[idx, "p_slope_holm"] = L.holm(res.loc[idx, "p_slope"])
                res.loc[idx, "p_drop_holm"] = L.holm(res.loc[idx, "p_drop"])
    return res


# ------------------------------------------------------------------ main


def md(frame):
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else f"{v:.3f}") if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def figure(summ):
    panels = [("GBDT", N_EVAL), ("GBDT", L.N_FULL), ("LR", N_EVAL)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    styles = {"L1": "-", "L2": "--", "L3": ":", "L4": "-."}
    colors = {"qwen3.5:9b": "#d62728", "gemma4:latest": "#1f77b4", "gemma3:4b": "#2ca02c"}
    for ax, (kind, n) in zip(axes, panels):
        d = summ[(summ["model"] == kind) & (summ["n"] == n)]
        for r in d.itertuples():
            y = [d.loc[r.Index, f"ratio_s{s:g}"] for s in SHIFTS]
            if r.llm_model:
                ax.plot(SHIFTS, y, styles[r.condition], color=colors[r.llm_model], lw=1, alpha=0.8,
                        label=f"{r.llm_model.split(':')[0]} {r.condition}")
            else:
                col = {"B2": "#7f7f7f", "LT": "#9467bd", "LTf": "#8c564b", "CTRL-thr": "black", "CTRL-phys": "#ff7f0e"}[r.condition]
                ax.plot(SHIFTS, y, "-o", color=col, lw=2.2, ms=4, label=r.condition)
        ax.set_title(f"twin · {kind} · n = {n}")
        ax.set_xlabel("threshold shift s (mode counts held fixed)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PR-AUC / ceiling of the same labelling")
    axes[2].legend(fontsize=6, ncol=2, loc="lower left")
    fig.suptitle("Fig. 5 · Dose–response: ratio to ceiling vs threshold shift (positive control CTRL-thr must fall)")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    plt.close(fig)


def main() -> None:
    tw = pd.read_csv(twin.TWIN_PATH)
    table = tw[L.IDENTIFIERS].copy()
    twf, rnf = tw["TWF_draw"].to_numpy(bool), tw["RNF_draw"].to_numpy(bool)
    raw = table.to_numpy(float)
    splits = json.loads(twin.TWIN_SPLITS_PATH.read_text("utf-8"))
    test = np.asarray(splits["test_indices"])
    cells = [(N_EVAL, int(k.split("|")[1]), np.asarray(v)) for k, v in splits["cells"].items() if int(k.split("|")[0]) == N_EVAL]
    cells.append((L.N_FULL, 0, np.asarray(splits["train_indices"])))

    # rules and checks
    c0 = mode_counts(table, L.ORIGINAL_RULES)
    rate0 = twin.label(table, twf, rnf, L.ORIGINAL_RULES)[0].mean()
    rules, labels, info = {}, {}, {}
    for s in SHIFTS:
        r = dose_rules(s, table, twf, rnf)
        y, _ = twin.label(table, twf, rnf, r)
        c = mode_counts(table, r)
        if abs(y.mean() - rate0) > RATE_TOL or any(abs(c[k] - c0[k]) > COUNT_TOL * c0[k] for k in c0):
            raise AssertionError(f"s={s}: rate {y.mean():.4f} vs {rate0:.4f}, counts {c} vs {c0}")
        for n, seed, tr in cells:
            if y[tr].sum() < 2:
                raise AssertionError(f"s={s} seed {seed}: < 2 positives")
        rules[s], labels[s] = r, y
        info[str(s)] = {"rules": r, "rate": float(y.mean()), "modes": c,
                        "rows_relabelled_vs_original": int((y != labels[0.0]).sum()) if s else 0}
    RULES_PATH.write_text(json.dumps(info, indent=1), encoding="utf-8")

    samples = L.parsed_samples()
    feats, dropped = {}, 0
    for smp in samples:
        x, _, drop = L.compute_llm_features(smp, table)
        feats[(smp["model"], smp["condition"], smp["gen_seed"])] = x
        dropped += len(drop)
    ctrl = {"CTRL-thr": control_matrix(CTRL_THR, table), "CTRL-phys": control_matrix(CTRL_PHYS, table)}

    rows, preds = [], {}
    for s in SHIFTS:
        y = labels[s]
        jobs = [delayed(run_refs)(table, raw, y, rules[s], test, cells)]
        jobs += [delayed(fit_set)(c, m, g, np.column_stack([raw, x]), y, test, cells, True) for (m, c, g), x in feats.items()]
        jobs += [delayed(fit_set)(name, "", -1, np.column_stack([raw, x]), y, test, cells, True) for name, x in ctrl.items()]
        jobs += [delayed(run_lt)(v, table, raw, y, test, [cell]) for v in ("LT", "LTf") for cell in cells]
        for r_, p_ in Parallel(n_jobs=6)(jobs):
            rows += [{"shift": s, **r} for r in r_]
            preds.update({(s, *k): v for k, v in p_.items()})
        print(f"s={s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    y_test = {s: labels[s][test] for s in SHIFTS}
    summ = summarize(df, preds, y_test)
    summ.to_csv(SUMMARY, index=False)
    figure(summ)

    refs = df[df["condition"].isin(["B0", "B1", "B2", "oracle", "CEIL"])].groupby(
        ["condition", "model", "n", "shift"])["pr_auc"].mean().unstack("shift").reset_index()
    rule_md = "\n".join(
        f"- s = {s}: power {v['rules']['p_lo_w']:.0f}–{v['rules']['p_hi_w']:.0f} W; OSF L/M/H "
        f"{', '.join(f'{x:.0f}' for x in v['rules']['osf'])}; HDF ΔT < {v['rules']['dt_k']:.2f} K and rpm < {v['rules']['rpm']:.1f}; "
        f"rate {v['rate']:.4f}; modes {v['modes']}; {v['rows_relabelled_vs_original']} rows relabelled"
        for s, v in info.items())
    cols = ["model", "n", "llm_model", "condition"] + [f"ratio_s{s:g}" for s in SHIFTS] + \
           ["slope", "slope_lo", "slope_hi", "p_slope_holm", "drop", "drop_lo", "drop_hi", "p_drop_holm", "M", "M_lo", "M_hi"]
    blocks = "\n\n".join(f"### {k}, n = {n}\n\n{md(summ[(summ['model'] == k) & (summ['n'] == n)].reindex(columns=cols))}"
                         for k, n in (("GBDT", N_EVAL), ("GBDT", L.N_FULL), ("LR", N_EVAL), ("LR", L.N_FULL)))
    REPORT.write_text(f"""# Step 3.2: Dose–response on the calibrated twin

Produced by `dose_response.py`. Design fixed in `docs/phase3-design.md` (prereg A8, A11) before this run.

## Threshold sets (each mode count held fixed)

{rule_md}

LLM formulas dropped on the twin (constant there): {dropped}.

## References (mean PR-AUC by shift)

{md(refs)}

## Ratio to ceiling, slope and drop

Ceiling = max(oracle LR, oracle GBDT, GBDT on oracle + raw) of the same labelling. Slope: OLS of ratio on s; drop: ratio(s = 0) − ratio(s = 0.40).
n = 512: crossed two-level bootstrap ({N_BOOT} draws); full pool: test rows and LLM samples ({N_BOOT // 4} draws).
Holm over L1–L4 × 2 learners per LLM model. M = (G_0 − G_0.4) / G_0, only where ceiling − floor > 0.05 at every s.
CTRL-thr (published thresholds, positive control) must fall; CTRL-phys (threshold-free physics, negative control) should stay flat.

![dose-response](../figures/fig5_dose_response.png)

{blocks}
""", encoding="utf-8")
    print(rule_md)
    print(summ[summ["model"] == "GBDT"][["n", "llm_model", "condition", "ratio_s0", "ratio_s0.4", "slope", "slope_lo", "slope_hi", "drop", "drop_lo", "drop_hi"]].round(3).to_string())


if __name__ == "__main__":
    main()
