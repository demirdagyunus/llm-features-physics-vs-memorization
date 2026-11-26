"""Step 2.5: statistics, figures and the Day-2 summary (prereg §6, §7; guide §12, §14.2).

Run from ml-lab-009 after run_main.py, mechanism.py, counterfactual.py and shift.py:

    python3 stats_report.py

Statistics (prereg §7):
    * unit of analysis = training seed; the 5 LLM samples are averaged first;
    * paired difference vs the comparison condition on the same seeds: paired-t 95 % CI
      and two-sided Wilcoxon signed-rank p; Holm within each family (4 n x 2 learners
      per LLM model);
    * sensitivity: two-level bootstrap, seeds x LLM samples crossed (prereg A10; 2,000 draws);
      the nested version of prereg §7.4 is reported next to it;
    * equivalent labels: n at which the floor reaches L2's PR-AUC at n = 128 (log-linear
      interpolation over n = 64, 128, 256, 512, 7000);
    * G = (PR - floor) / (ceiling - floor), ceiling = better oracle learner at that n.

Figures (guide §12.3): figures/fig1_learning_curves.png, fig2_mechanism_heatmap.png,
fig3_memorization.png, fig4_mode_recall.png.

Outputs: results/stats_pairs.csv, results/stats_gain.csv, results/equivalent_labels.csv,
reports/results_day2.md
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import lab009 as L

FIG = L.FIGURES_DIR
PAIRS_PATH = L.RESULTS_DIR / "stats_pairs.csv"
GAIN_PATH = L.RESULTS_DIR / "stats_gain.csv"
EQ_PATH = L.RESULTS_DIR / "equivalent_labels.csv"
REPORT_PATH = L.REPORTS_DIR / "results_day2.md"
FLOOR = {"LR": "B0", "GBDT": "B1"}
H1_MIN = {"LR": 0.15, "GBDT": 0.05}
H1_FULL_MAX = 0.02
COND_COLORS = {"B0": "#444444", "B1": "#444444", "B2": "#1f77b4", "B3": "#9467bd", "L1": "#d62728",
               "L2": "#ff7f0e", "L3": "#2ca02c", "L4": "#8c564b", "oracle": "#000000"}


# ------------------------------------------------------------------ data


def load_main() -> pd.DataFrame:
    m = pd.read_csv(L.RESULTS_DIR / "main.csv")
    m["llm_model"] = m["llm_model"].fillna("")
    return m


def seed_level(m: pd.DataFrame) -> pd.DataFrame:
    """One value per (llm_model, condition, model, n, seed): LLM samples averaged."""
    return m.groupby(["llm_model", "condition", "model", "n", "seed"], as_index=False)["pr_auc"].mean()


def vec(sl, llm, cond, kind, n) -> np.ndarray:
    s = sl[(sl["llm_model"] == llm) & (sl["condition"] == cond) & (sl["model"] == kind) & (sl["n"] == n)]
    return s.sort_values("seed")["pr_auc"].to_numpy()


def sample_matrix(m, llm, cond, kind, n) -> np.ndarray:
    s = m[(m["llm_model"] == llm) & (m["condition"] == cond) & (m["model"] == kind) & (m["n"] == n)]
    return s.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()


# --------------------------------------------------------------- families


def family(m, sl, llm, cond, against, label) -> list[dict]:
    """cond (LLM model llm) vs `against` ('floor', 'B2', 'B3' or an L condition of the same LLM)."""
    rows = []
    for kind in ("LR", "GBDT"):
        for n in L.SIZES:
            a = vec(sl, llm, cond, kind, n)
            if against == "floor":
                ref_cond, ref_llm = FLOOR[kind], ""
            elif against in ("B2", "B3"):
                ref_cond, ref_llm = against, ""
            else:
                ref_cond, ref_llm = against, llm
            b = vec(sl, ref_llm, ref_cond, kind, n)
            s = L.paired_summary(a, b)
            if ref_llm == "":
                mat = sample_matrix(m, llm, cond, kind, n)
                boot = L.hierarchical_bootstrap(mat, b)
                nested = L.hierarchical_bootstrap(mat, b, design="nested")
            else:  # both LLM: bootstrap the seed-level difference
                rng = np.random.default_rng(0)
                d = a - b
                boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                nested = boot
            rows.append({"family": label, "llm_model": llm, "condition": cond, "against": ref_cond,
                         "model": kind, "n": n, **s,
                         "boot_lo": float(np.percentile(boot, 2.5)), "boot_hi": float(np.percentile(boot, 97.5)),
                         "p_boot": L.bootstrap_p(boot),
                         "nested_lo": float(np.percentile(nested, 2.5)), "nested_hi": float(np.percentile(nested, 97.5))})
    adj = L.holm([r["p_wilcoxon"] for r in rows])
    adjb = L.holm([r["p_boot"] for r in rows])
    for r, a_, b_ in zip(rows, adj, adjb):
        r["p_holm"], r["p_boot_holm"] = a_, b_
    return rows


def all_pairs(m, sl) -> pd.DataFrame:
    rows = []
    for llm in L.LLM_MODELS:
        rows += family(m, sl, llm, "L2", "floor", "H1")
        for c in ("L1", "L3", "L4"):
            rows += family(m, sl, llm, c, "floor", f"H1-secondary {c} vs floor")
        rows += family(m, sl, llm, "L2", "B2", "H1-secondary L2 vs B2")
        rows += family(m, sl, llm, "L2", "B3", "H1-secondary L2 vs B3")
        rows += family(m, sl, llm, "L1", "L3", "H3b L1 vs L3")
        rows += family(m, sl, llm, "L2", "L3", "H3b L2 vs L3")
        rows += family(m, sl, llm, "L4", "L3", "H3c L4 vs L3")
    return pd.DataFrame(rows)


def h1_verdict(pairs, m) -> pd.DataFrame:
    out = []
    for llm in L.LLM_MODELS:
        row = {"llm_model": llm}
        for kind in ("LR", "GBDT"):
            p = pairs[(pairs["family"] == "H1") & (pairs["llm_model"] == llm) & (pairs["model"] == kind)]
            ok = p[(p["mean"] >= H1_MIN[kind]) & (p["p_holm"] < 0.05)]
            row[f"{kind}: n passing (≥{H1_MIN[kind]}, Holm p<0.05)"] = f"{len(ok)}/4 ({', '.join(map(str, ok['n']))})"
            row[f"{kind} holds"] = len(ok) >= 2
            full = m[(m["n"] == L.N_FULL) & (m["model"] == kind)]
            l2 = full[(full["llm_model"] == llm) & (full["condition"] == "L2")]["pr_auc"].mean()
            fl = full[(full["llm_model"] == "") & (full["condition"] == FLOOR[kind])]["pr_auc"].mean()
            row[f"{kind} full-data diff"] = l2 - fl
        row["H1 holds (LR and GBDT)"] = row["LR holds"] and row["GBDT holds"]
        row["H1 full-data part (GBDT diff < 0.02)"] = row["GBDT full-data diff"] < H1_FULL_MAX
        out.append(row)
    return pd.DataFrame(out)


def gains(m) -> pd.DataFrame:
    means = m.groupby(["llm_model", "condition", "model", "n"])["pr_auc"].mean()
    rows = []
    for n in list(L.SIZES) + [L.N_FULL]:
        ceil = max(means[("", "oracle", "LR", n)], means[("", "oracle", "GBDT", n)])
        for kind in ("LR", "GBDT"):
            fl = means[("", FLOOR[kind], kind, n)]
            for (llm, cond) in [("", "B2"), ("", "B3")] + [(x, c) for x in L.LLM_MODELS for c in L.LLM_CONDITIONS]:
                v = means[(llm, cond, kind, n)]
                rows.append({"llm_model": llm, "condition": cond, "model": kind, "n": n, "pr_auc": v,
                             "floor": fl, "ceiling": ceil, "G": (v - fl) / (ceil - fl)})
    g = pd.DataFrame(rows)
    d = []
    for (llm, kind, n), s in g[g["llm_model"] != ""].groupby(["llm_model", "model", "n"]):
        t = s.set_index("condition")["G"]
        d.append({"llm_model": llm, "model": kind, "n": n, "D = G_L3 / G_L1": t["L3"] / t["L1"] if t["L1"] != 0 else np.nan})
    return g, pd.DataFrame(d)


def equivalent_labels(m) -> pd.DataFrame:
    means = m.groupby(["llm_model", "condition", "model", "n"])["pr_auc"].mean()
    ns = np.array(list(L.SIZES) + [L.N_FULL], float)
    rows = []
    for llm in L.LLM_MODELS:
        for kind in ("LR", "GBDT"):
            target = means[(llm, "L2", kind, 128)]
            curve = np.array([means[("", FLOOR[kind], kind, int(n))] for n in ns])
            if target <= means[("", FLOOR[kind], kind, 128)]:
                eq, note = np.nan, "no gain (L2 ≤ floor at n = 128)"
            elif curve[0] >= target:
                eq, note = 64.0, "≤ 64"
            else:
                eq, note = np.nan, "> 7000 (floor never reaches it)"
                for i in range(len(ns) - 1):
                    if curve[i] < target <= curve[i + 1]:
                        frac = (target - curve[i]) / (curve[i + 1] - curve[i])
                        eq = float(np.exp(np.log(ns[i]) + frac * (np.log(ns[i + 1]) - np.log(ns[i]))))
                        note = f"{eq:.0f}"
                        break
                if np.isnan(eq) and curve.max() >= target:  # non-monotone curve: first crossing
                    note = "non-monotone floor curve"
            rows.append({"llm_model": llm, "model": kind, "L2 PR-AUC at n=128": target,
                         "floor at 128": means[("", FLOOR[kind], kind, 128)], "equivalent n": note,
                         "extra labels": (eq - 128) if not np.isnan(eq) else np.nan})
    return pd.DataFrame(rows)


def selection_summary() -> pd.DataFrame:
    s = pd.read_csv(L.RESULTS_DIR / "main_select.csv")
    m = load_main()
    allf = m[m["llm_model"] != ""]
    keys = ["llm_model", "condition", "gen_seed", "model", "n", "seed"]
    j = s.merge(allf[keys + ["pr_auc"]], on=keys, suffixes=("_select4", "_all"))
    j = j[j["model"] == "LR"]
    out = j.groupby(["condition", "n"]).agg(test_all=("pr_auc_all", "mean"), test_select4=("pr_auc_select4", "mean"),
                                            inner_cv_select4=("inner_cv_pr_auc_lr", "mean")).reset_index()
    out["optimism (inner CV - test)"] = out["inner_cv_select4"] - out["test_select4"]
    return out


# ------------------------------------------------------------------ figures


def t_ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), h


def fig_learning(sl, m):
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), sharex=True)
    ns = list(L.SIZES)
    for i, llm in enumerate(L.LLM_MODELS):
        for j, kind in enumerate(("LR", "GBDT")):
            ax = axes[i, j]
            lines = [("", FLOOR[kind]), ("", "B2"), ("", "B3")] + [(llm, c) for c in L.LLM_CONDITIONS] + [("", "oracle")]
            for lm, c in lines:
                mu, h = zip(*[t_ci(vec(sl, lm, c, kind, n)) for n in ns])
                mu, h = np.array(mu), np.array(h)
                full = m[(m["llm_model"] == lm) & (m["condition"] == c) & (m["model"] == kind) & (m["n"] == L.N_FULL)]["pr_auc"].mean()
                style = "--" if c in ("B0", "B1", "B2", "B3") else "-"
                ax.plot(ns + [L.N_FULL], list(mu) + [full], style, marker="o", ms=3, color=COND_COLORS[c], label=c)
                ax.fill_between(ns, mu - h, mu + h, color=COND_COLORS[c], alpha=0.12)
            ax.set_xscale("log")
            ax.set_xticks(ns + [L.N_FULL])
            ax.set_xticklabels([str(n) for n in ns] + ["7000\n(full)"])
            ax.set_ylim(0, 0.9)
            ax.set_title(f"{llm} · {kind}")
            ax.grid(alpha=0.3)
            if i == 2:
                ax.set_xlabel("training rows n (log)")
            if j == 0:
                ax.set_ylabel("PR-AUC (test, 3,000 rows)")
    axes[0, 0].legend(ncol=3, fontsize=8, loc="upper left")
    fig.suptitle("Fig. 1 · Learning curves (mean over 20 seeds; LLM: 5 samples averaged first; band = 95 % t-CI)")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_learning_curves.png", dpi=150)
    plt.close(fig)


def fig_mechanism():
    mech = pd.read_csv(L.RESULTS_DIR / "mechanism.csv")
    q = ["P", "abs_log_P_P0", "S_norm", "dT"]
    rows, labels, found = [], [], []
    for llm in L.LLM_MODELS:
        for c in L.LLM_CONDITIONS:
            s = mech[(mech["llm_model"] == llm) & (mech["condition"] == c)]
            rows.append([s[f"R_{g}"].mean() for g in q])
            found.append([int(s[f"found_{g}"].sum()) for g in q])
            labels.append(f"{llm} {c}")
    b3 = mech[mech["source"] == "B3"]
    rows.append([b3[f"R_{g}"].mean() for g in q])
    found.append([None] * 4)
    labels.append("B3 (20 recipes)")
    a = np.array(rows)
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(a, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            txt = f"{a[i, j]:.2f}" + (f"\n{found[i][j]}/5" if found[i][j] is not None else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if a[i, j] < 0.6 else "black")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["P", "|log(P/P0)|", "S_norm", "ΔT"])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(im, ax=ax, label="mean R (max |Spearman|)")
    ax.set_title("Fig. 2 · Mechanism recovery (cell: mean R; found count, prereg rule)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_mechanism_heatmap.png", dpi=150)
    plt.close(fig)


def fig_memorization():
    s = pd.read_csv(L.RESULTS_DIR / "counterfactual_summary.csv")
    s["llm_model"] = s["llm_model"].fillna("")
    panels = [("GBDT", 512), ("GBDT", L.N_FULL), ("LR", 512)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (kind, n) in zip(axes, panels):
        d = s[(s["world"] == "twin") & (s["model"] == kind) & (s["n"] == n)]
        labels, orig, shf = [], [], []
        b2 = d[d["condition"] == "B2"]
        if len(b2):
            labels.append("B2")
            orig.append(b2["ratio_original"].iloc[0])
            shf.append(b2["ratio_shifted"].iloc[0])
        for llm in L.LLM_MODELS:
            for c in L.LLM_CONDITIONS:
                r = d[(d["llm_model"] == llm) & (d["condition"] == c)]
                if len(r):
                    labels.append(f"{llm.split(':')[0]}\n{c}")
                    orig.append(r["ratio_original"].iloc[0])
                    shf.append(r["ratio_shifted"].iloc[0])
        x = np.arange(len(labels))
        ax.bar(x - 0.2, orig, 0.4, label="original thresholds")
        ax.bar(x + 0.2, shf, 0.4, label="shifted thresholds (s = 0.10)")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_title(f"twin · {kind} · n = {n}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("PR-AUC / oracle of the same labelling")
    axes[0].legend(fontsize=8)
    fig.suptitle("Fig. 3 · Memorization test: ratio to oracle, original vs shifted thresholds (calibrated twin)")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_memorization.png", dpi=150)
    plt.close(fig)


def fig_mode_recall(m):
    d = m[m["n"] == 512]
    modes = ["PWF", "OSF", "HDF", "TWF"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, kind in zip(axes, ("LR", "GBDT")):
        e = d[d["model"] == kind]
        conds = [FLOOR[kind], "B2", "B3", "L1", "L2", "L3", "L4", "oracle"]
        width = 0.8 / len(conds)
        for k, c in enumerate(conds):
            sub = e[e["condition"] == c]
            vals = [sub[f"recall_{mo}"].mean() for mo in modes]
            ax.bar(np.arange(4) + (k - len(conds) / 2 + 0.5) * width, vals, width, label=c, color=COND_COLORS[c])
        ax.set_xticks(range(4))
        ax.set_xticklabels(modes)
        ax.set_title(f"n = 512 · {kind} (L: mean over 3 LLMs × 5 samples × 20 seeds)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("recall at k = test failures")
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle("Fig. 4 · Mode-wise recall (top-102 test rows flagged)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_mode_recall.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ report


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}"))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    m = load_main()
    sl = seed_level(m)
    pairs = all_pairs(m, sl)
    pairs.to_csv(PAIRS_PATH, index=False)
    g, d = gains(m)
    g.to_csv(GAIN_PATH, index=False)
    eq = equivalent_labels(m)
    eq.to_csv(EQ_PATH, index=False)
    h1 = h1_verdict(pairs, m)
    sel = selection_summary()
    fig_learning(sl, m)
    fig_mechanism()
    fig_memorization()
    fig_mode_recall(m)

    curve = m.groupby(["llm_model", "condition", "model", "n"])["pr_auc"].mean().unstack("n").reset_index()
    curve = curve.sort_values(["model", "llm_model", "condition"])
    h1_tab = pairs[pairs["family"] == "H1"][["llm_model", "model", "n", "mean", "lo", "hi", "p_wilcoxon", "p_holm",
                                             "boot_lo", "boot_hi", "p_boot_holm", "nested_lo", "nested_hi"]]
    sec = pairs[pairs["family"] != "H1"]
    sec_sum = sec.assign(sig=sec["p_holm"] < 0.05).groupby(["family", "llm_model", "model"]).apply(
        lambda s: pd.Series({"mean diff n=64/128/256/512": " / ".join(f"{v:+.3f}" for v in s.sort_values("n")["mean"]),
                             "Holm-sig n": ",".join(str(n) for n in s[s["sig"]]["n"]) or "-"}),
        include_groups=False).reset_index()
    mech_h2 = pd.read_csv(L.RESULTS_DIR / "mechanism_h2.csv")
    cf = pd.read_csv(L.RESULTS_DIR / "counterfactual_summary.csv")
    cf["llm_model"] = cf["llm_model"].fillna("")
    cf_main = cf[(cf["world"] == "twin") & (cf["model"] == "GBDT")][
        ["llm_model", "condition", "n", "ratio_original", "ratio_shifted", "G_original", "G_shifted", "M", "M_lo", "M_hi",
         "ratio_drop", "ratio_drop_lo", "ratio_drop_hi"]]
    rules = json.loads((L.RESULTS_DIR / "counterfactual_rules.json").read_text())
    sh = pd.read_csv(L.RESULTS_DIR / "shift.csv")
    sh["llm_model"] = sh["llm_model"].fillna("")
    sh_tab = sh[sh["condition"].isin(["B0", "B1", "B2", "L2", "oracle"])][
        ["condition", "llm_model", "model", "pr_main", "pr_H", "retention", "retention_lo", "retention_hi",
         "effect_vs_floor", "effect_lo", "effect_hi", "p_holm"]]
    bk = pd.read_csv(L.RESULTS_DIR / "block.csv")
    bk["llm_model"] = bk["llm_model"].fillna("")
    bk_tab = bk[bk["condition"].isin(["B0", "B1", "B2", "L2", "oracle"])][
        ["condition", "llm_model", "model", "pr_stratified", "pr_block", "diff", "diff_lo", "diff_hi"]]
    disagree = pairs[(pairs["p_holm"] < 0.05) != (pairs["p_boot_holm"] < 0.05)][
        ["family", "llm_model", "model", "n", "mean", "lo", "hi", "p_holm", "boot_lo", "boot_hi", "p_boot_holm"]]
    gl = g[g["n"].isin([128, 512, L.N_FULL]) & (g["llm_model"] != "")].pivot_table(
        index=["model", "llm_model", "condition"], columns="n", values="G").reset_index()

    # ---------------- automatic verdict lines (rules fixed in prereg §6)
    v = []
    n_h1 = int(h1["H1 holds (LR and GBDT)"].sum())
    v.append(f"- **H1** holds for {n_h1}/3 LLM models (needs ≥ 2). LR part: {int(h1['LR holds'].sum())}/3; "
             f"GBDT part: {int(h1['GBDT holds'].sum())}/3; full-data GBDT difference < 0.02: "
             f"{int(h1['H1 full-data part (GBDT diff < 0.02)'].sum())}/3.")
    found_p = mech_h2[mech_h2["quantity"] == "P"]["L1_found"]
    found_dt = mech_h2[mech_h2["quantity"] == "dT"]["L1_found"]
    v.append(f"- **H2** (prediction P and ΔT found in ≥ 3/5 L1 samples): P in {int((found_p >= 3).sum())}/3 models, "
             f"ΔT in {int((found_dt >= 3).sum())}/3 models (ΔT cannot pass the strict rule, see reports/mechanism.md). "
             f"|log(P/P0)| is found in 0 samples of any condition.")
    tw = cf_main
    m_rows = tw[(tw["condition"] == "L2")]
    v.append("- **H3d** (twin, GBDT, L2): " + "; ".join(
        f"{r.llm_model} n={r.n}: M = {r.M:+.2f} [{r.M_lo:+.2f}, {r.M_hi:+.2f}]" for r in m_rows.itertuples()) + ".")
    l2s = sh[(sh["condition"] == "L2")]
    v.append("- **H4** (L2 retention − floor retention on H): " + "; ".join(
        f"{r.llm_model} {r.model}: {r.effect_vs_floor:+.2f} [{r.effect_lo:+.2f}, {r.effect_hi:+.2f}]"
        for r in l2s.itertuples()) + ".")

    text = f"""# Day 2 results (Phase 2, Steps 2.1–2.5)

Produced by `stats_report.py` from `results/main.csv`, `results/mechanism*.csv`, `results/fingerprint.csv`,
`results/counterfactual_summary.csv`, `results/shift.csv`, `results/block.csv`.
The hand-written reading of these numbers is in `docs/step-2.5-results-reading.md`.

## Automatic verdicts (decision rules of prereg §6)

{chr(10).join(v)}

## H1 · Learning curves (mean PR-AUC; LLM rows averaged over 5 samples and 20 seeds; n = 7000 is the full pool)

![learning curves](../figures/fig1_learning_curves.png)

{md(curve)}

### H1 confirmatory family: L2 − floor (B0 for LR, B1 for GBDT), per LLM model

Paired over 20 seeds; Holm over 4 n × 2 learners per model; bootstrap = seeds × LLM samples, crossed (prereg A10); `nested_lo/hi` = prereg §7.4 wording, for comparison.

{md(h1_tab)}

{md(h1)}

### Wilcoxon vs bootstrap (prereg §7.4)

Rows where the Holm-adjusted Wilcoxon test and the Holm-adjusted crossed bootstrap (A10) disagree on significance
at 0.05. Prereg §7.4: both are reported and the bootstrap is the one quoted in the abstract.

{md(disagree) if len(disagree) else "No disagreement."}

### Secondary comparisons (Holm within each family of 8 per model)

{md(sec_sum)}

### Normalized gain G (ceiling = better oracle learner at that n)

The GBDT oracle is not a ceiling at small n (n = 64: 0.121, n = 128: 0.147, below B1): with 2–7 training failures
LightGBM's `min_child_samples = 3` cannot isolate the few rows with a non-zero excess. The ceiling therefore uses the better
of the two oracle learners. On full data GBDT with LLM features can exceed the oracle (0.85 vs 0.84) because raw tool wear
carries part of the TWF signal, which the oracle excesses leave out.

{md(gl)}

{md(d[d['n'].isin([128, 512, L.N_FULL])])}

### Equivalent labels (prereg §7.5)

{md(eq)}

### Selection variant (prereg §7.6, LR; inner CV picks 4 of a sample's features)

{md(sel)}

## H2 · Mechanism recovery

![mechanism](../figures/fig2_mechanism_heatmap.png)

{md(mech_h2)}

Threshold fingerprint: 0 of 395 valid formulas (0 of 472 formulas) contain a generator constant (`reports/mechanism.md`).

## H3 · Counterfactual twin (Step 2.3)

Shift s = 0.10; HDF balance t = {rules['twin']['hdf_balance_t']:+.4f}; failure rate {rules['twin']['rate_original']:.4f} → {rules['twin']['rate_shifted']:.4f};
{rules['twin']['rows_relabelled']} rows change label. Details: `reports/counterfactual.md`.

![memorization](../figures/fig3_memorization.png)

{md(cf_main)}

## H4 · Shift L+M → H and block control (Step 2.4)

{md(sh_tab)}

Block split (UDI order) vs stratified, full training set:

{md(bk_tab)}

## Mode-wise recall (n = 512)

![mode recall](../figures/fig4_mode_recall.png)

## Phase 2 deliverables (guide §16.1)

- [x] Fixed test set and seed indices on disk (`splits/`)
- [x] Oracle, B0–B3, L1–L4 learning-curve table (`results/main.csv`, Fig. 1)
- [x] Contamination probe result (Step 1.4, `reports/probe.md`)
- [x] Mechanism heat map (Fig. 2, `reports/mechanism.md`)
- [x] Shifted-copy result (Fig. 3, `reports/counterfactual.md`)
- [x] Shift result with bootstrap CI (`reports/shift.md`)
- [x] Paired tests + Holm (`results/stats_pairs.csv`)
- [x] H1–H4 paragraph (`docs/step-2.5-results-reading.md`)
"""
    REPORT_PATH.write_text(text, encoding="utf-8")
    print("\n".join(v))
    print(md(h1))
    print(md(sec_sum))
    print(md(eq))
    print(md(sel))


if __name__ == "__main__":
    main()
