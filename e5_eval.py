"""Phase 4 · E5: parse, evaluate and test the new-law datasets (prereg A14).

Run from ml-lab-009 after e5_generate.py (both backends):   python3 e5_eval.py

Per dataset (archard, thermal, bearing):
  * parse the formulas with the Step 1.7 parser + A4 normalization, using the dataset's
    column names (N4 recovery for broken JSON answers);
  * fit B0, B1, B2, B3, oracle (true-threshold hinge excesses), FORM (threshold-free latent
    quantities) and L1-L3 of all eight LLMs, LR and GBDT, n = 64..512 x 20 seeds + full pool;
  * mechanism R(g) for the dataset's latent quantities, null = 20 B3 recipes;
  * E5-H1 (L1 - floor), E5-H2 (dG = G_new - G_AI4I, L1, GBDT, n = 512), E5-H4 (L1 - L3).
Thresholds are read from the git-ignored data/e5_secret/params.json and never printed.

Outputs: results/e5_parse.csv, results/e5_main.csv, results/e5_mechanism.csv,
results/e5_pairs.csv, results/e5_transfer.csv, reports/e5.md, figures/fig7_e5.png
"""

from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import baselines as bl
import e5_data as e5d
import lab009 as L
import llm_generate as g1
import parse_features as pf
import stats_report as sr
from e4_eval import ALL_MODELS

DATASETS = ("archard", "thermal", "bearing")
CONDS = ("L1", "L2", "L3")
FLOOR = {"LR": "B0", "GBDT": "B1"}
N_BOOT = 2000


def md(frame):
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}")) if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ parsing


def recover(model, tag, g):
    path = L.ROOT / "llm_cache" / f"fe_{g1.slug(model)}_{tag}_g{g}.json"
    text = json.loads(path.read_text("utf-8"))["response"]
    return [{"formula": f} for f in re.findall(r'"formula"\s*:\s*"([^"\n]*)"', text)[:8]]


def parse_sample(s, table):
    shown_to_col = {shown: col for col, shown in s["column_map"].items()}
    cols = list(shown_to_col)
    env = {shown: table[col].to_numpy(float) for shown, col in shown_to_col.items()}
    items, rules = s["features"], []
    if s["status"] not in ("ok", "extra_text"):
        items, rules = recover(s["model"], s["cache_tag"], s["gen_seed"]), ["N4"]
    values, recs = [], []
    for it in items[:8]:
        rec = {"raw": it["formula"], "valid": False, "reason": None, "fingerprint": False}
        try:
            norm, applied = pf.normalize(it["formula"])
            rec["normalized"], rec["rules"] = norm, applied + rules
            rec["constants"] = pf.constants_in(norm)
            expr = pf.parse_formula(norm, cols)
            values.append(pf.compute_column(expr, env, len(table)))
            rec["valid"] = True
        except pf.Reject as exc:
            rec["reason"] = exc.code
        recs.append(rec)
    x = np.column_stack(values) if values else np.empty((len(table), 0))
    return x, recs


# ------------------------------------------------------------------ fitting


def fit_matrix(label, llm, gen, x, y, test, cells):
    import warnings
    warnings.filterwarnings("ignore")
    rows = []
    for n, seed, tr in cells:
        for kind in ("LR", "GBDT"):
            r, _ = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
            rows.append({"condition": label, "llm_model": llm, "gen_seed": gen, "model": kind, "n": n, "seed": seed, **r})
    return rows


def fit_refs(raw, y, test, cells, ox, form):
    import warnings
    warnings.filterwarnings("ignore")
    cand, _ = bl.pairwise_candidates(raw)
    rows = []
    for n, seed, tr in cells:
        sel = bl.select_by_mutual_information(cand[tr], y[tr], seed)
        rx, _ = bl.random_features(raw, bl.random_recipe(seed))
        sets = {"B0": (raw, ("LR",)), "B1": (raw, ("GBDT",)), "B2": (np.column_stack([raw, cand[:, sel]]), ("LR", "GBDT")),
                "B3": (np.column_stack([raw, rx]), ("LR", "GBDT")), "oracle": (ox, ("LR", "GBDT")),
                "FORM": (np.column_stack([raw, form]), ("LR", "GBDT"))}
        for cond, (x, kinds) in sets.items():
            for kind in kinds:
                r, _ = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
                rows.append({"condition": cond, "llm_model": "", "gen_seed": -1, "model": kind, "n": n, "seed": seed, **r})
    return rows


# ------------------------------------------------------------------ G and transfer


def g_draws(m, llm, cond, kind, n, rng, boot=True):
    """Point G and crossed-bootstrap draws of G for one (model, condition) on one dataset frame."""
    def mat(c, l):
        s = m[(m["llm_model"] == l) & (m["condition"] == c) & (m["model"] == kind) & (m["n"] == n)]
        return s.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()
    c = mat(cond, llm)
    f = mat(FLOOR[kind], "")[:, 0]
    o_lr = m[(m["condition"] == "oracle") & (m["model"] == "LR") & (m["n"] == n)].sort_values("seed")["pr_auc"].to_numpy()
    o_gb = m[(m["condition"] == "oracle") & (m["model"] == "GBDT") & (m["n"] == n)].sort_values("seed")["pr_auc"].to_numpy()

    def g(si, ji):
        ce = max(o_lr[si].mean(), o_gb[si].mean())
        fl = f[si].mean()
        return (c[si][:, ji].mean() - fl) / (ce - fl)
    k, mm = c.shape
    point = g(np.arange(k), np.arange(mm))
    if not boot:
        return point, None
    return point, np.array([g(rng.integers(0, k, k), rng.integers(0, mm, mm)) for _ in range(N_BOOT)])


# ------------------------------------------------------------------ main


def main() -> None:
    params = json.loads((e5d.PARAMS).read_text("utf-8"))
    samples = {}
    for b in ("ollama", "api"):
        samples.update(json.loads((L.ROOT / "features" / f"formulas_e5_{b}.json").read_text("utf-8")))
    all_rows, parse_rows, mech_rows, frames = [], [], [], {}
    for ds in DATASETS:
        p = params[ds]
        data = pd.read_csv(e5d.SECRET / f"{ds}.csv")
        table = data[p["columns"]]
        raw = table.to_numpy(float)
        y = data["failure"].to_numpy(int)
        sp = json.loads((e5d.SECRET / f"{ds}_splits.json").read_text("utf-8"))
        test = np.asarray(sp["test_indices"])
        cells = [(int(k.split("|")[0]), int(k.split("|")[1]), np.asarray(v)) for k, v in sorted(sp["cells"].items())]
        cells.append((L.N_FULL, 0, np.asarray(sp["train_indices"])))
        lat = pd.DataFrame({k: np.asarray(v, float) for k, v in e5d.latents(ds, table, p).items()})
        ox = e5d.oracle_excess(ds, table, p)
        feats = {}
        for key, s in samples.items():
            if s["dataset"] != ds:
                continue
            x, recs = parse_sample(s, table)
            feats[(s["model"], s["condition"], s["gen_seed"])] = x
            consts = [c for r in recs if r["valid"] for c in r.get("constants", [])]
            thr = [float(v) for v in p["thresholds"].values()]
            parse_rows.append({"dataset": ds, "llm_model": s["model"], "condition": s["condition"], "gen_seed": s["gen_seed"],
                               "status": s["status"], "formulas": len(recs), "valid": int(sum(r["valid"] for r in recs)),
                               "reasons": ";".join(r["reason"] for r in recs if r["reason"]),
                               "threshold_hits": int(sum(any(np.isclose(c, t, rtol=0.02) for t in thr) for c in consts))})
            sc = L.mechanism_score(x, lat)
            mech_rows.append({"dataset": ds, "llm_model": s["model"], "condition": s["condition"], "gen_seed": s["gen_seed"],
                              **{f"R_{g}": sc[g][0] for g in lat.columns}})
        for seed in range(20):
            rx, _ = bl.random_features(raw, bl.random_recipe(seed))
            keep = [j for j in range(rx.shape[1]) if np.std(rx[:, j]) > 0]
            sc = L.mechanism_score(rx[:, keep], lat)
            mech_rows.append({"dataset": ds, "llm_model": "", "condition": "B3", "gen_seed": seed,
                              **{f"R_{g}": sc[g][0] for g in lat.columns}})
        sc = L.mechanism_score(lat.to_numpy(), lat)
        assert all(abs(v[0] - 1) < 1e-9 for v in sc.values())
        jobs = [delayed(fit_refs)(raw, y, test, cells, ox, lat.to_numpy())]
        jobs += [delayed(fit_matrix)(c, mdl, g, np.column_stack([raw, x]), y, test, cells) for (mdl, c, g), x in feats.items()]
        rows = [r for out in Parallel(n_jobs=-1)(jobs) for r in out]
        df = pd.DataFrame(rows).assign(dataset=ds)
        frames[ds] = df
        all_rows.append(df)
        print(ds, "fitted", len(df), flush=True)
    main_df = pd.concat(all_rows, ignore_index=True)
    main_df.to_csv(L.RESULTS_DIR / "e5_main.csv", index=False)
    parse_df = pd.DataFrame(parse_rows)
    parse_df.to_csv(L.RESULTS_DIR / "e5_parse.csv", index=False)
    mech = pd.DataFrame(mech_rows)
    mech.to_csv(L.RESULTS_DIR / "e5_mechanism.csv", index=False)

    # ---- pairs (E5-H1, E5-H4)
    pairs = []
    for ds, df in frames.items():
        sl = sr.seed_level(df)
        for llm in ALL_MODELS:
            for cond, against, fam in (("L1", "floor", "E5-H1 L1 vs floor"), ("L2", "floor", "L2 vs floor"),
                                       ("L3", "floor", "L3 vs floor"), ("L1", "L3", "E5-H4 L1 vs L3")):
                for r in sr.family(df, sl, llm, cond, against, fam):
                    pairs.append({"dataset": ds, **r})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm_3ds"] = np.nan  # E5-H1 family: 3 datasets x 4 n x 2 learners per model
    for llm in ALL_MODELS:
        idx = pairs[(pairs["family"] == "E5-H1 L1 vs floor") & (pairs["llm_model"] == llm)].index
        pairs.loc[idx, "p_holm_3ds"] = L.holm(pairs.loc[idx, "p_wilcoxon"])
    pairs.to_csv(L.RESULTS_DIR / "e5_pairs.csv", index=False)

    # ---- transfer (E5-H2)
    ai = pd.concat([pd.read_csv(L.RESULTS_DIR / "main.csv"), pd.read_csv(L.RESULTS_DIR / "e4_main.csv")], ignore_index=True)
    ai["llm_model"] = ai["llm_model"].fillna("")
    ai["gen_seed"] = ai["gen_seed"].fillna(-1)
    rng = np.random.default_rng(3)
    tr_rows = []
    for llm in ALL_MODELS:
        g_ai, d_ai = g_draws(ai, llm, "L1", "GBDT", 512, rng)
        block = []
        for ds, df in frames.items():
            g_new, d_new = g_draws(df, llm, "L1", "GBDT", 512, rng)
            dd = d_new - d_ai
            block.append({"llm_model": llm, "dataset": ds, "G_AI4I": g_ai, "G_new": g_new, "dG": g_new - g_ai,
                          "lo": float(np.percentile(dd, 2.5)), "hi": float(np.percentile(dd, 97.5)), "p_boot": L.bootstrap_p(dd)})
        for r, ph in zip(block, L.holm([b["p_boot"] for b in block])):
            r["p_holm"] = ph
        tr_rows += block
    transfer = pd.DataFrame(tr_rows)
    # FORM and B2/B3 G per dataset (reference)
    ref_g = []
    for ds, df in list(frames.items()) + [("AI4I", ai)]:
        means = df.groupby(["llm_model", "condition", "model", "n"])["pr_auc"].mean()
        ce = max(means[("", "oracle", "LR", 512)], means[("", "oracle", "GBDT", 512)])
        fl = means[("", "B1", "GBDT", 512)]
        row = {"dataset": ds, "floor B1": fl, "ceiling": ce}
        for c in ("B2", "B3", "FORM"):
            if ("", c, "GBDT", 512) in means:
                row[f"G {c}"] = (means[("", c, "GBDT", 512)] - fl) / (ce - fl)
        ref_g.append(row)
    ref_g = pd.DataFrame(ref_g)
    transfer.to_csv(L.RESULTS_DIR / "e5_transfer.csv", index=False)

    # ---- figure
    fig, ax = plt.subplots(figsize=(13, 4.8))
    x = np.arange(len(ALL_MODELS))
    names = ["AI4I"] + list(DATASETS)
    for j, ds in enumerate(names):
        vals = [transfer[(transfer["llm_model"] == m) & (transfer["dataset"] == DATASETS[0])]["G_AI4I"].iloc[0] if ds == "AI4I"
                else transfer[(transfer["llm_model"] == m) & (transfer["dataset"] == ds)]["G_new"].iloc[0] for m in ALL_MODELS]
        ax.bar(x + (j - 1.5) * 0.2, vals, 0.2, label=ds)
    for j, ds in enumerate(names):
        r = ref_g[ref_g["dataset"] == ds]
        if len(r) and "G FORM" in r and not np.isnan(r["G FORM"].iloc[0]):
            ax.axhline(r["G FORM"].iloc[0], color=f"C{j}", ls="--", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.split("/")[-1] for m in ALL_MODELS], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("normalized gain G of L1 (GBDT, n = 512)")
    ax.set_title("Fig. 7 · Same protocol on AI4I and three unpublished laws (dashed: FORM, the exact threshold-free forms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(L.FIGURES_DIR / "fig7_e5.png", dpi=150)
    plt.close(fig)

    # ---- report
    pq = parse_df.groupby(["dataset", "llm_model"]).agg(answers=("status", "size"),
                                                         broken_json=("status", lambda s: int((~s.isin(["ok", "extra_text"])).sum())),
                                                         formulas=("formulas", "sum"), valid=("valid", "sum"),
                                                         threshold_hits=("threshold_hits", "sum")).reset_index()
    pq["invalid_rate"] = 1 - pq["valid"] / pq["formulas"]
    curve = main_df[main_df["n"].isin([128, 512, L.N_FULL])].groupby(["dataset", "model", "llm_model", "condition", "n"])["pr_auc"].mean().unstack("n").reset_index()
    h1 = pairs[pairs["family"] == "E5-H1 L1 vs floor"]
    h1t = h1[h1["n"] == 512][["dataset", "llm_model", "model", "mean", "lo", "hi", "p_holm_3ds", "boot_lo", "boot_hi"]]
    h4 = pairs[(pairs["family"] == "E5-H4 L1 vs L3") & (pairs["n"] == 512)][["dataset", "llm_model", "model", "mean", "lo", "hi", "p_holm"]]
    mrows = []
    for ds in DATASETS:
        sub = mech[mech["dataset"] == ds].dropna(axis=1, how="all")
        rc = [c for c in sub.columns if c.startswith("R_")]
        p95 = {c: float(np.percentile(sub[sub["condition"] == "B3"][c], 95)) for c in rc}
        for (llm, cond), g in sub[sub["condition"] != "B3"].groupby(["llm_model", "condition"]):
            mrows.append({"dataset": ds, "llm_model": llm, "condition": cond,
                          **{c[2:]: f"{g[c].mean():.2f} ({int(((g[c] >= 0.95) & (g[c] > p95[c])).sum())}/5)" for c in rc}})
        mrows.append({"dataset": ds, "llm_model": "B3 p95", "condition": "", **{c[2:]: f"{p95[c]:.2f}" for c in rc}})
    mt = pd.DataFrame(mrows).fillna("")
    (L.REPORTS_DIR / "e5.md").write_text(f"""# Phase 4 · E5: three unpublished laws

Produced by `e5_eval.py`. Design: `docs/phase4-e5-design.md` (prereg A14). Thresholds are not shown (secret until publication).

## Generation and parse quality

{md(pq)}

`threshold_hits` = valid-formula constants within 2 % of a secret threshold (chance hits are possible; they cannot be recall).

## Mean PR-AUC (n = 128, 512, full)

{md(curve)}

## E5-H2 · Transfer: G_new − G_AI4I (L1, GBDT, n = 512; crossed bootstrap; Holm over 3 datasets per model)

![e5](../figures/fig7_e5.png)

{md(transfer)}

Reference G per dataset (GBDT, n = 512):

{md(ref_g)}

## E5-H1 · L1 − floor at n = 512 (Holm over 3 datasets × 4 n × 2 learners per model; full table in results/e5_pairs.csv)

{md(h1t)}

## E5-H3 · Mechanism (mean R; found count vs the dataset's B3 p95, strict rule)

{md(mt)}

## E5-H4 · L1 − L3 at n = 512 (Holm within each family of 8)

{md(h4)}
""", encoding="utf-8")
    print((L.REPORTS_DIR / "e5.md").read_text("utf-8")[:15000])


if __name__ == "__main__":
    main()
