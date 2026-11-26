"""Phase 4 · E9: LLM generation and evaluation on NASA C-MAPSS FD001 (prereg A18).

Run from ml-lab-009:
    python3 e9_run.py --backend ollama | --backend api
    python3 e9_run.py --eval

Outputs:
    llm_cache/fe_<slug>_e9-<cond>_g<seed>.json
    features/formulas_e9_{ollama,api}.json, results/e9_parse.csv
    results/e9_main.csv, results/e9_pairs.csv, reports/e9.md
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif

import baselines as bl
import e4_generate as e4g
import e9_prepare as e9p
import lab009 as L
import llm_generate as g1
import parse_features as pf
import stats_report as sr
from e4_eval import ALL_MODELS

ROOT = Path(__file__).resolve().parent
RENDERED = e9p.OUT_PROMPTS
MANIFEST = e9p.MANIFEST
CONDS = e9p.CONDS
COLS = e9p.COLS
FLOOR = {"LR": "B0", "GBDT": "B1"}


def load_prompt(cond: str, g: int, manifest: dict) -> dict:
    p = json.loads((RENDERED / f"{cond}_g{g}.json").read_text("utf-8"))
    d = g1.sha(p["system"] + "\n\n" + p["user"])
    if d != p["sha256"] or d != manifest["rendered"][f"{cond}_g{g}"]:
        raise AssertionError(f"{cond}_g{g}: prompt does not match manifest_e9.json")
    return p


def generate(backend: str) -> None:
    manifest = json.loads(MANIFEST.read_text("utf-8"))
    if backend == "ollama":
        installed = g1.installed_digests()
        models = {m: g1.check_model(m, installed) for m in g1.PINNED}
    else:
        key = e4g.api_key()
        start = e4g.usage(key)
        models = {m: None for m in e4g.MODELS}
    out = {}
    for model, info in models.items():
        for cond in CONDS:
            for g in g1.GEN_SEEDS:
                p = load_prompt(cond, g, manifest)
                tag = f"e9-{cond}"
                if backend == "ollama":
                    rec = g1.cached_answer(model, tag, g, p, info)
                else:
                    msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
                    rec = e4g.call(key, e4g.CACHE / f"fe_{g1.slug(model)}_{tag}_g{g}.json", model, msgs, g,
                                   {"condition": tag, "gen_seed": g, "prompt_sha256": p["sha256"]})
                ex = g1.extract(rec["response"])
                out[f"{model}|{cond}|{g}"] = {"model": model, "condition": cond, "gen_seed": g,
                                              "column_map": p["column_map"], "status": ex["status"],
                                              "features": ex["features"], "cache_tag": tag}
        print(model, "done", flush=True)
    if backend == "api":
        print(f"usage this run: {e4g.usage(key) - start:.3f} USD")
    (ROOT / "features" / f"formulas_e9_{backend}.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
    )


# ------------------------------------------------------------------ features


def expert_features(df: pd.DataFrame) -> np.ndarray:
    t24, t30, t50 = df["T24_R"].to_numpy(float), df["T30_R"].to_numpy(float), df["T50_R"].to_numpy(float)
    p30, ps30 = df["P30_psia"].to_numpy(float), df["Ps30_psia"].to_numpy(float)
    nf, nc = df["Nf_rpm"].to_numpy(float), df["Nc_rpm"].to_numpy(float)
    phi = df["phi_pps_psi"].to_numpy(float)
    return np.column_stack([
        t30 - t24,
        bl.safe_divide(t30, t24),
        bl.safe_divide(t50, t30),
        bl.safe_divide(p30, t30),
        bl.safe_divide(ps30, p30),
        bl.safe_divide(nc, nf),
        phi * ps30,
    ])


def pairwise_candidates(raw: np.ndarray) -> np.ndarray:
    p = raw.shape[1]
    cols = [raw[:, i] * raw[:, j] for i, j in combinations(range(p), 2)]
    cols += [bl.safe_divide(raw[:, i], raw[:, j]) for i, j in permutations(range(p), 2)]
    return np.column_stack(cols)


def random_features(raw: np.ndarray, seed: int, k: int = 8) -> np.ndarray:
    rng = np.random.default_rng([3, seed])
    p = raw.shape[1]
    cols = []
    for _ in range(k):
        i, j = rng.choice(p, size=2, replace=False)
        op = bl.RANDOM_OPS[int(rng.integers(len(bl.RANDOM_OPS)))]
        cols.append(bl.apply_op(op, raw[:, int(i)], raw[:, int(j)]))
    return np.column_stack(cols)


def recover(model: str, tag: str, g: int) -> list[dict]:
    path = ROOT / "llm_cache" / f"fe_{g1.slug(model)}_{tag}_g{g}.json"
    text = json.loads(path.read_text("utf-8"))["response"]
    return [{"formula": f} for f in re.findall(r'"formula"\s*:\s*"([^"\n]*)"', text)[:8]]


def parse_sample(s: dict, table: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    shown_to_col = {shown: col for col, shown in s["column_map"].items()}
    cols = list(shown_to_col)
    env = {shown: table[col].to_numpy(float) for shown, col in shown_to_col.items()}
    items = s["features"] if s["status"] in ("ok", "extra_text") else recover(s["model"], s["cache_tag"], s["gen_seed"])
    values, recs = [], []
    for it in items[:8]:
        rec = {"raw": it["formula"], "valid": False, "reason": None}
        try:
            norm, _ = pf.normalize(it["formula"])
            expr = pf.parse_formula(norm, cols)
            values.append(pf.compute_column(expr, env, len(table)))
            rec["valid"] = True
        except pf.Reject as exc:
            rec["reason"] = exc.code
        recs.append(rec)
    x = np.column_stack(values) if values else np.empty((len(table), 0))
    return x, recs


def fit_matrix(label, llm, gen, x, y, test, cells):
    import warnings
    warnings.filterwarnings("ignore")
    rows = []
    for n, seed, tr in cells:
        for kind in ("LR", "GBDT"):
            r, _ = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
            rows.append({"condition": label, "llm_model": llm, "gen_seed": gen, "model": kind, "n": n, "seed": seed, **r})
    return rows


def fit_refs(raw, exp, y, test, cells):
    import warnings
    warnings.filterwarnings("ignore")
    cand = pairwise_candidates(raw)
    rows = []
    for n, seed, tr in cells:
        mi = mutual_info_classif(cand[tr], y[tr], random_state=seed)
        sel = np.sort(np.argsort(-mi, kind="stable")[:8])
        rx = random_features(raw, seed)
        sets = {
            "B0": (raw, ("LR",)),
            "B1": (raw, ("GBDT",)),
            "B2": (np.column_stack([raw, cand[:, sel]]), ("LR", "GBDT")),
            "B3": (np.column_stack([raw, rx]), ("LR", "GBDT")),
            "EXPERT": (np.column_stack([raw, exp]), ("LR", "GBDT")),
        }
        for cond, (x, kinds) in sets.items():
            for kind in kinds:
                r, _ = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
                rows.append({"condition": cond, "llm_model": "", "gen_seed": -1, "model": kind, "n": n, "seed": seed, **r})
    return rows


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}")) if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


def evaluate() -> None:
    df = pd.read_csv(e9p.OUT_CSV)
    sp = json.loads(e9p.OUT_SPLITS.read_text("utf-8"))
    table = df[COLS]
    raw = table.to_numpy(float)
    exp = expert_features(df)
    y = df["failure"].to_numpy(int)
    test = np.asarray(sp["test_indices"])
    n_full = len(sp["train_indices"])
    cells = [(int(k.split("|")[0]), int(k.split("|")[1]), np.asarray(v)) for k, v in sorted(sp["cells"].items())]
    cells.append((n_full, 0, np.asarray(sp["train_indices"])))

    samples = {}
    for b in ("ollama", "api"):
        samples.update(json.loads((ROOT / "features" / f"formulas_e9_{b}.json").read_text("utf-8")))
    feats, parse_rows = {}, []
    for key, s in sorted(samples.items()):
        x, recs = parse_sample(s, table)
        feats[(s["model"], s["condition"], s["gen_seed"])] = x
        parse_rows.append({"llm_model": s["model"], "condition": s["condition"], "gen_seed": s["gen_seed"],
                           "status": s["status"], "formulas": len(recs), "valid": int(sum(r["valid"] for r in recs)),
                           "reasons": ";".join(r["reason"] for r in recs if r["reason"])})
    parse_df = pd.DataFrame(parse_rows)
    parse_df.to_csv(L.RESULTS_DIR / "e9_parse.csv", index=False)

    jobs = [delayed(fit_refs)(raw, exp, y, test, cells)]
    jobs += [delayed(fit_matrix)(c, mdl, g, np.column_stack([raw, x]), y, test, cells) for (mdl, c, g), x in feats.items()]
    main_df = pd.DataFrame([r for out in Parallel(n_jobs=-1)(jobs) for r in out])
    main_df.to_csv(L.RESULTS_DIR / "e9_main.csv", index=False)

    sl = sr.seed_level(main_df)
    pairs = []
    # EXPERT vs floor
    exp_rows = []
    for kind in ("LR", "GBDT"):
        for n in e9p.SIZES:
            a = sr.vec(sl, "", "EXPERT", kind, n)
            b = sr.vec(sl, "", FLOOR[kind], kind, n)
            exp_rows.append({"family": "EXPERT - floor", "llm_model": "", "condition": "EXPERT",
                             "against": FLOOR[kind], "model": kind, "n": n, **L.paired_summary(a, b),
                             "boot_lo": np.nan, "boot_hi": np.nan, "p_boot": np.nan})
    for r, ph in zip(exp_rows, L.holm([r["p_wilcoxon"] for r in exp_rows])):
        r["p_holm"], r["p_boot_holm"] = ph, np.nan
    pairs += exp_rows
    for llm in ALL_MODELS:
        for cond, against, fam in (
            ("L1", "floor", "L1 - floor"), ("L2", "floor", "L2 - floor"), ("L3", "floor", "L3 - floor"),
            ("L2", "B2", "L2 - B2"), ("L2", "B3", "L2 - B3"), ("L1", "L3", "L1 - L3"),
        ):
            pairs += sr.family(main_df, sl, llm, cond, against, fam)
        # L2 - EXPERT
        rows_e = []
        for kind in ("LR", "GBDT"):
            for n in e9p.SIZES:
                a = sr.vec(sl, llm, "L2", kind, n)
                b = sr.vec(sl, "", "EXPERT", kind, n)
                mat = sr.sample_matrix(main_df, llm, "L2", kind, n)
                boot = L.hierarchical_bootstrap(mat, b)
                rows_e.append({"family": "L2 - EXPERT", "llm_model": llm, "condition": "L2", "against": "EXPERT",
                               "model": kind, "n": n, **L.paired_summary(a, b),
                               "boot_lo": float(np.percentile(boot, 2.5)), "boot_hi": float(np.percentile(boot, 97.5)),
                               "p_boot": L.bootstrap_p(boot)})
        for r, ph, pbh in zip(rows_e, L.holm([r["p_wilcoxon"] for r in rows_e]), L.holm([r["p_boot"] for r in rows_e])):
            r["p_holm"], r["p_boot_holm"] = ph, pbh
        pairs += rows_e
    pairs_df = pd.DataFrame(pairs)
    pairs_df.to_csv(L.RESULTS_DIR / "e9_pairs.csv", index=False)

    pq = parse_df.groupby(["llm_model", "condition"]).agg(
        formulas=("formulas", "sum"), valid=("valid", "sum"),
        broken_json=("status", lambda s: int((~s.isin(["ok", "extra_text"])).sum())),
    ).reset_index()
    pq["invalid_rate"] = 1 - pq["valid"] / pq["formulas"]
    curve = main_df.groupby(["model", "llm_model", "condition", "n"])["pr_auc"].mean().unstack("n").reset_index()
    p512 = pairs_df[pairs_df["n"] == 512][["family", "llm_model", "model", "mean", "lo", "hi", "p_holm", "boot_lo", "boot_hi", "p_boot_holm"]]
    (L.REPORTS_DIR / "e9.md").write_text(f"""# Phase 4 · E9: external validity on NASA C-MAPSS FD001

Produced by `e9_run.py --eval`. Design: `docs/phase4-e9-design.md` (prereg A18, exploratory).
Group split by engine unit: 70 train engines ({sp['train_rows']} rows, {sp['train_positives']} positives), 30 test engines ({sp['test_rows']} rows, {sp['test_positives']} positives). Target: RUL ≤ 10.

## Parse quality

{md(pq)}

## Mean PR-AUC (n = 64…512 over 20 seeds; full = {n_full} rows)

{md(curve)}

## Paired comparisons at n = 512 (Holm over 4 n × 2 learners per family; crossed bootstrap A10)

{md(p512)}
""", encoding="utf-8")
    print((L.REPORTS_DIR / "e9.md").read_text("utf-8")[:10000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("ollama", "api"))
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    evaluate() if a.eval else generate(a.backend)


if __name__ == "__main__":
    main()
