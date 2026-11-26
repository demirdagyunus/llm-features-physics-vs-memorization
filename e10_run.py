"""Phase 4 · E10: generation and evaluation of the Turkish prompts (prereg A17).

Run from ml-lab-009:
    python3 e10_run.py --backend ollama | --backend api    # generation
    python3 e10_run.py --eval                               # parse, evaluate, report

Generation: same settings as Step 1.6 (local) and A13 (API); cache
llm_cache/fe_<slug>_L<k>tr_g<seed>.json. Evaluation: parse_features.process_sample
(A4 parser), run_main.run_sample, mechanism R, and Lk-TR - Lk-EN comparisons.
Outputs: features/formulas_e10.json (+ per-backend), features/parsed_e10.json,
results/e10_main.csv, results/e10_pairs.csv, results/e10_mechanism.csv, reports/e10.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import e4_generate as e4g
import lab009 as L
import llm_generate as g1
import parse_features as pf
import run_main
import stats_report as sr
from e4_eval import ALL_MODELS

ROOT = Path(__file__).resolve().parent
RENDERED = ROOT / "prompts" / "rendered_e10"
MANIFEST = ROOT / "prompts" / "manifest_e10.json"
CONDS = ("L1tr", "L2tr", "L3tr", "L4tr")
Q = ["P", "abs_log_P_P0", "S_norm", "dT"]


def load(cond, g, manifest):
    p = json.loads((RENDERED / f"{cond}_g{g}.json").read_text("utf-8"))
    d = g1.sha(p["system"] + "\n\n" + p["user"])
    if d != p["sha256"] or d != manifest["rendered"][f"{cond}_g{g}"]:
        raise AssertionError(f"{cond}_g{g}: prompt does not match manifest_e10.json")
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
                p = load(cond, g, manifest)
                if backend == "ollama":
                    rec = g1.cached_answer(model, cond, g, p, info)
                else:
                    msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
                    rec = e4g.call(key, e4g.CACHE / f"fe_{g1.slug(model)}_{cond}_g{g}.json", model, msgs, g,
                                   {"condition": cond, "gen_seed": g, "prompt_sha256": p["sha256"]})
                ex = g1.extract(rec["response"])
                out[f"{model}|{cond}|{g}"] = {"model": model, "condition": cond, "gen_seed": g, "column_map": p["column_map"],
                                              "status": ex["status"], "features": ex["features"]}
        print(model, "done", flush=True)
    if backend == "api":
        print(f"usage this run: {e4g.usage(key) - start:.3f} USD")
    (ROOT / "features" / f"formulas_e10_{backend}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def md(frame):
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}")) if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


def evaluate() -> None:
    data = L.load_real()
    samples = {}
    for b in ("ollama", "api"):
        samples.update(json.loads((ROOT / "features" / f"formulas_e10_{b}.json").read_text("utf-8")))
    results, feats = [], {}
    for key in sorted(samples):
        res, frame = pf.process_sample(key, samples[key], data["table"])
        frame.to_csv(ROOT / res["feature_file"], index=False, float_format="%.10g")
        results.append(res)
        feats[L.sample_key(res["model"], res["condition"], res["gen_seed"])] = frame.to_numpy(float).reshape(len(frame), frame.shape[1])
    (ROOT / "features" / "parsed_e10.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    out = Parallel(n_jobs=-1)(delayed(run_main.run_sample)(k, v, data) for k, v in sorted(feats.items()))
    new = pd.DataFrame([r for rows, _ in out for r in rows])
    new.to_csv(L.RESULTS_DIR / "e10_main.csv", index=False)

    lat = L.latent(data["table"])
    mrows = []
    for r in results:
        x = feats[L.sample_key(r["model"], r["condition"], r["gen_seed"])]
        sc = L.mechanism_score(x, lat)
        valid = [f for f in r["formulas"] if f["valid"]]
        mrows.append({"llm_model": r["model"], "condition": r["condition"], "gen_seed": r["gen_seed"],
                      "formulas": len(r["formulas"]), "valid": len(valid), "fp_valid": sum(f["fingerprint"] for f in valid),
                      **{f"R_{g}": sc[g][0] for g in Q}})
    mech = pd.DataFrame(mrows)
    mech.to_csv(L.RESULTS_DIR / "e10_mechanism.csv", index=False)

    m = pd.concat([pd.read_csv(L.RESULTS_DIR / "main.csv"), pd.read_csv(L.RESULTS_DIR / "e4_main.csv"), new], ignore_index=True)
    m["llm_model"] = m["llm_model"].fillna("")
    sl = sr.seed_level(m)
    pairs = []
    for llm in ALL_MODELS:
        for k in range(1, 5):
            pairs += sr.family(m, sl, llm, f"L{k}tr", f"L{k}", f"L{k}tr - L{k}")
            pairs += sr.family(m, sl, llm, f"L{k}tr", "floor", f"L{k}tr - floor")
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(L.RESULTS_DIR / "e10_pairs.csv", index=False)

    means = m.groupby(["llm_model", "condition", "model", "n"])["pr_auc"].mean()
    comp = []
    for llm in ALL_MODELS:
        for k in range(1, 5):
            for kind in ("LR", "GBDT"):
                fl = means[("", "B0" if kind == "LR" else "B1", kind, 512)]
                p = pairs[(pairs["family"] == f"L{k}tr - L{k}") & (pairs["llm_model"] == llm) & (pairs["model"] == kind)]
                comp.append({"llm_model": llm, "condition": f"L{k}", "model": kind,
                             "EN gain n=512": means[(llm, f"L{k}", kind, 512)] - fl,
                             "TR gain n=512": means[(llm, f"L{k}tr", kind, 512)] - fl,
                             "TR - EN n=64/128/256/512": " / ".join(f"{v:+.3f}" for v in p.sort_values("n")["mean"]),
                             "Holm-sig n (Wilcoxon)": ",".join(map(str, p[p["p_holm"] < 0.05]["n"])) or "-",
                             "Holm-sig n (crossed boot)": ",".join(map(str, p[p["p_boot_holm"] < 0.05]["n"])) or "-"})
    comp = pd.DataFrame(comp)
    en_mech = pd.concat([pd.read_csv(L.RESULTS_DIR / "mechanism.csv"), pd.read_csv(L.RESULTS_DIR / "e4_mechanism.csv")])
    en_mech = en_mech[en_mech["llm_model"].isin(ALL_MODELS)]
    mt = pd.concat([en_mech.assign(lang="EN"), mech.assign(lang="TR", condition=mech["condition"].str[:2])])
    mt = mt.groupby(["llm_model", "condition", "lang"])[[f"R_{g}" for g in Q]].mean().unstack("lang")
    mt.columns = [f"{a[2:]} {b}" for a, b in mt.columns]
    mt = mt.reset_index()
    qual = mech.groupby(["llm_model", "condition"]).agg(formulas=("formulas", "sum"), valid=("valid", "sum"),
                                                         fingerprint=("fp_valid", "sum")).reset_index()
    qual["invalid_rate"] = 1 - qual["valid"] / qual["formulas"]
    agg = comp.groupby("model")[["EN gain n=512", "TR gain n=512"]].mean().reset_index()
    (L.REPORTS_DIR / "e10.md").write_text(f"""# Phase 4 · E10: Turkish prompts

Produced by `e10_run.py --eval`. Design: `docs/phase4-e10-design.md` (prereg A17, exploratory).

## Parse quality and fingerprint

{md(qual)}

## Gain over the floor at n = 512 and TR − EN (paired over 20 seeds; Holm over 4 n × 2 learners per condition)

{md(comp)}

Mean over models and conditions:

{md(agg)}

## Mechanism R, EN vs TR (mean over 5 samples)

{md(mt)}
""", encoding="utf-8")
    print((L.REPORTS_DIR / "e10.md").read_text("utf-8")[:9000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("ollama", "api"))
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    evaluate() if a.eval else generate(a.backend)


if __name__ == "__main__":
    main()
