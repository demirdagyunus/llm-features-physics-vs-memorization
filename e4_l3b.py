"""Phase 4 · L3b (rescaled anonymous columns) for the five API models (prereg A19, exploratory).

Run from ml-lab-009 (generation needs network and ml-lab-009/.env):

    python3 e4_l3b.py            # generate (cached) + evaluate

Design: docs/phase4-l3b-api-design.md. Prompts: prompts/rendered_phase3/L3b_g*.json,
checked against prompts/manifest_phase3.json; API settings of A13 (e4_generate.call).
Parse and evaluation as phase3_eval.py (features on the scaled columns; run_main.run_sample).

Outputs: llm_cache/fe_<slug>_L3b_g<seed>.json, features/formulas_e4_l3b.json,
features/parsed_e4_l3b.json, results/e4_l3b_main.csv, results/e4_l3b_pairs.csv,
results/e4_l3b_mechanism.csv, reports/e4_l3b.md
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import e4_generate as e4g
import lab009 as L
import llm_generate as g1
import parse_features as pf
import run_main

RENDERED = L.ROOT / "prompts" / "rendered_phase3"
MANIFEST = L.ROOT / "prompts" / "manifest_phase3.json"
FORMULAS = L.ROOT / "features" / "formulas_e4_l3b.json"
PARSED = L.ROOT / "features" / "parsed_e4_l3b.json"
MAIN = L.RESULTS_DIR / "e4_l3b_main.csv"
PAIRS = L.RESULTS_DIR / "e4_l3b_pairs.csv"
MECH = L.RESULTS_DIR / "e4_l3b_mechanism.csv"
REPORT = L.REPORTS_DIR / "e4_l3b.md"
MODELS = tuple(e4g.MODELS)
FLOOR = {"LR": "B0", "GBDT": "B1"}
Q = ["P", "abs_log_P_P0", "S_norm", "dT"]
NAMES = re.compile(r"temperat|kelvin|\brpm\b|rotation|speed|torque|power|wear|ai4i|milling|machin|thermal|heat", re.I)


def generate() -> list[dict]:
    key = e4g.api_key()
    start = e4g.usage(key)
    manifest = json.loads(MANIFEST.read_text("utf-8"))
    out, rows = {}, []
    for model in MODELS:
        s = g1.slug(model)
        for seed in g1.GEN_SEEDS:
            prompt = json.loads((RENDERED / f"L3b_g{seed}.json").read_text("utf-8"))
            digest = g1.sha(prompt["system"] + "\n\n" + prompt["user"])
            if digest != prompt["sha256"] or digest != manifest["rendered"][f"L3b_g{seed}"]:
                raise AssertionError(f"L3b_g{seed}: prompt does not match manifest_phase3.json")
            msgs = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": prompt["user"]}]
            rec = e4g.call(key, L.ROOT / "llm_cache" / f"fe_{s}_L3b_g{seed}.json", model, msgs, seed,
                           {"condition": "L3b", "gen_seed": seed, "prompt_sha256": digest})
            ex = g1.extract(rec["response"])
            out[f"{model}|L3b|{seed}"] = {"model": model, "condition": "L3b", "gen_seed": seed,
                                          "column_map": prompt["column_map"], "scale": prompt["scale"],
                                          "status": ex["status"], "features": ex["features"]}
            rows.append({"model": model, "gen_seed": seed, "status": ex["status"], "n_formulas": len(ex["features"]),
                         "finish_reason": rec["finish_reason"], "provider": rec["provider"],
                         "cost": (rec.get("usage") or {}).get("cost"),
                         "names_quantity": ";".join(sorted({m.group(0).lower() for m in NAMES.finditer(rec["response"])}))})
        print(model, "done", flush=True)
        if e4g.usage(key) - start > e4g.COST_GUARD_USD:
            raise RuntimeError("cost guard reached")
    FORMULAS.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"usage this run: {e4g.usage(key) - start:.3f} USD")
    return rows


def parse(table):
    samples = json.loads(FORMULAS.read_text("utf-8"))
    results = []
    for key in sorted(samples):
        s = samples[key]
        tab = table.copy()
        for ident, c in s["scale"].items():
            tab[ident] = table[ident] * c
        res, frame = pf.process_sample(key, s, tab)
        frame.to_csv(L.ROOT / res["feature_file"], index=False, float_format="%.10g")
        results.append(res)
    PARSED.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def md(frame):
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(
            ("" if np.isnan(v) else (f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.3f}")) if isinstance(v, (float, np.floating)) else str(v)
            for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    gen = pd.DataFrame(generate())
    data = L.load_real()
    results = parse(data["table"])
    feats = {}
    for r in results:
        fr = pd.read_csv(L.ROOT / r["feature_file"])
        feats[L.sample_key(r["model"], r["condition"], r["gen_seed"])] = fr.to_numpy(float).reshape(len(fr), fr.shape[1])
    out = Parallel(n_jobs=-1)(delayed(run_main.run_sample)(k, v, data) for k, v in sorted(feats.items()))
    new = pd.DataFrame([r for rows, _ in out for r in rows])
    new.to_csv(MAIN, index=False)

    lat = L.latent(data["table"])
    mech = []
    for r in results:
        x = feats[L.sample_key(r["model"], r["condition"], r["gen_seed"])]
        sc = L.mechanism_score(x, lat)
        n_valid = sum(f["valid"] for f in r["formulas"])
        mech.append({"llm_model": r["model"], "condition": "L3b", "gen_seed": r["gen_seed"], "valid": n_valid,
                     "formulas": len(r["formulas"]), **{f"R_{g}": sc[g][0] for g in Q}})
    old_mech = pd.read_csv(L.RESULTS_DIR / "e4_mechanism.csv")
    old_mech = old_mech[old_mech["condition"] == "L3"][["llm_model", "condition", "gen_seed"] + [f"R_{g}" for g in Q]]
    mech = pd.concat([old_mech, pd.DataFrame(mech)], ignore_index=True)
    mech.to_csv(MECH, index=False)

    allm = pd.concat([pd.read_csv(L.RESULTS_DIR / "main.csv"), pd.read_csv(L.RESULTS_DIR / "e4_main.csv"), new],
                     ignore_index=True)
    allm["llm_model"] = allm["llm_model"].fillna("")
    sl = allm.groupby(["llm_model", "condition", "model", "n", "seed"], as_index=False)["pr_auc"].mean()

    def vec(llm, cond, kind, n):
        s = sl[(sl["llm_model"] == llm) & (sl["condition"] == cond) & (sl["model"] == kind) & (sl["n"] == n)]
        return s.sort_values("seed")["pr_auc"].to_numpy()

    def mat(llm, cond, kind, n):
        s = allm[(allm["llm_model"] == llm) & (allm["condition"] == cond) & (allm["model"] == kind) & (allm["n"] == n)]
        return s.pivot_table(index="seed", columns="gen_seed", values="pr_auc").sort_index().to_numpy()

    pairs = []
    for llm in MODELS:
        for fam, other in (("L3b - L3", "L3"), ("L3b - floor", None)):
            rows_f = []
            for kind in ("LR", "GBDT"):
                for n in L.SIZES:
                    a = vec(llm, "L3b", kind, n)
                    b = vec("", FLOOR[kind], kind, n) if other is None else vec(llm, other, kind, n)
                    if other is None:
                        boot = L.hierarchical_bootstrap(mat(llm, "L3b", kind, n), b)
                    else:
                        rng = np.random.default_rng(0)
                        ma, mb = mat(llm, "L3b", kind, n), mat(llm, other, kind, n)
                        boot = [(ma[si][:, rng.integers(0, ma.shape[1], ma.shape[1])].mean(axis=1)
                                 - mb[si][:, rng.integers(0, mb.shape[1], mb.shape[1])].mean(axis=1)).mean()
                                for si in (rng.integers(0, 20, 20) for _ in range(2000))]
                    rows_f.append({"family": fam, "llm_model": llm, "model": kind, "n": n, **L.paired_summary(a, b),
                                   "boot_lo": float(np.percentile(boot, 2.5)), "boot_hi": float(np.percentile(boot, 97.5)),
                                   "p_boot": L.bootstrap_p(boot)})
            for r, p, pb in zip(rows_f, L.holm([r["p_wilcoxon"] for r in rows_f]), L.holm([r["p_boot"] for r in rows_f])):
                r["p_holm"], r["p_boot_holm"] = p, pb
            pairs += rows_f
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(PAIRS, index=False)

    curve = allm[allm["llm_model"].isin(MODELS) & allm["condition"].isin(["L1", "L3", "L3b"])].groupby(
        ["model", "llm_model", "condition", "n"])["pr_auc"].mean().unstack("n").reset_index()
    mt = mech.groupby(["llm_model", "condition"])[[f"R_{g}" for g in Q]].mean().reset_index()
    REPORT.write_text(f"""# Phase 4 · L3b for the five API models (prereg A19, exploratory)

Produced by `e4_l3b.py`. Design: `docs/phase4-l3b-api-design.md`.

## Generation (names_quantity = physical words or dataset names in the answer text)

{md(gen)}

## Mean PR-AUC

{md(curve)}

## Paired comparisons (20 seeds; Holm within each family of 8; bootstrap = crossed seeds × samples)

{md(pairs[['family', 'llm_model', 'model', 'n', 'mean', 'lo', 'hi', 'p_holm', 'boot_lo', 'boot_hi', 'p_boot_holm']])}

## Mechanism recovery (mean R over 5 samples; R is invariant to the column scaling)

{md(mt)}
""", encoding="utf-8")
    print(REPORT.read_text("utf-8"))


if __name__ == "__main__":
    main()
