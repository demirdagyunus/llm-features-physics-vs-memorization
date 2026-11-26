"""Phase 4 · E5: LLM feature generation on the new-law prompts (prereg A14).

Run from ml-lab-009 (network / local Ollama):

    python3 e5_generate.py --backend ollama    # qwen3.5:9b, gemma4:latest, gemma3:4b (settings of prereg §4/A2)
    python3 e5_generate.py --backend api       # the five OpenRouter models of A13 (settings of A13)

Every prompt is checked against prompts/manifest_e5.json. Answers are cached as
llm_cache/fe_<slug>_e5-<dataset>-<cond>_g<seed>.json. Outputs:
features/formulas_e5_<backend>.json, results/e5_generation_<backend>.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import e4_generate as e4g
import llm_generate as g1

ROOT = Path(__file__).resolve().parent
RENDERED = ROOT / "prompts" / "rendered_e5"
MANIFEST = ROOT / "prompts" / "manifest_e5.json"
DATASETS = ("archard", "thermal", "bearing")
CONDS = ("L1", "L2", "L3")


def load(ds, cond, g, manifest):
    p = json.loads((RENDERED / f"{ds}_{cond}_g{g}.json").read_text("utf-8"))
    digest = g1.sha(p["system"] + "\n\n" + p["user"])
    if digest != p["sha256"] or digest != manifest["rendered"][f"{ds}_{cond}_g{g}"]:
        raise AssertionError(f"{ds}_{cond}_g{g}: prompt does not match manifest_e5.json")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("ollama", "api"), required=True)
    backend = ap.parse_args().backend
    manifest = json.loads(MANIFEST.read_text("utf-8"))
    if backend == "ollama":
        installed = g1.installed_digests()
        models = {m: g1.check_model(m, installed) for m in g1.PINNED}
    else:
        key = e4g.api_key()
        start = e4g.usage(key)
        models = {m: None for m in e4g.MODELS}
    formulas, rows = {}, []
    for model, info in models.items():
        for ds in DATASETS:
            for cond in CONDS:
                for g in g1.GEN_SEEDS:
                    p = load(ds, cond, g, manifest)
                    tag = f"e5-{ds}-{cond}"
                    if backend == "ollama":
                        rec = g1.cached_answer(model, tag, g, p, info)
                        meta = {"provider": "ollama", "finish": rec.get("done_reason")}
                    else:
                        msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
                        rec = e4g.call(key, e4g.CACHE / f"fe_{g1.slug(model)}_{tag}_g{g}.json", model, msgs, g,
                                       {"condition": tag, "gen_seed": g, "prompt_sha256": p["sha256"]})
                        meta = {"provider": rec.get("provider"), "finish": rec.get("finish_reason")}
                    ex = g1.extract(rec["response"])
                    formulas[f"{model}|{ds}|{cond}|{g}"] = {"model": model, "dataset": ds, "condition": cond, "gen_seed": g,
                                                            "column_map": p["column_map"], "status": ex["status"],
                                                            "features": ex["features"], "cache_tag": tag}
                    rows.append({"model": model, "dataset": ds, "condition": cond, "gen_seed": g, "status": ex["status"],
                                 "n_formulas": len(ex["features"]), **meta})
            print(model, ds, "done", flush=True)
        if backend == "api":
            spent = e4g.usage(key) - start
            print(f"usage this run: {spent:.3f} USD", flush=True)
            if spent > e4g.COST_GUARD_USD:
                raise RuntimeError("cost guard reached")
    (ROOT / "features" / f"formulas_e5_{backend}.json").write_text(json.dumps(formulas, indent=1, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"e5_generation_{backend}.csv", index=False)


if __name__ == "__main__":
    main()
