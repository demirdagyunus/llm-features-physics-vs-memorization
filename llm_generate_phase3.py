"""Phase 3 LLM generation: L3b and L1v2-L4v2 (Steps 3.3, 3.4; prereg A11).

Run from ml-lab-009 (needs the local Ollama server):

    python3 llm_generate_phase3.py

Same settings and guards as llm_generate.py (prereg §4, A1-A2): temperature 0.7,
seed = generation seed 101-105, num_predict 3072, num_ctx 8192, thinking off,
pinned model digests; every prompt must match prompts/manifest_phase3.json.
Answers are cached in llm_cache/fe_<model>_<cond>_g<seed>.json (new condition
names, so no Phase 1 file is touched).

Outputs: features/formulas_phase3.json, results/llm_generation_phase3.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

import llm_generate as g1

ROOT = Path(__file__).resolve().parent
RENDERED = ROOT / "prompts" / "rendered_phase3"
MANIFEST = ROOT / "prompts" / "manifest_phase3.json"
OUT_FORMULAS = ROOT / "features" / "formulas_phase3.json"
OUT_TABLE = ROOT / "results" / "llm_generation_phase3.csv"
CONDITIONS = ("L3b", "L1v2", "L2v2", "L3v2", "L4v2")


def load_prompt(cond: str, seed: int, manifest: dict) -> dict:
    prompt = json.loads((RENDERED / f"{cond}_g{seed}.json").read_text("utf-8"))
    digest = g1.sha(prompt["system"] + "\n\n" + prompt["user"])
    if digest != prompt["sha256"] or digest != manifest["rendered"][f"{cond}_g{seed}"]:
        raise AssertionError(f"{cond}_g{seed}: prompt does not match manifest_phase3.json")
    return prompt


def main() -> None:
    manifest = json.loads(MANIFEST.read_text("utf-8"))
    installed = g1.installed_digests()
    infos = {m: g1.check_model(m, installed) for m in g1.PINNED}
    formulas, rows = {}, []
    start = time.time()
    for model in g1.PINNED:
        for cond in CONDITIONS:
            for seed in g1.GEN_SEEDS:
                prompt = load_prompt(cond, seed, manifest)
                record = g1.cached_answer(model, cond, seed, prompt, infos[model])
                ex = g1.extract(record["response"])
                formulas[f"{model}|{cond}|{seed}"] = {
                    "model": model, "condition": cond, "gen_seed": seed,
                    "column_map": prompt["column_map"], "scale": prompt.get("scale"),
                    "status": ex["status"], "features": ex["features"]}
                rows.append({"model": model, "condition": cond, "gen_seed": seed, "status": ex["status"],
                             "n_formulas": len(ex["features"]), "over_limit": ex["n_dropped_over_limit"],
                             "done_reason": record.get("done_reason"), "eval_count": record.get("eval_count"),
                             "elapsed_s": record.get("elapsed_s")})
                print(model, cond, seed, ex["status"], len(ex["features"]), flush=True)
    OUT_FORMULAS.write_text(json.dumps(formulas, indent=1, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_TABLE, index=False)
    print(f"{len(rows)} answers, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
