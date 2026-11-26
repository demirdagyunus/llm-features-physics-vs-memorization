"""Phase 4 · E4: probe and L1-L4 feature generation for five OpenRouter models (prereg A13).

Run from ml-lab-009 (needs network; the key is read from ml-lab-009/.env,
OPENROUTER_API_KEY, and is never printed or stored in a cache file):

    python3 e4_generate.py

Design: docs/phase4-e4-design.md. Same prompts as the confirmatory run
(prompts/rendered/L1-L4, checked against prompts/manifest.json) and the probe
questions A/B of probe.py; temperature 0.7, max_tokens 3072, seed where the model
supports it, no reasoning, provider.require_parameters = true.

Outputs:
    llm_cache/or_probe_<slug>_<Q>_s<seed>.json, llm_cache/fe_<slug>_<cond>_g<seed>.json
    features/formulas_e4.json, results/e4_generation.csv, results/e4_probe_samples.csv
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

import llm_generate as g1
import probe

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "llm_cache"
OUT_FORMULAS = ROOT / "features" / "formulas_e4.json"
OUT_GEN = ROOT / "results" / "e4_generation.csv"
OUT_PROBE = ROOT / "results" / "e4_probe_samples.csv"
URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_URL = "https://openrouter.ai/api/v1/key"

MODELS = {  # id -> supports seed
    "qwen/qwen-2.5-coder-32b-instruct": True,
    "meta-llama/llama-3.3-70b-instruct": True,
    "deepseek/deepseek-chat-v3-0324": True,
    "openai/gpt-4.1": True,
    "anthropic/claude-sonnet-4.5": False,
}
TEMPERATURE = 0.7
MAX_TOKENS = 3072
COST_GUARD_USD = 10.0
CONDITIONS = ("L1", "L2", "L3", "L4")


def api_key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENROUTER_API_KEY missing in ml-lab-009/.env")


def usage(key: str) -> float:
    r = requests.get(KEY_URL, headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return float(r.json()["data"]["usage"] or 0.0)


def body(model: str, messages: list[dict], seed: int) -> dict:
    b = {"model": model, "messages": messages, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
         "provider": {"require_parameters": True}, "usage": {"include": True}}
    if MODELS[model]:
        b["seed"] = seed
    return b


def call(key: str, path: Path, model: str, messages: list[dict], seed: int, meta: dict) -> dict:
    req = body(model, messages, seed)
    if path.exists():
        rec = json.loads(path.read_text("utf-8"))
        if rec.get("request") == req and rec.get("response"):
            return rec
    for attempt in range(5):
        started = time.time()
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                              json=req, timeout=600)
            data = r.json()
            if r.status_code == 200 and data.get("choices"):
                break
            err = data.get("error", data)
        except (requests.RequestException, ValueError) as exc:
            err = str(exc)
        print(f"  retry {attempt + 1}: {str(err)[:200]}", flush=True)
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{model}: request failed: {err}")
    choice = data["choices"][0]
    rec = {**meta, "model": model, "request": req, "response": choice["message"].get("content") or "",
           "finish_reason": choice.get("finish_reason"), "returned_model": data.get("model"),
           "provider": data.get("provider"), "usage": data.get("usage"), "id": data.get("id"),
           "elapsed_s": round(time.time() - started, 2),
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    key = api_key()
    start_usage = usage(key)
    manifest = json.loads(g1.MANIFEST_PATH.read_text("utf-8"))
    probe_rows, gen_rows, formulas = [], [], {}
    for model in MODELS:
        s = g1.slug(model)
        for q in probe.MAIN_QUESTIONS:
            for seed in probe.SEEDS:
                rec = call(key, CACHE / f"or_probe_{s}_{q}_s{seed}.json", model,
                           [{"role": "user", "content": probe.PROMPTS[q]}], seed + 1,  # API seed must be >= 1
                           {"question": q, "seed": seed})
                text = rec["response"]
                hits = probe.count_thresholds(text)
                unit = probe.unit_matched_thresholds(text)
                probe_rows.append({"model": model, "question": q, "seed": seed, "score": sum(hits.values()),
                                   "unit_matched": sum(unit.values()),
                                   "names_dataset": bool(probe.IDENTIFY.search(text)),
                                   "constants": ";".join(k for k, v in hits.items() if v),
                                   "finish_reason": rec["finish_reason"], "provider": rec["provider"],
                                   "returned_model": rec["returned_model"],
                                   "cost": (rec.get("usage") or {}).get("cost")})
            print(model, q, "probe done", flush=True)
        for cond in CONDITIONS:
            for seed in g1.GEN_SEEDS:
                prompt = g1.load_prompt(cond, seed, manifest)
                msgs = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": prompt["user"]}]
                rec = call(key, CACHE / f"fe_{s}_{cond}_g{seed}.json", model, msgs, seed,
                           {"condition": cond, "gen_seed": seed, "prompt_sha256": prompt["sha256"]})
                ex = g1.extract(rec["response"])
                formulas[f"{model}|{cond}|{seed}"] = {"model": model, "condition": cond, "gen_seed": seed,
                                                      "column_map": prompt["column_map"], "status": ex["status"],
                                                      "features": ex["features"]}
                gen_rows.append({"model": model, "condition": cond, "gen_seed": seed, "status": ex["status"],
                                 "n_formulas": len(ex["features"]), "over_limit": ex["n_dropped_over_limit"],
                                 "finish_reason": rec["finish_reason"], "provider": rec["provider"],
                                 "returned_model": rec["returned_model"],
                                 "completion_tokens": (rec.get("usage") or {}).get("completion_tokens"),
                                 "cost": (rec.get("usage") or {}).get("cost")})
            print(model, cond, "done", flush=True)
        spent = usage(key) - start_usage
        print(f"usage so far this run: {spent:.3f} USD", flush=True)
        if spent > COST_GUARD_USD:
            raise RuntimeError("cost guard reached")
    OUT_FORMULAS.write_text(json.dumps(formulas, indent=1, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(gen_rows).to_csv(OUT_GEN, index=False)
    pd.DataFrame(probe_rows).to_csv(OUT_PROBE, index=False)
    print(f"total usage this run: {usage(key) - start_usage:.3f} USD")


if __name__ == "__main__":
    main()
