"""Step 1.6: LLM feature generation for conditions L1-L4.

Run from ml-lab-009 (needs a running Ollama server):

    python3 llm_generate.py                      # all models, conditions, seeds
    python3 llm_generate.py --models gemma3:4b --conditions L1 --seeds 101   # a subset

For every (model, condition, generation seed) the rendered prompt
prompts/rendered/<cond>_g<seed>.json is sent once to the model. Settings are
locked in reports/prereg.md (§4 and amendments A1-A2):

    temperature 0.7, seed = generation seed (101-105), num_predict 3072,
    num_ctx 8192, thinking off; other sampling parameters stay at the
    model's Modelfile defaults.

Guards (the script stops):
    * every rendered prompt must match the SHA-256 in prompts/manifest.json;
    * every model must have the digest pinned in the pre-registration.

The raw answer is cached in llm_cache/fe_<model>_<cond>_g<seed>.json and never
requested again for the same prompt, settings and digest. This step only
extracts the formula strings from the JSON answer; parsing them with the
sympy whitelist is Step 1.7. Nothing the model writes is executed.

Outputs:
    llm_cache/fe_*.json            request, raw answer, digest, timing
    results/llm_generation.csv     one row per answer: extraction status, formula count
    features/formulas.json         extracted formulas per (model, condition, seed)
    reports/llm_generation.md      summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RENDERED = ROOT / "prompts" / "rendered"
MANIFEST_PATH = ROOT / "prompts" / "manifest.json"
CACHE_DIR = ROOT / "llm_cache"
RESULTS_PATH = ROOT / "results" / "llm_generation.csv"
FORMULAS_PATH = ROOT / "features" / "formulas.json"
REPORT_PATH = ROOT / "reports" / "llm_generation.md"

OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"

# prereg §4: models pinned to these digests.
PINNED = {
    "qwen3.5:9b": "6488c96fa5fa",
    "gemma4:latest": "c6eb396dbd59",
    "gemma3:4b": "a2af6cc3eb7f",
}
CONDITIONS = ("L1", "L2", "L3", "L4")
GEN_SEEDS = (101, 102, 103, 104, 105)
TEMPERATURE = 0.7
MAX_TOKENS = 3072
NUM_CTX = 8192
MAX_FEATURES = 8
REQUEST_TIMEOUT_S = 1800


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")


# ------------------------------------------------------------------ guards


def load_prompt(cond: str, seed: int, manifest: dict) -> dict:
    prompt = json.loads((RENDERED / f"{cond}_g{seed}.json").read_text(encoding="utf-8"))
    digest = sha(prompt["system"] + "\n\n" + prompt["user"])
    if digest != prompt["sha256"] or digest != manifest["rendered"][f"{cond}_g{seed}"]:
        raise AssertionError(f"{cond}_g{seed}: prompt does not match prompts/manifest.json")
    return prompt


def installed_digests() -> dict[str, dict]:
    with urllib.request.urlopen(OLLAMA_TAGS, timeout=30) as response:
        tags = json.loads(response.read().decode("utf-8"))
    return {entry["name"]: entry for entry in tags.get("models", [])}


def check_model(model: str, installed: dict[str, dict]) -> dict:
    if model not in PINNED:
        raise AssertionError(f"{model} is not a pre-registered model")
    entry = installed.get(model)
    if entry is None:
        raise RuntimeError(f"{model} is not installed in Ollama")
    if not entry["digest"].startswith(PINNED[model]):
        raise AssertionError(
            f"{model} digest {entry['digest'][:12]} differs from the pinned {PINNED[model]}; "
            "rerun the probe (Step 1.4) and record an amendment before generating"
        )
    details = entry.get("details", {})
    return {
        "model_digest": entry["digest"],
        "parameter_size": details.get("parameter_size", ""),
        "quantization": details.get("quantization_level", ""),
    }


# -------------------------------------------------------------------- LLM


def request_body(model: str, prompt: dict, seed: int) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": TEMPERATURE, "seed": seed, "num_predict": MAX_TOKENS, "num_ctx": NUM_CTX},
    }


def post(body: dict) -> dict:
    request = urllib.request.Request(
        OLLAMA_CHAT, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def cached_answer(model: str, cond: str, seed: int, prompt: dict, info: dict) -> dict:
    path = CACHE_DIR / f"fe_{slug(model)}_{cond}_g{seed}.json"
    body = request_body(model, prompt, seed)
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("prompt_sha256") == prompt["sha256"]
            and record.get("options") == body["options"]
            and record.get("model_digest") == info["model_digest"]
        ):
            return record
    started = time.time()
    reply = post(body)
    message = reply.get("message", {})
    record = {
        "model": model,
        **info,
        "condition": cond,
        "gen_seed": seed,
        "prompt_sha256": prompt["sha256"],
        "options": body["options"],
        "think": body["think"],
        "request": body,
        "response": message.get("content", ""),
        "thinking": message.get("thinking", ""),
        "done_reason": reply.get("done_reason"),
        "prompt_eval_count": reply.get("prompt_eval_count"),
        "eval_count": reply.get("eval_count"),
        "elapsed_s": round(time.time() - started, 2),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


# ------------------------------------------------------------- extraction


def _json_candidates(text: str) -> list[str]:
    """Fenced ```json blocks first, then every balanced top-level [...] span."""
    candidates = re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.S)
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : i + 1])
    return candidates


def extract(text: str) -> dict:
    """Formula strings from the first JSON array of objects with a "formula" key.

    status: ok | extra_text (array found but other text around it) |
            no_json | bad_items (array without usable formula objects)
    Only the first MAX_FEATURES formulas are kept; extra ones are counted.
    """
    for candidate in _json_candidates(text):
        try:
            items = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(items, list):
            continue
        objects = [it for it in items if isinstance(it, dict) and isinstance(it.get("formula"), str)]
        if not objects:
            continue
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        status = "ok" if stripped.strip() == candidate.strip() else "extra_text"
        features = [
            {"name": str(it.get("name", "")), "formula": it["formula"].strip(), "reason": str(it.get("reason", ""))}
            for it in objects
        ]
        return {
            "status": status,
            "n_proposed": len(features),
            "n_dropped_over_limit": max(0, len(features) - MAX_FEATURES),
            "features": features[:MAX_FEATURES],
        }
    status = "bad_items" if "[" in text and "formula" in text else "no_json"
    return {"status": status, "n_proposed": 0, "n_dropped_over_limit": 0, "features": []}


def check_extract() -> None:
    cases = {
        '[{"name": "p", "formula": "torque_Nm * rpm", "reason": "r"}]': ("ok", 1),
        '```json\n[{"name": "p", "formula": "a*b"}]\n```': ("ok", 1),
        'Here you go:\n[{"formula": "a"}, {"formula": "b"}]\nHope it helps.': ("extra_text", 2),
        "no array here": ("no_json", 0),
        '[{"formula": "a"}' + ', {"formula": "b"}' * 9 + "]": ("ok", 8),
    }
    for text, (status, count) in cases.items():
        got = extract(text)
        if (got["status"], len(got["features"])) != (status, count):
            raise AssertionError(f"extract({text[:40]!r}) gave {got['status']}, {len(got['features'])}")


# ------------------------------------------------------------------- main


def run(models: list[str], conditions: list[str], seeds: list[int]) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    prompts = {(c, s): load_prompt(c, s, manifest) for c in conditions for s in seeds}
    installed = installed_digests()
    infos = {m: check_model(m, installed) for m in models}

    rows, formulas = [], {}
    for model in models:
        for cond in conditions:
            for seed in seeds:
                record = cached_answer(model, cond, seed, prompts[(cond, seed)], infos[model])
                got = extract(record["response"])
                formulas[f"{model}|{cond}|{seed}"] = {
                    "model": model,
                    "condition": cond,
                    "gen_seed": seed,
                    "column_map": prompts[(cond, seed)]["column_map"],
                    "status": got["status"],
                    "features": got["features"],
                }
                rows.append(
                    {
                        "model": model,
                        "condition": cond,
                        "gen_seed": seed,
                        "status": got["status"],
                        "n_proposed": got["n_proposed"],
                        "n_kept": len(got["features"]),
                        "n_dropped_over_limit": got["n_dropped_over_limit"],
                        "done_reason": record["done_reason"],
                        "prompt_eval_count": record.get("prompt_eval_count"),
                        "eval_count": record.get("eval_count"),
                        "elapsed_s": record.get("elapsed_s"),
                        "thinking_chars": len(record.get("thinking", "")),
                        "model_digest": record["model_digest"][:12],
                    }
                )
                r = rows[-1]
                print(f"{model:14s} {cond} g{seed}: {r['status']:10s} {r['n_kept']} formulas "
                      f"({r['done_reason']}, {r['eval_count']} tok, {r['elapsed_s']} s)", flush=True)
    return pd.DataFrame(rows), formulas


def write_report(table: pd.DataFrame) -> None:
    def md(frame: pd.DataFrame) -> str:
        cols = list(frame.columns)
        lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
        return "\n".join(lines)

    summary = (
        table.groupby(["model", "condition"], sort=False)
        .agg(
            answers=("status", "size"),
            json_ok=("status", lambda s: int((s == "ok").sum())),
            extra_text=("status", lambda s: int((s == "extra_text").sum())),
            failed=("status", lambda s: int(s.isin(["no_json", "bad_items"]).sum())),
            formulas=("n_kept", "sum"),
            over_limit=("n_dropped_over_limit", "sum"),
            truncated=("done_reason", lambda s: int((s == "length").sum())),
            mean_tokens=("eval_count", "mean"),
        )
        .reset_index()
    )
    summary["mean_tokens"] = summary["mean_tokens"].round(0).astype(int)
    total_time = table["elapsed_s"].sum() / 60
    report = f"""# LLM feature generation (Step 1.6)

Settings (prereg §4, A1–A2): temperature {TEMPERATURE}, generation seeds {GEN_SEEDS[0]}–{GEN_SEEDS[-1]},
num_predict {MAX_TOKENS}, num_ctx {NUM_CTX}, thinking off, Modelfile defaults for the other sampling
parameters. Prompts checked against `prompts/manifest.json`; model digests checked against the
pre-registration.

Status: **ok** = the answer is only the JSON array; **extra_text** = the array was found but the
model wrote other text around it (format violation, formulas still used); **failed** = no usable array.
At most {MAX_FEATURES} formulas are kept per answer (`over_limit` counts the extra ones).

## Per model and condition

{md(summary)}

Answers: {len(table)}. Generation time (sum of request times): {total_time:.0f} min.

Formulas: `features/formulas.json`. Raw answers: `llm_cache/fe_*.json`. Per answer: `results/llm_generation.csv`.
Formula parsing and the invalid-formula rate (prereg §8, ≤ 10 %) are Step 1.7.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(PINNED))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(GEN_SEEDS))
    args = parser.parse_args()
    check_extract()
    table, formulas = run(args.models, args.conditions, args.seeds)
    full = set(args.models) == set(PINNED) and set(args.conditions) == set(CONDITIONS) and set(args.seeds) == set(GEN_SEEDS)
    if not full:
        print("subset run: answers cached, summary files not written")
        return
    for path in (RESULTS_PATH, FORMULAS_PATH, REPORT_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    FORMULAS_PATH.write_text(json.dumps(formulas, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(table)
    print(f"results: {RESULTS_PATH.relative_to(ROOT)}, {FORMULAS_PATH.relative_to(ROOT)}, {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
