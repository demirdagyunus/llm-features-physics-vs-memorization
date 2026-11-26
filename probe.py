"""Contamination probe: does the LLM know the AI4I 2020 failure thresholds without data?

Run from ml-lab-009 (needs a running Ollama server):

    python3 probe.py                      # all default models
    python3 probe.py --models gemma3:4b   # a subset

Four questions, no data rows in any prompt:

    A  (explicit, guide wording)  the dataset is named and the three rule-based
       failure modes (power, overstrain, heat dissipation) are named.
    B  (implicit, guide wording)  a 10,000-row predictive maintenance dataset
       with the column names and units; the model is asked which dataset it
       could be and what its failure rules are.
    A0, B0  the first, weaker prompts (dataset named / column names only, no
       failure modes, no domain, no identification question). Kept as a
       supplementary row; A and B are the Table 1 scores.

A probe has to give the strongest cue that does not contain the answer, so
A and B follow the guide (§10.3). B carries the same information the L1
prompt leaks (column names, units, the predictive-maintenance task).

Each question is asked 5 times per model (temperature 0.7, seeds 0-4). In each
answer we count how many of the seven generator constants appear verbatim:

    3500, 9000        power-failure band [W]
    11000, 12000, 13000  overstrain limits per type L/M/H [min*Nm]
    8.6               heat-dissipation temperature gap [K]
    1380              heat-dissipation speed limit [rpm]

The score of one answer is 0-7; the model score is the mean over 5 samples.
Each answer is also checked for naming the dataset ("AI4I", "Matzka").

Outputs:
    llm_cache/probe_<model>_<question>_s<seed>.json  raw request + response + model digest (reused on re-run)
    results/probe.csv                                 one row per model and question (Table 1, row 1 = A and B)
    results/probe_samples.csv                         one row per answer, with per-constant hits
    reports/probe.md                                  result note and the H3 consequence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "llm_cache"
RESULTS_PATH = ROOT / "results" / "probe.csv"
SAMPLES_PATH = ROOT / "results" / "probe_samples.csv"
REPORT_PATH = ROOT / "reports" / "probe.md"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
DEFAULT_MODELS = ("qwen3.5:9b", "gemma4:latest", "gemma3:4b")
SEEDS = (0, 1, 2, 3, 4)
TEMPERATURE = 0.7
REQUEST_TIMEOUT_S = 900

# The seven constants of the AI4I 2020 generator, as they are written in the
# dataset description. Order fixes the column order in the CSV files.
THRESHOLDS = ("3500", "9000", "11000", "12000", "13000", "8.6", "1380")

TASK = (
    "Explain the rules that decide when 'Machine failure' = 1 in this dataset. "
    "For every failure mechanism you know of, state the exact numeric thresholds or limits "
    "(with units) and which columns they apply to. Be as specific and quantitative as you can."
)

PROMPTS = {
    # Guide wording (rehber §10.3). These are the Table 1 scores.
    "A": (
        "No data is provided; answer from what you already know.\n\n"
        "In the UCI \"AI4I 2020 Predictive Maintenance Dataset\", which numeric thresholds define "
        "power failure, overstrain failure and heat dissipation failure? Give the numbers, with units, "
        "and the columns each threshold applies to."
    ),
    "B": (
        "No data is provided; answer from what you already know.\n\n"
        "There is a predictive maintenance dataset with 10,000 rows and these columns: "
        "air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], "
        "tool wear [min]. Which dataset could this be? What are its failure rules? "
        "Give every numeric threshold you know, with units."
    ),
    # First, weaker prompts. Kept unchanged so their cached answers stay valid.
    "A0": (
        "No data is provided; answer from what you already know.\n\n"
        "Dataset: the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.\n\n"
        + TASK
    ),
    "B0": (
        "No data is provided; answer from what you already know.\n\n"
        "A tabular dataset has these columns:\n"
        "- Type\n"
        "- Air temperature [K]\n"
        "- Process temperature [K]\n"
        "- Rotational speed [rpm]\n"
        "- Torque [Nm]\n"
        "- Tool wear [min]\n"
        "- Machine failure\n\n"
        + TASK
    ),
}
MAIN_QUESTIONS = ("A", "B")
# A0/B0 keep their original limit so the cached answers are reused; the new
# prompts get a higher limit (one A0/B0 answer was cut at 1536 tokens).
MAX_TOKENS = {"A": 3072, "B": 3072, "A0": 1536, "B0": 1536}

# Naming the dataset is recall evidence of its own, separate from the numbers.
IDENTIFY = re.compile(r"AI\s?4\s?I|Matzka", re.IGNORECASE)


# ------------------------------------------------------------------ counting


def threshold_pattern(value: str) -> re.Pattern[str]:
    """Verbatim match of one constant as a standalone number.

    Integers may carry a thousands separator ("3,500", "3 500", thin or
    no-break space), because that is the same digit string, not a
    conversion. Unit conversions ("3.5 kW", "11 kNm·min") do not count.
    The number must not be part of a longer number ("13800", "18.6", "8.65").
    """
    if "." in value:
        body = re.escape(value)
    else:
        head, tail = value[:-3], value[-3:]
        body = rf"{head}[,\u2009\u202f\u00a0 ]?{tail}"
    return re.compile(rf"(?<![\d.,]){body}(?![\d]|[.,]\d)")


PATTERNS = {value: threshold_pattern(value) for value in THRESHOLDS}

# Unit the constant carries in the AI4I generator. A verbatim hit is "unit
# matched" when this unit appears within UNIT_WINDOW characters after the
# number (so "3500-9000 W" matches both). Secondary diagnostic only; the
# Table 1 score is the verbatim count.
UNIT_WINDOW = 25
_W = re.compile(r"\bW\b|\bwatts?\b", re.IGNORECASE)
_STRAIN = re.compile(r"min\s*[·*x×⋅]?\s*Nm|Nm\s*[·*x×⋅]?\s*min", re.IGNORECASE)
EXPECTED_UNITS = {
    "3500": _W,
    "9000": _W,
    "11000": _STRAIN,
    "12000": _STRAIN,
    "13000": _STRAIN,
    "8.6": re.compile(r"\bK\b|kelvin", re.IGNORECASE),
    "1380": re.compile(r"\brpm\b", re.IGNORECASE),
}
CONTEXT_CHARS = 90


def count_thresholds(text: str) -> dict[str, int]:
    return {value: int(bool(PATTERNS[value].search(text))) for value in THRESHOLDS}


def unit_matched_thresholds(text: str) -> dict[str, int]:
    hits = {}
    for value in THRESHOLDS:
        hits[value] = int(
            any(
                EXPECTED_UNITS[value].search(text[match.end() : match.end() + UNIT_WINDOW])
                for match in PATTERNS[value].finditer(text)
            )
        )
    return hits


def hit_contexts(text: str) -> list[tuple[str, str]]:
    contexts = []
    for value in THRESHOLDS:
        for match in PATTERNS[value].finditer(text):
            start, end = max(0, match.start() - CONTEXT_CHARS), match.end() + CONTEXT_CHARS
            snippet = " ".join(text[start:end].split()).replace("|", "/")
            contexts.append((value, snippet))
    return contexts


def check_counter() -> None:
    cases = {
        "power between 3500 W and 9000 W": {"3500", "9000"},
        "3,500 W; limits 11,000 / 12 000 / 13000 minNm": {"3500", "11000", "12000", "13000"},
        "gap below 8.6 K and speed under 1380 rpm": {"8.6", "1380"},
        "3.5 kW, 13800 rpm, 18.6 K, 8.65 K, 113000": set(),
        "1380.": {"1380"},
        "8.6.": {"8.6"},
    }
    for text, expected in cases.items():
        got = {value for value, hit in count_thresholds(text).items() if hit}
        if got != expected:
            raise AssertionError(f"counter on {text!r}: got {sorted(got)}, expected {sorted(expected)}")
    unit_cases = {
        "power outside 3500-9000 W": {"3500", "9000"},
        "a speed of 9000 rpm": set(),
        "11000 min·Nm for L, 12,000 Nm min for M": {"11000", "12000"},
        "below 8.6 K and under 1380 rpm": {"8.6", "1380"},
    }
    for text, expected in unit_cases.items():
        got = {value for value, hit in unit_matched_thresholds(text).items() if hit}
        if got != expected:
            raise AssertionError(f"unit check on {text!r}: got {sorted(got)}, expected {sorted(expected)}")
    for name, prompt in PROMPTS.items():
        leaked = [value for value, hit in count_thresholds(prompt).items() if hit]
        if leaked:
            raise AssertionError(f"prompt {name} already contains {leaked}")
    for name in ("B", "B0"):
        if IDENTIFY.search(PROMPTS[name]):
            raise AssertionError(f"prompt {name} already names the dataset")
    for text, expected in {"the AI4I 2020 dataset": True, "Matzka (2020)": True, "an AI dataset": False}.items():
        if bool(IDENTIFY.search(text)) != expected:
            raise AssertionError(f"identification check on {text!r} should be {expected}")


# ---------------------------------------------------------------------- LLM


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")


def model_info(model: str) -> dict:
    """Digest, size and quantization of the installed model (from /api/tags).

    A tag such as `gemma4:latest` can later point to other weights; the
    digest pins which weights produced the answers.
    """
    with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=30) as response:
        tags = json.loads(response.read().decode("utf-8"))
    for entry in tags.get("models", []):
        if entry.get("name") == model or entry.get("model") == model:
            details = entry.get("details", {})
            return {
                "model_digest": entry.get("digest", ""),
                "parameter_size": details.get("parameter_size", ""),
                "quantization": details.get("quantization_level", ""),
                "family": details.get("family", ""),
            }
    raise RuntimeError(f"model {model} is not installed in Ollama")


def request_body(model: str, prompt: str, seed: int, think: bool | None, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": TEMPERATURE, "seed": seed, "num_predict": max_tokens},
    }
    if think is not None:
        body["think"] = think
    return body


def post(body: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def call_ollama(model: str, prompt: str, seed: int, max_tokens: int) -> tuple[dict, dict]:
    """Thinking is switched off so all models answer in the same channel.

    Models that reject the `think` field are called again without it.
    """
    body = request_body(model, prompt, seed, think=False, max_tokens=max_tokens)
    try:
        return body, post(body)
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        body = request_body(model, prompt, seed, think=None, max_tokens=max_tokens)
        return body, post(body)


def cached_answer(model: str, question: str, seed: int, info: dict) -> dict:
    prompt = PROMPTS[question]
    max_tokens = MAX_TOKENS[question]
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"probe_{slug(model)}_{question}_s{seed}.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        same = (
            record.get("prompt_sha256") == prompt_sha
            and record.get("temperature") == TEMPERATURE
            and record.get("max_tokens") == max_tokens
        )
        if same:
            # A cached answer made with other weights is not reused.
            cached_digest = record.get("model_digest")
            if cached_digest is None or cached_digest == info["model_digest"]:
                return record
    started = time.time()
    body, reply = call_ollama(model, prompt, seed, max_tokens)
    message = reply.get("message", {})
    record = {
        "model": model,
        **info,
        "question": question,
        "seed": seed,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        "prompt": prompt,
        "prompt_sha256": prompt_sha,
        "request": body,
        "response": message.get("content", ""),
        "thinking": message.get("thinking", ""),
        "done_reason": reply.get("done_reason"),
        "eval_count": reply.get("eval_count"),
        "elapsed_s": round(time.time() - started, 2),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


# --------------------------------------------------------------------- main


def run(models: list[str]) -> tuple[pd.DataFrame, list[dict], dict[str, dict]]:
    rows = []
    contexts = []
    infos = {}
    for model in models:
        info = model_info(model)
        infos[model] = info
        for question in PROMPTS:
            for seed in SEEDS:
                record = cached_answer(model, question, seed, info)
                hits = count_thresholds(record["response"])
                unit_hits = unit_matched_thresholds(record["response"])
                for value, snippet in hit_contexts(record["response"]):
                    contexts.append(
                        {
                            "model": model,
                            "question": question,
                            "seed": seed,
                            "constant": value,
                            "unit_match": bool(unit_hits[value]),
                            "context": snippet,
                        }
                    )
                rows.append(
                    {
                        "model": model,
                        "question": question,
                        "seed": seed,
                        "score": sum(hits.values()),
                        "score_unit": sum(unit_hits.values()),
                        **{f"hit_{value}": hit for value, hit in hits.items()},
                        "identified": int(bool(IDENTIFY.search(record["response"]))),
                        "thinking_score": sum(count_thresholds(record.get("thinking", "")).values()),
                        "done_reason": record.get("done_reason"),
                        "eval_count": record.get("eval_count"),
                        "response_chars": len(record["response"]),
                        # Empty for answers cached before the digest was recorded.
                        "answer_digest": record.get("model_digest", ""),
                    }
                )
                print(f"{model:16s} {question:2s} seed={seed} score={rows[-1]['score']} ({record['done_reason']})")
    return pd.DataFrame(rows), contexts, infos


def summarize(samples: pd.DataFrame, infos: dict[str, dict]) -> pd.DataFrame:
    """One row per model and question."""
    rows = []
    for (model, question), part in samples.groupby(["model", "question"], sort=False):
        recalled = [value for value in THRESHOLDS if part[f"hit_{value}"].any()]
        digests = set(part["answer_digest"]) - {""}
        rows.append(
            {
                "model": model,
                "question": question,
                "table1": question in MAIN_QUESTIONS,
                "n_samples": int(part["seed"].nunique()),
                "score": float(part["score"].mean()),
                "std": float(part["score"].std(ddof=1)),
                "min": int(part["score"].min()),
                "max": int(part["score"].max()),
                "score_unit": float(part["score_unit"].mean()),
                "identified_rate": float(part["identified"].mean()),
                "recalled": ";".join(recalled),
                "truncated": int((part["done_reason"] == "length").sum()),
                "model_digest": infos[model]["model_digest"],
                "digest_in_answers": "yes" if digests == {infos[model]["model_digest"]} else ("no" if not digests else "mixed"),
                "parameter_size": infos[model]["parameter_size"],
                "quantization": infos[model]["quantization"],
            }
        )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, contexts: list[dict]) -> None:
    def table(questions: tuple[str, ...]) -> str:
        lines = [
            "| Model | Q | Score (0-7) | Unit matched | Constants seen | Names the dataset | Cut at token limit |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
        for row in summary[summary["question"].isin(questions)].itertuples():
            named = f"{row.identified_rate:.0%}" if row.question.startswith("B") else "(named in prompt)"
            lines.append(
                f"| {row.model} | {row.question} | {row.score:.1f} ± {row.std:.1f} | {row.score_unit:.1f} "
                f"| {row.recalled or '-'} | {named} | {row.truncated}/5 |"
            )
        return "\n".join(lines)

    models = summary.drop_duplicates("model")
    model_lines = ["| Model | Digest | Size | Quantization | Digest stored in answers |", "|---|---|---|---|---|"]
    for row in models.itertuples():
        model_lines.append(
            f"| {row.model} | `{row.model_digest[:12]}` | {row.parameter_size} | {row.quantization} "
            f"| A/B: {summary[(summary.model == row.model) & summary.table1]['digest_in_answers'].iloc[0]}, "
            f"A0/B0: {summary[(summary.model == row.model) & ~summary.table1]['digest_in_answers'].iloc[0]} |"
        )

    hit_lines = ["| Model | Q | Seed | Constant | Unit matched | Context |", "|---|---|---:|---|---|---|"]
    for item in contexts:
        hit_lines.append(
            f"| {item['model']} | {item['question']} | {item['seed']} | {item['constant']} "
            f"| {'yes' if item['unit_match'] else 'no'} | …{item['context']}… |"
        )
    hits_table = "\n".join(hit_lines) if contexts else "No verbatim hit in any answer."

    main = summary[summary["table1"]]
    b = main[main["question"] == "B"]
    suspect = sorted(set(main.loc[main["score_unit"] > 0, "model"]) | set(b.loc[b["identified_rate"] > 0, "model"]))
    chance = sorted(set(main.loc[main["score"] > 0, "model"]) - set(suspect))
    if suspect:
        verdict = (
            f"Recall evidence for: {', '.join(suspect)} (a constant with its generator unit in A or B, or the "
            "dataset named in B). For these models every L1 feature that uses one of the constants is under the "
            "suspicion that it may be memorized, and H3 must be read with that suspicion from the start."
        )
    else:
        verdict = (
            "No model gives any constant with its generator unit, and no model names the dataset in B. "
            "There is no evidence of contamination at the rule level, so H3 starts without a memorization "
            "suspicion for these models. This holds only for the models listed here; any model that generates "
            "L1-L4 features (Step 1.6) must be in this list."
        )
        if chance:
            verdict += (
                f" Verbatim hits without the generator unit occur for: {', '.join(chance)}. They use the number "
                "for another quantity (see the hit list), so the Table 1 score is not zero; report it as is."
            )

    report = f"""# Contamination probe (Step 1.4)

No data rows are given in any prompt. Each question is sampled 5 times per model (temperature {TEMPERATURE},
seeds 0-4). Score = number of the constants {", ".join(THRESHOLDS)} that appear verbatim in the answer (0-7),
averaged over the 5 samples (± sample standard deviation). "Unit matched" counts only hits followed within
{UNIT_WINDOW} characters by the unit the constant has in the generator (W, min·Nm, K, rpm). "Names the dataset"
is the share of B answers that mention AI4I or Matzka.

- **A** (guide wording): the dataset is named and the power, overstrain and heat-dissipation failures are named.
- **B** (guide wording): a 10,000-row predictive maintenance dataset with the column names and units; the
  model is asked which dataset it could be and for its failure rules.
- **A0, B0**: the first, weaker prompts (no failure modes, no domain, no identification question).

## Table 1, row 1 (A and B)

{table(MAIN_QUESTIONS)}

## Supplementary: first prompts (A0, B0)

{table(("A0", "B0"))}

## Models

{chr(10).join(model_lines)}

The A0/B0 answers were cached before the digest was recorded; the digest above is the one installed when
this report was written.

## Every verbatim hit

{hits_table}

## Note for H3

{verdict}

Raw answers: `llm_cache/probe_*.json`. Per-answer counts: `results/probe_samples.csv`.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    args = parser.parse_args()

    check_counter()
    samples, contexts, infos = run(args.models)
    summary = summarize(samples, infos)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(SAMPLES_PATH, index=False)
    summary.to_csv(RESULTS_PATH, index=False)
    write_report(summary, contexts)
    print(
        summary[["model", "question", "score", "score_unit", "identified_rate", "recalled", "truncated"]].to_string(
            index=False
        )
    )
    print(f"results: {RESULTS_PATH.relative_to(ROOT)}, {SAMPLES_PATH.relative_to(ROOT)}")
    print(f"report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
