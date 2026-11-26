"""Step 1.5: build the L1-L4 feature-engineering prompts and check them for leaks.

Run from ml-lab-009:

    python3 prompts/build.py             # render + checks
    python3 prompts/build.py --measure   # also measure prompt length in each Ollama model

Templates: prompts/templates/L1.txt ... L4.txt (+ rules.txt, shared).
For each condition and generation seed 101-105 one prompt is rendered to
prompts/rendered/<cond>_g<seed>.json. L1 and L4 contain no data rows, so their
five prompts are identical. L2 and L3 contain 10 training rows (5 failures,
5 non-failures) drawn from the n = 512 few-shot subset with seed
(generation seed - 101), never from the test set (prereg §4).

Checks (the script stops on any failure):
    * no example row is a test row; all rows come from that seed's n = 512 subset;
    * each L2/L3 prompt has exactly 10 rows, 5 of them failures;
    * no prompt contains any of the 7 generator constants (probe.py counter);
    * no prompt names the dataset, a failure mode, or a mode code;
    * L3 contains none of the column names, units or domain words;
    * L1 and L2 use the same wording apart from the rows (L2 minus rows == L1);
    * the column identifiers in L1/L2/L4 are exactly the ones Step 1.7 parses.

Outputs:
    prompts/rendered/*.json   system + user text, row indices, SHA-256
    prompts/manifest.json     SHA-256 of every template and rendered prompt
    reports/prompts.md        checks, token lengths, one example per condition
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from probe import IDENTIFY, count_thresholds  # noqa: E402

TEMPLATES = HERE / "templates"
RENDERED = HERE / "rendered"
MANIFEST_PATH = HERE / "manifest.json"
REPORT_PATH = ROOT / "reports" / "prompts.md"
MODELING_PATH = ROOT / "data" / "modeling.csv"
SPLITS_DIR = ROOT / "splits"

CONDITIONS = ("L1", "L2", "L3", "L4")
GEN_SEEDS = (101, 102, 103, 104, 105)
ROW_POOL_N = 512
N_POS, N_NEG = 5, 5
MODELS = ("qwen3.5:9b", "gemma4:latest", "gemma3:4b")
OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
LONG_CONTEXT = 16_384

TYPE_CODE = {"L": 1, "M": 2, "H": 3}  # prereg §2: same encoding as baselines.py
# Identifier in the prompt -> column in data/modeling.csv. Step 1.7 uses this map.
COLUMNS = {
    "type_ord": "Type",
    "air_temp_K": "Air temperature [K]",
    "process_temp_K": "Process temperature [K]",
    "rpm": "Rotational speed [rpm]",
    "torque_Nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
ANON = {name: f"x{i + 1}" for i, name in enumerate(COLUMNS)}
TARGET = "Machine failure"

FORBIDDEN_ALL = re.compile(
    r"tool wear failure|heat dissipation|power failure|overstrain|random failure"
    r"|\b(TWF|HDF|PWF|OSF|RNF)\b|UCI|Kaggle",
    re.IGNORECASE,
)
FORBIDDEN_L3 = re.compile(
    r"type|air|process|temp|rpm|rev|torque|tool|wear|Nm\b|\[K\]|\bK\b|kelvin|machine|milling|CNC"
    r"|spindle|failure|maintenance|manufactur|engineer|speed",
    re.IGNORECASE,
)


# ------------------------------------------------------------------ helpers


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_template(name: str) -> tuple[str, str]:
    text = (TEMPLATES / f"{name}.txt").read_text(encoding="utf-8")
    rules = (TEMPLATES / "rules.txt").read_text(encoding="utf-8").strip()
    head, user = text.split("[USER]\n", 1)
    system = head.replace("[SYSTEM]\n", "", 1).strip()
    return system, user.replace("{RULES}", rules).strip()


def load_frame() -> pd.DataFrame:
    raw = pd.read_csv(MODELING_PATH)
    frame = pd.DataFrame({name: raw[source] for name, source in COLUMNS.items()})
    frame["type_ord"] = raw["Type"].map(TYPE_CODE)
    if frame["type_ord"].isna().any():
        raise ValueError("unknown product type")
    frame["failure"] = raw[TARGET].astype(int)
    return frame


def pick_rows(frame: pd.DataFrame, gen_seed: int, test: set[int], pool: set[int]) -> list[int]:
    """5 failures + 5 non-failures from the n = 512 subset of seed gen_seed - 101."""
    fewshot = json.loads((SPLITS_DIR / "fewshot.json").read_text(encoding="utf-8"))
    subset = np.asarray(fewshot["by_n"][str(ROW_POOL_N)][str(gen_seed - 101)]["indices"], dtype=int)
    rng = np.random.default_rng([5, gen_seed])
    labels = frame["failure"].to_numpy()[subset]
    pos = rng.choice(subset[labels == 1], N_POS, replace=False)
    neg = rng.choice(subset[labels == 0], N_NEG, replace=False)
    rows = rng.permutation(np.r_[pos, neg]).tolist()
    if set(rows) & test:
        raise AssertionError(f"g{gen_seed}: example rows include test rows")
    if not set(rows) <= pool or not set(rows) <= set(subset.tolist()):
        raise AssertionError(f"g{gen_seed}: example rows outside the training subset")
    return [int(r) for r in rows]


def format_rows(frame: pd.DataFrame, rows: list[int], anonymous: bool) -> str:
    names = [ANON[c] if anonymous else c for c in COLUMNS] + ["y" if anonymous else "failure"]
    width = [max(len(n), 8) for n in names]
    lines = ["  " + "  ".join(n.rjust(w) for n, w in zip(names, width))]
    for r in rows:
        values = [str(int(frame.at[r, "type_ord"]))]
        values += [f"{frame.at[r, c]:.1f}" for c in list(COLUMNS)[1:]]
        values += [str(int(frame.at[r, "failure"]))]
        lines.append("  " + "  ".join(v.rjust(w) for v, w in zip(values, width)))
    return "\n".join(lines)


# ------------------------------------------------------------------- render


def render(frame: pd.DataFrame) -> list[dict]:
    stratified = json.loads((SPLITS_DIR / "stratified.json").read_text(encoding="utf-8"))
    test, pool = set(stratified["test_indices"]), set(stratified["train_indices"])
    prompts = []
    for cond in CONDITIONS:
        system, user = load_template(cond)
        for gen_seed in GEN_SEEDS:
            rows: list[int] = []
            text = user
            if "{ROWS}" in user:
                rows = pick_rows(frame, gen_seed, test, pool)
                text = user.replace("{ROWS}", format_rows(frame, rows, anonymous=cond == "L3"))
            prompts.append(
                {
                    "condition": cond,
                    "gen_seed": gen_seed,
                    "system": system,
                    "user": text,
                    "row_indices": rows,
                    "row_failures": int(frame["failure"].to_numpy()[rows].sum()) if rows else 0,
                    "column_map": ANON if cond == "L3" else {c: c for c in COLUMNS},
                    "sha256": sha(system + "\n\n" + text),
                }
            )
    return prompts


# ------------------------------------------------------------------- checks


def check(prompts: list[dict]) -> list[str]:
    notes = []
    for p in prompts:
        tag = f"{p['condition']} g{p['gen_seed']}"
        full = p["system"] + "\n" + p["user"]
        leaked = [v for v, hit in count_thresholds(full).items() if hit]
        if leaked:
            raise AssertionError(f"{tag}: contains generator constants {leaked}")
        if IDENTIFY.search(full) or FORBIDDEN_ALL.search(full):
            raise AssertionError(f"{tag}: names the dataset or a failure mode")
        if p["condition"] in ("L2", "L3"):
            if len(p["row_indices"]) != N_POS + N_NEG or p["row_failures"] != N_POS:
                raise AssertionError(f"{tag}: expected 10 rows with 5 failures")
            body = [l for l in p["user"].splitlines() if re.match(r"^\s+[\d.]+(\s+[\d.]+){6}$", l)]
            if len(body) != N_POS + N_NEG:
                raise AssertionError(f"{tag}: {len(body)} data rows rendered, expected 10")
        if p["condition"] == "L3":
            hit = FORBIDDEN_L3.search(full)
            if hit:
                raise AssertionError(f"{tag}: anonymous prompt contains {hit.group(0)!r}")
        if p["condition"] in ("L1", "L2", "L4"):
            for name in COLUMNS:
                if not re.search(rf"^\s+{re.escape(name)}\s", p["user"], re.MULTILINE):
                    raise AssertionError(f"{tag}: column {name} missing from the column table")
    # L2 = L1 + the row block, nothing else.
    _, l1 = load_template("L1")
    _, l2 = load_template("L2")
    l2_without_rows = re.sub(r"\n10 rows from the training data.*?\n\{ROWS\}\n", "", l2, flags=re.S)
    if l2_without_rows != l1:
        raise AssertionError("L2 differs from L1 in more than the row block")
    notes.append("L2 equals L1 plus the row block (checked on the templates).")
    for cond in ("L1", "L4"):
        if len({p["sha256"] for p in prompts if p["condition"] == cond}) != 1:
            raise AssertionError(f"{cond} prompts differ across seeds")
    notes.append("L1 and L4 are identical across the five generation seeds (no rows).")
    distinct = {c: len({tuple(p["row_indices"]) for p in prompts if p["condition"] == c}) for c in ("L2", "L3")}
    notes.append(f"Distinct row sets: L2 {distinct['L2']}, L3 {distinct['L3']} (one per generation seed).")
    same_rows = all(
        a["row_indices"] == b["row_indices"]
        for a in prompts
        if a["condition"] == "L2"
        for b in prompts
        if b["condition"] == "L3" and b["gen_seed"] == a["gen_seed"]
    )
    if not same_rows:
        raise AssertionError("L2 and L3 must show the same rows for the same generation seed")
    notes.append("L2 and L3 show the same rows for the same generation seed (only names differ).")
    return notes


# ------------------------------------------------------------------ measure


def prompt_tokens(model: str, prompt: dict, num_ctx: int | None) -> int:
    options = {"num_predict": 1, "temperature": 0}
    if num_ctx:
        options["num_ctx"] = num_ctx
    body = {
        "model": model,
        "messages": [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": prompt["user"]}],
        "stream": False,
        "think": False,
        "options": options,
    }
    req = urllib.request.Request(OLLAMA_CHAT, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return int(json.loads(r.read())["prompt_eval_count"])


def measure(prompts: list[dict]) -> pd.DataFrame:
    """Prompt tokens with the server's default context and with a long one.

    Equal counts mean the default context did not cut the prompt. The longest
    prompt per condition is measured (L2/L3 differ only in their rows).
    """
    rows = []
    for model in MODELS:
        for cond in CONDITIONS:
            group = [p for p in prompts if p["condition"] == cond]
            longest = max(group, key=lambda p: len(p["user"]))
            default = prompt_tokens(model, longest, None)
            long = prompt_tokens(model, longest, LONG_CONTEXT)
            rows.append({"model": model, "condition": cond, "gen_seed": longest["gen_seed"],
                         "tokens_default_ctx": default, f"tokens_ctx_{LONG_CONTEXT}": long,
                         "cut_by_default_ctx": default != long})
            print(f"{model:14s} {cond} tokens={long} default_ctx={default}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- main


def write_outputs(prompts: list[dict], notes: list[str], tokens: pd.DataFrame | None) -> None:
    RENDERED.mkdir(parents=True, exist_ok=True)
    for p in prompts:
        path = RENDERED / f"{p['condition']}_g{p['gen_seed']}.json"
        path.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    templates = sorted(TEMPLATES.glob("*.txt"))
    manifest = {
        "templates": {t.name: sha(t.read_text(encoding="utf-8")) for t in templates},
        "rendered": {f"{p['condition']}_g{p['gen_seed']}": p["sha256"] for p in prompts},
        "build_py": sha(Path(__file__).read_text(encoding="utf-8")),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha(MANIFEST_PATH.read_text(encoding="utf-8"))

    token_md = "Not measured (run with `--measure`)."
    if tokens is not None:
        cols = list(tokens.columns)
        token_md = "\n".join(
            ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            + ["| " + " | ".join(str(v) for v in row) + " |" for row in tokens.itertuples(index=False)]
        )
    examples = []
    for cond in CONDITIONS:
        p = next(x for x in prompts if x["condition"] == cond and x["gen_seed"] == GEN_SEEDS[0])
        examples.append(f"### {cond} (g{GEN_SEEDS[0]})\n\n```text\n[SYSTEM]\n{p['system']}\n\n[USER]\n{p['user']}\n```")
    rows_md = "\n".join(
        f"| {p['gen_seed']} | {ROW_POOL_N} / seed {p['gen_seed'] - 101} | {', '.join(map(str, p['row_indices']))} |"
        for p in prompts
        if p["condition"] == "L2"
    )
    report = f"""# Feature-engineering prompts (Step 1.5)

Templates: `prompts/templates/`. Rendered prompts: `prompts/rendered/`. Manifest SHA-256: `{manifest_sha}`.

## Checks (all passed)

- No example row is a test row; every row comes from the n = {ROW_POOL_N} few-shot subset of seed (generation seed − 101).
- Each L2/L3 prompt has 10 rendered rows, 5 of them failures.
- No prompt contains any of the 7 generator constants, names the dataset, or names a failure mode.
- L3 contains no column name, unit or domain word.
- The column tables of L1, L2 and L4 list exactly the identifiers Step 1.7 will parse.
{chr(10).join("- " + n for n in notes)}

## Example rows (row positions in `data/modeling.csv`)

| Generation seed | Drawn from | Rows (L2 and L3) |
|---:|---|---|
{rows_md}

## Prompt length

{token_md}

## Prompts

{chr(10).join(examples)}
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"manifest sha256: {manifest_sha}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    frame = load_frame()
    prompts = render(frame)
    notes = check(prompts)
    tokens = measure(prompts) if args.measure else None
    write_outputs(prompts, notes, tokens)
    print(f"{len(prompts)} prompts rendered, checks passed; report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
