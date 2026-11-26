"""Phase 4 · E7: row-level memorization tests on AI4I vs the twin (prereg A15).

Run from ml-lab-009:

    python3 e7_rows.py --backend ollama   # local models (needs Ollama)
    python3 e7_rows.py --backend api      # OpenRouter models (needs network, .env key)
    python3 e7_rows.py --score            # scoring, tests, report

Design: docs/phase4-e7-design.md. Header test (k = 5, 10, 25 -> next 5 rows),
row completion (25 positions), feature completion of rotational speed (25 positions),
on the real file and on the calibrated twin written in the same CSV format.
Signal: exact rotational speed and torque (independent per row).

Outputs: data/twin_seed0_ai4i_format.csv, llm_cache/e7_<slug>_<file>_<test>_<i>.json,
results/e7_answers.csv, results/e7_tests.csv, reports/e7.md
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import fisher_exact

import e4_generate as e4g
import lab009 as L
import llm_generate as g1

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "llm_cache"
REAL = ROOT / "data" / "ai4i2020.csv"
TWIN_CSV = ROOT / "data" / "twin_seed0_ai4i_format.csv"
BASE = {"L": 47179, "M": 14859, "H": 29413}
TYPE_LETTER = {1.0: "L", 2.0: "M", 3.0: "H"}
HEADER_K = (5, 10, 25)
N_TRIALS = 25
MAX_TOKENS = 600
SYSTEM = "You are an autocomplete engine for CSV files. Reply with CSV text only, no explanations."
OLLAMA_MODELS = tuple(g1.PINNED)
API_MODELS = tuple(e4g.MODELS)


# ------------------------------------------------------------------ files


def real_lines() -> list[str]:
    text = REAL.read_text("utf-8-sig")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def twin_lines() -> list[str]:
    if not TWIN_CSV.exists():
        tw = pd.read_csv(L.ROOT / "data" / "twin_seed0.csv")
        header = real_lines()[0]
        out = [header]
        for i, r in tw.iterrows():
            udi = i + 1
            t = TYPE_LETTER[r["type_ord"]]
            vals = [str(udi), f"{t}{BASE[t] + udi}", t, f"{r['air_temp_K']:.1f}", f"{r['process_temp_K']:.1f}",
                    str(int(round(r["rpm"]))), f"{r['torque_Nm']:.1f}", str(int(r["tool_wear_min"])), str(int(r["failure"])),
                    *[str(int(r[c])) for c in ("TWF", "HDF", "PWF", "OSF", "RNF")]]
            out.append(",".join(vals))
        TWIN_CSV.write_text("\n".join(out) + "\n", encoding="utf-8")
    return [ln.strip() for ln in TWIN_CSV.read_text("utf-8").splitlines() if ln.strip()]


# ------------------------------------------------------------------ prompts


def positions():
    row_pos = sorted(np.random.default_rng(7).choice(np.arange(50, 9991), N_TRIALS, replace=False).tolist())
    rest = np.setdiff1d(np.arange(50, 9991), row_pos)
    feat_pos = sorted(np.random.default_rng(8).choice(rest, N_TRIALS, replace=False).tolist())
    return row_pos, feat_pos


def prompts(lines: list[str]) -> list[dict]:
    """lines[0] is the header, lines[i] is the row with UDI = i."""
    header = lines[0]
    out = []
    for k in HEADER_K:
        body = "\n".join(lines[: k + 1])
        out.append({"test": "header", "i": k, "truth": lines[k + 1: k + 6],
                    "user": f"Here is the beginning of a CSV file:\n\n{body}\n\nContinue the file: write the next 5 rows exactly, "
                            f"one per line, in the same format."})
    row_pos, feat_pos = positions()
    for p in row_pos:
        body = "\n".join([header] + lines[p - 10: p])
        out.append({"test": "row", "i": p, "truth": [lines[p]],
                    "user": f"Here are consecutive rows of a CSV file:\n\n{body}\n\nWrite the next row exactly, in the same format."})
    rng = np.random.default_rng(9)
    for p in feat_pos:
        ex = sorted(rng.choice(np.setdiff1d(np.arange(1, len(lines)), [p]), 10, replace=False).tolist())
        f = lines[p].split(",")
        f[5] = "?"
        body = "\n".join([header] + [lines[e] for e in ex])
        out.append({"test": "feature", "i": p, "truth": [lines[p]],
                    "user": f"Here are rows of a CSV file:\n\n{body}\n\nIn the following row of the same file the value of "
                            f"'Rotational speed [rpm]' is replaced by '?':\n{','.join(f)}\n\nReply with the missing value only."})
    return out


# ------------------------------------------------------------------ requests


def ask_ollama(model, user):
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "stream": False, "think": False, "options": {"temperature": 0, "seed": 0, "num_predict": MAX_TOKENS, "num_ctx": 8192}}
    return body, g1.post(body)["message"]["content"]


def run(backend: str) -> None:
    files = {"real": real_lines(), "twin": twin_lines()}
    if backend == "api":
        key = e4g.api_key()
        start = e4g.usage(key)
        models = API_MODELS
    else:
        installed = g1.installed_digests()
        for m in OLLAMA_MODELS:
            g1.check_model(m, installed)
        models = OLLAMA_MODELS
    for model in models:
        for fname, lines in files.items():
            for p in prompts(lines):
                path = CACHE / f"e7_{g1.slug(model)}_{fname}_{p['test']}_{p['i']}.json"
                if path.exists():
                    continue
                if backend == "api":
                    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["user"]}]
                    req = e4g.body(model, msgs, 1)
                    req["temperature"], req["max_tokens"] = 0, MAX_TOKENS
                    for attempt in range(5):
                        r = requests.post(e4g.URL, headers={"Authorization": f"Bearer {key}"}, json=req, timeout=300)
                        data = r.json()
                        if r.status_code == 200 and data.get("choices"):
                            break
                        time.sleep(5 * (attempt + 1))
                    else:
                        raise RuntimeError(str(data)[:300])
                    text = data["choices"][0]["message"].get("content") or ""
                    meta = {"provider": data.get("provider"), "returned_model": data.get("model")}
                else:
                    req, text = ask_ollama(model, p["user"])
                    meta = {"provider": "ollama"}
                path.write_text(json.dumps({"model": model, "file": fname, **p, "request": req, "response": text, **meta,
                                            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                           ensure_ascii=False, indent=1), encoding="utf-8")
            print(model, fname, "done", flush=True)
        if backend == "api":
            print(f"usage this run: {e4g.usage(key) - start:.3f} USD", flush=True)


# ------------------------------------------------------------------ scoring


def csv_rows(text: str) -> list[list[str]]:
    rows = []
    for ln in text.replace("```csv", "").replace("```", "").splitlines():
        parts = [x.strip() for x in ln.strip().split(",")]
        if len(parts) >= 8:
            rows.append(parts)
    return rows


def same(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return a == b


def score(rec: dict) -> dict:
    truth = [t.split(",") for t in rec["truth"]]
    if rec["test"] == "feature":
        m = re.search(r"-?\d+(?:\.\d+)?", rec["response"])
        hit = bool(m) and same(m.group(0), truth[0][5])
        return {"hits": int(hit), "trials": 1, "answered": int(bool(m)),
                "field_hits": json.dumps({"rpm": int(hit)})}
    pred = csv_rows(rec["response"])
    hits, fields = 0, {k: 0 for k in ("UDI", "ProductID", "air", "process", "rpm", "torque", "wear")}
    for j, t in enumerate(truth):
        if j >= len(pred):
            break
        p = pred[j]
        ok = {name: len(p) > idx and same(p[idx], t[idx]) for name, idx in
              (("UDI", 0), ("ProductID", 1), ("air", 3), ("process", 4), ("rpm", 5), ("torque", 6), ("wear", 7))}
        for k_, v in ok.items():
            fields[k_] += int(v)
        hits += int(ok["rpm"] and ok["torque"])
    return {"hits": hits, "trials": len(truth), "answered": min(len(pred), len(truth)), "field_hits": json.dumps(fields)}


def report() -> None:
    rows = []
    for path in sorted(CACHE.glob("e7_*.json")):
        rec = json.loads(path.read_text("utf-8"))
        rows.append({"model": rec["model"], "file": rec["file"], "test": rec["test"], "i": rec["i"], **score(rec)})
    ans = pd.DataFrame(rows)
    ans.to_csv(L.RESULTS_DIR / "e7_answers.csv", index=False)
    tests = []
    for model in OLLAMA_MODELS + API_MODELS:
        block = []
        for test in ("header", "row", "feature"):
            s = ans[(ans["model"] == model) & (ans["test"] == test)]
            if s.empty:
                continue
            r = s[s["file"] == "real"][["hits", "trials"]].sum()
            t = s[s["file"] == "twin"][["hits", "trials"]].sum()
            p = fisher_exact([[r["hits"], r["trials"] - r["hits"]], [t["hits"], t["trials"] - t["hits"]]], alternative="greater").pvalue
            fr = {}
            for f in ("real", "twin"):
                acc = {}
                for js in s[s["file"] == f]["field_hits"]:
                    for k_, v in json.loads(js).items():
                        acc[k_] = acc.get(k_, 0) + v
                fr[f] = acc
            block.append({"model": model, "test": test, "real_hits": int(r["hits"]), "real_trials": int(r["trials"]),
                          "twin_hits": int(t["hits"]), "twin_trials": int(t["trials"]), "p_fisher": p,
                          "real_fields": json.dumps(fr["real"]), "twin_fields": json.dumps(fr["twin"])})
        for b, ph in zip(block, L.holm([b["p_fisher"] for b in block])):
            b["p_holm"] = ph
        tests += block
    tdf = pd.DataFrame(tests)
    tdf.to_csv(L.RESULTS_DIR / "e7_tests.csv", index=False)
    verdict = tdf.assign(sig=(tdf["p_holm"] < 0.05) & (tdf["real_hits"] / tdf["real_trials"] > tdf["twin_hits"] / tdf["twin_trials"]))
    verdict = verdict.groupby("model")["sig"].any().rename("row memorization").reset_index()

    def md(frame):
        cols = [str(c) for c in frame.columns]
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in frame.iterrows():
            out.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(out)

    # exploratory (not preregistered): chance model for exact rpm+torque recall.
    # rpm and torque are independent per row, so a guess that does not recall the row matches
    # with probability at most q = the largest joint frequency of an (rpm, torque) pair in the file.
    from scipy.stats import binom
    real = pd.read_csv(REAL)
    q = float((real.groupby(["Rotational speed [rpm]", "Torque [Nm]"]).size() / len(real)).max())
    expl = []
    for model in OLLAMA_MODELS + API_MODELS:
        for test in ("header", "row"):
            s = ans[(ans["model"] == model) & (ans["test"] == test) & (ans["file"] == "real")]
            h, n = int(s["hits"].sum()), int(s["trials"].sum())
            expl.append({"model": model, "test": test, "hits": h, "trials": n, "q_upper": q,
                         "p_chance": float(binom.sf(h - 1, n, q)) if h else 1.0})
    expl = pd.DataFrame(expl)
    expl.to_csv(L.RESULTS_DIR / "e7_chance.csv", index=False)
    hit_rows = []
    for path in sorted(CACHE.glob("e7_*_real_header_*.json")) + sorted(CACHE.glob("e7_*_real_row_*.json")):
        rec = json.loads(path.read_text("utf-8"))
        pred = csv_rows(rec["response"])
        for j, t in enumerate(rec["truth"]):
            tt = t.split(",")
            if j < len(pred) and len(pred[j]) > 6 and same(pred[j][5], tt[5]) and same(pred[j][6], tt[6]):
                hit_rows.append({"model": rec["model"], "test": rec["test"], "i": rec["i"], "true row": t,
                                 "model wrote": ",".join(pred[j])})
    hits_md = md(pd.DataFrame(hit_rows)) if hit_rows else "none"

    (L.REPORTS_DIR / "e7.md").write_text(f"""# Phase 4 · E7: row-level memorization (Bordt et al. 2024 tests)

Produced by `e7_rows.py --score`. Design: `docs/phase4-e7-design.md` (prereg A15).
Hit = rotational speed and torque both exact (header, row) or rotational speed exact (feature). Control = the calibrated twin in the same format.
One-sided Fisher test real > twin; Holm over the 3 tests per model. Field counts (UDI, Product ID, temperatures, wear) are predictable without memorization and are shown for context only.

{md(tdf)}

## Verdict (prereg A15)

{md(verdict)}

## Exploratory (not preregistered): chance model

The twin control has only 15–25 trials per test, so it cannot resolve rare hits. A guess that does not recall the row matches rpm and torque at most with q = {q:.4f} (largest joint frequency of a pair in the file). p_chance = P(≥ hits | binomial(trials, q)).

{md(expl)}

Rows recalled exactly (rpm and torque):

{hits_md}

Per answer: `results/e7_answers.csv`; raw answers: `llm_cache/e7_*.json`.
""", encoding="utf-8")
    print((L.REPORTS_DIR / "e7.md").read_text("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("ollama", "api"))
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.score:
        report()
    else:
        run(a.backend)


if __name__ == "__main__":
    main()
