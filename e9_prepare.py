"""Phase 4 · E9: prepare NASA C-MAPSS FD001 splits and prompts (prereg A18).

Run from ml-lab-009:   python3 e9_prepare.py

Outputs:
    data/cmapss_fd001.csv               8 sensors + unit + RUL + failure (RUL <= 10)
    splits/cmapss_splits.json           70/30 engine-level split + few-shot cells
    prompts/rendered_e9/<cond>_g<seed>.json, prompts/manifest_e9.json
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_TXT = ROOT / "data" / "cmapss_train_FD001.txt"
OUT_CSV = ROOT / "data" / "cmapss_fd001.csv"
OUT_SPLITS = ROOT / "splits" / "cmapss_splits.json"
OUT_PROMPTS = ROOT / "prompts" / "rendered_e9"
MANIFEST = ROOT / "prompts" / "manifest_e9.json"
RULES = (ROOT / "prompts" / "templates" / "rules.txt").read_text("utf-8").strip()

RUL_WINDOW = 10
SIZES = (64, 128, 256, 512)
SEEDS = range(20)
GEN_SEEDS = (101, 102, 103, 104, 105)
CONDS = ("L1", "L2", "L3")

SENSORS = [
    ("T24_R", "s2", "total temperature at low-pressure compressor (LPC) outlet [degR]"),
    ("T30_R", "s3", "total temperature at high-pressure compressor (HPC) outlet [degR]"),
    ("T50_R", "s4", "total temperature at low-pressure turbine (LPT) outlet [degR]"),
    ("P30_psia", "s7", "total pressure at high-pressure compressor (HPC) outlet [psia]"),
    ("Nf_rpm", "s8", "physical fan speed [rev/min]"),
    ("Nc_rpm", "s9", "physical core speed [rev/min]"),
    ("Ps30_psia", "s11", "static pressure at high-pressure compressor (HPC) outlet [psia]"),
    ("phi_pps_psi", "s12", "ratio of fuel flow to Ps30 [pps/psi]"),
]
COLS = [c for c, _, _ in SENSORS]
ANON = {c: f"x{i + 1}" for i, c in enumerate(COLS)}
FORBIDDEN_L3 = re.compile(
    r"turbofan|engine|compressor|turbine|fan|core|fuel|pressure|temperature|psia|degR|rpm|C-?MAPSS|NASA|failure|maintenance|engineer",
    re.IGNORECASE,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_data_and_splits() -> tuple[pd.DataFrame, dict]:
    raw_cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    raw = pd.read_csv(RAW_TXT, sep=r"\s+", header=None, names=raw_cols)
    max_c = raw.groupby("unit")["cycle"].transform("max")
    rul = max_c - raw["cycle"]
    df = pd.DataFrame({"unit": raw["unit"].astype(int), "cycle": raw["cycle"].astype(int), "rul": rul.astype(int)})
    for name, src, _ in SENSORS:
        df[name] = raw[src].astype(float)
    df["failure"] = (rul <= RUL_WINDOW).astype(int)
    df.to_csv(OUT_CSV, index=False)

    units = np.sort(df["unit"].unique())
    rng = np.random.default_rng(0)
    perm = rng.permutation(units)
    train_units, test_units = sorted(int(u) for u in perm[:70]), sorted(int(u) for u in perm[70:])
    train_idx = np.flatnonzero(df["unit"].isin(train_units)).tolist()
    test_idx = np.flatnonzero(df["unit"].isin(test_units)).tolist()
    assert not (set(train_idx) & set(test_idx))
    y = df["failure"].to_numpy()
    tr_arr = np.asarray(train_idx)
    cells = {}
    for n in SIZES:
        for s in SEEDS:
            r = np.random.default_rng([n, s])
            for _ in range(1000):
                c = r.choice(tr_arr, size=n, replace=False)
                if y[c].sum() >= 2:
                    break
            else:
                raise RuntimeError(f"n={n} s={s}: too few positives")
            cells[f"{n}|{s}"] = sorted(int(i) for i in c)
    sp = {"protocol": "cmapss_fd001_engine_group_split", "rul_window": RUL_WINDOW,
          "train_units": train_units, "test_units": test_units,
          "train_indices": train_idx, "test_indices": test_idx,
          "train_rows": len(train_idx), "test_rows": len(test_idx),
          "train_positives": int(y[train_idx].sum()), "test_positives": int(y[test_idx].sum()),
          "cells": cells}
    OUT_SPLITS.write_text(json.dumps(sp), encoding="utf-8")
    return df, sp


def format_rows(df: pd.DataFrame, rows: list[int], anonymous: bool) -> str:
    names = [ANON[c] if anonymous else c for c in COLS] + ["y" if anonymous else "failure"]
    width = [max(len(n), 10) for n in names]
    lines = ["  " + "  ".join(n.rjust(w) for n, w in zip(names, width))]
    for r in rows:
        vals = [f"{df.at[r, c]:.2f}" for c in COLS] + [str(int(df.at[r, "failure"]))]
        lines.append("  " + "  ".join(v.rjust(w) for v, w in zip(vals, width)))
    return "\n".join(lines)


def build_prompts(df: pd.DataFrame, sp: dict) -> None:
    OUT_PROMPTS.mkdir(parents=True, exist_ok=True)
    test = set(sp["test_indices"])
    col_block = "\n".join(f"  {c.ljust(12)}  {desc}" for c, _, desc in SENSORS)
    manifest = {"rendered": {}}
    for g in GEN_SEEDS:
        cell = np.asarray(sp["cells"][f"512|{g - 101}"])
        rng = np.random.default_rng([5, g])
        y = df["failure"].to_numpy()[cell]
        rows = rng.permutation(np.r_[rng.choice(cell[y == 1], 5, replace=False),
                                     rng.choice(cell[y == 0], 5, replace=False)]).tolist()
        assert not (set(rows) & test)
        for cond in CONDS:
            if cond == "L3":
                system = "You are a data scientist."
                user = ("Binary classification problem. Columns: x1, x2, x3, x4, x5, x6, x7, x8. Target: y (0/1). "
                        "Very little labelled data is available.\n\n10 rows from the training data:\n"
                        + format_rows(df, rows, True) + "\n\nTask: propose AT MOST 8 new features, derived from these "
                        "columns, that will help separate y = 1 from y = 0.\n\n" + RULES)
                if FORBIDDEN_L3.search(system + "\n" + user):
                    raise AssertionError(f"L3 leak: {FORBIDDEN_L3.search(system + user).group(0)}")
            else:
                system = "You are an experienced aircraft propulsion and maintenance engineer and data scientist."
                user = ("We are building a model that predicts, from instantaneous engine sensor readings of a "
                        "commercial turbofan engine, whether the engine is near failure (within its last few cycles). "
                        f"Very little labelled data is available.\n\nColumns:\n{col_block}\n\n")
                if cond == "L2":
                    user += ("10 rows from the training data (failure = 1 means the engine is near failure):\n"
                             + format_rows(df, rows, False) + "\n\n")
                user += ("Task: propose AT MOST 8 new features, derived from these columns, that will help separate "
                         "near-failure states from normal operation.\n\n" + RULES)
            key = f"{cond}_g{g}"
            cmap = ANON if cond == "L3" else {c: c for c in COLS}
            rec = {"condition": cond, "gen_seed": g, "system": system, "user": user,
                   "row_indices": rows if cond != "L1" else [], "column_map": cmap,
                   "sha256": sha(system + "\n\n" + user)}
            (OUT_PROMPTS / f"{key}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
            manifest["rendered"][key] = rec["sha256"]
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"data: {len(df)} rows, train {sp['train_rows']} ({sp['train_positives']} pos), "
          f"test {sp['test_rows']} ({sp['test_positives']} pos); {len(manifest['rendered'])} prompts, "
          f"manifest sha256 {sha(MANIFEST.read_text('utf-8'))}")


def main() -> None:
    df, sp = build_data_and_splits()
    build_prompts(df, sp)


if __name__ == "__main__":
    main()
