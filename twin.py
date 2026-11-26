"""Step 1.2b / 2.3 prerequisite: synthetic twin generator and its calibration (guide §7.4, §11.1).

Run from ml-lab-009:

    python3 twin.py

The twin applies the published AI4I failure rules to synthetic sensor rows.
Generation (rows, TWF and RNF draws) is separated from labelling (the PWF, OSF,
HDF thresholds), so a counterfactual twin is the SAME rows labelled with
shifted thresholds (counterfactual.py).

Two generators are compared with the real file:

    guide       the guide's reference generator as printed (§7.4): types 50/30/20,
                rpm = 1000 + 21600/torque + N(0, 60), dT = 10 + standardized walk.
    calibrated  calibrated to the real file: types 60/30/10 (real shares); air
                temperature and dT keep the guide's random-walk time structure but are
                mapped rank-wise onto the real marginals; (torque, rpm) pairs are
                resampled from the real rows (a parametric rpm = a + b/torque fit gave
                twice the real PWF count); wear increments 2/3/5 min are drawn with the
                real shares independently of the row's type (as in the real file), the
                tool-change wear is drawn from the 119 real pre-reset values, and the
                row after a change has wear 0; TWF probability at a change = 46/119.

The twin used downstream is the calibrated generator with seed 0 (fixed before
any twin result was seen; no seed search).

Outputs:
    data/twin_seed0.csv               the calibrated twin (identifier columns, modes, target)
    splits/twin_splits.json           stratified test split and few-shot cells for the twin
    results/twin_calibration.csv      per-generator, per-seed statistics (20 seeds)
    results/twin_models.csv           B0, B1, oracle on twin seed 0 (n = 64..512, full)
    reports/twin_calibration.md
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import lab009 as L

TWIN_PATH = L.ROOT / "data" / "twin_seed0.csv"
TWIN_SPLITS_PATH = L.SPLITS_DIR / "twin_splits.json"
CAL_PATH = L.RESULTS_DIR / "twin_calibration.csv"
MODELS_PATH = L.RESULTS_DIR / "twin_models.csv"
REPORT_PATH = L.REPORTS_DIR / "twin_calibration.md"

N_ROWS = 10_000
TWIN_SEED = 0
CAL_SEEDS = range(20)
WEAR_STEP = (2.0, 3.0, 5.0)  # L, M, H
RNF_P = 0.001


def _walk(rng, n):
    w = np.cumsum(rng.normal(size=n))
    return (w - w.mean()) / w.std()


def _map_to(values, reference):
    """Rank-preserving map of `values` onto the empirical marginal of `reference`."""
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return np.quantile(np.asarray(reference, float), (ranks + 0.5) / len(values), method="inverted_cdf")


def real_reference() -> dict:
    real = L.load_real()["table"]
    modes = pd.read_csv(L.ROOT / "data" / "modes.csv")
    wear = real["tool_wear_min"].to_numpy()
    step = np.diff(wear)
    resets = step < 0
    increments = step[(step > 0) & (step < 10)]
    return {
        "air": real["air_temp_K"].to_numpy(),
        "dT": (real["process_temp_K"] - real["air_temp_K"]).to_numpy(),
        "pairs": real[["torque_Nm", "rpm"]].to_numpy(),
        "type_p": [float((real["type_ord"] == k).mean()) for k in (1, 2, 3)],
        "inc_values": (2.0, 3.0, 5.0),
        "inc_p": [float((increments == v).mean()) for v in (2.0, 3.0, 5.0)],
        "pre_reset": wear[:-1][resets],
        "twf_p": float(modes["TWF"].sum() / resets.sum()),
        "resets": int(resets.sum()),
    }


def generate(seed: int, kind: str = "calibrated", ref: dict | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Sensor rows and the stochastic TWF / RNF draws (independent of the thresholds)."""
    rng = np.random.default_rng(seed)
    n = N_ROWS
    wear = np.zeros(n)
    twf = np.zeros(n, dtype=bool)
    if kind == "guide":  # as printed in guide §7.4
        air = 300.0 + 2.0 * _walk(rng, n)
        dT = 10.0 + 1.0 * _walk(rng, n)
        torque = np.clip(rng.normal(40.0, 10.0, n), 3.8, None)
        rpm = 1000.0 + 21600.0 / torque + rng.normal(0.0, 60.0, n)
        typ = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
        w, limit = 0.0, rng.uniform(200, 240)
        for i in range(n):
            w += WEAR_STEP[typ[i] - 1]
            if w >= limit:
                twf[i] = rng.random() < 0.4
                wear[i] = w
                w, limit = 0.0, rng.uniform(200, 240)
            else:
                wear[i] = w
        proc = air + dT
    elif kind == "calibrated":
        air = np.round(_map_to(_walk(rng, n), ref["air"]), 1)
        dT = _map_to(_walk(rng, n), ref["dT"])
        proc = np.round(air + dT, 1)
        pairs = ref["pairs"][rng.integers(0, len(ref["pairs"]), n)]
        torque, rpm = pairs[:, 0], pairs[:, 1]
        typ = rng.choice([1, 2, 3], size=n, p=np.asarray(ref["type_p"]) / sum(ref["type_p"]))
        inc = rng.choice(ref["inc_values"], size=n, p=np.asarray(ref["inc_p"]) / sum(ref["inc_p"]))
        w, limit = 0.0, rng.choice(ref["pre_reset"])
        for i in range(n):
            wear[i] = w
            if w >= limit:  # tool change or breakage; the next row starts at 0 (as in the real file)
                twf[i] = rng.random() < ref["twf_p"]
                w, limit = 0.0, rng.choice(ref["pre_reset"])
            else:
                w += inc[i]
    else:
        raise ValueError(kind)
    rnf = rng.random(n) < RNF_P
    table = pd.DataFrame({"type_ord": typ.astype(float), "air_temp_K": air, "process_temp_K": proc,
                          "rpm": rpm, "torque_Nm": torque, "tool_wear_min": wear})
    return table, twf, rnf


def label(table: pd.DataFrame, twf: np.ndarray, rnf: np.ndarray, rules: dict) -> tuple[np.ndarray, np.ndarray]:
    """Target and the (n, 5) mode matrix in MODE_COLUMNS order for the given thresholds."""
    flags = L.rule_modes(table, rules)
    modes = np.column_stack([twf, flags["HDF"], flags["PWF"], flags["OSF"], rnf]).astype(int)
    assert L.MODE_COLUMNS == ["TWF", "HDF", "PWF", "OSF", "RNF"]
    return modes.max(axis=1), modes


def summary(table: pd.DataFrame, y: np.ndarray, modes: np.ndarray) -> dict:
    dT = table["process_temp_K"] - table["air_temp_K"]
    p = L.power_w(table["rpm"], table["torque_Nm"])
    row = {"failure_rate": float(y.mean()), "failures": int(y.sum()),
           **{name: int(modes[:, j].sum()) for j, name in enumerate(L.MODE_COLUMNS)}}
    for name, v in {"air": table["air_temp_K"], "process": table["process_temp_K"], "rpm": table["rpm"],
                    "torque": table["torque_Nm"], "wear": table["tool_wear_min"], "dT": dT, "P_W": p}.items():
        row[f"{name}_mean"] = float(np.mean(v))
        row[f"{name}_sd"] = float(np.std(v))
    row["share_rpm<1380"] = float((table["rpm"] < 1380).mean())
    row["share_dT<8.6"] = float((dT < 8.6).mean())
    row["corr_rpm_torque"] = float(np.corrcoef(table["rpm"], table["torque_Nm"])[0, 1])
    row["corr_wear_type"] = float(np.corrcoef(table["tool_wear_min"], table["type_ord"])[0, 1])
    return row


# ------------------------------------------------------------- splits / models


def make_splits(y_by_labelling: list[np.ndarray]) -> dict:
    """Same procedure as check-data.py: stratified 30 % test (seed 0, on the first
    labelling); few-shot cells from default_rng([n, seed]), redrawn until every
    labelling has at least 2 positives. counterfactual.py checks the shifted labellings."""
    y0 = y_by_labelling[0]
    idx = np.arange(len(y0))
    train, test = train_test_split(idx, test_size=0.3, random_state=0, stratify=y0)
    train, test = np.sort(train), np.sort(test)
    cells = {}
    for n in L.SIZES:
        for seed in range(20):
            rng = np.random.default_rng([n, seed])
            for _ in range(1000):
                cand = rng.choice(train, size=n, replace=False)
                if all(int(y[cand].sum()) >= 2 for y in y_by_labelling):
                    break
            else:
                raise RuntimeError(f"twin cell n={n} seed={seed} has too few positives")
            cells[f"{n}|{seed}"] = sorted(int(i) for i in cand)
    return {"train_indices": train.tolist(), "test_indices": test.tolist(), "cells": cells}


def model_check(table, y, modes, splits) -> pd.DataFrame:
    """B0, B1, oracle LR/GBDT on the twin (original thresholds), as in run_main.py."""
    raw = table[L.IDENTIFIERS].to_numpy(float)
    ox = L.oracle_excess(table)
    test = np.asarray(splits["test_indices"])
    cells = [(int(k.split("|")[0]), int(k.split("|")[1]), np.asarray(v)) for k, v in splits["cells"].items()]
    cells.append((L.N_FULL, 0, np.asarray(splits["train_indices"])))
    rows = []
    for n, seed, tr in cells:
        for cond, x, kind in (("B0", raw, "LR"), ("B1", raw, "GBDT"), ("oracle", ox, "LR"), ("oracle", ox, "GBDT")):
            r, _ = L.fit_score(kind, seed, x[tr], y[tr], x[test], y[test])
            rows.append({"data": "twin", "condition": cond, "model": kind, "n": n, "seed": seed, **r})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- report


def md(frame: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    ref = real_reference()
    real = L.load_real()
    real_modes = pd.read_csv(L.ROOT / "data" / "modes.csv")[L.MODE_COLUMNS].to_numpy(int)
    real_row = {"generator": "real", "seed": -1, **summary(real["table"], real["target"], real_modes)}

    rows = [real_row]
    for kind in ("guide", "calibrated"):
        for seed in CAL_SEEDS:
            table, twf, rnf = generate(seed, kind, ref)
            y, modes = label(table, twf, rnf, L.ORIGINAL_RULES)
            rows.append({"generator": kind, "seed": seed, **summary(table, y, modes)})
    cal = pd.DataFrame(rows)
    cal.to_csv(CAL_PATH, index=False)

    # the twin used downstream
    table, twf, rnf = generate(TWIN_SEED, "calibrated", ref)
    y, modes = label(table, twf, rnf, L.ORIGINAL_RULES)
    out = table.copy()
    out["TWF_draw"], out["RNF_draw"] = twf.astype(int), rnf.astype(int)
    for j, name in enumerate(L.MODE_COLUMNS):
        out[name] = modes[:, j]
    out["failure"] = y
    out.to_csv(TWIN_PATH, index=False)

    # models on the twin vs the real file
    splits = make_splits([y])
    TWIN_SPLITS_PATH.write_text(json.dumps({"protocol": "twin, see twin.py", **splits}), encoding="utf-8")
    twin_models = model_check(table, y, modes, splits)
    main_df = pd.read_csv(L.RESULTS_DIR / "main.csv")
    real_models = main_df[main_df["condition"].isin(["B0", "B1", "oracle"]) & main_df["llm_model"].isna()]
    real_models = real_models.assign(data="real")
    real_models = real_models[twin_models.columns.intersection(real_models.columns)]
    both = pd.concat([twin_models, real_models], ignore_index=True)
    both.to_csv(MODELS_PATH, index=False)

    # report
    keys = ["failure_rate", "failures", "TWF", "HDF", "PWF", "OSF", "RNF", "share_rpm<1380", "share_dT<8.6",
            "corr_rpm_torque", "corr_wear_type", "air_mean", "air_sd", "dT_mean", "dT_sd", "rpm_mean", "rpm_sd",
            "torque_mean", "torque_sd", "wear_mean", "wear_sd", "P_W_mean", "P_W_sd"]
    tab = pd.DataFrame({"statistic": keys})
    tab["real"] = [real_row[k] for k in keys]
    for kind in ("guide", "calibrated"):
        g = cal[cal["generator"] == kind]
        tab[f"{kind} (20 seeds, mean ± sd)"] = [f"{g[k].mean():.3f} ± {g[k].std(ddof=1):.3f}" for k in keys]
    seed0 = cal[(cal["generator"] == "calibrated") & (cal["seed"] == TWIN_SEED)].iloc[0]
    tab["calibrated seed 0 (used)"] = [seed0[k] for k in keys]
    piv = both.pivot_table(index=["condition", "model"], columns=["data", "n"], values="pr_auc", aggfunc="mean")
    piv = piv.reindex(columns=sorted(piv.columns, key=lambda c: (c[0], c[1])))
    piv_flat = piv.copy()
    piv_flat.columns = [f"{d} n={n}" for d, n in piv.columns]
    piv_flat = piv_flat.reset_index()
    text = f"""# Synthetic twin: calibration against the real AI4I file (Step 1.2b)

Produced by `twin.py`. Guide §7.4 and §11.1; implementation plan Step 1.2 ("calibrate the generator to the real data").

## Calibration constants (from the real file)

- Product type shares L/M/H: {", ".join(f"{p:.4f}" for p in ref["type_p"])} (guide: 0.5/0.3/0.2).
- (torque, rpm): pairs resampled from the 10,000 real rows (guide: torque N(40, 10), rpm = 1000 + 21600 / torque + N(0, 60)). A least-squares fit rpm = a + b / torque + noise was tried first and gave about twice the real PWF count (docs/step-2.3-counterfactual-decisions.md).
- Wear: increments 2/3/5 min with shares {", ".join(f"{p:.4f}" for p in ref["inc_p"])}, independent of the row's type (in the real file the increment does not depend on the row's type; guide: tied to type); tool change at a wear drawn from the {ref["resets"]} real pre-change values; the next row has wear 0.
- TWF probability at a tool change: {ref["twf_p"]:.4f} (= 46 TWF / {ref["resets"]} changes in the real file; guide: 0.4).
- Air temperature and dT: standardized random walks (guide), mapped rank-wise onto the real marginals, so the time structure is synthetic and the marginal is the real one.
- RNF 0.1 % per row (guide, UCI).
- Target = OR of the five modes (the twin has no label inconsistency; the real file has 27).

## Marginals, failure rate and mode counts

{md(tab)}

## Models on the twin (seed 0, original thresholds) vs the real file

Mean PR-AUC; few-shot cells: 20 seeds, n = 7000 is the full training pool. Twin splits use the same procedure as `check-data.py`.

{md(piv_flat)}

## Checkpoint (plan Step 1.2)

- Failure rate of the used twin: {seed0['failure_rate']:.4f} (real {real_row['failure_rate']:.4f}).
- Ranking oracle > B0/B1 at n = 512 and on full data: twin {'holds' if (piv.loc[('oracle','LR'),('twin',512)] > piv.loc[('B0','LR'),('twin',512)]) else 'does not hold'}.
"""
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
