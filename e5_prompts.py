"""Phase 4 · E5: prompts for the three new-law datasets (prereg A14).

Run from ml-lab-009 after e5_data.py:   python3 e5_prompts.py

For each dataset (archard, thermal, bearing) and generation seed 101-105:
    L1  named columns with units and a correct domain story, no rows
    L2  L1 + 10 training rows (5 failures, 5 non-failures) from the n = 512 cell of
        seed (gen_seed - 101); never test rows
    L3  anonymous x1..x6, neutral role, the same 10 rows
The shared rules block is prompts/templates/rules.txt (A5), unchanged.

Checks: no test row; 10 rows with 5 failures; no threshold value of
data/e5_secret/params.json appears in any prompt; L3 contains no column name, unit
or domain word; no failure mode is described.

Outputs: prompts/rendered_e5/<ds>_<cond>_g<seed>.json, prompts/manifest_e5.json
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SECRET = ROOT / "data" / "e5_secret"
OUT = ROOT / "prompts" / "rendered_e5"
MANIFEST = ROOT / "prompts" / "manifest_e5.json"
RULES = (ROOT / "prompts" / "templates" / "rules.txt").read_text("utf-8").strip()
GEN_SEEDS = (101, 102, 103, 104, 105)
CONDS = ("L1", "L2", "L3")

DOMAIN = {
    "archard": {
        "system": "You are an experienced tribology and maintenance engineer and data scientist.",
        "story": "We are building a model that predicts, from the records of a plain-bearing (bushing) test rig, "
                 "whether the bushing will fail at the next inspection.",
        "what": "failures from normal inspections",
        "cols": [("grade", "bushing material grade (1 = soft bronze, 2 = hard bronze, 3 = hardened steel)"),
                 ("load_N", "normal contact load on the bushing [N]"),
                 ("speed_m_s", "sliding speed at the contact [m/s]"),
                 ("runtime_h", "operating time since the bushing was installed [h]"),
                 ("oil_temp_C", "lubricant temperature [degC]"),
                 ("humidity_pct", "ambient relative humidity [%]")],
    },
    "thermal": {
        "system": "You are an experienced machine-tool design and maintenance engineer and data scientist.",
        "story": "We are building a model that predicts, from the records of precision machine spindles, "
                 "whether the spindle will fail during the next run.",
        "what": "failures from normal runs",
        "cols": [("material", "shaft material (1 = carbon steel, 2 = stainless steel, 3 = aluminium alloy)"),
                 ("length_mm", "free length of the shaft between its bearings [mm]"),
                 ("op_temp_C", "shaft operating temperature [degC]"),
                 ("amb_temp_C", "ambient (housing) temperature [degC]"),
                 ("clearance_um", "axial clearance at assembly, cold [micrometres]"),
                 ("speed_rpm", "spindle speed [rev/min]")],
    },
    "bearing": {
        "system": "You are an experienced rotating-equipment reliability engineer and data scientist.",
        "story": "We are building a model that predicts, from the records of centrifugal pumps, "
                 "whether the pump's rolling bearing will fail before the next service.",
        "what": "failures from normal service intervals",
        "cols": [("btype", "bearing type (1 = ball bearing, 2 = roller bearing)"),
                 ("C_kN", "basic dynamic load rating of the bearing [kN]"),
                 ("P_kN", "equivalent dynamic load on the bearing [kN]"),
                 ("speed_rpm", "shaft speed [rev/min]"),
                 ("hours_h", "operating hours since the bearing was installed [h]"),
                 ("visc_cSt", "lubricant viscosity at operating temperature [cSt]")],
    },
}
FORBIDDEN_L3 = re.compile(
    r"bush|bronze|steel|alumin|load|speed|wear|oil|lubric|humid|shaft|spindle|clearance|expansion|bearing|pump|"
    r"rev|rpm|kN|\bN\b|degC|micromet|hours|cSt|viscos|failure|maintenance|engineer|temperature|tribolog",
    re.IGNORECASE)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fmt(v: float, integer: bool) -> str:
    return str(int(round(v))) if integer or abs(v) >= 100 else f"{v:.4g}"


def table(frame: pd.DataFrame, rows: list[int], cols: list[str], anonymous: bool) -> str:
    names = [f"x{i + 1}" for i in range(len(cols))] if anonymous else list(cols)
    names.append("y" if anonymous else "failure")
    width = [max(len(n), 9) for n in names]
    lines = ["  " + "  ".join(n.rjust(w) for n, w in zip(names, width))]
    for r in rows:
        vals = [fmt(frame.at[r, c], i == 0) for i, c in enumerate(cols)] + [str(int(frame.at[r, "failure"]))]
        lines.append("  " + "  ".join(v.rjust(w) for v, w in zip(vals, width)))
    return "\n".join(lines)


def user_text(ds: str, cond: str, rows_txt: str | None) -> tuple[str, str]:
    d = DOMAIN[ds]
    if cond == "L3":
        system = "You are a data scientist."
        user = ("Binary classification problem. Columns: x1, x2, x3, x4, x5, x6. Target: y (0/1). "
                "Very little labelled data is available.\n\n10 rows from the training data:\n" + rows_txt +
                "\n\nTask: propose AT MOST 8 new features, derived from these columns, that will help separate "
                "y = 1 from y = 0.\n\n" + RULES)
        return system, user
    colt = "\n".join(f"  {n.ljust(14)}  {desc}" for n, desc in d["cols"])
    user = f"{d['story']} Very little labelled data is available.\n\nColumns:\n{colt}\n\n"
    if cond == "L2":
        user += f"10 rows from the training data (failure = 1 means a failure occurred):\n{rows_txt}\n\n"
    user += (f"Task: propose AT MOST 8 new features, derived from these columns, that will help separate "
             f"{d['what']}.\n\n{RULES}")
    return d["system"], user


def main() -> None:
    params = json.loads((SECRET / "params.json").read_text("utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"rendered": {}}
    for ds, d in DOMAIN.items():
        cols = [c for c, _ in d["cols"]]
        assert cols == params[ds]["columns"], ds
        frame = pd.read_csv(SECRET / f"{ds}.csv")
        sp = json.loads((SECRET / f"{ds}_splits.json").read_text("utf-8"))
        test = set(sp["test_indices"])
        secret_strings = {f"{v:g}" for v in params[ds]["thresholds"].values()}
        for g in GEN_SEEDS:
            cell = np.asarray(sp["cells"][f"512|{g - 101}"])
            rng = np.random.default_rng([5, g])
            y = frame["failure"].to_numpy()[cell]
            rows = rng.permutation(np.r_[rng.choice(cell[y == 1], 5, replace=False),
                                         rng.choice(cell[y == 0], 5, replace=False)]).tolist()
            if set(rows) & test:
                raise AssertionError("test row in prompt")
            for cond in CONDS:
                rows_txt = table(frame, rows, cols, anonymous=cond == "L3") if cond != "L1" else None
                system, user = user_text(ds, cond, rows_txt)
                full = system + "\n" + user
                # threshold values must not appear (rows are data, not rules; check the non-row text)
                text_wo_rows = full.replace(rows_txt, "") if rows_txt else full
                leaked = [s for s in secret_strings if re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", text_wo_rows)]
                if leaked:
                    raise AssertionError(f"{ds} {cond}: threshold value in prompt text: {leaked}")
                if cond == "L3" and FORBIDDEN_L3.search(full):
                    raise AssertionError(f"{ds} L3: domain word {FORBIDDEN_L3.search(full).group(0)!r}")
                cmap = {c: (f"x{i + 1}" if cond == "L3" else c) for i, c in enumerate(cols)}
                key = f"{ds}_{cond}_g{g}"
                rec = {"dataset": ds, "condition": cond, "gen_seed": g, "system": system, "user": user,
                       "row_indices": rows if cond != "L1" else [], "column_map": cmap, "sha256": sha(system + "\n\n" + user)}
                (OUT / f"{key}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
                manifest["rendered"][key] = rec["sha256"]
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(len(manifest["rendered"]), "prompts; manifest sha256", sha(MANIFEST.read_text("utf-8")))
    print(json.loads((OUT / "bearing_L2_g101.json").read_text())["user"])


if __name__ == "__main__":
    main()
