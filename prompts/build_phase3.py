"""Phase 3 prompts: L3b (strong anonymization, Step 3.3) and the v2 wording of L1-L4 (Step 3.4).

Run from ml-lab-009:   python3 prompts/build_phase3.py

Design: docs/phase3-design.md (prereg A11). Reuses the Step 1.5 helpers, so the
rows are exactly the L2/L3 rows of the same generation seed.

    L3b      L3 template; every column x_j multiplied by c_j = exp(U(log 0.3, log 30)),
             rng default_rng([31, gen_seed]); x2 and x3 (the two temperatures) share
             one constant; values printed with 2 decimals.
    L1v2..L4v2  second wording (templates/L*v2.txt), same rows and rules block.

Checks: no test rows; L3b/L3v2 contain no column name, unit or domain word; no
prompt contains a generator constant; no prompt names the dataset or a mode; each
row prompt has 10 rows with 5 failures; L3b rows are the L3 rows times the constants.

Outputs: prompts/rendered_phase3/*.json, prompts/manifest_phase3.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import build as b1  # noqa: E402

OUT = HERE / "rendered_phase3"
MANIFEST = HERE / "manifest_phase3.json"
CONDITIONS = ("L3b", "L1v2", "L2v2", "L3v2", "L4v2")
SCALE_LO, SCALE_HI = 0.3, 30.0


def scale_constants(gen_seed: int) -> dict[str, float]:
    rng = np.random.default_rng([31, gen_seed])
    c = np.exp(rng.uniform(np.log(SCALE_LO), np.log(SCALE_HI), 5))
    names = list(b1.COLUMNS)  # type_ord, air, process, rpm, torque, wear
    return {names[0]: float(c[0]), names[1]: float(c[1]), names[2]: float(c[1]),
            names[3]: float(c[2]), names[4]: float(c[3]), names[5]: float(c[4])}


def format_scaled(frame, rows, consts) -> str:
    names = [b1.ANON[c] for c in b1.COLUMNS] + ["y"]
    width = [max(len(n), 9) for n in names]
    lines = ["  " + "  ".join(n.rjust(w) for n, w in zip(names, width))]
    for r in rows:
        values = [f"{frame.at[r, c] * consts[c]:.2f}" for c in b1.COLUMNS]
        values.append(str(int(frame.at[r, "failure"])))
        lines.append("  " + "  ".join(v.rjust(w) for v, w in zip(values, width)))
    return "\n".join(lines)


def render() -> list[dict]:
    frame = b1.load_frame()
    strat = json.loads((b1.SPLITS_DIR / "stratified.json").read_text("utf-8"))
    test, pool = set(strat["test_indices"]), set(strat["train_indices"])
    prompts = []
    for cond in CONDITIONS:
        system, user = b1.load_template("L3" if cond == "L3b" else cond)
        anonymous = cond in ("L3b", "L3v2")
        for g in b1.GEN_SEEDS:
            rows, consts, text = [], None, user
            if "{ROWS}" in user:
                rows = b1.pick_rows(frame, g, test, pool)
                if cond == "L3b":
                    consts = scale_constants(g)
                    text = user.replace("{ROWS}", format_scaled(frame, rows, consts))
                else:
                    text = user.replace("{ROWS}", b1.format_rows(frame, rows, anonymous=anonymous))
            prompts.append({
                "condition": cond, "gen_seed": g, "system": system, "user": text,
                "row_indices": rows,
                "row_failures": int(frame["failure"].to_numpy()[rows].sum()) if rows else 0,
                "column_map": b1.ANON if anonymous else {c: c for c in b1.COLUMNS},
                "scale": consts,
                "sha256": b1.sha(system + "\n\n" + text),
            })
    return prompts


def check(prompts) -> None:
    for p in prompts:
        full = p["system"] + "\n" + p["user"]
        tag = f"{p['condition']}_g{p['gen_seed']}"
        leaked = [v for v, hit in b1.count_thresholds(full).items() if hit]
        if leaked:
            raise AssertionError(f"{tag}: generator constant in prompt: {leaked}")
        if b1.FORBIDDEN_ALL.search(full) or b1.IDENTIFY.search(full):
            raise AssertionError(f"{tag}: names the dataset or a mode")
        if p["condition"] in ("L3b", "L3v2") and b1.FORBIDDEN_L3.search(full):
            raise AssertionError(f"{tag}: domain word in anonymous prompt: {b1.FORBIDDEN_L3.search(full).group(0)}")
        if p["row_indices"]:
            if len(p["row_indices"]) != 10 or p["row_failures"] != 5:
                raise AssertionError(f"{tag}: needs 10 rows with 5 failures")
    # L3b rows = L3 rows of the same seed
    l3 = {json.loads((b1.RENDERED / f"L3_g{g}.json").read_text("utf-8"))["gen_seed"]:
          json.loads((b1.RENDERED / f"L3_g{g}.json").read_text("utf-8"))["row_indices"] for g in b1.GEN_SEEDS}
    for p in prompts:
        if p["condition"] in ("L3b", "L2v2", "L3v2") and p["row_indices"] != l3[p["gen_seed"]]:
            raise AssertionError(f"{p['condition']}_g{p['gen_seed']}: rows differ from L3/L2")


def main() -> None:
    prompts = render()
    check(prompts)
    OUT.mkdir(exist_ok=True)
    manifest = {"templates": {}, "rendered": {}}
    for name in ("L3", "L1v2", "L2v2", "L3v2", "L4v2", "rules"):
        manifest["templates"][name] = b1.sha((b1.TEMPLATES / f"{name}.txt").read_text("utf-8"))
    for p in prompts:
        key = f"{p['condition']}_g{p['gen_seed']}"
        (OUT / f"{key}.json").write_text(json.dumps(p, indent=1, ensure_ascii=False), encoding="utf-8")
        manifest["rendered"][key] = p["sha256"]
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(prompts)} prompts; manifest sha256 {b1.sha(MANIFEST.read_text('utf-8'))}")
    print(next(p for p in prompts if p["condition"] == "L3b")["user"][:900])


if __name__ == "__main__":
    main()
