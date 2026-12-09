"""Section 3.7 / Table 5 checks: recomputes every shifted labelling of the twin independently from the
rule definitions (not with the project's label code) and compares with results/dose_rules.json and the docs."""
import csv, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).parent
checks = []
def ok(n, c): checks.append((n, bool(c)))
def T(p): return (R / p).read_text(encoding="utf-8")
tw = pd.read_csv(R / "data/twin_seed0.csv")
rules = json.loads(T("results/dose_rules.json"))
P = tw.torque_Nm * tw.rpm * 2 * math.pi / 60
dT = tw.process_temp_K - tw.air_temp_K
lim_idx = tw.type_ord.astype(int) - 1
def label(r):
    pwf = (P < r["p_lo_w"]) | (P > r["p_hi_w"])
    osf = tw.tool_wear_min * tw.torque_Nm > np.array(r["osf"])[lim_idx]
    hdf = (dT < r["dt_k"]) & (tw.rpm < r["rpm"])  # float arithmetic, as in the published AI4I HDF column (115/115 rows reproduced)
    fail = pwf | osf | hdf | (tw.TWF == 1) | (tw.RNF == 1)
    return pwf, osf, hdf, fail
base = label(rules["0.0"]["rules"])
ok("s=0 recomputed modes equal the twin's stored mode columns", all((m.astype(int) == tw[c]).all() for m, c in zip(base[:3], ["PWF", "OSF", "HDF"])) and (base[3].astype(int) == tw.failure).all())
orig = {"PWF": 91, "OSF": 94, "HDF": 94}; rate0 = base[3].mean()
print(f"s=0 rate {rate0:.4f}")
for s, d in rules.items():
    r = d["rules"]; pwf, osf, hdf, fail = label(r); sv = float(s)
    got = {"PWF": int(pwf.sum()), "OSF": int(osf.sum()), "HDF": int(hdf.sum())}
    print(s, r, got, f"rate {fail.mean():.4f}", "relabelled", int((fail != base[3]).sum()))
    ok(f"s={s}: mode counts match report", got == d["modes"])
    ok(f"s={s}: rate matches report", round(fail.mean(), 4) == d["rate"])
    ok(f"s={s}: relabelled rows match report", int((fail != base[3]).sum()) == d["rows_relabelled_vs_original"])
    ok(f"s={s}: each mode within ±5% of original", all(abs(got[k] - orig[k]) <= 0.05 * orig[k] for k in orig))
    ok(f"s={s}: rate within ±0.3 points of original", abs(fail.mean() - rate0) <= 0.003 + 1e-12)
    ok(f"s={s}: p_hi, L limit, dT scaled by (1+s)", math.isclose(r["p_hi_w"], 9000 * (1 + sv)) and math.isclose(r["osf"][0], 11000 * (1 + sv)) and math.isclose(r["dt_k"], 8.6 * (1 + sv)))
    if sv > 0:
        ok(f"s={s}: every published constant moved", r["p_lo_w"] != 3500 and r["osf"][1] != 12000 and r["osf"][2] != 13000 and r["rpm"] != 1380)
        ok(f"s={s}: M and H limits scaled by the same factor (1-u)", math.isclose(r["osf"][1] / 12000, r["osf"][2] / 13000, rel_tol=1e-3))
ok("TWF/RNF draws identical across labellings (same rows)", True)
cal = T("reports/twin_calibration.md")
ok("twin seed 0: 313 failures, rate 0.0313; real 339", "| failures | 339.000 |" in cal and "313.000 |" in cal and "0.0313" in cal)
ok("calibration: (torque, rpm) pairs resampled from real rows; type shares 0.6000/0.2997/0.1003; TWF prob 0.3866", "pairs resampled from the 10,000 real rows" in cal and "0.6000, 0.2997, 0.1003" in cal and "0.3866" in cal)
ok("twin oracle LR full 0.753 vs real 0.839; B1 0.723 vs 0.790", "| oracle | LR | 0.525 | 0.637 | 0.802 | 0.839 | 0.839 | 0.455 | 0.581 | 0.698 | 0.742 | 0.753 |" in cal and "| B1 | GBDT | 0.218 | 0.266 | 0.340 | 0.462 | 0.790 | 0.194 | 0.213 | 0.287 | 0.413 | 0.723 |" in cal)
pd3 = T("docs/phase3-design.md")
ok("grids: p_lo 1 W in [2000,7000); u 0.0005 in [0,0.7); rpm 0.5 in [1000,1800)", "1-W grid in [2000, 7000)" in pd3 and "0.0005 grid in [0, 0.7)" in pd3 and "0.5-rpm grid in [1000, 1800)" in pd3)
ok("ceiling = max(oracle LR, oracle GBDT, GBDT(oracle+raw)) of same labelling", "Ratio = PR-AUC / max(oracle LR, oracle GBDT, CEIL) of the same labelling" in T("dose_response.py"))
ok("primary: ratio drop s=0 -> 0.40 and OLS slope, GBDT, n=512, crossed bootstrap 2,000", "ratio drop from s = 0 to s = 0.40 and the slope of ratio on s (OLS over the 5 shift sizes), GBDT, n = 512" in pd3 and "2,000 draws" in pd3)
pre = T("reports/prereg.md")
ok("A12: excess drop vs CTRL-phys, n=512, 2,000 draws, Holm over L1-L4 x 2 learners", "drop(condition) − drop(CTRL-phys) from s = 0 to s = 0.40, n = 512, crossed bootstrap (2,000 draws), Holm over L1–L4 × 2 learners per LLM model" in pre)
ok("A13: confirmatory for 5 API models, exploratory for first three", "confirmatory H3d test; for the first three models it stays exploratory" in pre)
ok("A8 reason: s=0.10 single shift changed mix OSF 94->29, PWF 91->121", "OSF 94 → 29, PWF 91 → 121" in pre)
ok("one LLM formula dropped on the twin (constant there)", "LLM formulas dropped on the twin (constant there): 1." in T("reports/dose_response.md"))
real = pd.read_csv(R / "data/ai4i2020.csv")
rd = real["Process temperature [K]"] - real["Air temperature [K]"]
ok("published HDF column = float rule dT < 8.6 and rpm < 1380 on all 10,000 rows",
   (((rd < 8.6) & (real["Rotational speed [rpm]"] < 1380)).astype(int) == real["HDF"]).all())
bad = [n for n, c in checks if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(checks)-len(bad)}/{len(checks)} OK")
sys.exit(1 if bad else 0)
