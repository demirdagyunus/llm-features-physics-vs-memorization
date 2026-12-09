"""Checks every number and claim used in Section 3.6 against mechanism.py, parse_features.py, the design docs and results."""
import csv, re, sys
from pathlib import Path
R = Path(__file__).parent
checks = []
def ok(n, c): checks.append((n, bool(c)))
def T(p): return (R / p).read_text(encoding="utf-8")
pf = T("parse_features.py")
ok("fingerprint constants = 7 generator constants + kW forms 3.5, 9.0", "FINGERPRINT_CONSTANTS = (3500.0, 9000.0, 11000.0, 12000.0, 13000.0, 8.6, 1380.0, 3.5, 9.0)" in pf)
ok("fingerprint = numeric equality after normalization (atol 1e-9)", "np.isclose(c, k, rtol=0, atol=1e-9)" in pf)
dec = T("docs/step-2.2-mechanism-decisions.md")
ok("R over valid derived features only; raw columns not counted", "raw columns are not counted" in dec)
ok("quantities P, |log(P/P0)| with P0 = sqrt(3500*9000), S_norm, dT; all 10,000 rows, no labels", "P0 = √(3500·9000)" in dec and "S_norm = wear·torque / type limit" in dec and "all 10,000 rows, no labels" in dec)
ok("B3 null = 20 recipes (seeds 0-19)", "The 20 B3 recipes (seeds 0–19" in dec)
ok("found = R >= 0.95 and R > B3 p95", "R ≥ 0.95** and** R > the B3 95th percentile".replace("** and**", " **and**") in dec)
ok("H2 test: one-sided Mann-Whitney 5 L1 vs 20 B3, Holm over 4 quantities", "one-sided Mann–Whitney U of the 5 L1 R values against the 20 B3 values, Holm over the 4 quantities" in dec)
mech = T("reports/mechanism.md")
ok("oracle check R = 1 for all four", "Oracle check: R = 1 for all four quantities (passed)" in mech)
ok("B3 p95: P 0.979, |log| 0.608, S_norm 0.997, dT 1.000", "P 0.979, |log(P/P0)| 0.608, S_norm 0.997, ΔT 1.000" in mech)
ok("2 of 20 B3 recipes contain process - air", "2 of the 20 B3 recipes contain `process - air`" in mech)
pre = T("reports/prereg.md")
ok("A7: tie-inclusive sensitivity, margin R - p95, 1,000-recipe null as sensitivity", "tie-inclusive sensitivity" in pre and "R − p95(B3)" in pre and "1,000 recipes" in pre)
h2 = list(csv.DictReader(open(R / "results/mechanism_h2.csv")))
ok("mechanism_h2 has 4 quantities per model", all(sum(r["llm_model"] == m for r in h2) == 4 for m in {r["llm_model"] for r in h2}))
ok("Spearman definition in report", "max over a sample's valid features of |Spearman(f, g)| on all 10,000 rows (no labels)" in mech)
# fingerprint totals across 8 models, confirmatory run
tot_v = tot_fp = tot_all = tot_fpall = 0
for p in ("results/fingerprint.csv",):
    for r in csv.DictReader(open(R / p)):
        tot_v += int(r["valid"]); tot_fp += int(r["fp_valid"]); tot_all += int(r["formulas"]); tot_fpall += int(r["fp_all"])
print("local fingerprint: valid", tot_v, "fp", tot_fp, "all", tot_all, "fp_all", tot_fpall)
e4 = list(csv.DictReader(open(R / "results/e4_parse_quality.csv")))
e4v = sum(int(r["valid"]) for r in e4 if r["condition"] in ("L1","L2","L3","L4")); e4fp = sum(int(r["fingerprint_formulas"]) for r in e4 if r["condition"] in ("L1","L2","L3","L4"))
ok("0 of 1,111 valid formulas carry a fingerprint (8 models, L1-L4)", tot_v + e4v == 1111 and tot_fp + e4fp == 0)
ok("0 fingerprints among all local formulas incl. invalid", tot_fpall == 0)
b = "1000-recipe B3 null computed"
ok_1000 = any("1000" in f.name or "b3null" in f.name.lower() for f in (R / "results").iterdir())
print("NOTE: 1,000-recipe B3 null result file present:", ok_1000)
bad = [n for n, c in checks if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(checks)-len(bad)}/{len(checks)} OK")
sys.exit(1 if bad else 0)
