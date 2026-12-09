"""Checks every number and claim used in Section 3.4 against the code, design docs and result files."""
import csv, re, sys, ast
from pathlib import Path
R = Path(__file__).parent
checks = []
def ok(n, c): checks.append((n, bool(c)))
def T(p): return (R / p).read_text(encoding="utf-8")
def rows(p): return list(csv.DictReader(open(R / p)))

# --- parsing totals, confirmatory run (v1 prompts, 8 models x L1-L4 x 5 answers)
pq = [r for r in rows("results/parse_quality.csv") if r["condition"] in ("L1", "L2", "L3", "L4")]
pe = [r for r in rows("results/e4_parse_quality.csv") if r["condition"] in ("L1", "L2", "L3", "L4")]
allr = pq + pe
F = sum(int(r["formulas"]) for r in allr); V = sum(int(r["valid"]) for r in allr)
print("cells", len(allr), "formulas", F, "valid", V, f"{V/F:.1%}", "local", sum(int(r['formulas']) for r in pq), sum(int(r['valid']) for r in pq),
      "api", sum(int(r['formulas']) for r in pe), sum(int(r['valid']) for r in pe))
rates = [float(r["invalid_rate"]) for r in allr]
print("invalid rate range", min(rates), max(rates), "cells >10%:", sum(x > 0.10 for x in rates))
ok("32 model-condition cells", len(allr) == 32)
ok("1,111 valid formulas", V == 1111)
ok("every answer keeps >= 1 valid feature", all(int(r["samples_no_valid"]) == 0 for r in allr))
ok("no valid formula contains a generator constant", all(int(r["fingerprint_formulas"]) == 0 for r in allr))
reasons = {}
for r in allr:
    for part in filter(None, r["reasons"].split(";")):
        k, v = part.split("="); reasons[k] = reasons.get(k, 0) + int(v)
print("invalid reasons", reasons, "sum", sum(reasons.values()), "invalid", F - V)
ok("reasons sum to invalid count", sum(reasons.values()) == F - V)
ok("constant column is the most common reason", max(reasons, key=reasons.get) == "constant_column")
# --- parser rules
s17 = T("docs/step-1.7-parse-decisions.md")
ok("parser: length <= 200, ast whitelist, sympy", "length ≤ 200" in s17 and "`ast` node whitelist" in s17 and "sympy.parse_expr" in s17)
ok("parser: a/0 = 0", "`a / 0 = 0`" in s17)
ok("parser: constant = sd 0 over 10,000 rows", "standard deviation over all 10,000 rows is 0" in s17)
ok("parser: nothing executed", "never executed" in s17)
pre = T("reports/prereg.md")
ok("A4: N1-N4 normalizations, N4 regex, at most 8 kept", all(k in pre for k in ["**N1**", "**N2**", "**N3**", "**N4**", "at most 8 kept"]))
src = T("run_main.py")
ok("LLM features appended to 6 raw columns without selection", "appended to the 6 raw columns without selection" in src)
# --- baselines
s13 = T("docs/step-1.3-baseline-decisions.md")
ok("B2: 15 products + 30 ratios = 45, MI top 8 on training subset", "15 unordered products" in s13 and "30 ordered ratios" in s13 and "= 45 candidates" in s13 and "mutual_info_classif" in s13)
ok("B3: 8 random pair x {+,-,x,/} from default_rng([3, seed])", "8 features are generated" in s13 and "default_rng([3, seed])" in s13)
ok("LR: StandardScaler + LogisticRegression L2 C=1 max_iter 5000", "LogisticRegression(L2, C = 1, max_iter 5000)" in pre)
ok("GBDT: LightGBM 200 trees depth 3 leaves 8 lr 0.05 mcs 3", "LightGBM, 200 trees, max_depth 3, num_leaves 8, learning_rate 0.05, min_child_samples 3" in pre)
orc = T("reports/oracle.md")
ok("oracle: three excesses, LR PR-AUC 0.839 on 3,000-row test (102 failures)", "PR-AUC **0.839**" in orc and "3000 rows, 102 failures" in orc)
ok("oracle: P0 = sqrt(3.5*9.0)", "sqrt(3.5 * 9.0) = 5.612486" in orc)
ok("A6: ceiling = better of LR/GBDT oracle", "better of the LR and GBDT oracle" in pre)
# --- LT / LTf
pd3 = T("docs/phase3-design.md")
ok("LT forms P, |log(P/P0)|, S_norm, dT; 19 quantiles x 2 directions; inner CV", "P, |log(P/P0)|" in pd3 and "(19 values) × 2 directions" in pd3 and "folds = min(5, training positives)" in pd3)
ok("LTf: P, wear*torque, dT, no published constant, 4 hinges", "No published constant at all" in pd3 and "S_raw = wear·torque" in pd3 and "raw + 4 hinges" in pd3)
# --- controls
mod = ast.parse(T("dose_response.py")); vals = {}
for node in mod.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("CTRL_PHYS", "CTRL_THR"):
        vals[node.targets[0].id] = ast.literal_eval(node.value)
ok("CTRL-phys: 8 formulas, none with a generator constant", len(vals["CTRL_PHYS"]) == 8 and not any(re.search(r"3500|9000|11000|12000|13000|8\.6|1380", f) for f in vals["CTRL_PHYS"]))
ok("CTRL-thr: 8 formulas, each with a generator constant", len(vals["CTRL_THR"]) == 8 and all(re.search(r"3500|9000|11000|12000|13000|8\.6|1380", f) for f in vals["CTRL_THR"]))
ok("CTRL-phys contains the 0.09 type-limit ratio (A12 caveat)", any("0.09" in f for f in vals["CTRL_PHYS"]) and "0.09·type" in pre)
bad = [n for n, c in checks if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(checks)-len(bad)}/{len(checks)} OK")
sys.exit(1 if bad else 0)
