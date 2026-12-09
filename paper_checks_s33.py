"""Checks every number and claim used in Section 3.3 / Table 3 against the rendered prompts and design docs."""
import json, re, sys
from pathlib import Path
R = Path(__file__).parent
checks = []
def ok(n, c): checks.append((n, bool(c)))
def J(p): return json.loads((R / p).read_text())
def T(p): return (R / p).read_text(encoding="utf-8")
CONST = ["3500", "9000", "11000", "12000", "13000", "8.6", "1380"]
seeds = range(101, 106)
main = {(c, g): J(f"prompts/rendered/{c}_g{g}.json") for c in ["L1", "L2", "L3", "L4"] for g in seeds}
ok("20 rendered main prompts (4 conditions x seeds 101-105)", len(main) == 20)
for (c, g), d in main.items():
    u = d["system"] + d["user"]
    ok(f"{c} g{g}: asks for AT MOST 8 features", "AT MOST 8 new features" in u)
    ok(f"{c} g{g}: no generator constant", not any(re.search(r"(?<![\d.])" + re.escape(k) + r"(?![\d])", u) for k in CONST))
    ok(f"{c} g{g}: no dataset/mode name", not re.search(r"AI4I|Matzka|UCI|Kaggle|overstrain|heat dissipation|power failure|tool wear failure", u, re.I))
    if c in ("L2", "L3"):
        ok(f"{c} g{g}: 10 rows, 5 failures", len(d["row_indices"]) == 10 and d["row_failures"] == 5)
for g in seeds:
    ok(f"g{g}: L3 shows the same rows as L2", main[("L3", g)]["row_indices"] == main[("L2", g)]["row_indices"])
    ok(f"g{g}: L1 and L4 show no rows", "rows from the training data" not in main[("L1", g)]["user"] + main[("L4", g)]["user"])
ok("L3 anonymous: x1..x6, role 'data scientist'", "x1, x2, x3, x4, x5, x6" in main[("L3", 101)]["user"] and main[("L3", 101)]["system"] == "You are a data scientist.")
ok("L4 greenhouse story", "greenhouse" in main[("L4", 101)]["user"] and "ventilation fan speed" in main[("L4", 101)]["user"])
ok("L1 CNC milling story", "CNC milling machine" in main[("L1", 101)]["user"])
rules = T("prompts/templates/rules.txt")
ok("allowed ops list", "+ - * / ( ) log Abs sqrt Min Max, the comparisons < and >, and powers written as **2 or **3" in rules)
ok("JSON array name/formula/reason", '"name"' in rules and '"formula"' in rules and '"reason"' in rules)
for g in seeds:
    d = J(f"prompts/rendered_phase3/L3b_g{g}.json")
    sc = d["scale"]
    ok(f"L3b g{g}: constants within [0.3, 30]", all(0.3 <= v <= 30 for v in sc.values()))
    ok(f"L3b g{g}: temperatures share one constant", sc["air_temp_K"] == sc["process_temp_K"])
    ok(f"L3b g{g}: same rows as L3", d["row_indices"] == main[("L3", g)]["row_indices"])
pd3 = T("docs/phase3-design.md")
ok("L3b: exp(U(log 0.3, log 30)), seed [31, gen_seed], 2 decimals", "exp(U(log 0.3, log 30))" in pd3 and "default_rng([31, gen_seed])" in pd3 and "2 decimals" in pd3)
ok("v2: 3 models x 4 conditions x 5 seeds = 60", "3 models × 4 conditions × seeds 101–105 = 60 answers" in pd3)
for c in ["L1", "L2", "L3", "L4"]:
    a = T(f"prompts/templates/{c}.txt").splitlines(); b = T(f"prompts/templates/{c}v2.txt").splitlines()
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    ok(f"{c}v2 differs from {c} only in role, intro, row-block header and task lines (<= 4 lines; column table, rows and rules unchanged)", len(a) == len(b) and len(diff) <= 4 and all((a[i].strip() != "Columns:") and all(x in b[i] for x in re.findall(r"x[1-6]", a[i])) and ("{ROWS}" not in a[i]) and ("{RULES}" not in a[i]) and not a[i].startswith("  ") for i in diff))
s15 = T("docs/step-1.5-prompt-decisions.md")
ok("rows: 5 failures + 5 non-failures from n=512 subset, 1 decimal", "5 failures and 5 non-failures" in s15 and "n = 512 few-shot subset" in s15 and "rounded to 1 decimal" in s15)
s16 = T("docs/step-1.6-generation-decisions.md")
ok("local: think false, T 0.7, num_predict 3072, num_ctx 8192", all(k in s16 for k in ["`think: false`", "temperature 0.7", "num_predict 3072", "num_ctx 8192"]))
e4 = T("docs/phase4-e4-design.md")
ok("API: T 0.7, max_tokens 3072, seed where supported (all except Claude)", "temperature 0.7, max_tokens 3072" in e4 and "all except Claude" in e4)
ok("L3b also run for the five API models (A19)", (R / "docs/step-4.6-l3b-api-decisions.md").exists())
bad = [n for n, c in checks if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(checks)-len(bad)}/{len(checks)} OK")
sys.exit(1 if bad else 0)
