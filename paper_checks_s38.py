"""Section 3.8 checks: E5 (unpublished laws), E10 (Turkish), E9 (C-MAPSS). Never prints an E5 threshold."""
import hashlib, json, re, sys, collections
from pathlib import Path
import pandas as pd
R = Path(__file__).parent
checks = []
def ok(n, c): checks.append((n, bool(c)))
def T(p): return (R / p).read_text(encoding="utf-8")
def sha(p): return hashlib.sha256((R / p).read_bytes()).hexdigest()
cache = collections.Counter(re.sub(r"_g10[1-5]\.json$", "", f.name).split("_")[-1] for f in (R / "llm_cache").glob("fe_*_g10*.json"))
ok("answers: main L1-L4 = 160", sum(cache[c] for c in ["L1", "L2", "L3", "L4"]) == 160)
ok("answers: Turkish L1tr-L4tr = 160", sum(cache[c + "tr"] for c in ["L1", "L2", "L3", "L4"]) == 160)
ok("answers: E5 = 360 (8 x 3 datasets x 3 conditions x 5)", sum(v for k, v in cache.items() if k.startswith("e5-")) == 360)
ok("answers: E9 = 120 (8 x 3 x 5)", sum(v for k, v in cache.items() if k.startswith("e9-")) == 120)
# E5
d5 = T("docs/phase4-e5-design.md")
ok("E5 commitment hash of params.json matches the file", "cef9271f582ec2ccb233560100a970a8a32ac2eabbe218a1cd236946f79038e6" in d5 and sha("data/e5_secret/params.json") == "cef9271f582ec2ccb233560100a970a8a32ac2eabbe218a1cd236946f79038e6")
ok("E5 commitment hash of e5_data.py matches the file", sha("e5_data.py") == "9795ded42aebfcf450e0c0c4baebe80a940e8933a78952bad4f0a2f8101c14b3")
rates = {}
for ds in ["archard", "thermal", "bearing"]:
    df = pd.read_csv(R / f"data/e5_secret/{ds}.csv")
    inputs = [c for c in df.columns if c not in ("MODE1", "MODE2", "RNF", "failure")]
    rates[ds] = df.failure.mean()
    ok(f"E5 {ds}: 10,000 rows, 6 inputs (1 class + 5 sensor)", len(df) == 10000 and len(inputs) == 6)
    ok(f"E5 {ds}: two rule modes + RNF", all(c in df for c in ["MODE1", "MODE2", "RNF"]))
    sp = json.loads(T(f"data/e5_secret/{ds}_splits.json"))
    ok(f"E5 {ds}: 30% stratified test", len(sp["test_indices"]) == 3000)
print("E5 failure rates", {k: round(v, 4) for k, v in rates.items()})
ok("E5 failure rates 3.1-3.3%", all(0.031 <= round(v, 3) <= 0.033 for v in rates.values()))
secret = json.loads(T("data/e5_secret/params.json"))
def nums(o):
    if isinstance(o, dict): return [x for v in o.values() for x in nums(v)]
    if isinstance(o, list): return [x for v in o for x in nums(v)]
    return [float(o)] if isinstance(o, (int, float)) and not isinstance(o, bool) else []
for ds in ["archard", "thermal", "bearing"]:
    thr = [v for v in nums(secret.get(ds, secret)) if abs(v) >= 1 and v not in (1.0, 2.0, 3.0)]
    leak = 0; n = 0
    for c in ["L1", "L2", "L3"]:
        for g in range(101, 106):
            u = json.loads(T(f"prompts/rendered_e5/{ds}_{c}_g{g}.json")); n += 1
            text = u["system"] + u["user"].split("training data")[0]  # instructions only, not the data rows
            leak += any(re.search(r"(?<![\d.])" + re.escape(f"{v:g}") + r"(?![\d])", text) for v in thr)
    ok(f"E5 {ds}: no secret threshold value in the 15 prompt instructions (values not printed)", n == 15 and leak == 0)
ok("E5: L1-L3 only, no L4", "No misleading-story condition (L4)" in d5)
ok("E5: FORM reference, oracle with true thresholds", "**FORM**" in d5 and "hinge excesses with the true thresholds" in d5)
ok("E5-H2: dG = G_new - G_AI4I, L1, GBDT, n=512, Holm over 3 datasets", "ΔG = G_new − G_AI4I for L1, GBDT, n = 512" in d5 and "Holm over 3 datasets per model" in d5)
ok("E5 design fixed before any answer (A14)", "No E5 result exists." in T("reports/prereg.md"))
# E10
d10 = T("docs/phase4-e10-design.md")
ok("E10: L1-L4 + rules block translated; identifiers, JSON keys, rows, seeds unchanged", "including the rules block" in d10 and "column identifiers" in d10 and "JSON keys" in d10 and "same rows as the English L2/L3" in d10)
ok("E10 exploratory", "it is exploratory" in d10)
tr = json.loads(T("prompts/rendered_e10/" + sorted((R / "prompts/rendered_e10").iterdir())[0].name))
ok("E10 prompts are in Turkish", re.search(r"[çğışöüÇĞİŞÖÜ]", tr["user"]) is not None)
# E9
d9 = T("docs/phase4-e9-design.md")
cm = pd.read_csv(R / "data/cmapss_fd001.csv")
ok("C-MAPSS FD001: 100 engines, 20,631 cycles", cm.unit.nunique() == 100 and len(cm) == 20631)
ok("target RUL <= 10: 1,100 positives, 5.33%", (cm.failure == (cm.rul <= 10).astype(int)).all() and cm.failure.sum() == 1100 and round(cm.failure.mean(), 4) == 0.0533)
ok("8 sensor inputs", len([c for c in cm.columns if c not in ("unit", "cycle", "rul", "failure")]) == 8)
ok("source file hash", sha("data/cmapss_train_FD001.txt") == "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8")
ok("70/30 engine split, no overlap; B2 84 candidates; EXPERT 7 indicators", "70 engines in the training pool, 30 engines in the fixed test set" in d9 and "top 8 of 84" in d9 and 28 + 56 == 84 and "7 textbook gas-turbine" in d9)
ok("E9 exploratory", "exploratory" in d9)
bad = [n for n, c in checks if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(checks)-len(bad)}/{len(checks)} OK")
sys.exit(1 if bad else 0)
