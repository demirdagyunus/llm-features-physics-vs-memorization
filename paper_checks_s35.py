"""Checks every number and claim used in Section 3.5 against probe.py, the E7 design/decisions and the result files."""
import csv, re, sys, ast, math
from pathlib import Path
R = Path(__file__).parent
checks = []
def ok(n, c): checks.append((n, bool(c)))
def T(p): return (R / p).read_text(encoding="utf-8")
src = T("probe.py"); mod = ast.parse(src)
Q = MAXT = None
for node in mod.body:
    tgt = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(tgt, ast.Name) and node.value is not None:
        nm = tgt.id
        try: val = ast.literal_eval(node.value)
        except Exception: continue
        if nm == "MAX_TOKENS": MAXT = val
for node in mod.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PROMPTS":
        Q = {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(node.value.keys, node.value.values) if ast.literal_eval(k) in ("A", "B")}
qa, qb = Q["A"], Q["B"]
ok("Q-A names the dataset and the three rule-based modes", "AI4I 2020 Predictive Maintenance Dataset" in qa and all(k in qa for k in ["power failure", "overstrain failure", "heat dissipation failure"]))
ok("Q-B: 10,000 rows, five sensor columns with units, asks which dataset", "10,000 rows" in qb and qb.count("[") == 5 and "Which dataset could this be?" in qb)
ok("Q-B does not name the dataset", not re.search(r"AI4I|Matzka|UCI", qb))
ok("no prompt contains a constant", not any(re.search(r"(?<![\d.])(3500|9000|11000|12000|13000|8\.6|1380)(?!\d)", q) for q in (qa, qb)))
ok("both prompts say no data is provided", all(q.startswith("No data is provided") for q in (qa, qb)))
ok("max tokens 3072 for A and B", MAXT["A"] == 3072 and MAXT["B"] == 3072)
ok("dataset identification = AI4I or Matzka", 'AI\\s?4\\s?I|Matzka' in src)
dec = T("docs/step-1.4-probe-decisions.md")
ok("verbatim rules: thousands separators allowed; conversions and longer numbers not counted", "thousands separator is allowed" in dec and "unit conversions" in dec and "inside a longer number" in dec)
ok("unit map W / min·Nm / K / rpm within 25 characters", "within 25 characters" in dec and "3500 and 9000 → W" in dec and "8.6 → K" in dec and "1380 → rpm" in dec)
ok("thinking off", "`think: false`" in dec)
ok("recall evidence = unit-matched constant or dataset named in B", "a constant with its generator unit in A or B, or the dataset named in B" in dec)
e4 = T("docs/phase4-e4-design.md")
ok("API probe: same questions verbatim, seeds 0-4, T 0.7, 3072 tokens, no reasoning", "verbatim from `probe.py`, seeds 0–4" in e4 and "temperature 0.7, max_tokens 3072" in e4 and "no reasoning" in T("docs/phase4-l3b-api-design.md"))
# probe counts: 8 models x 2 questions x 5
ps = list(csv.DictReader(open(R / "results/probe_samples.csv"))); pe = list(csv.DictReader(open(R / "results/e4_probe_samples.csv")))
qcol = "question" if "question" in ps[0] else [k for k in ps[0] if k.lower().startswith("q")][0]
n_local = sum(r[qcol] in ("A", "B") for r in ps); n_api = sum(r[[k for k in pe[0] if k.lower().startswith("q")][0]] in ("A", "B") for r in pe)
print("probe answers A/B: local", n_local, "api", n_api)
ok("80 probe answers (8 models x 2 questions x 5)", n_local + n_api == 80)
# E7
d7 = T("docs/phase4-e7-design.md")
ok("E7: T 0, max tokens 600, seed 0 / 1, thinking off", "temperature 0, max tokens 600, seed 0 (Ollama) / 1 (API), thinking off" in d7)
ok("E7: k = 5,10,25; next 5 rows; 15 per model and file", "k = 5, 10, 25" in d7 and "15 per model and file" in d7)
ok("E7: row completion 25 positions rows 50-9,990, 10 rows before", "25 positions" in d7 and "rows 50–9,990" in d7 and "the 10 rows before" in d7)
ok("E7: feature completion, 10 random rows, rpm replaced by ?", "10 random other rows" in d7 and "replaced by `?`" in d7)
ok("E7: 848 requests = 8 x 2 x 53", "8 × 2 files × 53 prompts = 848" in d7 and 8 * 2 * (3 + 25 + 25) == 848)
ok("E7: rpm and torque drawn independently; UDI, Product ID, temps, wear predictable", "drawn independently per row" in d7 and "tool wear grows by 2/3/5 per row" in d7)
ok("E7: decision rule Holm p < 0.05 and real rate above twin", "at least one test with Holm p < 0.05 and a real hit rate above the twin's" in d7)
e7 = T("reports/e7.md")
ok("E7 chance model q = 0.0004 (largest joint frequency)", "q = 0.0004 (largest joint frequency of a pair in the file)" in e7)
# recompute q from the data file
import collections
rows = list(csv.DictReader(open(R / "data/ai4i2020.csv", encoding="utf-8-sig")))
cnt = collections.Counter((r["Rotational speed [rpm]"], r["Torque [Nm]"]) for r in rows)
q = max(cnt.values()) / len(rows); print("recomputed q", q, cnt.most_common(2))
ok("q recomputed from data = 0.0004", abs(q - 0.0004) < 1e-12)
# the single-chance rpm p over 25 trials quoted in decisions (~0.11): check largest rpm frequency
rc = collections.Counter(r["Rotational speed [rpm]"] for r in rows); qr = max(rc.values()) / len(rows)
p1 = 1 - (1 - qr) ** 25; print("max rpm freq", qr, "P(>=1 in 25)", round(p1, 3))
bad = [n for n, c in checks if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(checks)-len(bad)}/{len(checks)} OK")
sys.exit(1 if bad else 0)
