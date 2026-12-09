"""Checks every number used in Section 3.2 / Figure 2 against the project's design docs and reports."""
import re, sys
from pathlib import Path
R = Path(__file__).parent
def txt(p): return (R / p).read_text(encoding="utf-8")
checks = []
def ok(name, cond): checks.append((name, bool(cond)))

probe = txt("reports/probe.md")
ok("probe: 5 samples, temperature 0.7, seeds 0-4", "sampled 5 times per model (temperature 0.7" in probe and "seeds 0-4" in probe)
ok("probe: seven constants listed", "3500, 9000, 11000, 12000, 13000, 8.6, 1380" in probe and "(0-7)" in probe)
ok("probe: unit within 25 characters", "25 characters" in probe)
ok("probe: no data rows in any prompt", "No data rows are given in any prompt" in probe)
e7d = txt("docs/phase4-e7-design.md")
ok("E7: header test k = 5, 10, 25; next 5 rows", "k = 5, 10, 25" in e7d and "next 5 rows" in e7d)
ok("E7: row completion 25 positions, rows 50-9,990, 10 rows before", "25 positions" in e7d and "rows 50–9,990" in e7d and "10 rows before" in e7d)
ok("E7: feature completion 25 positions, rpm replaced", "25 other positions" in e7d and "rotational speed replaced" in e7d)
e7 = txt("reports/e7.md")
ok("E7: twin control, one-sided Fisher, Holm over 3 tests", "calibrated twin" in e7 and "One-sided Fisher" in e7 and "Holm over the 3 tests" in e7)
ok("E7: 15 header trials per model", "| header | 0 | 15 | 0 | 15 |" in e7)
pre = txt("docs/prereg.md") if (R/"docs/prereg.md").exists() else txt("reports/prereg.md")
ok("twin: shifts 5/10/20/40 %", "5 %, 10 %, 20 %, 40 %" in pre)
ok("twin: failure rate tolerance 0.3 points", "0.3 points" in pre)
ok("twin: mode counts held fixed (A8/A11)", "each mode count stays at its original value" in pre)
ok("twin: p_hi, L limit, dT x (1+s); others solved", "p_hi, L limit and ΔT threshold × (1 + s)" in pre)
ok("twin: excess drop vs CTRL-phys confirmatory for API models (A13)", "confirmatory H3d test" in pre)
dr = txt("reports/dose_response.md")
for s in ["s = 0.0:", "s = 0.05:", "s = 0.1:", "s = 0.2:", "s = 0.4:"]:
    ok(f"dose-response run has {s}", s in dr)
ok("CTRL-thr positive / CTRL-phys negative control", "CTRL-thr (published thresholds, positive control)" in dr and "CTRL-phys (threshold-free physics, negative control)" in dr)
ok("dose-response holds mode counts (s=0.05 PWF 91)", "'PWF': 91" in dr)
mech = txt("reports/mechanism.md")
ok("fingerprint section exists (prereg §5)", "## Threshold fingerprint (prereg §5)" in mech)
for n, c in checks: print(("OK  " if c else "FAIL"), n)
print(f"{sum(c for _, c in checks)}/{len(checks)} OK"); sys.exit(0 if all(c for _, c in checks) else 1)
