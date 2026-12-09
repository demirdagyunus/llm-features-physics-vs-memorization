"""Checks every number quoted in Section 4 (Tables 8-10, Figures 4-7 text) against the result files."""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).parent / "results"
C = []
def ok(n, c): C.append((n, bool(c)))
def r3(x): return round(float(x) + 1e-12, 3)
ORDER = ["qwen3.5:9b", "gemma4:latest", "gemma3:4b", "qwen/qwen-2.5-coder-32b-instruct", "meta-llama/llama-3.3-70b-instruct",
         "deepseek/deepseek-chat-v3-0324", "openai/gpt-4.1", "anthropic/claude-sonnet-4.5"]
a = pd.read_csv(R / "stats_pairs.csv"); a["family"] = a.family.str.replace("H1-secondary ", "").str.replace("H3b ", "").str.replace("H3c ", "")
P = pd.concat([a, pd.read_csv(R / "e4_pairs.csv")])
def cell(m, fam, model, n=512, col="mean"):
    s = P[(P.llm_model == m) & (P.family == fam) & (P.model == model) & (P.n == n)]
    assert len(s) == 1, (m, fam, model, len(s)); return s.iloc[0][col]
# Table 8
T8 = {"qwen3.5:9b": [.085, .056, .032, .071, .017], "gemma4:latest": [.104, .090, .023, .094, -.029],
      "gemma3:4b": [.138, .110, -.013, .115, .024], "qwen/qwen-2.5-coder-32b-instruct": [.113, .102, .020, .091, -.002],
      "meta-llama/llama-3.3-70b-instruct": [.090, .093, .048, .092, .003], "deepseek/deepseek-chat-v3-0324": [.136, .128, .064, .107, .004],
      "openai/gpt-4.1": [.139, .113, .043, .129, .013], "anthropic/claude-sonnet-4.5": [.165, .158, .133, .148, .001]}
STAR8 = {"qwen3.5:9b": "1001" + "0", "gemma4:latest": "1101" + "1", "gemma3:4b": "1101" + "1", "qwen/qwen-2.5-coder-32b-instruct": "11010",
         "meta-llama/llama-3.3-70b-instruct": "11010", "deepseek/deepseek-chat-v3-0324": "11010", "openai/gpt-4.1": "11010", "anthropic/claude-sonnet-4.5": "11110"}
H1 = {"qwen3.5:9b": (1, 0), "gemma4:latest": (2, 0), "gemma3:4b": (2, 0), "qwen/qwen-2.5-coder-32b-instruct": (2, 0),
      "meta-llama/llama-3.3-70b-instruct": (2, 0), "deepseek/deepseek-chat-v3-0324": (3, 0), "openai/gpt-4.1": (3, 0), "anthropic/claude-sonnet-4.5": (3, 0)}
for m in ORDER:
    keys = [("L1 vs floor", "GBDT"), ("H1", "GBDT"), ("L3 vs floor", "GBDT"), ("L4 vs floor", "GBDT"), ("H1", "LR")]
    vals = [r3(cell(m, f, md)) for f, md in keys]
    stars = "".join("1" if cell(m, f, md, col="p_boot_holm") < 0.05 else "0" for f, md in keys)
    ok(f"T8 {m} values", vals == T8[m]); ok(f"T8 {m} stars", stars == STAR8[m])
    h = P[(P.llm_model == m) & (P.family == "H1")]
    g = int(((h.model == "GBDT") & (h["mean"] >= .05) & (h.p_holm < .05)).sum()); l = int(((h.model == "LR") & (h["mean"] >= .15) & (h.p_holm < .05)).sum())
    ok(f"T8 {m} H1", (g, l) == H1[m])
ok("L2-B3 range .043 (ns) .. .145", r3(cell("qwen3.5:9b", "L2 vs B3", "GBDT")) == .043 and cell("qwen3.5:9b", "L2 vs B3", "GBDT", col="p_boot_holm") >= .05 and r3(cell("anthropic/claude-sonnet-4.5", "L2 vs B3", "GBDT")) == .145
   and max(r3(cell(m, "L2 vs B3", "GBDT")) for m in ORDER) == .145 and min(r3(cell(m, "L2 vs B3", "GBDT")) for m in ORDER) == .043)
ok("L2-B2 local .030 (ns) .. .083", [r3(cell(m, "L2 vs B2", "GBDT")) for m in ORDER[:3]] == [.030, .064, .083] and cell("qwen3.5:9b", "L2 vs B2", "GBDT", col="p_boot_holm") >= .05)
lt = pd.read_csv(R / "lt.csv"); b = pd.read_csv(R / "baselines.csv")
ltf = lt[(lt.condition == "LTf") & (lt.model == "GBDT") & (lt.n == 512)].pr_auc.mean(); b1 = b[(b.baseline == "B1") & (b.n == 512)].pr_auc.mean()
ok("LTf GBDT 512 = 0.648, +0.186; best LLM L2 0.620", r3(ltf) == .648 and r3(ltf - b1) == .186 and r3(b1 + max(T8[m][1] for m in ORDER)) == .620)
# 4.2
m1 = pd.read_csv(R / "mechanism.csv"); m1 = m1[m1.source == "LLM"]; m2 = pd.read_csv(R / "e4_mechanism.csv")
q = ["R_P", "R_abs_log_P_P0", "R_S_norm", "R_dT"]
M = pd.concat([m1[["llm_model", "condition"] + q], m2[["llm_model", "condition"] + q]]); M = M[M.condition.isin(["L1", "L2", "L3", "L4"])]
L1 = M[M.condition == "L1"]; L3 = M[M.condition == "L3"]
ok("L1 mean R: P .977, dT .957, S .936", [r3(L1[c].mean()) for c in ["R_P", "R_dT", "R_S_norm"]] == [.977, .957, .936])
ok("six models with mean dT R = 1.00 (L1)", int((L1.groupby("llm_model").R_dT.mean().round(2) == 1.0).sum()) == 6)
ok("|log| max 0.66 (<= 0.66)", M.R_abs_log_P_P0.max() <= 0.66)
ok("L3 mean P .909, dT .696; Claude L3 dT 1.00", r3(L3.R_P.mean()) == .909 and r3(L3.R_dT.mean()) == .696 and round(L3[L3.llm_model == ORDER[-1]].R_dT.mean(), 2) == 1.0)
nul = pd.read_csv(R / "mechanism_b3null1000.csv"); ok("B3 S_norm mean .895; P 12.0%, dT 14.2% exact", r3(nul.R_S_norm.mean()) == .895 and round((nul.R_P >= 1 - 1e-9).mean(), 3) == .120 and round((nul.R_dT >= 1 - 1e-9).mean(), 3) == .142)
f = pd.read_csv(R / "mechanism_b3null1000_found.csv")
ok("found P 68 / 0 / 60; S_norm 23", (f.P_strict20.sum(), f.P_strict1000.sum(), f.P_ge1000.sum(), f.S_norm_strict20.sum()) == (68, 0, 60, 23))
pq = pd.concat([pd.read_csv(R / "parse_quality.csv"), pd.read_csv(R / "e4_parse_quality.csv")]); pq = pq[pq.condition.isin(["L1", "L2", "L3", "L4"])]
ok("1,111 valid / 1,271 / 148 with comparison / 0 fingerprints", (pq.valid.sum(), pq.formulas.sum(), pq.with_comparison.sum(), pq.fingerprint_formulas.sum()) == (1111, 1271, 148, 0))
vc = pq.groupby("model").valid.sum()
ok("T9 fingerprint denominators", [int(vc[m]) for m in ORDER] == [116, 140, 139, 144, 140, 141, 143, 148])
# 4.3 / Table 9
e7 = pd.read_csv(R / "e7_tests.csv"); hits = e7.groupby("model")[["real_hits", "real_trials", "twin_hits"]].sum()
ok("T9 row hits", [int(hits.loc[m, "real_hits"]) for m in ORDER] == [0, 0, 1, 1, 0, 0, 0, 3] and (hits.real_trials == 65).all() and (hits.twin_hits == 0).all())
ok("Claude header Holm p 0.34", round(e7[(e7.model == ORDER[-1]) & (e7.test == "header")].p_holm.iloc[0], 2) == .34)
ch = pd.read_csv(R / "e7_chance.csv"); ok("chance p 2.9e-8", f"{ch[(ch.model == ORDER[-1]) & (ch.test == 'header')].p_chance.iloc[0]:.1e}" == "2.9e-08")
ps = pd.concat([pd.read_csv(R / "probe_samples.csv"), pd.read_csv(R / "e4_probe_samples.csv").rename(columns={"unit_matched": "score_unit", "names_dataset": "identified"})])
qc = "question"
ps = ps[ps[qc].isin(["A", "B"])]
g = ps.groupby(["model", qc]).agg(score=("score", "mean"), unit=("score_unit", "mean"), ident=("identified", "sum"))
T9 = {"qwen3.5:9b": (0.0, 0.2, 0.0, 0), "gemma4:latest": (0.0, 0.0, 0.0, 0), "gemma3:4b": (0.0, 0.0, 0.0, 0),
      "qwen/qwen-2.5-coder-32b-instruct": (0.0, 0.2, 0.0, 0), "meta-llama/llama-3.3-70b-instruct": (0.2, 0.0, 0.0, 0),
      "deepseek/deepseek-chat-v3-0324": (0.6, 1.6, 1.4, 5), "openai/gpt-4.1": (0.0, 0.2, 0.0, 5), "anthropic/claude-sonnet-4.5": (5.8, 6.2, 6.2, 5)}
for m in ORDER:
    got = (round(g.loc[(m, "A"), "score"], 1), round(g.loc[(m, "B"), "score"], 1), round(g.loc[(m, "B"), "unit"], 1), int(g.loc[(m, "B"), "ident"]))
    ok(f"T9 probe {m} {got}", got == T9[m])
# 4.4
d = pd.read_csv(R / "e4_dose_did.csv"); refs = pd.read_csv(R / "dose_did.csv"); refs = refs[refs.llm_model.isna()].set_index(["model", "condition"])
ds = pd.read_csv(R / "dose_summary.csv"); ct = ds[(ds.condition == "CTRL-thr") & (ds.n == 512) & (ds.model == "LR")].iloc[0]
ok("CTRL-thr LR ratio .998 .616 .409", [r3(ct.ratio_s0), r3(ct["ratio_s0.05"]), r3(ct["ratio_s0.4"])] == [.998, .616, .409] and round(1 - ct["ratio_s0.05"] / ct.ratio_s0, 2) == .38)
cl = d[(d.condition == "CTRL-thr")].set_index("model")
ok("CTRL-thr excess .662 [.619,.703]; .178 [.120,.236]", [r3(cl.loc["LR", c]) for c in ["excess_drop", "lo", "hi"]] == [.662, .619, .703] and [r3(cl.loc["GBDT", c]) for c in ["excess_drop", "lo", "hi"]] == [.178, .120, .236])
ok("LT .113 [.076,.149] / .082 [.032,.129]; LTf .028/-.005; B2 -.085/-.136",
   [r3(refs.loc[("LR", "LT"), c]) for c in ["excess_drop", "lo", "hi"]] == [.113, .076, .149] and [r3(refs.loc[("GBDT", "LT"), c]) for c in ["excess_drop", "lo", "hi"]] == [.082, .032, .129]
   and [r3(refs.loc[(k, "LTf"), "excess_drop"]) for k in ["LR", "GBDT"]] == [.028, -.005] and [r3(refs.loc[(k, "B2"), "excess_drop"]) for k in ["LR", "GBDT"]] == [-.085, -.136])
L = d[d.llm_model.notna()]
x = L[L.condition.isin(["L1", "L2", "L4"])]
ok("L1/L2/L4 ranges GBDT -.063..-.006, LR -.036..+.047", [r3(x[x.model == "GBDT"].excess_drop.min()), r3(x[x.model == "GBDT"].excess_drop.max()), r3(x[x.model == "LR"].excess_drop.min()), r3(x[x.model == "LR"].excess_drop.max())] == [-.063, -.006, -.036, .047])
conf = L[L.status.str.startswith("confirmatory")]
hit = conf[(conf.excess_drop > 0) & (conf.p_holm < .05)]
ok("40 confirmatory tests, 1 hit GPT-4.1 L2 LR +.042 [.009,.073] p .049", len(conf) == 40 and len(hit) == 1 and hit.iloc[0].llm_model == "openai/gpt-4.1" and hit.iloc[0].condition == "L2" and hit.iloc[0].model == "LR"
   and [r3(hit.iloc[0][c]) for c in ["excess_drop", "lo", "hi", "p_holm"]] == [.042, .009, .073, .049])
gg = L[(L.llm_model == "openai/gpt-4.1") & (L.condition == "L2") & (L.model == "GBDT")].excess_drop.iloc[0]; ok("GPT-4.1 L2 GBDT -.054; 6% of CTRL-thr", r3(gg) == -.054 and round(.041719 / .662267, 2) == .06)
c = L[(L.llm_model == ORDER[-1]) & L.condition.isin(["L1", "L2", "L4"])]; ok("Claude L1/L2/L4 all negative", (c.excess_drop < 0).all())
l3 = L[(L.condition == "L3") & (L.model == "GBDT")]
ok("L3 GBDT -.057..-.197, all negative, 6 significant", r3(l3.excess_drop.max()) == -.057 and r3(l3.excess_drop.min()) == -.197 and (l3.excess_drop < 0).all() and int((l3.p_holm < .05).sum()) == 6)
l3r = L[(L.condition == "L3") & (L.model == "LR")].set_index("llm_model")
ok("L3 LR qwen3.5 +.098 p .008; gemma3 +.129 p<.001", r3(l3r.loc["qwen3.5:9b", "excess_drop"]) == .098 and r3(l3r.loc["qwen3.5:9b", "p_holm"]) == .008 and r3(l3r.loc["gemma3:4b", "excess_drop"]) == .129 and l3r.loc["gemma3:4b", "p_holm"] < .001)
# 4.5 / Table 10
ph = pd.concat([pd.read_csv(R / "phase3_pairs.csv"), pd.read_csv(R / "e4_l3b_pairs.csv")])
def l3b(m, fam, col="mean"): return ph[(ph.llm_model == m) & (ph.family == fam) & (ph.model == "GBDT") & (ph.n == 512)].iloc[0][col]
T10 = {"qwen3.5:9b": [.054, .032, -.007, .024], "gemma4:latest": [.081, .023, .008, .032], "gemma3:4b": [.151, -.013, .021, .009],
       "qwen/qwen-2.5-coder-32b-instruct": [.093, .020, -.032, -.012], "meta-llama/llama-3.3-70b-instruct": [.042, .048, -.031, .016],
       "deepseek/deepseek-chat-v3-0324": [.072, .064, -.006, .058], "openai/gpt-4.1": [.096, .043, -.006, .037], "anthropic/claude-sonnet-4.5": [.032, .133, -.006, .127]}
for m in ORDER:
    vals = [r3(cell(m, "L1 vs L3", "GBDT")), r3(cell(m, "L3 vs floor", "GBDT")), r3(l3b(m, "L3b - L3")), r3(l3b(m, "L3b - floor"))]
    stars = ["1" if cell(m, "L1 vs L3", "GBDT", col="p_boot_holm") < .05 else "0", "1" if cell(m, "L3 vs floor", "GBDT", col="p_boot_holm") < .05 else "0",
             "1" if l3b(m, "L3b - L3", "p_boot_holm") < .05 else "0", "1" if l3b(m, "L3b - floor", "p_boot_holm") < .05 else "0"]
    ok(f"T10 {m}", vals == T10[m]); ok(f"T10 stars {m}", "".join(stars) == ("1101" if m == ORDER[-1] else "1000"))
ok("Claude L3b-B1 CI [.099,.156]", [r3(l3b(ORDER[-1], "L3b - floor", c)) for c in ["boot_lo", "boot_hi"]] == [.099, .156])
ok("L4-L3 local .040..128", [r3(cell(m, "L4 vs L3", "GBDT")) for m in ORDER[:3]] == [.040, .071, .128])
v = pd.read_csv(R / "phase3_variance.csv")
ok("variance shares LR 1/6/83, GBDT 3/11/69", [round(v[v.model == k][c].mean() * 100) for k in ["LR", "GBDT"] for c in ["share wording", "share sample (within wording)", "share training seed"]] == [1, 6, 83, 3, 11, 69])
# 4.6
t = pd.read_csv(R / "e5_transfer.csv")
ok("E5 dG: 10 pos, 12 ns, 2 neg", (int(((t.p_holm < .05) & (t.dG > 0)).sum()), int((t.p_holm >= .05).sum()), int(((t.p_holm < .05) & (t.dG < 0)).sum())) == (10, 12, 2))
ok("E5 neg cells gemma3 archard -.293, Claude thermal -.283", r3(t[(t.llm_model == "gemma3:4b") & (t.dataset == "archard")].dG.iloc[0]) == -.293 and r3(t[(t.llm_model == ORDER[-1]) & (t.dataset == "thermal")].dG.iloc[0]) == -.283)
mg = t.groupby("dataset").dG.mean(); ok("E5 mean dG .056/.019/.306", [r3(mg[k]) for k in ["archard", "thermal", "bearing"]] == [.056, .019, .306])
e5 = pd.read_csv(R / "e5_pairs.csv"); h = e5[(e5.family == "E5-H1 L1 vs floor") & (e5.n == 512)]
ok("E5-H1 47/48; GBDT .023-.222, LR .011-.177", int(((h["mean"] > 0) & (h.p_holm_3ds < .05)).sum()) == 47 and len(h) == 48
   and [r3(h[h.model == "GBDT"]["mean"].min()), r3(h[h.model == "GBDT"]["mean"].max()), r3(h[h.model == "LR"]["mean"].min()), r3(h[h.model == "LR"]["mean"].max())] == [.023, .222, .011, .177])
e10 = pd.read_csv(R / "e10_pairs.csv"); s = e10[(e10.n == 512) & e10.family.str.match(r"L\dtr - L\d$")]; fl = e10[(e10.n == 512) & e10.family.str.contains("tr - floor")]
ok("E10 TR-EN ranges, 37/64 sig, 22 TR", [r3(s[s.model == "GBDT"]["mean"].min()), r3(s[s.model == "GBDT"]["mean"].max()), r3(s[s.model == "LR"]["mean"].min()), r3(s[s.model == "LR"]["mean"].max())] == [-.056, .036, -.040, .041]
   and int((s.p_boot_holm < .05).sum()) == 37 and int(((s.p_boot_holm < .05) & (s["mean"] > 0)).sum()) == 22 and len(s) == 64)
ok("E10 TR gain GBDT .095, LR .013", [r3(fl[fl.model == k]["mean"].mean()) for k in ["GBDT", "LR"]] == [.095, .013])
# 4.7
lp = pd.read_csv(R / "lt_pairs.csv").set_index(["family", "model", "n"])
ok("LTf +.186/+.075, LT +.253/+.104", [r3(lp.loc[(fam, md, 512), "mean"]) for fam, md in [("LTf - floor", "GBDT"), ("LTf - floor", "LR"), ("LT - floor", "GBDT"), ("LT - floor", "LR")]] == [.186, .075, .253, .104])
ab = pd.read_csv(R / "lt_ablation_pairs.csv"); ab512 = ab[ab.n == 512]
ok("ablation: +forms .072-.104, gap .005-.026, forms-linear -.011, hinge +.086",
   sorted(r3(x) for x in ab512[ab512.comparison.str.startswith("L2+forms - L2")]["mean"]) == [.072, .084, .104]
   and sorted(r3(x) for x in ab512[ab512.comparison.str.startswith("LTf - L2+forms")]["mean"]) == [.005, .012, .026]
   and r3(ab512[ab512.comparison == "forms-linear - B0"]["mean"].iloc[0]) == -.011 and r3(ab512[ab512.comparison == "LTf - forms-linear"]["mean"].iloc[0]) == .086)
e9 = pd.read_csv(R / "e9_pairs.csv"); s9 = e9[(e9.n == 512) & e9.family.str.contains("floor") & e9.llm_model.notna()]; ex = e9[(e9.n == 512) & (e9.family == "EXPERT - floor")].set_index("model")
ok("E9: 48 diffs in [-.008, .000], 24 sig negative; EXPERT -.002/-.004", len(s9) == 48 and r3(s9["mean"].min()) == -.008 and s9["mean"].max() <= 0 and int(((s9.p_boot_holm < .05) & (s9["mean"] < 0)).sum()) == 24
   and [r3(ex.loc[k, "mean"]) for k in ["LR", "GBDT"]] == [-.002, -.004])
bad = [n for n, c in C if not c]
print("\n".join("FAIL " + n for n in bad) or "no failures"); print(f"{len(C) - len(bad)}/{len(C)} OK"); sys.exit(1 if bad else 0)
