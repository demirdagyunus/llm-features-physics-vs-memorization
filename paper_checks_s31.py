import json, sys, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
B = sys.argv[1] if len(sys.argv) > 1 else "."
d = pd.read_csv(f"{B}/data/ai4i2020.csv")
ok = lambda name, got, exp: print(f"{'OK ' if got == exp else 'FAIL'} {name}: computed={got} text={exp}")
y = d["Machine failure"]
ok("rows", len(d), 10000); ok("failures", int(y.sum()), 339); ok("failure %", round(100*y.mean(), 2), 3.39)
sh = (d.Type.value_counts(normalize=True)*100).round(0).astype(int).to_dict()
ok("variant shares L/M/H", (sh["L"], sh["M"], sh["H"]), (60, 30, 10))
for m, e in [("PWF",95),("OSF",98),("HDF",115),("TWF",46),("RNF",19)]: ok(f"{m} rows", int(d[m].sum()), e)
anyf = d[["TWF","HDF","PWF","OSF","RNF"]].max(axis=1)
ok("target != OR(modes)", int((anyf != y).sum()), 27)
ok("RNF with negative target", int(((d.RNF==1)&(y==0)).sum()), 18)
ok("positive without any mode", int(((anyf==0)&(y==1)).sum()), 9)
T, n, w = d["Torque [Nm]"], d["Rotational speed [rpm]"], d["Tool wear [min]"]
Ta, Tp = d["Air temperature [K]"], d["Process temperature [K]"]; dT = Tp - Ta
P = T * 2*np.pi*n/60
lim = d.Type.map({"L":11000,"M":12000,"H":13000})
for name, rule, flag in [("PWF", (P<3500)|(P>9000), d.PWF), ("OSF", w*T>lim, d.OSF), ("HDF", (dT<8.6)&(n<1380), d.HDF)]:
    ok(f"{name} rule reproduces flags (disagreements)", int((rule.astype(int)!=flag).sum()), 0)
fmt = lambda s, k=1: (f"{s.mean():.{k}f} ± {s.std():.{k}f}", f"{s.min():.{k}f}–{s.max():.{k}f}")
ok("T_air", fmt(Ta), ("300.0 ± 2.0", "295.3–304.5"))
ok("T_process", fmt(Tp), ("310.0 ± 1.5", "305.7–313.8"))
ok("n", (f"{n.mean():.1f} ± {n.std():.1f}", f"{n.min()}–{n.max()}"), ("1538.8 ± 179.3", "1168–2886"))
ok("tau", fmt(T), ("40.0 ± 10.0", "3.8–76.6"))
ok("w", (f"{w.mean():.1f} ± {w.std():.1f}", f"{w.min()}–{w.max()}"), ("108.0 ± 63.7", "0–253"))
ok("dT", fmt(dT), ("10.0 ± 1.0", "7.6–12.1"))
ok("P kW", fmt(P/1000, 2), ("6.28 ± 1.07", "1.15–10.47"))
ok("r(n, tau)", round(float(np.corrcoef(n, T)[0,1]), 3), -0.875)
print("wear by variant (mean, median, max):", d.groupby("Type")["Tool wear [min]"].agg(["mean","median","max"]).round(1).to_dict("index"))
# also SD definition note
print("std uses ddof=1 (pandas default)")
# oracle PR-AUC on the stratified split, recomputed independently
o = pd.read_csv(f"{B}/data/oracle_features.csv"); s = json.load(open(f"{B}/splits/stratified.json"))
print("oracle cols:", list(o.columns)[:12])
tr, te = np.array(s["train_indices"]), np.array(s["test_indices"])
X = o[["power_excess","strain_excess","heat_excess"]].to_numpy(float)
yy = pd.read_csv(f"{B}/data/modeling.csv")
tcol = [c for c in yy.columns if "fail" in c.lower()][0]; yt = yy[tcol].to_numpy()
ok("modeling target == raw target", bool((yt == y.to_numpy()).all()), True)
ok("train/test sizes", (len(tr), len(te)), (7000, 3000))
m = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=2000))]).fit(X[tr], yt[tr])
ok("oracle PR-AUC (full train split)", round(average_precision_score(yt[te], m.predict_proba(X[te])[:,1]), 3), 0.839)
# excess>0 equals flags (independent from oracle.py)
for c, f in [("power_excess","PWF"),("strain_excess","OSF"),("heat_excess","HDF")]:
    ok(f"{c}>0 == {f}", int(((o[c]>0).astype(int) != d[f]).sum()), 0)
