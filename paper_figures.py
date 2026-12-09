"""Figures for the paper "Knowing the Rules Is Not Using Them" (ML Lab #009).

Every figure in the manuscript is produced by one function in this file, from the
data and result files of this repository. Output: <out>/figNN_<name>.pdf (vector,
for submission) and .png (300 dpi, for preview).

Usage:
    python paper_figures.py --out <paper folder>/images            # all figures
    python paper_figures.py --out <paper folder>/images --only 1   # one figure
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
TEXT_WIDTH_IN = 6.3          # template: A4, 2.5 cm margins -> 16 cm text width
GREY, HIGHLIGHT, INK = "#bdbdbd", "#f47230", "#191919"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def _scatter(ax, x, y, flag, title, xlabel, ylabel):
    ax.scatter(x[flag == 0], y[flag == 0], s=2, c=GREY, lw=0, rasterized=True)
    ax.scatter(x[flag == 1], y[flag == 1], s=9, c=HIGHLIGHT, lw=0.3,
               edgecolors="white", zorder=3)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, lw=0.3, alpha=0.5)


def fig01_failure_rules(out: Path) -> None:
    """Figure 1 (Section 3.1): geometry of the three deterministic AI4I failure rules."""
    d = pd.read_csv(ROOT / "data" / "ai4i2020.csv")
    tau, n, w = d["Torque [Nm]"], d["Rotational speed [rpm]"], d["Tool wear [min]"]
    dT = d["Process temperature [K]"] - d["Air temperature [K]"]

    fig, ax = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.45), constrained_layout=True)

    # (a) power failure: P = tau * omega outside [3500, 9000] W
    _scatter(ax[0], n, tau, d["PWF"], "(a) Power failure",
             "Rotational speed n [rpm]", "Torque τ [N·m]")
    nn = np.linspace(1150, 2900, 300)
    for p in (3500, 9000):
        t = p / (2 * np.pi * nn / 60)
        ax[0].plot(nn[t < 80], t[t < 80], c=INK, lw=1.0, ls="--")
    ax[0].text(1180, 9.0, "P = 3500 W", fontsize=6.5)
    ax[0].text(2300, 40.5, "P = 9000 W", fontsize=6.5, rotation=-10)
    ax[0].set_ylim(0, 80)

    # (b) overstrain failure: w * tau above a variant-specific limit
    _scatter(ax[1], w, tau, d["OSF"], "(b) Overstrain failure",
             "Tool wear w [min]", "Torque τ [N·m]")
    ww = np.linspace(120, 260, 300)
    for lim, ls, lab in [(11000, "--", "L: 11,000"), (12000, "-.", "M: 12,000"),
                         (13000, ":", "H: 13,000")]:
        ax[1].plot(ww, lim / ww, c=INK, lw=1.0, ls=ls, label=f"{lab} min·N·m")
    ax[1].set_ylim(0, 80)
    ax[1].set_xlim(-5, 260)
    ax[1].legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none",
                 title="w·τ limit by variant", title_fontsize=6.5)

    # (c) heat dissipation failure: dT < 8.6 K and n < 1380 rpm
    _scatter(ax[2], n, dT, d["HDF"], "(c) Heat dissipation failure",
             "Rotational speed n [rpm]",
             r"$\Delta T = T_{\mathrm{process}} - T_{\mathrm{air}}$ [K]")
    ax[2].axhline(8.6, c=INK, lw=1.0, ls="--")
    ax[2].axvline(1380, c=INK, lw=1.0, ls="--")
    box = dict(fc="white", ec="none", pad=1)
    ax[2].text(2900, 8.5, "ΔT = 8.6 K", fontsize=6.5, ha="right", va="top", bbox=box)
    ax[2].text(1410, 12.2, "n = 1380 rpm", fontsize=6.5, ha="left", va="top", bbox=box)

    save(fig, out, "fig01_failure_rules")


def fig02_protocol(out: Path) -> None:
    """Figure 2 (Section 3.2): three levels of benchmark exposure and how each is measured."""
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    cols = [(1, 15), (18, 22), (42.5, 36), (81, 18)]   # (x, width) of the four columns
    heads = ["Level", "Question", "Instrument", "Evidence of exposure"]
    rows = [
        ("1  Row\nmemorization",
         "Can the model reproduce\nrows of the data file?",
         "Header, row and feature completion\ntests [7]; the same tests on a synthetic\nfile in the same format as control",
         "Exact speed and\ntorque values", "§3.5"),
        ("2  Rule\nknowledge",
         "Can the model state the\nrules when asked?",
         "Contamination probe: dataset named (A)\nor only described (B); no data rows\nin the prompt",
         "Generator constants\nnamed (0–7)", "§3.5"),
        ("3  Rule use",
         "Do the proposed features\nencode the rules?",
         "Feature-engineering prompts L1–L4\n(i) threshold fingerprint in formulas\n(ii) rule-shifted twin, shift s = 0–0.40,\n     with positive and negative controls",
         "(i) Constants in formulas\n(ii) Gain lost as the\n     thresholds move", "§3.6–3.7"),
    ]
    y_head, h, gap = 42.5, 11.0, 1.6
    for (x, w), t in zip(cols, heads):
        ax.text(x + w / 2, y_head, t, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color="#444444")
    for i, (lvl, q, ins, ev, sec) in enumerate(rows):
        y = y_head - 3.5 - (i + 1) * h - i * gap
        target = i == 2
        fill = "#fde3d6" if target else "#f2f2f2"
        edge = HIGHLIGHT if target else "#bdbdbd"
        for j, ((x, w), txt) in enumerate(zip(cols, (lvl, q, ins, ev))):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                        fc=fill, ec=edge, lw=0.8))
            ax.text(x + (1.2 if j == 2 else w / 2), y + h / 2, txt,
                    ha="left" if j == 2 else "center", va="center",
                    fontsize=6.6, fontweight="bold" if j == 0 else "normal",
                    color=INK, linespacing=1.25)
            if j < 3:
                x2 = cols[j + 1][0]
                ax.annotate("", xy=(x2 - 0.3, y + h / 2), xytext=(x + w + 0.3, y + h / 2),
                            arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#777777",
                                            mutation_scale=7))
    save(fig, out, "fig02_protocol")


def fig03_shifted_twin(out: Path) -> None:
    """Figure 3 (Section 3.7): the same twin rows labelled with shifted thresholds.

    Orange: rows whose label for that panel's failure mode differs between s = 0 and s = 0.40.
    """
    import json, math
    t = pd.read_csv(ROOT / "data" / "twin_seed0.csv")
    rules = json.loads((ROOT / "results" / "dose_rules.json").read_text())
    P = t.torque_Nm * t.rpm * 2 * math.pi / 60
    dT = t.process_temp_K - t.air_temp_K
    idx = t.type_ord.astype(int) - 1
    r0, r4 = rules["0.0"]["rules"], rules["0.4"]["rules"]
    pwf = lambda r: (P < r["p_lo_w"]) | (P > r["p_hi_w"])
    osf = lambda r: t.tool_wear_min * t.torque_Nm > np.array(r["osf"])[idx]
    hdf = lambda r: (dT < r["dt_k"]) & (t.rpm < r["rpm"])
    shifts = [("0.0", "-", "s = 0"), ("0.2", "--", "s = 0.20"), ("0.4", ":", "s = 0.40")]
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.45), constrained_layout=True)

    def base(a, x, y, changed, title, xl, yl):
        ch = changed.to_numpy()
        a.scatter(x[~ch], y[~ch], s=1.2, c=GREY, lw=0, rasterized=True)
        a.scatter(x[ch], y[ch], s=4, c=HIGHLIGHT, lw=0, rasterized=True)
        a.set_title(title, loc="left", fontweight="bold")
        a.set_xlabel(xl); a.set_ylabel(yl)

    base(ax[0], t.rpm, t.torque_Nm, pwf(r0) != pwf(r4), "(a) Power band",
         "Rotational speed n [rpm]", "Torque τ [N·m]")
    nn = np.linspace(1150, 2900, 300)
    for key, ls, lab in shifts:
        r = rules[key]["rules"]
        for j, pw in enumerate((r["p_lo_w"], r["p_hi_w"])):
            tq = pw / (2 * np.pi * nn / 60)
            ax[0].plot(nn[tq < 80], tq[tq < 80], c=INK, lw=0.9, ls=ls, label=lab if j else None)
    ax[0].set_ylim(0, 80)
    ax[0].legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")

    base(ax[1], t.tool_wear_min, t.torque_Nm, osf(r0) != osf(r4), "(b) Overstrain limits",
         "Tool wear w [min]", "Torque τ [N·m]")
    ww = np.linspace(100, 260, 300)
    for r, ls, tag in ((r0, "-", "s = 0"), (r4, ":", "s = 0.40")):
        ax[1].plot(ww, r["osf"][0] / ww, c=INK, lw=0.9, ls=ls, label=f"L, {tag}")
        ax[1].plot(ww, r["osf"][1] / ww, c="#8a8a8a", lw=0.9, ls=ls, label=f"M, {tag}")
    ax[1].set_ylim(0, 80); ax[1].set_xlim(-5, 260)
    ax[1].legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", ncol=2,
                 columnspacing=0.8, handlelength=1.6)

    base(ax[2], t.rpm, dT, hdf(r0) != hdf(r4), "(c) Heat-dissipation box",
         "Rotational speed n [rpm]", r"$\Delta T$ [K]")
    for key, ls, lab in shifts:
        r = rules[key]["rules"]
        ax[2].plot([1100, r["rpm"], r["rpm"]], [r["dt_k"], r["dt_k"], 6.5], c=INK, lw=0.9, ls=ls)
    ax[2].set_xlim(1100, 2950); ax[2].set_ylim(6.5, 13.5)

    save(fig, out, "fig03_shifted_twin")

MODEL_ORDER = ["qwen3.5:9b", "gemma4:latest", "gemma3:4b", "qwen/qwen-2.5-coder-32b-instruct",
               "meta-llama/llama-3.3-70b-instruct", "deepseek/deepseek-chat-v3-0324", "openai/gpt-4.1",
               "anthropic/claude-sonnet-4.5"]
MODEL_LABEL = {"qwen3.5:9b": "Qwen3.5 9B", "gemma4:latest": "Gemma 4", "gemma3:4b": "Gemma 3 4B",
               "qwen/qwen-2.5-coder-32b-instruct": "Qwen2.5-Coder 32B", "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B",
               "deepseek/deepseek-chat-v3-0324": "DeepSeek-V3", "openai/gpt-4.1": "GPT-4.1",
               "anthropic/claude-sonnet-4.5": "Claude Sonnet 4.5"}


def fig04_learning_curves(out: Path) -> None:
    """Figure 4 (Section 4.1): learning curves on AI4I; L2 features of all eight LLMs vs references."""
    R = ROOT / "results"
    m = pd.read_csv(R / "main.csv", usecols=["condition", "llm_model", "n", "model", "pr_auc"])
    e = pd.read_csv(R / "e4_main.csv", usecols=["condition", "llm_model", "n", "model", "pr_auc"])
    lt = pd.read_csv(R / "lt.csv", usecols=["condition", "model", "n", "pr_auc"])
    ns = [64, 128, 256, 512, 7000]; xs = np.arange(len(ns))
    fig, ax = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.6), constrained_layout=True, sharey=True)
    for a, learner, floor in ((ax[0], "LR", "B0"), (ax[1], "GBDT", "B1")):
        llm = pd.concat([m[m.llm_model.notna()], e])
        llm = llm[(llm.condition == "L2") & (llm.model == learner)]
        per = llm.groupby(["llm_model", "n"]).pr_auc.mean().unstack()[ns]
        for mod in per.index:
            a.plot(xs, per.loc[mod], c=HIGHLIGHT, lw=0.6, alpha=0.45)
        a.plot(xs, per.mean(), c=HIGHLIGHT, lw=1.8, marker="o", ms=3, label="L2, mean of 8 LLMs")
        ref = m[m.llm_model.isna()]
        def curve(df, cond, mdl):
            return df[(df.condition == cond) & (df.model == mdl)].groupby("n").pr_auc.mean()[ns]
        a.plot(xs, curve(ref, floor, learner), c=INK, lw=1.2, marker="s", ms=3, label=f"{floor} (raw)")
        a.plot(xs, curve(ref, "B2", learner), c="#7a7a7a", lw=1.0, ls="--", label="B2 (search)")
        a.plot(xs, curve(lt, "LTf", learner), c=INK, lw=1.0, ls="-.", label="LTf (learned thresholds)")
        a.plot(xs, curve(ref, "oracle", learner), c="#7a7a7a", lw=1.0, ls=":", label="Oracle")
        a.set_xticks(xs, ["64", "128", "256", "512", "full"])
        a.set_xlabel("Training set size n")
        a.set_title(f"({'a' if learner == 'LR' else 'b'}) {'Logistic regression' if learner == 'LR' else 'Gradient-boosted trees'}",
                    loc="left", fontweight="bold")
        a.set_ylim(0, 0.95)
    ax[0].set_ylabel("PR-AUC (test set)")
    ax[1].legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="none")
    save(fig, out, "fig04_learning_curves")


def fig05_mechanism(out: Path) -> None:
    """Figure 5 (Section 4.2): mean mechanism recovery R(g) per model, L1 and L3, with the B3 null."""
    R = ROOT / "results"
    q = ["R_P", "R_abs_log_P_P0", "R_S_norm", "R_dT"]
    ql = ["P", "|log(P/P₀)|", "S_norm", "ΔT"]
    a = pd.read_csv(R / "mechanism.csv"); a = a[a.source == "LLM"]
    b = pd.read_csv(R / "e4_mechanism.csv")
    mech = pd.concat([a[["llm_model", "condition"] + q], b[["llm_model", "condition"] + q]])
    null = pd.read_csv(R / "mechanism_b3null1000.csv")
    fig, axs = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.9), constrained_layout=True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("w2o", ["#ffffff", "#fbd3bf", HIGHLIGHT, "#8a3a12"])
    for ax_, cond, tag in ((axs[0], "L1", "(a) L1: names and units"), (axs[1], "L3", "(b) L3: anonymous")):
        t = mech[mech.condition == cond].groupby("llm_model")[q].mean().reindex(MODEL_ORDER)
        mat = np.vstack([t.to_numpy(), null[q].mean().to_numpy()[None, :]])
        labels = [MODEL_LABEL[x] for x in MODEL_ORDER] + ["B3 null (1,000)"]
        im = ax_.imshow(mat, cmap=cmap, vmin=0.4, vmax=1.0, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax_.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                         color="white" if v > 0.9 else INK)
        ax_.axhline(len(MODEL_ORDER) - 0.5, c="white", lw=2)
        ax_.set_xticks(range(4), ql); ax_.set_yticks(range(len(labels)), labels if cond == "L1" else [""] * len(labels))
        ax_.tick_params(length=0)
        for sp in ax_.spines.values(): sp.set_visible(False)
        ax_.set_title(tag, loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.01); cb.set_label("Mean recovery score R(g)"); cb.outline.set_visible(False)
    save(fig, out, "fig05_mechanism")


def fig06_excess_drop(out: Path) -> None:
    """Figure 6 (Section 4.4): excess drop (s = 0 -> 0.40, n = 512) of every LLM feature set vs controls."""
    R = ROOT / "results"
    d = pd.read_csv(R / "e4_dose_did.csv"); refs = pd.read_csv(R / "dose_did.csv")
    conds = [("L1", "o", INK), ("L2", "s", "#7a7a7a"), ("L4", "D", "#b0b0b0"), ("L3", "^", HIGHLIGHT)]
    fig, axs = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.2), layout="constrained", sharey=True)
    for ax_, learner, tag in ((axs[0], "GBDT", "(a) Gradient-boosted trees"), (axs[1], "LR", "(b) Logistic regression")):
        sub = d[(d.model == learner) & d.llm_model.notna()]
        for k, (c, mk, col) in enumerate(conds):
            for i, mod in enumerate(MODEL_ORDER):
                r = sub[(sub.llm_model == mod) & (sub.condition == c)].iloc[0]
                y = i + (k - 1.5) * 0.18
                ax_.plot([r.lo, r.hi], [y, y], c=col, lw=0.8)
                ax_.plot(r.excess_drop, y, marker=mk, ms=3.2, c=col, mec=col, ls="none",
                         label=c if i == 0 else None)
        ax_.axvline(0, c=INK, lw=0.7)
        rr = refs[(refs.model == learner)].set_index("condition")
        for cond, ls, lab in (("CTRL-thr", "--", "CTRL-thr"), ("LT", ":", "LT"), ("B2", "-.", "B2")):
            v = rr.loc[cond, "excess_drop"]
            if -0.3 <= v <= 0.7:
                ax_.axvline(v, c="#7a7a7a", lw=0.8, ls=ls)
                ax_.text(v, len(MODEL_ORDER) - 0.35, lab, fontsize=6, ha="center", va="bottom", color="#555555",
                         bbox=dict(fc="white", ec="none", pad=0.5))
        ax_.set_xlabel("Excess drop vs CTRL-phys")
        ax_.set_title(tag, loc="left", fontweight="bold")
        ax_.set_ylim(len(MODEL_ORDER) - 0.2, -0.6)
    axs[0].set_yticks(range(len(MODEL_ORDER)), [MODEL_LABEL[x] for x in MODEL_ORDER])
    axs[0].set_xlim(-0.3, 0.3); axs[1].set_xlim(-0.15, 0.75)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, [f"Prompt {x}" for x in l], loc="outside lower center", ncol=4, frameon=False)
    save(fig, out, "fig06_excess_drop")


def fig07_transfer(out: Path) -> None:
    """Figure 7 (Section 4.6): change in normalized gain, new law vs AI4I (L1, GBDT, n = 512)."""
    t = pd.read_csv(ROOT / "results" / "e5_transfer.csv")
    ds = [("archard", "o", INK), ("thermal", "s", "#8a8a8a"), ("bearing", "D", HIGHLIGHT)]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.5), constrained_layout=True)
    for k, (dname, mk, col) in enumerate(ds):
        for i, mod in enumerate(MODEL_ORDER):
            r = t[(t.llm_model == mod) & (t.dataset == dname)].iloc[0]
            x = i + (k - 1) * 0.22
            ax.plot([x, x], [r.lo, r.hi], c=col, lw=0.8)
            ax.plot(x, r.dG, marker=mk, ms=3.5, c=col, ls="none", label=dname.capitalize() if i == 0 else None)
    ax.axhline(0, c=INK, lw=0.7)
    ax.set_xticks(range(len(MODEL_ORDER)), [MODEL_LABEL[x] for x in MODEL_ORDER], rotation=20, ha="right")
    ax.set_ylabel(r"$\Delta G = G_{\mathrm{new}} - G_{\mathrm{AI4I}}$")
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.9, edgecolor="none")
    save(fig, out, "fig07_transfer")


FIGURES = {1: fig01_failure_rules, 2: fig02_protocol, 3: fig03_shifted_twin, 4: fig04_learning_curves,
           5: fig05_mechanism, 6: fig06_excess_drop, 7: fig07_transfer}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", type=int, choices=sorted(FIGURES))
    a = ap.parse_args()
    for k, f in FIGURES.items():
        if a.only is None or a.only == k:
            f(a.out)
