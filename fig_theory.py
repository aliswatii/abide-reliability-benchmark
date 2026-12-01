"""
fig_theory.py - Figure: theoretical predictions (Section 3) checked against the real ABIDE I results.

  (a) ComBat-with-diagnosis leakage vs participants per site (Proposition 1, Corollary 1)
  (b) Selection leakage vs sqrt(k/n)                            (Proposition 2)
  (c) Temperature scaling on real LOSO predictions               (Lemma 1, Proposition 3)

Uses only real benchmark outputs:
  benchmark/results/summary.csv                          (sample-size and NYU runs)
  benchmark/results/<MLP fusion LOSO run>/predictions.csv

Usage (from the repository root):
  python benchmark\\fig_theory.py
Writes benchmark/results/analysis/fig10_theory_vs_observed.(png|pdf) and table_theory.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, rankdata

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"svm": "#257de0", "mlp": "#f47230"}           # validated categorical slots 1-2
LABEL = {"svm": "Linear SVM", "mlp": "MLP"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

K_SEL, P_EDGES = 2000, 19900          # selected and total CC200 edges
# Section 3 (Corollary 1), computed on the actual random subsets:
# median participants per site and AUC of the site label-mean alone (channel (i))
SITE_MEDIAN = {100: 3.9, 200: 7.4, 400: 14.7, 871: 30.5}
CHANNEL_I_AUC = {100: 0.724, 200: 0.654, 400: 0.603, 871: 0.590}


# ------------------------------------------------------------------ metrics (as in analyze_results.py)
def auc_fast(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(y, p, bins=10):
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
               for b in range(bins) if (idx == b).any())


def aurc(y, p):
    order = np.argsort(-np.abs(p - 0.5), kind="stable")
    correct = ((p >= 0.5).astype(int) == y)[order]
    return np.mean(1 - np.cumsum(correct) / np.arange(1, len(y) + 1))


def dprime(auc):
    return np.sqrt(2) * norm.ppf(np.clip(auc, 1e-4, 1 - 1e-4))


# ------------------------------------------------------------------ data
def paired_inflation(s, leak, transform=None):
    """Leaky minus honest, paired by (method, n, site set, rep). Returns per-rep rows."""
    key = ["method", "n_subjects", "sites", "rep"]
    a = s[s.leak == leak].set_index(key)["auc"]
    b = s[s.leak == "none"].set_index(key)["auc"]
    a, b = a.align(b, join="inner")
    f = transform or (lambda v: v)
    return pd.Series(np.asarray(f(a)) - np.asarray(f(b)), index=a.index, name="delta").reset_index()


def summarize(d):
    return d.groupby(["method", "n_subjects", "sites"])["delta"].agg(["mean", "std", "count"]).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="benchmark/results")
    ap.add_argument("--pred_run", default="CC200_loso_mlp_fusion_combat-on_phe-without_seed0")
    a = ap.parse_args()
    res = Path(a.results); out = res / "analysis"; out.mkdir(parents=True, exist_ok=True)

    summ = pd.read_csv(res / "summary.csv")
    s = summ[summ.n_subjects.notna() & (summ.protocol == "kfold") & (summ.modality == "fmri")].copy()
    s["n_subjects"] = s.n_subjects.astype(int)
    s["sites"] = s.sites.fillna("all").astype(str)

    cb = summarize(paired_inflation(s, "combat"))
    fs = summarize(paired_inflation(s, "fs", dprime))
    rows = []

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": 0.42})

    # ---- (a) ComBat leakage vs site size
    ax = axes[0]
    ns = [100, 200, 400, 871]
    xpos = {n: i for i, n in enumerate(ns)}; x_single = len(ns) + 0.3
    pred = [CHANNEL_I_AUC[n] - 0.5 for n in ns]
    ax.plot(range(len(ns)), pred, color=INK2, ls="--", lw=1.4, marker="D", ms=4.5, zorder=2,
            label="Predicted (Cor. 1)")
    ax.plot([x_single], [0.0], color=INK2, marker="D", ms=4.5, ls="", zorder=2)
    for j, m in enumerate(["svm", "mlp"]):
        g = cb[(cb.method == m) & (cb.sites == "all")].set_index("n_subjects").loc[ns]
        off = (j - 0.5) * 0.12
        ax.errorbar(np.arange(len(ns)) + off, g["mean"], yerr=g["std"], color=C[m], lw=2,
                    marker="o", ms=5, mec="white", mew=1, capsize=0, elinewidth=1, zorder=3, label=LABEL[m])
        h = cb[(cb.method == m) & (cb.sites != "all")]
        ax.errorbar([x_single + off], h["mean"], yerr=h["std"], color=C[m], marker="o", ms=5,
                    mfc="white", mew=1.5, ls="", capsize=0, elinewidth=1, zorder=3)
        for n, r in g.iterrows():
            rows.append(dict(panel="a", method=m, setting=f"n={n}", x=SITE_MEDIAN[n],
                             observed=r["mean"], sd=r["std"], predicted=CHANNEL_I_AUC[n] - 0.5))
        rows.append(dict(panel="a", method=m, setting=f"NYU n={int(h.n_subjects.iloc[0])}",
                         x=int(h.n_subjects.iloc[0]), observed=h["mean"].iloc[0],
                         sd=h["std"].iloc[0], predicted=0.0))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(list(range(len(ns))) + [x_single])
    ax.set_xticklabels([f"{SITE_MEDIAN[n]:g}" for n in ns] + ["single\nsite"])
    ax.set_xlabel("Participants per site (median)")
    ax.set_ylabel("AUC gain over honest pipeline")
    ax.set_title("(a) ComBat with diagnosis", loc="left")
    ax.legend(loc="upper right", fontsize=7, handlelength=1.6)

    # ---- (b) selection leakage vs sqrt(k/n)
    ax = axes[1]
    allx, ally = [], []
    for j, m in enumerate(["svm", "mlp"]):
        g = fs[(fs.method == m) & (fs.sites == "all")].sort_values("n_subjects")
        x = np.sqrt(K_SEL / g.n_subjects.values)
        ax.errorbar(x, g["mean"], yerr=g["std"], color=C[m], lw=2, marker="o", ms=5, mec="white",
                    mew=1, capsize=0, elinewidth=1, zorder=3, label=LABEL[m])
        allx += list(x); ally += list(g["mean"])
        h = fs[(fs.method == m) & (fs.sites != "all")]
        xh = np.sqrt(K_SEL / h.n_subjects.values)
        ax.errorbar(xh, h["mean"], yerr=h["std"], color=C[m], marker="o", ms=5, mfc="white",
                    mew=1.5, ls="", capsize=0, zorder=3)
        for (_, r), xv in zip(g.iterrows(), x):
            rows.append(dict(panel="b", method=m, setting=f"n={r.n_subjects}", x=xv,
                             observed=r["mean"], sd=r["std"]))
        rows.append(dict(panel="b", method=m, setting=f"NYU n={int(h.n_subjects.iloc[0])}",
                         x=xh[0], observed=h["mean"].iloc[0], sd=h["std"].iloc[0]))
    slope, icpt = np.polyfit(allx, ally, 1)
    yhat = slope * np.array(allx) + icpt
    r2 = 1 - np.sum((np.array(ally) - yhat) ** 2) / np.sum((np.array(ally) - np.mean(ally)) ** 2)
    xx = np.linspace(1.3, 4.7, 50)
    ax.plot(xx, slope * xx + icpt, color=INK2, ls="--", lw=1.4, zorder=2,
            label=fr"Linear in $\sqrt{{k/n}}$ ($R^2$={r2:.2f})")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(1.2, 4.8)
    ax.set_xticks([np.sqrt(K_SEL / n) for n in ns])
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel(r"Subset size $n$ (axis linear in $\sqrt{k/n}$)")
    ax.set_ylabel(r"Separation gain $\Delta d'$")
    ax.set_title("(b) Selection on all labels", loc="left")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.6)
    rows.append(dict(panel="b", method="pooled_fit", setting="slope", observed=slope))
    rows.append(dict(panel="b", method="pooled_fit", setting="intercept", observed=icpt))
    rows.append(dict(panel="b", method="pooled_fit", setting="R2", observed=r2))

    # ---- (c) temperature scaling on real predictions
    ax = axes[2]
    pr = pd.read_csv(res / a.pred_run / "predictions.csv")
    y = pr.y.values.astype(int); p = np.clip(pr.prob.values, 1e-6, 1 - 1e-6)
    taus = np.exp(np.linspace(np.log(0.25), np.log(16), 49))
    z = np.log(p / (1 - p))
    met = []
    for t in taus:
        pt = 1 / (1 + np.exp(-z / t))
        # ranking metrics computed on the scaled logit itself, so floating-point saturation of
        # sigmoid(z / t) at small t cannot create artificial ties
        order = np.argsort(-np.abs(z / t), kind="stable")
        correct = ((z > 0).astype(int) == y)[order]
        a_rc = np.mean(1 - np.cumsum(correct) / np.arange(1, len(y) + 1))
        met.append((t, ece(y, pt), a_rc, auc_fast(y, z / t)))
    met = pd.DataFrame(met, columns=["tau", "ece", "aurc", "auc"])
    ax.plot(met.tau, met.ece, color=C["svm"], lw=2, label="ECE")
    ax.plot(met.tau, met.aurc, color=C["mlp"], lw=2, label="AURC")
    best = met.loc[met.ece.idxmin()]
    base = met.iloc[(met.tau - 1).abs().argmin()]
    ax.plot([base.tau], [base.ece], "o", color=C["svm"], ms=5, mec="white", mew=1, zorder=4)
    ax.plot([best.tau], [best.ece], "o", color=C["svm"], ms=5, mfc="white", mew=1.5, zorder=4)
    ax.annotate("uncalibrated", (base.tau, base.ece), xytext=(4, 8), textcoords="offset points",
                fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_xticks([0.25, 1, 4, 16]); ax.set_xticklabels(["0.25", "1", "4", "16"])
    ax.minorticks_off()
    ax.set_xlabel(r"Temperature $\tau$")
    ax.set_ylabel("Metric value (lower is better)")
    ax.set_ylim(0, max(met.ece.max(), met.aurc.max()) * 1.25)
    ax.text(0.04, 0.04, f"AUC = {met.auc.iloc[0]:.3f} at every $\\tau$", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.5, color=INK)
    ax.set_title("(c) Temperature scaling", loc="left")
    ax.legend(loc="upper right", fontsize=7, ncol=2, handlelength=1.6)
    rows += [dict(panel="c", method="mlp_fusion_loso", setting=k, observed=v) for k, v in
             dict(ece_tau1=base.ece, ece_min=best.ece, tau_ece_min=best.tau,
                  aurc_min=met.aurc.min(), aurc_max=met.aurc.max(),
                  auc_min=met.auc.min(), auc_max=met.auc.max()).items()]

    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig10_theory_vs_observed.{ext}")
    pd.DataFrame(rows).to_csv(out / "table_theory.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print("wrote", out / "fig10_theory_vs_observed.pdf")


if __name__ == "__main__":
    main()
