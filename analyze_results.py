"""
Stage 4 analysis: turn the benchmark runs into the paper's tables and figures.

Run from the repository root (works on partial results; re-run any time):
    python benchmark\\analyze_results.py
    python benchmark\\analyze_results.py --results benchmark\\results_smoke

Main configuration for the figures (change with --modality/--combat/--phe):
    fusion features, ComBat on, no phenotypes

Writes to <results>\\analysis\\
    table_main.csv / table_main.md   one row per method x modality x ComBat x phenotype:
                                     10-fold vs LOSO AUC (paired bootstrap CI for the drop),
                                     accuracy, ECE, AURC, worst site, site probe,
                                     site-level confidence-accuracy correlation
    table_site_probe.csv             site decodability by modality / ComBat / phenotypes
    table_leakage.md/.csv            AUC under honest vs deliberately leaky pipelines
    table_stage3.md/.csv             UAF vs TMC, MLP + temperature scaling, deep ensemble
    table_uaf_reliability_*.csv      fitted per-modality reliability (tau, r) per fold
    fig7_leakage                     inflation caused by each leak
    fig8_stage3                      selective prediction + calibration, stage 3 methods
    table_main_seeds.md/.csv         mean ± SD across seeds (when several seeds were run)
    table_sample_size.md/.csv        AUC and leakage inflation vs number of subjects
    fig9_sample_size                 AUC vs N for honest and leaky pipelines
    fig1_kfold_vs_loso.png/.pdf      the generalization gap
    fig2_site_probe.png/.pdf         site information in model features
    fig3_per_site_accuracy.png/.pdf  accuracy at each held-out site
    fig4_reliability.png/.pdf        calibration, 10-fold vs LOSO
    fig5_risk_coverage.png/.pdf      accuracy when the least-confident cases are referred
    fig6_site_confidence.png/.pdf    does confidence track accuracy across sites?
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METHODS = ["svm", "mlp", "ae_fcn", "gcn", "ev_gcn"]
UQ = ["tmc", "uaf", "mlp_ts", "ens"]
LABEL = {"svm": "SVM", "mlp": "MLP", "ae_fcn": "AE-FCN", "gcn": "GCN", "ev_gcn": "EV-GCN",
         "tmc": "TMC (uncalibrated)", "uaf": "UAF (ours)", "mlp_ts": "MLP + temp. scaling",
         "ens": "Deep ensemble"}
# stage-3 figure palette (validated order): SVM, MLP, MLP+TS, ensemble, UAF; TMC = dashed UAF hue
S3 = ["svm", "mlp", "mlp_ts", "ens", "tmc", "uaf"]
S3_STYLE = {"svm": ("#257de0", "-"), "mlp": ("#f47230", "-"), "mlp_ts": ("#6a4ce2", "-"),
            "ens": ("#008a17", "-"), "tmc": ("#ec4647", "--"), "uaf": ("#ec4647", "-")}
LEAK_ORDER = ["none", "sel", "fs", "combat", "tune", "all"]
LEAK_LABEL = {"none": "Honest", "sel": "Honest + feature selection", "fs": "Leak: selection on all labels",
              "combat": "Leak: ComBat with diagnosis", "tune": "Leak: tuning on test fold",
              "all": "All leaks"}
# validated categorical palette (fixed order; identity also carried by labels/legend)
COLOR = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
PROTO = {"kfold": ("10-fold CV", "#257de0"), "loso": ("Leave-one-site-out", "#f47230")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ metrics
def auc_fast(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(y, p, bins=10):
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
               for b in range(bins) if (idx == b).any())


def risk_coverage(y, p, conf=None):
    """Accuracy of the retained cases as the least-confident ones are referred.
    conf: the model's own confidence score (e.g. 1 - evidential uncertainty);
    defaults to distance of the probability from 0.5."""
    conf = np.abs(p - 0.5) if conf is None else conf
    order = np.argsort(-conf)
    correct = ((p >= 0.5).astype(int) == y)[order]
    n = np.arange(1, len(y) + 1)
    acc = np.cumsum(correct) / n
    return n / len(y), acc


def aurc(y, p, conf=None):
    cov, acc = risk_coverage(y, p, conf)
    return np.mean(1 - acc)  # area under risk-coverage curve, lower = better


def paired_auc_drop(a, b, B=2000, seed=0):
    """a, b: prediction frames for the same subjects (10-fold, LOSO).
    Returns AUC(a) - AUC(b) with a 95% paired-bootstrap CI and two-sided p."""
    m = a.merge(b, on="SUB_ID", suffixes=("_a", "_b"))
    y, pa, pb = m.y_a.values, m.prob_a.values, m.prob_b.values
    obs = auc_fast(y, pa) - auc_fast(y, pb)
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for i in range(B):
        s = rng.integers(0, len(y), len(y))
        diffs[i] = auc_fast(y[s], pa[s]) - auc_fast(y[s], pb[s])
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return obs, lo, hi, max(p, 1 / B)


def site_conf_acc(pred):
    """Across held-out sites: does mean confidence track accuracy?"""
    conf = pred["conf"] if "conf" in pred else np.maximum(pred.prob, 1 - pred.prob)
    g = pred.assign(conf=conf, correct=((pred.prob >= 0.5).astype(int) == pred.y))
    s = g.groupby("site").agg(conf=("conf", "mean"), acc=("correct", "mean"), n=("y", "size"))
    rho = spearmanr(s.conf, s.acc).statistic if len(s) > 3 else np.nan
    return s, rho


# ------------------------------------------------------------------ loading
def load(results):
    summ = pd.read_csv(results / "summary.csv")
    if "leak" not in summ:
        summ["leak"] = "none"
    summ["leak"] = summ["leak"].fillna("none")
    if "n_subjects" not in summ:
        summ["n_subjects"] = np.nan
    if "sites" not in summ:
        summ["sites"] = np.nan
    preds = {}
    for r in summ.run:
        f = results / r / "predictions.csv"
        if f.exists():
            preds[r] = pd.read_csv(f)
    return summ, preds


def key(row):
    return (row["atlas"], row["method"], row["modality"], row["combat"], row["phe"], row["seed"])


def build_table(summ, preds):
    rows = []
    groups = summ.groupby(["atlas", "method", "modality", "combat", "phe", "seed"])
    for k, g in groups:
        rec = dict(zip(["atlas", "method", "modality", "combat", "phe", "seed"], k))
        by = {r.protocol: r for r in g.itertuples()}
        for prot in ("kfold", "loso"):
            if prot in by and by[prot].run in preds:
                pr = preds[by[prot].run]
                y, p = pr.y.values, pr.prob.values
                rec[f"{prot}_auc"] = auc_fast(y, p)
                rec[f"{prot}_acc"] = ((p >= 0.5).astype(int) == y).mean()
                rec[f"{prot}_ece"] = ece(y, p)
                rec[f"{prot}_aurc"] = aurc(y, p, pr["conf"].values if "conf" in pr else None)
                rec[f"{prot}_site_probe"] = getattr(by[prot], "site_probe_bacc", np.nan)
                rec[f"{prot}_n"] = len(pr)
        if "loso" in by and by["loso"].run in preds:
            pr = preds[by["loso"].run]
            s, rho = site_conf_acc(pr)
            rec["loso_worst_site_acc"] = s.acc.min()
            rec["loso_site_acc_sd"] = s.acc.std()
            rec["loso_site_conf_acc_rho"] = rho
        if {"kfold", "loso"} <= by.keys() and by["kfold"].run in preds and by["loso"].run in preds:
            a, b = preds[by["kfold"].run], preds[by["loso"].run]
            if len(a) == len(b):
                d, lo, hi, p = paired_auc_drop(a, b)
                rec.update(auc_drop=d, auc_drop_lo=lo, auc_drop_hi=hi, auc_drop_p=p)
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["method"] = pd.Categorical(t.method, METHODS, ordered=True)
    return t.sort_values(["atlas", "modality", "combat", "phe", "method"]).reset_index(drop=True)


def to_markdown(t):
    cols = [("method", "Method"), ("modality", "Modality"), ("combat", "ComBat"), ("phe", "Phenotypes"),
            ("kfold_auc", "AUC 10-fold"), ("loso_auc", "AUC LOSO"), ("auc_drop", "Drop"),
            ("loso_acc", "Acc LOSO"), ("loso_worst_site_acc", "Worst site"),
            ("kfold_ece", "ECE 10-fold"), ("loso_ece", "ECE LOSO"), ("loso_site_probe", "Site probe")]
    cols = [(c, h) for c, h in cols if c in t]
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        cells = []
        for c, _ in cols:
            v = r[c]
            if c == "method":
                cells.append(LABEL.get(str(v), str(v)))
            elif c == "auc_drop" and pd.notna(v):
                star = "*" if r.get("auc_drop_p", 1) < 0.05 else ""
                cells.append(f"{v:+.3f} [{r.auc_drop_lo:+.3f}, {r.auc_drop_hi:+.3f}]{star}")
            elif isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nDrop = AUC(10-fold) - AUC(LOSO), paired bootstrap 95% CI over subjects; * p < 0.05.")
    return "\n".join(lines)


# ------------------------------------------------------------------ figures
def save(fig, out, name):
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def fig_gap(t, out, combat, phe):
    sub = t[(t.combat == combat) & (t.phe == phe)]
    # average over seeds so each method appears once per modality
    num = sub.select_dtypes("number").columns.drop("seed", errors="ignore")
    sub = (sub.assign(method=sub.method.astype(str))
           .groupby(["modality", "method"], as_index=False)[list(num)].mean())
    mods = [m for m in ["fmri", "smri", "fusion"] if m in set(sub.modality)]
    if not mods or "loso_auc" not in sub:
        return
    fig, axes = plt.subplots(1, len(mods), figsize=(2.6 * len(mods) + 0.6, 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, mod in zip(axes, mods):
        s = sub[sub.modality == mod].set_index("method")
        ys = np.arange(len(METHODS))[::-1]
        for yv, m in zip(ys, METHODS):
            if m not in s.index or pd.isna(s.loc[m].get("loso_auc")):
                continue
            k, l = s.loc[m].get("kfold_auc", np.nan), s.loc[m]["loso_auc"]
            if pd.notna(k):
                ax.plot([k, l], [yv, yv], color=GRID, lw=2, zorder=1)
                ax.scatter(k, yv, s=40, color=PROTO["kfold"][1], zorder=3,
                           edgecolor="white", linewidth=1.5)
            ax.scatter(l, yv, s=40, color=PROTO["loso"][1], zorder=3,
                       edgecolor="white", linewidth=1.5)
        ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
        ax.set_yticks(ys, [LABEL[m] for m in METHODS])
        ax.set_title({"fmri": "fMRI", "smri": "sMRI", "fusion": "fMRI + sMRI"}[mod])
        ax.set_xlabel("AUC")
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in PROTO.values()]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(f"Generalization gap (ComBat {combat}, phenotypes {phe}; mean over seeds; dashed = chance)",
                 y=1.15, fontsize=10)
    save(fig, out, "fig1_kfold_vs_loso")


def fig_probe(summ, out):
    s = summ[summ.protocol == "loso"].dropna(subset=["site_probe_bacc"])
    if s.empty:
        return
    s = s.assign(kind=np.where(s.method.isin(["gcn", "ev_gcn"]), "Graph models", "Non-graph models"))
    conds = [("off", "without"), ("off", "with"), ("on", "without"), ("on", "with")]
    cond_lbl = ["ComBat off", "ComBat off\n+ phenotypes", "ComBat on", "ComBat on\n+ phenotypes"]
    cond_col = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    mods = ["fmri", "smri", "fusion"]
    kinds = [k for k in ["Non-graph models", "Graph models"] if k in set(s.kind)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.4 * len(kinds), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, kd in zip(axes, kinds):
        sk = s[s.kind == kd]
        w = 0.19
        for ci, ((cb, ph), lbl, col) in enumerate(zip(conds, cond_lbl, cond_col)):
            vals = [sk[(sk.modality == m) & (sk.combat == cb) & (sk.phe == ph)].site_probe_bacc.mean()
                    for m in mods]
            x = np.arange(len(mods)) + (ci - 1.5) * (w + 0.01)
            ax.bar(x, vals, width=w, color=col, label=lbl.replace("\n", " "),
                   edgecolor="white", linewidth=1)
            rows += [dict(models=kd, modality=m, combat=cb, phe=ph, site_probe=v)
                     for m, v in zip(mods, vals)]
        chance = s.site_probe_chance.mean()
        ax.axhline(chance, color=INK, lw=0.8, ls="--", label="Chance")
        ax.set_xticks(np.arange(len(mods)), ["fMRI", "sMRI", "fMRI + sMRI"])
        ax.set_title(kd)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Site decodable from features\n(balanced accuracy)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), fontsize=8)
    save(fig, out, "fig2_site_probe")
    pd.DataFrame(rows).to_csv(out / "table_site_probe.csv", index=False)


def pick(summ, preds, protocol, method, modality, combat, phe):
    r = summ[(summ.protocol == protocol) & (summ.method == method) & (summ.modality == modality)
             & (summ.combat == combat) & (summ.phe == phe)]
    return preds.get(r.run.iloc[0]) if len(r) else None


def fig_sites(summ, preds, out, mod, cb, ph):
    data = [(m, pick(summ, preds, "loso", m, mod, cb, ph)) for m in METHODS]
    data = [(m, p) for m, p in data if p is not None]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    rng = np.random.default_rng(0)
    for i, (m, p) in enumerate(data):
        s, _ = site_conf_acc(p)
        x = i + rng.uniform(-0.18, 0.18, len(s))
        ax.scatter(x, s.acc, s=np.clip(s.n, 10, 170) * 0.6, color=COLOR[m], alpha=0.8,
                   edgecolor="white", linewidth=1)
        ax.plot([i - 0.28, i + 0.28], [s.acc.mean()] * 2, color=INK, lw=2)
        worst = s.acc.idxmin()
        ax.annotate(worst, (x[list(s.index).index(worst)], s.acc.min()), xytext=(4, -9),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_ylim(ax.get_ylim()[0] - 0.05, ax.get_ylim()[1])
    ax.set_xticks(range(len(data)), [LABEL[m] for m, _ in data])
    ax.set_ylabel("Accuracy at held-out site")
    ax.set_title(f"Per-site accuracy, LOSO ({mod}, ComBat {cb}, phenotypes {ph})\n"
                 "dot size = site sample size; bar = mean over sites", fontsize=9)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig3_per_site_accuracy")


def fig_reliability(summ, preds, out, mod, cb, ph, bins=10):
    ms = [m for m in METHODS if pick(summ, preds, "loso", m, mod, cb, ph) is not None]
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(2.2 * len(ms), 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    edges = np.linspace(0.5, 1, bins + 1)
    for ax, m in zip(axes, ms):
        ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.8, ls="--")
        for prot, (lbl, col) in PROTO.items():
            p = pick(summ, preds, prot, m, mod, cb, ph)
            if p is None:
                continue
            conf = np.maximum(p.prob, 1 - p.prob).values
            corr = ((p.prob >= 0.5).astype(int) == p.y).values
            idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
            xs, ys = [], []
            for b in range(bins):
                if (idx == b).sum() >= 5:
                    xs.append(conf[idx == b].mean())
                    ys.append(corr[idx == b].mean())
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=4, label=lbl)
            short = "10-fold" if prot == "kfold" else "LOSO"
            ax.text(0.98, 0.34 + 0.08 * (prot == "kfold"),
                    f"{short} ECE {ece(p.y.values, p.prob.values):.3f}",
                    color=INK, ha="right", fontsize=7)
        ax.set_title(LABEL[m])
        ax.set_xlabel("Confidence")
        ax.set_xlim(0.5, 1)
        ax.set_ylim(0.3, 1)
    axes[0].set_ylabel("Observed accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13), fontsize=8)
    fig.suptitle(f"Reliability diagrams ({mod}, ComBat {cb}, phenotypes {ph}); dashed = perfect calibration",
                 y=1.2, fontsize=10)
    save(fig, out, "fig4_reliability")


def fig_risk_cov(summ, preds, out, mod, cb, ph):
    ms = [m for m in METHODS if pick(summ, preds, "loso", m, mod, cb, ph) is not None]
    if not ms:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for ax, prot in zip(axes, ["kfold", "loso"]):
        for m in ms:
            p = pick(summ, preds, prot, m, mod, cb, ph)
            if p is None:
                continue
            cov, acc = risk_coverage(p.y.values, p.prob.values,
                                     p["conf"].values if "conf" in p else None)
            keep = cov >= 0.1
            ax.plot(cov[keep], acc[keep], color=COLOR[m], lw=2, label=LABEL[m])
        ax.set_title(PROTO[prot][0])
        ax.set_xlabel("Fraction of subjects kept\n(least confident referred)")
        ax.invert_xaxis()
    axes[0].set_ylabel("Accuracy on kept subjects")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.suptitle(f"Selective prediction ({mod}, ComBat {cb}, phenotypes {ph})", y=1.03, fontsize=10)
    save(fig, out, "fig5_risk_coverage")


def fig_site_conf(summ, preds, out, mod, cb, ph):
    ms = [m for m in METHODS if pick(summ, preds, "loso", m, mod, cb, ph) is not None]
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(2.2 * len(ms), 2.5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    stats = [site_conf_acc(pick(summ, preds, "loso", m, mod, cb, ph)) for m in ms]
    lo = min(min(s.conf.min(), s.acc.min()) for s, _ in stats) - 0.03
    hi = max(max(s.conf.max(), s.acc.max()) for s, _ in stats) + 0.03
    for ax, m, (s, rho) in zip(axes, ms, stats):
        ax.scatter(s.conf, s.acc, s=np.clip(s.n, 10, 170) * 0.5, color=COLOR[m],
                   edgecolor="white", linewidth=1)
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{LABEL[m]}\nSpearman ρ = {rho:.2f}", fontsize=9)
        ax.set_xlabel("Mean confidence at site")
    axes[0].set_ylabel("Accuracy at site")
    fig.suptitle("Does confidence track accuracy across unseen sites? "
                 "(each dot = one held-out site; dashed = ideal)", y=1.12, fontsize=10)
    save(fig, out, "fig6_site_confidence")



# ------------------------------------------------------------------ leakage analysis
def leak_table(summ, preds, out):
    L = summ[summ.method.isin(METHODS)]
    L = L[L.seed == L[L.leak != "none"].seed.min()] if (L.leak != "none").any() else L
    if L.leak.nunique() < 2:
        return None
    rows = []
    for (m, mod, prot, cb), g in L.groupby(["method", "modality", "protocol", "combat"]):
        rec = dict(method=m, modality=mod, protocol=prot, combat=cb)
        for r in g[g.phe == "without"].itertuples():
            if r.run in preds:
                pr = preds[r.run]
                rec["auc_" + r.leak] = auc_fast(pr.y.values, pr.prob.values)
        if len([k for k in LEAK_ORDER if "auc_" + k in rec]) >= 2:
            rows.append(rec)
    t = pd.DataFrame(rows)
    if t.empty:
        return None
    t.to_csv(out / "table_leakage.csv", index=False)
    cols = [c for c in LEAK_ORDER if "auc_" + c in t]
    lines = ["| Method | Modality | Protocol | ComBat | " + " | ".join(LEAK_LABEL[c] for c in cols) + " |",
             "|" + "---|" * (4 + len(cols))]
    for _, r in t.iterrows():
        cells = [LABEL[r.method], r.modality, r.protocol, r.combat]
        cells += ["" if pd.isna(r.get("auc_" + c)) else f"{r['auc_' + c]:.3f}" for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nAUC. Honest = all preprocessing fitted on training folds only.")
    (out / "table_leakage.md").write_text("\n".join(lines), encoding="utf-8")
    return t


def fig_leakage(t, out):
    if t is None:
        return
    cols = [c for c in LEAK_ORDER if "auc_" + c in t]
    sub = t[(t.combat == "on") & (t.modality == "fmri")]
    if sub.empty:
        sub = t[t.modality == t.modality.iloc[0]]
    prots = [p for p in ["kfold", "loso"] if p in set(sub.protocol)]
    fig, axes = plt.subplots(1, len(prots), figsize=(3.6 * len(prots), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, prot in zip(axes, prots):
        s = sub[sub.protocol == prot]
        ms = [m for m in METHODS if m in set(s.method)]
        for i, c in enumerate(cols):
            for _, r in s.iterrows():
                off = (ms.index(r.method) - (len(ms) - 1) / 2) * 0.15
                if pd.notna(r.get("auc_" + c)):
                    ax.scatter(r["auc_" + c], i + off, s=40, color=COLOR[r.method], edgecolor="white",
                               linewidth=1.5, zorder=3, label=LABEL[r.method] if i == 0 else None)
        ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
        ax.set_yticks(range(len(cols)), [LEAK_LABEL[c] for c in cols])
        ax.invert_yaxis()
        ax.set_xlabel("AUC")
        ax.set_title(PROTO[prot][0])
        ax.grid(axis="y", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.6, 1.1), fontsize=8)
    fig.suptitle("Where inflated accuracy comes from (fMRI, ComBat on; dashed = chance)",
                 y=1.17, fontsize=10)
    save(fig, out, "fig7_leakage")


# ------------------------------------------------------------------ stage 3 comparison
def s3_runs(summ, preds, protocol, combat, modality="fusion", seed=None):
    got = {}
    if seed is None:
        seed = summ.seed.min()
    for m in S3:
        r = summ[(summ.protocol == protocol) & (summ.method == m) & (summ.modality == modality)
                 & (summ.combat == combat) & (summ.phe == "without") & (summ.leak == "none")
                 & (summ.seed == seed)]
        if len(r) and r.run.iloc[0] in preds:
            got[m] = preds[r.run.iloc[0]]
    return got


def stage3_table(summ, preds, out):
    if not summ.method.isin(UQ).any():
        return None
    rows = []
    for prot, cb, sd in [(p_, c_, s_) for p_ in ["loso", "kfold"] for c_ in ["on", "off"]
                         for s_ in sorted(summ.seed.unique())]:
            runs = s3_runs(summ, preds, prot, cb, seed=sd)
            if not any(m in runs for m in UQ):
                continue
            for m, pr in runs.items():
                y, p = pr.y.values, pr.prob.values
                conf = pr["conf"].values if "conf" in pr else None
                s, rho = site_conf_acc(pr)
                rec = dict(protocol=prot, combat=cb, seed=sd, method=m, auc=auc_fast(y, p),
                           acc=((p >= 0.5).astype(int) == y).mean(), ece=ece(y, p),
                           brier=np.mean((p - y) ** 2), aurc=aurc(y, p, conf),
                           site_conf_acc_rho=rho, worst_site_acc=s.acc.min())
                cov, acc = risk_coverage(y, p, conf)
                for keep in (0.8, 0.5):
                    rec[f"acc_at_{int(keep*100)}pct"] = acc[np.searchsorted(cov, keep)]
                rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_stage3.csv", index=False)
    mcols = ["auc", "acc", "ece", "brier", "aurc", "acc_at_80pct", "acc_at_50pct",
             "site_conf_acc_rho", "worst_site_acc"]
    g = t.groupby(["protocol", "combat", "method"], sort=False)[mcols]
    mean, sd, n = g.mean(), g.std(), g.size()
    hdr = ["Protocol", "ComBat", "Method", "Seeds", "AUC", "Acc", "ECE", "Brier", "AURC",
           "Acc @80% kept", "Acc @50% kept", "Site ρ (conf vs acc)", "Worst site"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for key in mean.index:
        cells = [key[0], key[1], LABEL[key[2]], str(n[key])]
        for c in mcols:
            m_, s_ = mean.loc[key, c], sd.loc[key, c]
            cells.append(f"{m_:.3f}" + (f" ± {s_:.3f}" if n[key] > 1 else ""))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nFusion features, no phenotypes. Lower is better for ECE, Brier, AURC. "
                 "'Acc @k% kept' = accuracy after referring the least confident subjects.")
    (out / "table_stage3.md").write_text("\n".join(lines), encoding="utf-8")
    return t


def stage3_params(summ, results, out):
    rows = []
    for r in summ[(summ.method == "uaf") & (summ.leak == "none")].itertuples():
        f = results / r.run / "params.csv"
        if f.exists():
            prm = pd.read_csv(f)
            prm.insert(0, "protocol", r.protocol)
            prm.insert(1, "combat", r.combat)
            rows.append(prm)
    if not rows:
        return
    P = pd.concat(rows)
    P.to_csv(out / "table_uaf_reliability_per_fold.csv", index=False)
    P.groupby(["protocol", "combat"])[["tau_fmri", "tau_smri", "r_fmri", "r_smri"]] \
        .agg(["mean", "std"]).round(3).to_csv(out / "table_uaf_reliability_summary.csv")


def fig_stage3(summ, preds, out, combat):
    runs = s3_runs(summ, preds, "loso", combat)
    if not any(m in runs for m in UQ):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    ax = axes[0]
    for m in S3:
        if m not in runs:
            continue
        pr = runs[m]
        cov, acc = risk_coverage(pr.y.values, pr.prob.values,
                                 pr["conf"].values if "conf" in pr else None)
        keep = cov >= 0.2
        col, ls = S3_STYLE[m]
        ax.plot(cov[keep], acc[keep], color=col, ls=ls, lw=2, label=LABEL[m])
    ax.invert_xaxis()
    ax.set_xlabel("Fraction of subjects kept\n(least confident referred)")
    ax.set_ylabel("Accuracy on kept subjects")
    ax.set_title("Selective prediction, unseen sites")
    ax = axes[1]
    edges = np.linspace(0.5, 1, 11)
    ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.8, ls="--")
    for m in S3:
        if m not in runs:
            continue
        pr = runs[m]
        conf = np.maximum(pr.prob, 1 - pr.prob).values
        corr = ((pr.prob >= 0.5).astype(int) == pr.y).values
        idx = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
        xs = [conf[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ys = [corr[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        col, ls = S3_STYLE[m]
        ax.plot(xs, ys, color=col, ls=ls, lw=2, marker="o", ms=3)
    ax.set_xlim(0.5, 1)
    ax.set_ylim(0.3, 1)
    ax.set_xlabel("Predicted probability of the chosen class")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Calibration, unseen sites")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), fontsize=8)
    fig.suptitle(f"Uncertainty-aware fusion vs baselines (fusion, ComBat {combat}, LOSO)",
                 y=1.24, fontsize=10)
    save(fig, out, "fig8_stage3")


# ------------------------------------------------------------------ multiple seeds
SEED_COLS = ["kfold_auc", "loso_auc", "auc_drop", "kfold_ece", "loso_ece", "loso_aurc",
             "loso_worst_site_acc", "loso_site_conf_acc_rho", "loso_site_probe"]


def seeds_table(t, out):
    if t.seed.nunique() < 2:
        return
    cols = [c for c in SEED_COLS if c in t]
    g = t.groupby(["atlas", "method", "modality", "combat", "phe"], observed=True)[cols]
    agg = g.agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "table_main_seeds.csv", index=False)
    lines = ["| Method | Modality | ComBat | Phenotypes | Seeds | " +
             " | ".join(cols) + " |", "|" + "---|" * (5 + len(cols))]
    for key, r in agg.iterrows():
        cells = [LABEL.get(str(key[1]), str(key[1])), key[2], key[3], key[4],
                 str(int(r[f"{cols[0]}_count"]))]
        cells += ["" if pd.isna(r[f"{c}_mean"]) else
                  f"{r[f'{c}_mean']:.3f} ± {r[f'{c}_std']:.3f}" for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nMean ± SD across seeds (10-fold split and model initialization vary; "
                 "LOSO splits are fixed by site).")
    (out / "table_main_seeds.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ sample size
SS_LEAKS = ["none", "fs", "combat", "tune", "all"]
SS_COLOR = dict(zip(SS_LEAKS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))


def sample_size_table(summ_all, preds, out):
    S = summ_all.dropna(subset=["n_subjects"])
    if S.empty:
        return None
    rows = []
    for r in S.itertuples():
        if r.run in preds:
            pr = preds[r.run]
            rows.append(dict(method=r.method, modality=r.modality, combat=r.combat,
                             sites=r.sites, n=int(r.n_subjects), rep=int(r.rep), leak=r.leak,
                             auc=auc_fast(pr.y.values, pr.prob.values)))
    R = pd.DataFrame(rows)
    R.to_csv(out / "table_sample_size_runs.csv", index=False)
    honest = R[R.leak == "none"].set_index(["method", "modality", "combat", "sites", "n", "rep"]).auc
    R["inflation"] = R.apply(lambda x: x.auc - honest.get(
        (x.method, x.modality, x.combat, x.sites, x.n, x.rep), np.nan), axis=1)
    agg = (R.groupby(["sites", "method", "modality", "combat", "n", "leak"])
           .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                inflation_mean=("inflation", "mean"), inflation_sd=("inflation", "std"),
                reps=("auc", "size")).reset_index())
    agg.to_csv(out / "table_sample_size.csv", index=False)
    lines = ["| Sites | Method | N | Leak | AUC (mean ± SD) | Inflation vs honest | Subsets |",
             "|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        infl = "" if r.leak == "none" else f"{r.inflation_mean:+.3f} ± {r.inflation_sd:.3f}"
        lines.append(f"| {r.sites} | {LABEL.get(r.method, r.method)} | {r.n} | "
                     f"{LEAK_LABEL.get(r.leak, r.leak)} | {r.auc_mean:.3f} ± {r.auc_sd:.3f} | "
                     f"{infl} | {r.reps} |")
    (out / "table_sample_size.md").write_text("\n".join(lines), encoding="utf-8")
    return agg


def fig_sample_size(agg, out):
    if agg is None:
        return
    A = agg[agg.sites == "all"]
    if A.n.nunique() < 2:
        return
    ms = [m for m in METHODS if m in set(A.method)]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.3 * len(ms), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        for lk in SS_LEAKS:
            g = A[(A.method == m) & (A.leak == lk)].sort_values("n")
            if g.empty:
                continue
            ax.plot(g.n, g.auc_mean, color=SS_COLOR[lk], lw=2, marker="o", ms=4,
                    label=LEAK_LABEL[lk])
            ax.fill_between(g.n, g.auc_mean - g.auc_sd, g.auc_mean + g.auc_sd,
                            color=SS_COLOR[lk], alpha=0.12, lw=0)
        ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ns = sorted(A.n.unique())
        ax.set_xticks(ns, [str(v) for v in ns])
        ax.minorticks_off()
        ax.set_xlabel("Number of subjects")
        ax.set_title(LABEL[m])
    axes[0].set_ylabel("AUC (10-fold CV)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.suptitle("Leakage inflates small studies most (mean ± SD over random subsets)",
                 y=1.2, fontsize=10)
    save(fig, out, "fig9_sample_size")


# ------------------------------------------------------------------ atlas comparison
def atlas_compare(full, preds, out):
    if full.atlas.nunique() < 2:
        return
    rows = []
    for r in full[(full.leak == "none")].itertuples():
        if r.run in preds:
            pr = preds[r.run]
            rows.append(dict(atlas=r.atlas, method=r.method, modality=r.modality, combat=r.combat,
                             phe=r.phe, seed=r.seed, protocol=r.protocol,
                             auc=auc_fast(pr.y.values, pr.prob.values), ece=ece(pr.y.values, pr.prob.values)))
    R = pd.DataFrame(rows)
    R = R[R.seed == R.seed.min()]
    t = R.pivot_table(index=["method", "modality", "combat", "phe", "protocol"],
                      columns="atlas", values=["auc", "ece"]).dropna()
    if t.empty:
        return
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.reset_index()
    t.to_csv(out / "table_atlas_compare.csv", index=False)
    atl = sorted(R.atlas.unique())
    lines = ["| Method | Modality | ComBat | Protocol | " + " | ".join(f"AUC {x}" for x in atl) +
             " | " + " | ".join(f"ECE {x}" for x in atl) + " |", "|" + "---|" * (4 + 2 * len(atl))]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([LABEL.get(r.method, r.method), r.modality, r.combat, r.protocol]
                     + [f"{r[f'auc_{x}']:.3f}" for x in atl] + [f"{r[f'ece_{x}']:.3f}" for x in atl]) + " |")
    (out / "table_atlas_compare.md").write_text("\n".join(lines), encoding="utf-8")

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--modality", default="fusion")
    ap.add_argument("--combat", default="on")
    ap.add_argument("--phe", default="without")
    ap.add_argument("--atlas", default="CC200", help="atlas used for figures and stage tables")
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "analysis"
    out.mkdir(exist_ok=True)

    summ_all, preds = load(res)
    print(f"{len(summ_all)} runs in summary, {len(preds)} with predictions")
    full_all = summ_all[summ_all.n_subjects.isna()]
    atlas_compare(full_all, preds, out)
    summ_all = summ_all[summ_all.atlas == a.atlas]
    full = full_all[full_all.atlas == a.atlas]
    summ = full[(full.leak == "none") & full.method.isin(METHODS)]
    t = build_table(summ, preds)
    seeds_table(t, out)
    t.to_csv(out / "table_main.csv", index=False)
    (out / "table_main.md").write_text(to_markdown(t), encoding="utf-8")

    fig_gap(t, out, a.combat, a.phe)
    fig_probe(summ, out)
    cfg = (a.modality, a.combat, a.phe)
    fig_sites(summ, preds, out, *cfg)
    fig_reliability(summ, preds, out, *cfg)
    fig_risk_cov(summ, preds, out, *cfg)
    fig_site_conf(summ, preds, out, *cfg)

    lt = leak_table(full, preds, out)
    fig_leakage(lt, out)
    s3 = stage3_table(full, preds, out)
    stage3_params(full, res, out)
    fig_stage3(full, preds, out, a.combat)
    ss = sample_size_table(summ_all, preds, out)
    fig_sample_size(ss, out)
    if ss is not None:
        print("\nSample size (AUC, all sites):")
        print(ss[ss.sites == "all"].pivot_table(index=["method", "n"], columns="leak",
              values="auc_mean").round(3).to_string())
    if s3 is not None:
        print("\nStage 3 (LOSO, ComBat " + a.combat + "):")
        print(s3[(s3.protocol == "loso") & (s3.combat == a.combat) & (s3.seed == s3.seed.min())]
              [["method", "auc", "ece", "aurc", "acc_at_50pct", "site_conf_acc_rho"]]
              .round(3).to_string(index=False))
    if lt is not None:
        print("\nLeakage (AUC):")
        print(lt.round(3).to_string(index=False))

    # console digest
    if "auc_drop" in t:
        d = t.dropna(subset=["auc_drop"])
        if len(d):
            print(f"\nAUC drop 10-fold -> LOSO: mean {d.auc_drop.mean():+.3f}, "
                  f"significant in {(d.auc_drop_p < 0.05).sum()}/{len(d)} configurations")
    if "kfold_ece" in t and "loso_ece" in t:
        d = t.dropna(subset=["kfold_ece", "loso_ece"])
        if len(d):
            print(f"ECE: 10-fold {d.kfold_ece.mean():.3f} -> LOSO {d.loso_ece.mean():.3f}")
    if "loso_site_conf_acc_rho" in t:
        print(f"Site-level confidence-accuracy Spearman (LOSO), mean: "
              f"{t.loso_site_conf_acc_rho.mean():.2f}")
    print(f"\nTables and figures written to {out}")


if __name__ == "__main__":
    main()
