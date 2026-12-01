"""
ABIDE I benchmark (871 subjects, 20 sites): stage 2 baselines, leakage analysis,
and stage 3 uncertainty-aware fusion (UAF), all on identical splits.

Stage 3 methods (need --modalities fusion):
    uaf     evidential fMRI/sMRI branches + Dempster-Shafer fusion + per-modality
            reliability (evidence temperature, discounting) fitted on inner
            leave-sites-out predictions of the training sites only
    tmc     same model without the reliability step (Han et al. 2021 style)
    mlp_ts  fusion MLP + temperature scaling fitted the same way
    ens     deep ensemble of 5 fusion MLPs

Leakage analysis (--leaks): sel (honest control), fs, combat, tune, all; see LEAKS.

Stage 2 (original description):
leave-one-site-out (LOSO) vs 10-fold benchmark on ABIDE I (871 subjects).

Shows how much accuracy the standard methods lose on sites they never saw, and
saves every subject's predicted probability so the calibration / uncertainty
analysis (stage 4) can reuse exactly the same runs.

Methods     svm, mlp (FCN), ae_fcn, gcn (population graph), ev_gcn (learned edges)
Modalities  fmri, smri, fusion (fMRI + sMRI concatenated)
Conditions  protocol: loso | kfold     combat: on | off     phe: with | without

Run from the repository root:
    python benchmark\\loso_benchmark.py --smoke          (2-minute test, do this first)
    python benchmark\\loso_benchmark.py                  (full grid, resumable)
    python benchmark\\loso_benchmark.py --methods svm gcn --modalities fusion --protocols loso

Results: benchmark\\results\\summary.csv  (one row per run)
         benchmark\\results\\<run>\\predictions.csv, per_site.csv, probe.csv

Leakage rules followed in every fold
  * imputation, scaling, feature selection, ComBat covariate effects: fitted on
    training subjects only
  * ComBat never sees diagnosis; site effects for a held-out site are estimated
    from that site's own images only (no labels), which is how ComBat would be
    used on a new hospital's data
  * graph methods are transductive (test nodes are in the graph without labels),
    as in Parisot et al. 2018 / EV-GCN
  * "phe = with" adds age, sex, FIQ to non-graph models and uses sex/age/site
    to build edges in graph models; site is never given to non-graph models
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results"


# =========================================================================
# Data
# =========================================================================
SMRI_KEEP = ("_Volume_mm3", "_ThickAvg", "_SurfArea", "_GrayVol")
SMRI_GLOBAL = ("CortexVol", "CorticalWhiteMatterVol", "SubCortGrayVol", "TotalGrayVol",
               "SupraTentorialVol", "ICV", "WhiteSurfArea", "MeanThickness")


def select_smri_columns(cols):
    """Anatomical measures only. Intensity stats (normMean/normStdDev/...) are
    scanner-dependent and act as a site label, so they are excluded."""
    keep = []
    for c in cols:
        if "_measure_" in c:
            if c.split("_measure_")[1] in SMRI_GLOBAL:
                keep.append(c)
        elif c.endswith(SMRI_KEEP):
            keep.append(c)
    return keep


def load_data(atlas="CC200"):
    ids = [int(x) for x in
           (ROOT / "phenotypic/phenotypic_image_quality/subject_IDs.txt").read_text().split()]
    lab = sio.loadmat(ROOT / "phenotypic/phenotypic_image_quality/ABIDE_label_871.mat")["label"]
    y = lab[0].astype(np.int64)  # row 0 = ASD -> 1, control -> 0

    ph = pd.read_csv(ROOT / "phenotypic/Phenotypic_V1_0b_preprocessed1.csv").set_index("SUB_ID")
    ph = ph.loc[ids]
    site = np.asarray(ph["SITE_ID"].astype(str).str.strip().tolist(), dtype=object)
    sex = (ph["SEX"].values == 1).astype(float)  # 1 = male
    age = ph["AGE_AT_SCAN"].astype(float).values
    fiq = ph["FIQ"].astype(float).replace(-9999, np.nan).values
    assert ((ph["DX_GROUP"].values == 1).astype(int) == y).all(), "label file and CSV disagree"

    # fMRI: upper triangle of the connectivity matrix, Fisher z
    mats = [sio.loadmat(ROOT / f"fMRI/data/{atlas}/original/{s}.mat")["connectivity"] for s in ids]
    iu = np.triu_indices(mats[0].shape[0], 1)
    Xf = np.arctanh(np.clip(np.stack([m[iu] for m in mats]), -0.999, 0.999)).astype(np.float32)

    sm = pd.read_csv(ROOT / "sMRI/data/sMRI_features.csv", index_col=0).loc[ids]
    cols = select_smri_columns(sm.columns)
    Xs = sm[cols].astype(float).values.astype(np.float32)

    return dict(ids=np.array(ids), y=y, site=site, sex=sex, age=age, fiq=fiq,
                fmri=Xf, smri=Xs, smri_cols=cols)


# =========================================================================
# ComBat (Johnson et al. 2007, parametric empirical Bayes)
# =========================================================================
def _eb_site(Z, n_iter=100, tol=1e-4):
    """Empirical-Bayes location/scale for one site. Z: standardized data (n x p)."""
    g_hat = Z.mean(0)
    d_hat = Z.var(0, ddof=1) if len(Z) > 1 else np.ones(Z.shape[1])
    d_hat = np.maximum(d_hat, 1e-6)
    g_bar, t2 = g_hat.mean(), g_hat.var(ddof=1)
    m, s2 = d_hat.mean(), d_hat.var(ddof=1)
    a = (2 * s2 + m ** 2) / max(s2, 1e-12)
    b = (m * s2 + m ** 3) / max(s2, 1e-12)
    n = len(Z)
    g_new, d_new = g_hat.copy(), d_hat.copy()
    for _ in range(n_iter):
        g_prev, d_prev = g_new, d_new
        g_new = (t2 * n * g_hat + d_prev * g_bar) / (t2 * n + d_prev)
        ss = ((Z - g_new) ** 2).sum(0)
        d_new = (b + 0.5 * ss) / (n / 2.0 + a - 1.0)
        if max(np.abs(g_new - g_prev).max() / (np.abs(g_prev).max() + 1e-12),
               np.abs(d_new - d_prev).max() / (np.abs(d_prev).max() + 1e-12)) < tol:
            break
    return g_new, np.maximum(d_new, 1e-6)


def combat(X, site, cov, train):
    """Harmonize X across sites.
    Covariate effects (age, sex) and the grand mean are fitted on training
    subjects only. Each site's offset/scale is estimated from that site's own
    data (no labels), so a held-out site is harmonized without leakage.
    Diagnosis is NOT used (protecting it would require test labels)."""
    X = X.astype(np.float64)
    tr_sites = np.unique(site[train])
    S = (site[train][:, None] == tr_sites[None, :]).astype(float)
    D = np.hstack([S, cov[train]])
    coef, *_ = np.linalg.lstsq(D, X[train], rcond=None)
    n_s = S.sum(0)
    alpha = (n_s / n_s.sum()) @ coef[:len(tr_sites)]
    beta = coef[len(tr_sites):]
    resid = X[train] - D @ coef
    var = np.maximum(resid.var(0), 1e-8)
    sd = np.sqrt(var)
    fixed = alpha + cov @ beta
    Z = (X - fixed) / sd
    out = np.empty_like(X)
    for s in np.unique(site):
        idx = site == s
        g, d = _eb_site(Z[idx])
        out[idx] = (Z[idx] - g) / np.sqrt(d) * sd + fixed[idx]
    return out.astype(np.float32)


# =========================================================================
# Per-fold preprocessing
# =========================================================================
def prep_modality(X, D, train, use_combat, combat_fit=None, combat_dx=False):
    """train: subjects used to fit imputation and scaling.
    combat_fit / combat_dx are only changed by the deliberate leakage conditions:
    fitting ComBat on all subjects with diagnosis as a protected covariate."""
    X = X.copy()
    med = np.nanmedian(X[train], axis=0)
    med = np.where(np.isnan(med), 0, med)
    r, c = np.where(np.isnan(X))
    X[r, c] = med[c]
    if use_combat:
        fit = train if combat_fit is None else combat_fit
        cov = np.column_stack([D["age"], D["sex"]] + ([D["y"]] if combat_dx else []))
        mu_c, sd_c = cov[fit].mean(0), cov[fit].std(0) + 1e-8
        X = combat(X, D["site"], (cov - mu_c) / sd_c, fit)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


def phenotype_block(D, train):
    """age, sex, FIQ standardized on training data (FIQ imputed with train median)."""
    fiq = D["fiq"].copy()
    fiq[np.isnan(fiq)] = np.nanmedian(fiq[train])
    P = np.column_stack([D["age"], D["sex"], fiq]).astype(np.float32)
    return (P - P[train].mean(0)) / (P[train].std(0) + 1e-6)


def select_top(X, y, train, k):
    if X.shape[1] <= k:
        return X
    F, _ = f_classif(X[train], y[train])
    F = np.nan_to_num(F)
    return X[:, np.argsort(-F)[:k]]


LEAKS = ("none", "sel", "fs", "combat", "tune", "all")
# none   honest pipeline
# sel    honest control: top-k fMRI feature selection fitted on training subjects
# fs     LEAK: top-k feature selection using the labels of ALL subjects (incl. test)
# combat LEAK: ComBat fitted on all subjects with diagnosis as protected covariate
# tune   LEAK: model selection / early stopping on the test fold
# all    fs + combat + tune, and imputation/scaling fitted on all subjects


def build_blocks(D, modality, train, use_combat, k_fmri=None, leak="none"):
    n = len(D["y"])
    everyone = np.arange(n)
    fit = everyone if leak == "all" else train
    combat_leak = leak in ("combat", "all")
    cfit = everyone if combat_leak else None
    sel_fit = everyone if leak in ("fs", "all") else train
    if leak in ("sel", "fs", "all") and not k_fmri:
        k_fmri = 2000
    out = {}
    if modality in ("fmri", "fusion"):
        Xf = prep_modality(D["fmri"], D, fit, use_combat or combat_leak, cfit, combat_leak)
        if k_fmri:
            Xf = select_top(Xf, D["y"], sel_fit, k_fmri)
        out["fmri"] = Xf
    if modality in ("smri", "fusion"):
        out["smri"] = prep_modality(D["smri"], D, fit, use_combat or combat_leak, cfit, combat_leak)
    return out


def build_features(D, modality, train, use_combat, k_fmri=None, leak="none"):
    return np.hstack(list(build_blocks(D, modality, train, use_combat, k_fmri, leak).values()))


# =========================================================================
# Models (all return test probabilities + an embedding for every subject)
# =========================================================================
def run_svm(X, y, train, test, cfg, seed):
    Cs = [1e-4, 1e-3, 1e-2, 1e-1, 1.0] if cfg.get("tune_on_test") else [cfg["svm_C"]]
    best, best_p = -1, None
    for C in Cs:
        base = LinearSVC(C=C, max_iter=5000, random_state=seed)
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(X[train], y[train])
        p = clf.predict_proba(X[test])[:, 1]
        score = roc_auc_score(y[test], p) if len(Cs) > 1 and len(np.unique(y[test])) > 1 else 0
        if score > best:
            best, best_p = score, p
    return best_p, X  # embedding = input features


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def _inner_split(train, y, seed, cfg=None, test=None):
    if cfg is not None and cfg.get("tune_on_test") and test is not None:
        return train, test  # LEAK condition: early stopping on the test fold
    tr, va = train_test_split(train, test_size=0.1, stratify=y[train], random_state=seed)
    return tr, va


def _fit_loop(model, loss_fn, eval_fn, epochs, lr, wd, patience, torch):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            score = eval_fn()
        if score > best + 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()


def run_mlp(X, y, train, test, cfg, seed, autoencoder=False):
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    dev = cfg["device"]
    tr, va = _inner_split(train, y, seed, cfg, test)
    Xt = torch.tensor(X, device=dev)
    yt = torch.tensor(y, device=dev)
    d = X.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            h1, h2 = (512, 128) if autoencoder else (256, 64)
            self.enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, h1), nn.ReLU(), nn.Dropout(0.5),
                                     nn.Linear(h1, h2), nn.ReLU())
            self.cls = nn.Sequential(nn.Dropout(0.5), nn.Linear(h2, 2))
            if autoencoder:
                self.dec = nn.Sequential(nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d))

        def forward(self, x):
            z = self.enc(x)
            return self.cls(z), z

    m = Net().to(dev)
    bs = cfg["batch"]
    tr_t = torch.tensor(tr, device=dev)

    def loss_fn():
        idx = tr_t[torch.randint(len(tr_t), (min(bs, len(tr_t)),), device=dev)]
        logit, z = m(Xt[idx])
        loss = F.cross_entropy(logit, yt[idx])
        if autoencoder:
            loss = loss + cfg["ae_lambda"] * F.mse_loss(m.dec(z), Xt[idx])
        return loss

    def eval_fn():
        p = F.softmax(m(Xt[va])[0], 1)[:, 1].cpu().numpy()
        return roc_auc_score(y[va], p) if len(np.unique(y[va])) > 1 else 0

    _fit_loop(m, loss_fn, eval_fn, cfg["steps"], 1e-3, 1e-4, cfg["patience"], torch)
    with torch.no_grad():
        logit, z = m(Xt)
        prob = F.softmax(logit, 1)[:, 1].cpu().numpy()
    return prob[test], z.cpu().numpy()


# ---------------------------- population graphs ----------------------------
def feature_similarity(X):
    Xc = X - X.mean(1, keepdims=True)
    Xc /= np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8
    dist = 1 - Xc @ Xc.T  # correlation distance
    sigma = dist[np.triu_indices(len(X), 1)].mean()
    return np.exp(-dist ** 2 / (2 * sigma ** 2))


def phenotype_score(D):
    """Parisot et al. 2018: count of matching phenotypes (sex, site, age within 2 y)."""
    sex, site, age = D["sex"], D["site"], D["age"]
    return ((sex[:, None] == sex[None, :]).astype(float)
            + (site[:, None] == site[None, :]).astype(float)
            + (np.abs(age[:, None] - age[None, :]) < 2).astype(float))


def knn_mask(S, k):
    S = S.copy()
    np.fill_diagonal(S, -np.inf)  # never pick yourself
    idx = np.argsort(-S, axis=1)[:, :k]
    M = np.zeros_like(S, dtype=bool)
    M[np.arange(len(S))[:, None], idx] = True
    return M | M.T


def build_graph(X, D, phe, k):
    """Edge weight = feature similarity (x phenotype agreement if phe), then each
    node keeps only its k strongest edges. Without this, the phenotype graph is
    almost fully connected (~85% of ABIDE is male, so nearly every pair shares sex)
    and a GCN over-smooths every subject to the same prediction."""
    S = feature_similarity(X)
    W = S * phenotype_score(D) if phe else S.copy()
    np.fill_diagonal(W, 0)
    W = W * knn_mask(W, k)
    return W.astype(np.float32)


def _norm_adj(W, torch):
    A = W + torch.eye(W.shape[0], device=W.device)
    dinv = A.sum(1).clamp(min=1e-8).pow(-0.5)
    return dinv[:, None] * A * dinv[None, :]


def run_gcn(X, y, train, test, cfg, seed, D, phe, learn_edges=False):
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    dev = cfg["device"]
    tr, va = _inner_split(train, y, seed, cfg, test)
    Xt = torch.tensor(X, device=dev)
    yt = torch.tensor(y, device=dev)
    W0 = build_graph(X, D, phe, cfg["knn"])

    if learn_edges:
        # EV-GCN style: candidate edges from the graph above, weights learned by a
        # pairwise association encoder (PAE) on phenotypes (phe=with) or features (phe=without)
        if phe:
            sites = np.unique(D["site"])
            E = np.column_stack([(D["site"][:, None] == sites[None, :]).astype(float),
                                 D["sex"], (D["age"] - D["age"].mean()) / D["age"].std()])
        else:
            E = X
        Et = torch.tensor(E.astype(np.float32), device=dev)
        cand = torch.tensor((W0 > 0).astype(np.float32), device=dev)
    else:
        A = _norm_adj(torch.tensor(W0, device=dev), torch)

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            h = cfg["gcn_hidden"]
            self.l1, self.l2, self.l3 = nn.Linear(X.shape[1], h), nn.Linear(h, h), nn.Linear(h, 2)
            if learn_edges:
                self.pae = nn.Sequential(nn.Linear(Et.shape[1], 128), nn.ReLU(),
                                         nn.Dropout(0.2), nn.Linear(128, 128))

        def adj(self):
            if not learn_edges:
                return A
            h = F.normalize(self.pae(Et), dim=1)
            Wl = cand * (1 + h @ h.T) / 2
            if self.training:
                Wl = Wl * (torch.rand_like(Wl) > cfg["edge_drop"]).float()
            return _norm_adj(Wl, torch)

        def forward(self):
            Ah = self.adj()
            h = F.dropout(Xt, cfg["gcn_drop"], self.training)
            h = F.relu(Ah @ self.l1(h))
            h = F.dropout(h, cfg["gcn_drop"], self.training)
            z = F.relu(Ah @ self.l2(h))
            return Ah @ self.l3(F.dropout(z, cfg["gcn_drop"], self.training)), z

    m = GCN().to(dev)
    tr_t, va_np = torch.tensor(tr, device=dev), va

    def loss_fn():
        return F.cross_entropy(m()[0][tr_t], yt[tr_t])

    def eval_fn():
        p = F.softmax(m()[0], 1)[:, 1].cpu().numpy()[va_np]
        return roc_auc_score(y[va_np], p) if len(np.unique(y[va_np])) > 1 else 0

    _fit_loop(m, loss_fn, eval_fn, cfg["gcn_epochs"], cfg["gcn_lr"], 5e-4, cfg["patience"], torch)
    with torch.no_grad():
        logit, z = m()
        prob = F.softmax(logit, 1)[:, 1].cpu().numpy()
    return prob[test], z.cpu().numpy()


# =========================================================================
# Stage 3: uncertainty-aware fusion (UAF) and uncertainty baselines
# =========================================================================
# Each modality (fMRI, sMRI) has its own evidential classifier (Sensoy et al. 2018)
# that outputs Dirichlet evidence: belief per class + an explicit uncertainty mass.
# The two opinions are combined with Dempster's rule (as in Trusted Multi-view
# Classification, Han et al. 2021), so a modality that is unsure contributes little.
#
# UAF adds site-held-out reliability calibration: inside the training sites only,
# an inner leave-sites-out loop produces predictions on sites each inner model
# never saw. On those, we fit per-modality
#   evidence temperature tau_m  (is this modality over/under-confident off-site?)
#   reliability r_m in [0, 1]   (Shafer discounting: how much to trust it at all)
# by minimizing the negative log-likelihood of the fused prediction. The test site
# is never used. tmc = same model without this step.
#
# Baselines: mlp_ts = fusion MLP + temperature scaling fitted on the same inner
# off-site predictions; ens = deep ensemble of 5 fusion MLPs.

UQ_METHODS = ("tmc", "uaf", "mlp_ts", "ens")
TAU_GRID = np.logspace(-1, 1, 13)   # 0.1 .. 10
R_GRID = np.linspace(0, 1, 11)


def opinion(e, tau=1.0, r=1.0):
    """Dirichlet evidence (n x 2) -> subjective-logic opinion (belief n x 2, uncertainty n)."""
    e = e / tau
    S = e.sum(1) + 2.0
    b = e / S[:, None]
    u = 2.0 / S
    return r * b, 1.0 - r * (1.0 - u)


def ds_combine(b1, u1, b2, u2):
    """Dempster's rule for two binary opinions (works for numpy and torch)."""
    C = b1[:, 0] * b2[:, 1] + b1[:, 1] * b2[:, 0]
    k = 1.0 / (1.0 - C)
    b = (b1 * b2 + b1 * u2[:, None] + b2 * u1[:, None]) * k[:, None]
    u = u1 * u2 * k
    return b, u


def opinion_to_prob(b, u):
    S = 2.0 / u
    alpha = b * S[:, None] + 1.0
    return alpha[:, 1] / S  # P(ASD)


def fuse_prob(ef, es, tf=1.0, ts=1.0, rf=1.0, rs=1.0):
    bf, uf = opinion(ef, tf, rf)
    bs, us = opinion(es, ts, rs)
    b, u = ds_combine(bf, uf, bs, us)
    return opinion_to_prob(b, u), u


def fit_reliability(ef, es, y):
    """Grid-search tau_f, tau_s, r_f, r_s minimizing NLL of the fused prediction."""
    best = (np.inf, None)
    rf = R_GRID[:, None, None]
    rs = R_GRID[None, :, None]
    for tf in TAU_GRID:
        ef_t = ef / tf
        Sf = ef_t.sum(1) + 2
        bf0, uf0 = ef_t / Sf[:, None], 2 / Sf
        for ts in TAU_GRID:
            es_t = es / ts
            Ss = es_t.sum(1) + 2
            bs0, us0 = es_t / Ss[:, None], 2 / Ss
            # broadcast over (r_f, r_s, subject)
            bf = rf[..., None] * bf0[None, None]          # (R,1,n,2)
            uf = 1 - rf * (1 - uf0[None, None])            # (R,1,n)
            bs = rs[..., None] * bs0[None, None]           # (1,R,n,2)
            us = 1 - rs * (1 - us0[None, None])            # (1,R,n)
            C = bf[..., 0] * bs[..., 1] + bf[..., 1] * bs[..., 0]
            k = 1 / (1 - C)
            b1 = (bf[..., 1] * bs[..., 1] + bf[..., 1] * us + bs[..., 1] * uf) * k
            u = uf * us * k
            S = 2 / u
            p = np.clip((b1 * S + 1) / S, 1e-6, 1 - 1e-6)
            nll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(-1)
            i, j = np.unravel_index(np.argmin(nll), nll.shape)
            if nll[i, j] < best[0]:
                best = (nll[i, j], dict(tau_fmri=tf, tau_smri=ts,
                                        r_fmri=R_GRID[i], r_smri=R_GRID[j]))
    return best[1]


def fit_temperature(logits, y):
    best_T, best = 1.0, np.inf
    for T in np.logspace(-1, 1.3, 40):
        z = logits / T
        z = z - z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        nll = -logp[np.arange(len(y)), y].mean()
        if nll < best:
            best_T, best = T, nll
    return best_T


def _edl_loss(alpha, y1h, lam, torch):
    S = alpha.sum(1, keepdim=True)
    A = (y1h * (torch.digamma(S) - torch.digamma(alpha))).sum(1)
    at = y1h + (1 - y1h) * alpha  # remove evidence for the true class before KL
    St = at.sum(1, keepdim=True)
    kl = (torch.lgamma(St).squeeze(1) - torch.lgamma(torch.tensor(2.0, device=alpha.device))
          - torch.lgamma(at).sum(1)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(St))).sum(1))
    return (A + lam * kl).mean()


def train_evidential(Xf, Xs, y, tr, va, cfg, seed):
    """Train the two-branch evidential model; return (evidence_fmri, evidence_smri, hidden)
    for every subject."""
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    dev = cfg["device"]
    Xft, Xst = torch.tensor(Xf, device=dev), torch.tensor(Xs, device=dev)
    y1h = F.one_hot(torch.tensor(y, device=dev), 2).float()

    class Ev(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Dropout(0.2), nn.Linear(Xf.shape[1], 256), nn.ReLU(),
                                   nn.Dropout(0.5), nn.Linear(256, 64), nn.ReLU())
            self.s = nn.Sequential(nn.Linear(Xs.shape[1], 64), nn.ReLU(), nn.Dropout(0.5),
                                   nn.Linear(64, 32), nn.ReLU())
            self.hf, self.hs = nn.Linear(64, 2), nn.Linear(32, 2)

        def forward(self, xf, xs):
            zf, zs = self.f(xf), self.s(xs)
            return F.softplus(self.hf(zf)), F.softplus(self.hs(zs)), torch.cat([zf, zs], 1)

    m = Ev().to(dev)
    tr_t = torch.tensor(tr, device=dev)
    bs = cfg["batch"]
    step = {"n": 0}

    def loss_fn():
        step["n"] += 1
        lam = min(1.0, step["n"] / cfg["edl_anneal"])
        idx = tr_t[torch.randint(len(tr_t), (min(bs, len(tr_t)),), device=dev)]
        ef, es, _ = m(Xft[idx], Xst[idx])
        bf, uf = opinion(ef)
        bsm, us = opinion(es)
        b, u = ds_combine(bf, uf, bsm, us)
        ea = b * (2.0 / u)[:, None]
        return (_edl_loss(ea + 1, y1h[idx], lam, torch) + _edl_loss(ef + 1, y1h[idx], lam, torch)
                + _edl_loss(es + 1, y1h[idx], lam, torch))

    def eval_fn():
        ef, es, _ = m(Xft[va], Xst[va])
        p, _ = fuse_prob(ef.cpu().numpy(), es.cpu().numpy())
        return roc_auc_score(y[va], p) if len(np.unique(y[va])) > 1 else 0

    _fit_loop(m, loss_fn, eval_fn, cfg["steps"], 1e-3, 1e-4, cfg["patience"], torch)
    with torch.no_grad():
        ef, es, z = m(Xft, Xst)
    return ef.cpu().numpy(), es.cpu().numpy(), z.cpu().numpy()


def mlp_logits(X, y, tr, va, cfg, seed):
    """Fusion MLP (same architecture as 'mlp'); returns logits and hidden for every subject."""
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    dev = cfg["device"]
    Xt, yt = torch.tensor(X, device=dev), torch.tensor(y, device=dev)
    m = nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.5),
                      nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 2)).to(dev)
    tr_t = torch.tensor(tr, device=dev)
    bs = cfg["batch"]

    def loss_fn():
        idx = tr_t[torch.randint(len(tr_t), (min(bs, len(tr_t)),), device=dev)]
        return F.cross_entropy(m(Xt[idx]), yt[idx])

    def eval_fn():
        p = F.softmax(m(Xt[va]), 1)[:, 1].cpu().numpy()
        return roc_auc_score(y[va], p) if len(np.unique(y[va])) > 1 else 0

    _fit_loop(m, loss_fn, eval_fn, cfg["steps"], 1e-3, 1e-4, cfg["patience"], torch)
    with torch.no_grad():
        logits = m(Xt)
        hidden = m[:6](Xt)
    return logits.cpu().numpy(), hidden.cpu().numpy()


def inner_site_splits(train, D, seed, n_splits=5):
    """Leave-sites-out splits inside the training set (test site never involved)."""
    from sklearn.model_selection import GroupKFold
    sites = D["site"][train]
    k = min(n_splits, len(np.unique(sites)))
    for itr, iva in GroupKFold(k).split(train, groups=sites):
        yield train[itr], train[iva]


def run_uq(blocks, y, train, test, cfg, seed, D, method):
    """Returns prob (test), conf (test), hidden (all subjects), params dict."""
    if set(blocks) != {"fmri", "smri"}:
        raise SystemExit(f"{method} needs --modalities fusion")
    Xf, Xs = blocks["fmri"], blocks["smri"]
    params = {}
    if method in ("tmc", "uaf"):
        if method == "uaf":
            off_f = np.zeros((len(y), 2), np.float32)
            off_s = np.zeros((len(y), 2), np.float32)
            for j, (itr, iva) in enumerate(inner_site_splits(train, D, seed)):
                tr_i, va_i = _inner_split(itr, y, seed + 17 * (j + 1))
                ef, es, _ = train_evidential(Xf, Xs, y, tr_i, va_i, cfg, seed + 17 * (j + 1))
                off_f[iva], off_s[iva] = ef[iva], es[iva]
            params = fit_reliability(off_f[train], off_s[train], y[train])
        tr, va = _inner_split(train, y, seed, cfg, test)
        ef, es, Z = train_evidential(Xf, Xs, y, tr, va, cfg, seed)
        p_args = (params["tau_fmri"], params["tau_smri"], params["r_fmri"], params["r_smri"]) \
            if params else ()
        p, u = fuse_prob(ef[test], es[test], *p_args)
        # per-modality uncertainty at test, for analysis
        _, uf = opinion(ef[test], *(p_args[0::2] if params else ()))
        _, us = opinion(es[test], *(p_args[1::2] if params else ()))
        return p, 1 - u, Z, params, dict(u_fmri=uf, u_smri=us)
    X = np.hstack([Xf, Xs])
    if method == "mlp_ts":
        off = np.zeros((len(y), 2), np.float32)
        for j, (itr, iva) in enumerate(inner_site_splits(train, D, seed)):
            tr_i, va_i = _inner_split(itr, y, seed + 17 * (j + 1))
            lg, _ = mlp_logits(X, y, tr_i, va_i, cfg, seed + 17 * (j + 1))
            off[iva] = lg[iva]
        T = fit_temperature(off[train], y[train])
        tr, va = _inner_split(train, y, seed, cfg, test)
        lg, Z = mlp_logits(X, y, tr, va, cfg, seed)
        z = lg[test] / T
        p = 1 / (1 + np.exp(-(z[:, 1] - z[:, 0])))
        return p, np.maximum(p, 1 - p), Z, dict(temperature=T), {}
    if method == "ens":
        ps, Zs = [], []
        for j in range(cfg["ens_size"]):
            tr, va = _inner_split(train, y, seed + 101 * j, cfg, test)
            lg, Z = mlp_logits(X, y, tr, va, cfg, seed + 101 * j)
            z = lg[test]
            ps.append(1 / (1 + np.exp(-(z[:, 1] - z[:, 0]))))
            Zs.append(Z)
        P = np.stack(ps)
        p = P.mean(0)
        return p, np.maximum(p, 1 - p), np.hstack(Zs), {}, dict(member_sd=P.std(0))
    raise ValueError(method)


# =========================================================================
# Metrics and site probe
# =========================================================================
def ece(y, p, bins=10):
    conf = np.where(p >= 0.5, p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi) if hi < 1 else (conf >= lo)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    out = dict(acc=(yhat == y).mean(), bacc=balanced_accuracy_score(y, yhat),
               sens=yhat[y == 1].mean(), spec=1 - yhat[y == 0].mean(),
               ece=ece(y, p), brier=np.mean((p - y) ** 2))
    out["auc"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    return out


def site_probe(Z, site, idx, seed):
    """How well can site be decoded from a model's embedding? (5-fold CV on training subjects)"""
    Zs = Z[idx]
    s = site[idx]
    keep = pd.Series(s).map(pd.Series(s).value_counts()) >= 5
    Zs, s = Zs[keep.values], s[keep.values]
    if len(np.unique(s)) < 2:
        return np.nan, np.nan
    n_comp = min(50, Zs.shape[1], len(Zs) - 1)
    if Zs.shape[1] > n_comp:
        Zs = PCA(n_comp, random_state=seed).fit_transform(Zs)
    Zs = (Zs - Zs.mean(0)) / (Zs.std(0) + 1e-6)
    lr = LogisticRegression(max_iter=2000)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    score = cross_val_score(lr, Zs, s, cv=cv, scoring="balanced_accuracy").mean()
    return score, 1.0 / len(np.unique(s))


# =========================================================================
# Experiment loop
# =========================================================================
def subset_data(D, idx):
    """Restrict every per-subject array in D to the given subject indices."""
    out = dict(D)
    for k, v in D.items():
        if isinstance(v, np.ndarray) and len(v) == len(D["y"]):
            out[k] = v[idx]
    return out


def sample_specs(D, sizes, reps, sites):
    """Yield (suffix, D_subset, rep) for the sample-size / single-site experiments."""
    base = D
    tag = ""
    if sites:
        keep = np.where(np.isin(D["site"], sites))[0]
        if len(keep) == 0:
            raise SystemExit(f"No subjects at sites {sites}")
        base = subset_data(D, keep)
        tag = "_sites-" + "+".join(sites)
    if not sizes:
        sizes = [len(base["y"])]
    n_all = len(base["y"])
    for N in sizes:
        for r in range(reps):
            if N >= n_all:
                idx = np.arange(n_all)
            else:
                idx, _ = train_test_split(np.arange(n_all), train_size=N, stratify=base["y"],
                                          random_state=1000 + r)
            yield f"{tag}_n{min(N, n_all)}_rep{r}", subset_data(base, np.sort(idx)), r


def folds_for(protocol, D, seed):
    n = len(D["y"])
    if protocol == "loso":
        for s in np.unique(D["site"]):
            test = np.where(D["site"] == s)[0]
            yield s, np.setdiff1d(np.arange(n), test), test
    else:
        skf = StratifiedKFold(10, shuffle=True, random_state=seed)
        for i, (tr, te) in enumerate(skf.split(np.zeros(n), D["y"])):
            yield f"fold{i}", tr, te


def run_one(D, method, modality, protocol, use_combat, phe, cfg, seed, max_folds=None,
            leak="none"):
    y = D["y"]
    preds, probes, params = [], [], []
    is_graph = method in ("gcn", "ev_gcn")
    cfg = dict(cfg, tune_on_test=leak in ("tune", "all"))
    for fi, (fold, train, test) in enumerate(folds_for(protocol, D, seed)):
        if max_folds and fi >= max_folds:
            break
        k = cfg["k_fmri_graph"] if is_graph else cfg["k_fmri"]
        fseed = seed * 1000 + fi
        extra = {}
        conf = None
        if method in UQ_METHODS:
            blocks = build_blocks(D, modality, train, use_combat, k_fmri=k, leak=leak)
            p, conf, Z, prm, extra = run_uq(blocks, y, train, test, cfg, fseed, D, method)
            if prm:
                params.append(dict(fold=fold, **prm))
            X = None
        else:
            X = build_features(D, modality, train, use_combat, k_fmri=k, leak=leak)
            if phe and not is_graph:
                X = np.hstack([X, phenotype_block(D, train)])
        if X is None:
            pass
        elif method == "svm":
            p, Z = run_svm(X, y, train, test, cfg, fseed)
        elif method == "mlp":
            p, Z = run_mlp(X, y, train, test, cfg, fseed)
        elif method == "ae_fcn":
            p, Z = run_mlp(X, y, train, test, cfg, fseed, autoencoder=True)
        elif method == "gcn":
            p, Z = run_gcn(X, y, train, test, cfg, fseed, D, phe)
        elif method == "ev_gcn":
            p, Z = run_gcn(X, y, train, test, cfg, fseed, D, phe, learn_edges=True)
        else:
            raise ValueError(method)
        if conf is None:
            conf = np.maximum(p, 1 - p)
        preds.append(pd.DataFrame(dict(SUB_ID=D["ids"][test], site=D["site"][test],
                                       fold=fold, y=y[test], prob=p, conf=conf, **extra)))
        if cfg["probe"] and fi < cfg["probe_folds"]:
            sc, ch = site_probe(Z, D["site"], train, fseed)
            probes.append(dict(fold=fold, site_probe_bacc=sc, chance=ch))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(probes), pd.DataFrame(params)


def summarize(pred, probe, protocol):
    row = metrics(pred.y.values, pred.prob.values)
    per_site = []
    for s, g in pred.groupby("site"):
        m = metrics(g.y.values, g.prob.values)
        m.update(site=s, n=len(g))
        per_site.append(m)
    per_site = pd.DataFrame(per_site)
    if protocol == "loso":
        row["site_acc_mean"] = per_site.acc.mean()
        row["site_acc_sd"] = per_site.acc.std()
        row["site_acc_min"] = per_site.acc.min()
    if len(probe):
        row["site_probe_bacc"] = probe.site_probe_bacc.mean()
        row["site_probe_chance"] = probe.chance.mean()
    return row, per_site


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["svm", "mlp", "ae_fcn", "gcn", "ev_gcn"])
    ap.add_argument("--modalities", nargs="+", default=["fmri", "smri", "fusion"])
    ap.add_argument("--protocols", nargs="+", default=["loso", "kfold"])
    ap.add_argument("--combat", nargs="+", default=["off", "on"])
    ap.add_argument("--phe", nargs="+", default=["without", "with"])
    ap.add_argument("--atlas", default="CC200", choices=["CC200", "AAL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--leaks", nargs="+", default=["none"], choices=LEAKS,
                    help="deliberately leaky pipelines for the leakage analysis")
    ap.add_argument("--subsample", nargs="+", type=int, default=None,
                    help="sample-size experiment: random stratified subsets of these sizes")
    ap.add_argument("--reps", type=int, default=5, help="subsets per size (sample-size experiment)")
    ap.add_argument("--sites", nargs="+", default=None,
                    help="restrict to these sites (e.g. NYU) for the single-site experiment")
    ap.add_argument("--smoke", action="store_true", help="2 folds, short training, separate folder")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
        if set(a.methods) - {"svm"}:
            raise SystemExit("PyTorch is needed for every method except svm.")

    cfg = dict(device=device, svm_C=0.01, k_fmri=None, k_fmri_graph=2000,
               steps=3000, batch=64, patience=300, ae_lambda=0.5,
               gcn_epochs=400, gcn_lr=0.01, gcn_hidden=64, gcn_drop=0.3,
               edge_drop=0.2, knn=10, probe=not a.no_probe, probe_folds=5,
               edl_anneal=1000, ens_size=5)
    out_root = OUT
    max_folds = None
    if a.smoke:
        cfg.update(steps=200, patience=50, gcn_epochs=60, probe_folds=1, edl_anneal=100, ens_size=2)
        out_root = OUT.parent / "results_smoke"
        max_folds = 2

    print(f"Loading data (atlas {a.atlas}) ...")
    D = load_data(a.atlas)
    print(f"  {len(D['y'])} subjects, {D['y'].sum()} ASD, {len(np.unique(D['site']))} sites, "
          f"fMRI {D['fmri'].shape[1]} features, sMRI {D['smri'].shape[1]} features, device {device}")

    out_root.mkdir(parents=True, exist_ok=True)
    summary_file = out_root / "summary.csv"
    rows = pd.read_csv(summary_file).to_dict("records") if summary_file.exists() else []
    done = {r["run"] for r in rows}

    if a.subsample or a.sites:
        specs = list(sample_specs(D, a.subsample, a.reps, a.sites))
        if "loso" in a.protocols:
            print("Note: sample-size / single-site runs use 10-fold CV only (LOSO skipped).")
        protocols = ["kfold"]
    else:
        specs = [("", D, None)]
        protocols = a.protocols
    grid = [(s, p, m, mod, c, ph, lk, sp) for s in a.seeds for sp in specs for lk in a.leaks
            for p in protocols for m in a.methods for mod in a.modalities for c in a.combat
            for ph in a.phe]
    print(f"{len(grid)} runs planned\n")
    for i, (seed, prot, meth, mod, cb, ph, lk, (suffix, Ds, rp)) in enumerate(grid, 1):
        run = f"{a.atlas}_{prot}_{meth}_{mod}_combat-{cb}_phe-{ph}_seed{seed}{suffix}"
        if lk != "none":
            run += f"_leak-{lk}"
        eff_seed = seed if rp is None else seed * 100 + rp
        if run in done and not a.overwrite:
            print(f"[{i}/{len(grid)}] skip (done) {run}")
            continue
        t0 = time.time()
        pred, probe, params = run_one(Ds, meth, mod, prot, cb == "on", ph == "with", cfg,
                                      eff_seed, max_folds, leak=lk)
        row, per_site = summarize(pred, probe, prot)
        row.update(run=run, atlas=a.atlas, protocol=prot, method=meth, modality=mod,
                   combat=cb, phe=ph, seed=seed, leak=lk, minutes=(time.time() - t0) / 60)
        if rp is not None:
            row.update(n_subjects=len(Ds["y"]), rep=rp,
                       sites="+".join(a.sites) if a.sites else "all")
        if len(params):
            for c in params.columns.drop("fold"):
                row[f"param_{c}"] = params[c].mean()
        d = out_root / run
        d.mkdir(exist_ok=True)
        pred.to_csv(d / "predictions.csv", index=False)
        per_site.to_csv(d / "per_site.csv", index=False)
        probe.to_csv(d / "probe.csv", index=False)
        if len(params):
            params.to_csv(d / "params.csv", index=False)
        (d / "config.json").write_text(json.dumps({k: str(v) for k, v in cfg.items()}, indent=1))
        rows = [r for r in rows if r["run"] != run] + [row]
        pd.DataFrame(rows).to_csv(summary_file, index=False)
        probe_txt = (f" site-probe {row['site_probe_bacc']:.2f} (chance {row['site_probe_chance']:.2f})"
                     if "site_probe_bacc" in row else "")
        print(f"[{i}/{len(grid)}] {run}: acc {row['acc']:.3f} auc {row['auc']:.3f} "
              f"ece {row['ece']:.3f}{probe_txt}  ({row['minutes']:.1f} min)", flush=True)
    print(f"\nSummary: {summary_file}")


if __name__ == "__main__":
    main()
