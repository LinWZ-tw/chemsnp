"""Shared splits, features and metrics for the v6 re-analysis (see retrain_plan.md)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# 07_gdsc.py points these at its own folders, so the PRISM results are never overwritten
DATA, OUT = ROOT / os.environ.get("V6_DATA", "data/v6"), ROOT / os.environ.get("V6_OUT", "results/v6")
N_FOLDS = 5
WARM_FRAC = 0.05          # of cell x compound pairs in the training block, each for val and test
REGIMES = ("warm", "cold_cell", "cold_drug", "cold_cold")
# drugs with a textbook genetic determinant (BRAF, TP53, PIK3CA): a sensitivity check for every model
CONTROL_DRUGS = ("dabrafenib", "vemurafenib", "plx-4720", "az-628", "trametinib", "selumetinib", "cobimetinib",
                 "pd-0325901", "idasanutlin", "amg-232", "nutlin-3", "alpelisib", "taselisib", "gdc-0941")
GENOMIC = ("snp_lm_old", "snp_lm_fixed", "geno_pc", "mutations", "ploidy")


# ---------------------------------------------------------------- data
def load():
    """Y: cells x treatments (LFC, NaN missing); cells/treat: metadata tables in the same order."""
    Y = np.load(DATA / "response.npz")["Y"]
    return Y, pd.read_csv(DATA / "cells.csv"), pd.read_csv(DATA / "treatments.csv")


def atomic_write(path, write):
    """Write via a temporary file, so an interrupted run never leaves a damaged result."""
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    tmp.replace(path)


def available_genomic():
    return [g for g in GENOMIC if (DATA / f"cell_{g}.npy").exists()]


# ---------------------------------------------------------------- splits
def _group_folds(groups, seed, strata=None):
    """Assign whole groups to folds, balancing strata first and total size second."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": groups, "s": strata if strata is not None else 0})
    info = df.groupby("g").agg(n=("s", "size"), s=("s", "first")).sample(frac=1, random_state=seed)
    size, per_stratum, fold_of = np.zeros(N_FOLDS), {}, {}
    for g, r in info.sort_values("n", ascending=False, kind="stable").iterrows():
        c = per_stratum.setdefault(r.s, np.zeros(N_FOLDS))
        f = int(np.argmin(c * 1e3 + size + rng.random(N_FOLDS) * 1e-3))
        fold_of[g] = f
        c[f] += r.n
        size[f] += r.n
    return np.array([fold_of[g] for g in groups])


def make_split(cells, treat, fold, seed=2026):
    """Fold k = test, fold k+1 = validation, the remaining three = training, on both axes.

    Cells are grouped by donor (genotype-identical lines) and compounds by InChIKey skeleton,
    so related lines, stereoisomers, salts, doses and re-screens never straddle a boundary.
    Returns masks (cells x treatments) plus the per-axis membership vectors.
    """
    cf = _group_folds(cells.donor_group.values, seed, cells.primary_tissue.values)
    df = _group_folds(treat.compound_group.values, seed)
    c = {"test": cf == fold, "val": cf == (fold + 1) % N_FOLDS}
    d = {"test": df == fold, "val": df == (fold + 1) % N_FOLDS}
    c["train"], d["train"] = ~(c["test"] | c["val"]), ~(d["test"] | d["val"])
    # warm pairs are held out per cell x compound: every dose moves together
    rng = np.random.default_rng(seed + 100 + fold)
    _, gid = np.unique(treat.compound_group.values, return_inverse=True)
    u = rng.random((len(cells), gid.max() + 1))[:, gid]
    block = np.outer(c["train"], d["train"])
    m = {("warm", "test"): block & (u < WARM_FRAC),
         ("warm", "val"): block & (u >= WARM_FRAC) & (u < 2 * WARM_FRAC),
         "train": block & (u >= 2 * WARM_FRAC)}
    for p in ("val", "test"):
        m["cold_cell", p] = np.outer(c[p], d["train"])
        m["cold_drug", p] = np.outer(c["train"], d[p])
        m["cold_cold", p] = np.outer(c[p], d[p])
    return m, c, d


# ---------------------------------------------------------------- features
def genomic_features(name, train_cells):
    """Cells x p matrix, standardised with training-cell statistics only."""
    if name == "geno_pc":
        G = np.load(DATA / "cell_geno_pc.npy")          # linear kernel (GRM), all cells
        t = np.where(train_cells)[0]
        Ktt, Kat = G[np.ix_(t, t)], G[:, t]
        Kc = Kat - Kat.mean(1, keepdims=True) - Ktt.mean(0) + Ktt.mean()
        w, V = np.linalg.eigh(Kc[t])
        o = np.argsort(w)[::-1][:50]
        X = Kc @ V[:, o] / np.sqrt(np.maximum(w[o], 1e-9))
        X = X / X[t].std(0)[0]                          # common scale, so late PCs are not inflated
        return X.astype(np.float32)
    X = np.load(DATA / f"cell_{name}.npy").astype(np.float64)
    if name == "mutations":                             # NaN = line absent from DepMap omics
        X = X[:, np.nansum(X[train_cells], 0) >= 5]
    mu, sd = np.nanmean(X[train_cells], 0), np.nanstd(X[train_cells], 0)
    if name == "mutations":                             # one common scale: do not inflate rare mutations
        sd = np.full_like(sd, sd.max())
    X = (X - mu) / np.where(sd > 1e-8, sd, 1)
    return np.clip(np.nan_to_num(X), -8, 8).astype(np.float32)


def permute_within_tissue(tissue, rng, subset=None):
    """Index vector giving each line the genotype of another line of the same tissue."""
    idx = np.arange(len(tissue))
    pool = idx if subset is None else np.where(subset)[0]
    for t in np.unique(tissue[pool]):
        g = pool[tissue[pool] == t]
        if len(g) > 1:                                  # random cycle: no line keeps its own
            s = rng.permutation(g)
            idx[s] = np.roll(s, 1)
    return idx


def tissue_index(tissue, train_cells, min_n=5):
    """Integer tissue code; tissues with < min_n training lines share code 0 ('other')."""
    n = pd.Series(tissue[train_cells]).value_counts()
    keep = {t: i + 1 for i, t in enumerate(sorted(n.index[n >= min_n]))}
    return np.array([keep.get(t, 0) for t in tissue]), len(keep) + 1


def dose_features(dose):
    """log10 dose plus radial basis functions over the observed range (15 columns)."""
    x = np.log10(dose)
    c = np.linspace(-4, 1.2, 14)
    rbf = np.exp(-0.5 * ((x[:, None] - c) / (c[1] - c[0])) ** 2)
    return np.c_[(x + 1.5) / 1.5, rbf].astype(np.float32)


# ---------------------------------------------------------------- metrics
def _col_r(Y, P, M, min_cells=10):
    n = M.sum(0)
    ok = n >= min_cells
    Y, P, M, n = np.where(M, Y, 0)[:, ok], np.where(M, P, 0)[:, ok], M[:, ok], n[ok]
    y, p = np.where(M, Y - Y.sum(0) / n, 0), np.where(M, P - P.sum(0) / n, 0)
    sy, sp = np.sqrt((y ** 2).sum(0) / n), np.sqrt((p ** 2).sum(0) / n)
    # a constant prediction cannot rank cells: scored 0, not dropped
    r = np.where((sp > 1e-5) & (sy > 1e-8), (y * p).sum(0) / (n * np.maximum(sy * sp, 1e-12)), 0.0)
    return r, sy


def control_columns(treat):
    """Treatments of the control drugs at doses high enough (>= 0.5 uM) to show an effect."""
    return (treat.name.str.lower().isin(CONTROL_DRUGS) & (treat.dose >= 0.5)).values


def evaluate(Y, P, mask, controls=None):
    """Metrics on one regime. `r_within` (primary) is the mean over compound-dose columns of the
    Pearson correlation ACROSS cell lines, which drug potency and dose cannot inflate."""
    M = mask & ~np.isnan(Y) & ~np.isnan(P)
    y, p = Y[M].astype(float), P[M].astype(float)
    e = y - p
    ix = np.ix_(M.any(1), M.any(0))
    Ys, Ps, Ms = Y[ix].astype(float), P[ix].astype(float), M[ix]
    r, sy = _col_r(Ys, Ps, Ms)

    def rank(A):
        return np.nan_to_num(pd.DataFrame(np.where(Ms, A, np.nan)).rank().to_numpy())

    # float noise in a constant prediction must not become a ranking
    rho, _ = _col_r(rank(Ys), rank(np.round(Ps, 5)), Ms)
    hi = sy >= np.quantile(sy, 0.75) if len(sy) else np.zeros(0, bool)

    def avg(a):
        return float(a.mean()) if len(a) else np.nan

    extra = {}
    if controls is not None:                            # NaN when no control drug is in this block
        j = controls[ix[1].ravel()]
        rc = _col_r(Ys[:, j], Ps[:, j], Ms[:, j])[0] if j.any() else np.zeros(0)
        extra = dict(r_controls=avg(rc), n_controls=len(rc))
    return dict(**extra, n=int(M.sum()), n_cols=int(len(r)), r_within=avg(r), rho_within=avg(rho),
                r_within_variable=avg(r[hi]),
                r_pooled=float(np.corrcoef(y, p)[0, 1]) if p.std() > 1e-8 else 0.0,
                rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def fast_r_within(Y, P, mask):
    M = mask & ~np.isnan(Y)
    ix = np.ix_(M.any(1), M.any(0))
    return float(_col_r(Y[ix].astype(float), P[ix].astype(float), M[ix])[0].mean())
