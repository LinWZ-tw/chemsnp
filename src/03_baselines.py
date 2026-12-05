"""Mean, tissue-only and kernel-ridge baselines on the same folds (CPU).

Ridge is fitted to the residual from each treatment's training mean, the part of the response
that cell identity must explain:
  cold_cell   mean(treatment) + cell-kernel ridge on residuals
  cold_drug   chemistry/dose ridge for the mean + residuals smoothed over similar treatments
  cold_cold   both
Hyper-parameters are chosen on validation blocks only (cell ridge: separately per compound). Genomic kernels are ADDED to the tissue
kernel, so each is compared with ridge_tissue. --n-perm refits after shuffling genotypes within
tissue, re-tuning hyper-parameters every time.
"""
import argparse
import time

import numpy as np
import pandas as pd

from common import (DATA, N_FOLDS, OUT, REGIMES, atomic_write, available_genomic, control_columns, evaluate, fast_r_within,
                    genomic_features, load, make_split, permute_within_tissue, tissue_index)

LAM_C, WEIGHTS, LAM_D = np.logspace(-1.5, 2, 8), (0.3, 1.0, 3.0), np.logspace(-2, 2, 7)


def fit_cell(kernels, R, Yv, muv, Mv, group, tr, va, te):
    """Residual prediction (test cells x training treatments) from cell ridge.

    The kernel weight and penalty are chosen per COMPOUND on the validation cells, with "no cell
    effect" as an option. One shared penalty hides strong drug-specific effects such as BRAF.
    """
    V0 = np.where(Mv, Yv - muv, 0)
    nG = group.max() + 1

    def per_group(e):
        return np.bincount(group, (e ** 2).sum(0), nG)

    best = per_group(V0)                                # SSE of predicting the treatment mean
    D = np.zeros((len(te), R.shape[1]))
    for K in kernels:
        w, V = np.linalg.eigh(K[np.ix_(tr, tr)])
        w = np.maximum(w, 0)
        VR, Kv, Kt = V.T @ R, K[np.ix_(va, tr)] @ V, K[np.ix_(te, tr)] @ V
        for lam in LAM_C:
            sse = per_group(np.where(Mv, V0 - (Kv / (w + lam)) @ VR, 0))
            win = sse < best
            best = np.where(win, sse, best)
            j = win[group]
            if j.any():
                D[:, j] = (Kt / (w + lam)) @ VR[:, j]
    return D


def run_fold(fold, Y, cells, treat, sets, n_perm):
    m, c, d = make_split(cells, treat, fold)
    obs = ~np.isnan(Y)
    tr, va, te = (np.where(c[p])[0] for p in ("train", "val", "test"))
    dt, dv, ds = (np.where(d[p])[0] for p in ("train", "val", "test"))
    T = np.where(m["train"] & obs, Y, np.nan).astype(np.float64)
    gm, nT, sT = np.nanmean(T), (~np.isnan(T)).sum(0), np.nansum(T, 0)
    col = (sT + gm) / (nT + 1)                          # one pseudo-count; equals gm for unseen treatments
    tissue, rows, null = cells.primary_tissue.values, [], []
    ctl = control_columns(treat)

    def full(v):
        return np.array(np.broadcast_to(v, Y.shape), np.float64)

    def score(model, P, regimes=REGIMES):
        for r in regimes:
            rows.append(dict(model=model, fold=fold, regime=r, **evaluate(Y, P, m[r, "test"], ctl)))

    def group_mean(key):
        g = pd.DataFrame({"k": key, "s": sT, "n": nT}).groupby("k")[["s", "n"]].sum()
        return pd.Series(key).map(g.s / g.n.replace(0, np.nan)).fillna(gm).values

    # ---- means
    score("global_mean", full(gm))
    score("dose_mean", full(group_mean(np.log10(treat.dose.values).round(1))))
    score("drug_mean", full(group_mean(treat.compound_group.values)), ("warm", "cold_cell"))
    score("drug_dose_mean", full(col), ("warm", "cold_cell"))
    Rm = T[np.ix_(tr, dt)] - col[dt]
    R = np.nan_to_num(Rm)                               # missing residual = treatment mean
    bias = np.zeros(len(Y))
    bias[tr] = R.sum(1) / ((~np.isnan(Rm)).sum(1) + 20)
    score("drug_dose_mean+cell_mean", full(col) + bias[:, None], ("warm",))

    # ---- chemistry + dose ridge for unseen compounds
    F = np.load(DATA / "drug_morgan.npy")[treat.smiles_idx].astype(np.float32)
    bits, ld = F.sum(1), np.log10(treat.dose.values)

    def kd(a, b):
        inter = F[a] @ F[b].T
        tanimoto = inter / (bits[a][:, None] + bits[b][None] - inter)
        return np.exp(-0.5 * ((ld[a][:, None] - ld[b][None]) / 0.6) ** 2) * (tanimoto + 0.3)

    w, V = np.linalg.eigh(kd(dt, dt).astype(np.float64))
    w = np.maximum(w, 0)
    Kv, Ks, b, RV = kd(dv, dt) @ V, kd(ds, dt) @ V, V.T @ (col[dt] - gm), R @ V
    Yv, Mv = Y[np.ix_(tr, dv)], (m["cold_drug", "val"] & obs)[np.ix_(tr, dv)]

    def mse(P):
        return ((Yv - P)[Mv] ** 2).mean()

    l1 = min(LAM_D, key=lambda l: mse(gm + (Kv / (w + l)) @ b))
    muv, mus = gm + (Kv / (w + l1)) @ b, gm + (Ks / (w + l1)) @ b
    l2 = min(LAM_D, key=lambda l: mse(muv + (RV / (w + l)) @ Kv.T))
    mu = col.copy()
    mu[dv], mu[ds] = muv, mus
    smooth = (V / (w + l2)) @ Ks.T                      # training-treatment residuals -> test treatments
    score("ridge_chem_dose", full(mu), ("cold_drug", "cold_cold"))
    P = full(mu)
    P[np.ix_(tr, ds)] += R @ smooth
    score("ridge_chem_dose+cell", P, ("cold_drug",))

    # ---- cell ridge for unseen lines
    ti, nt = tissue_index(tissue, c["train"])
    onehot = np.eye(nt)[ti]
    onehot[ti == 0] = 0
    Kt = onehot @ onehot.T
    Kt /= np.mean(np.diag(Kt)[tr])
    cgroup = np.unique(treat.compound_group.values[dt], return_inverse=True)[1]
    Yc, Mc = Y[np.ix_(va, dt)], (m["cold_cell", "val"] & obs)[np.ix_(va, dt)]

    def cell_ridge(kernels):
        D = fit_cell(kernels, R, Yc, col[dt], Mc, cgroup, tr, va, te)
        P = full(mu)
        P[np.ix_(te, dt)] += D
        P[np.ix_(te, ds)] += D @ smooth
        return P

    cold = ("cold_cell", "cold_cold")
    score("ridge_tissue", cell_ridge([Kt]), cold)
    for s in sets:
        t0 = time.time()
        X = genomic_features(s, c["train"]).astype(np.float64)
        Kg = X @ X.T
        Kg /= np.mean(np.diag(Kg)[tr])
        score(f"ridge_tissue+{s}", cell_ridge([Kt + a * Kg for a in WEIGHTS]), cold)
        for i in range(n_perm):                         # permutation i is the same shuffle in every fold
            q = permute_within_tissue(tissue, np.random.default_rng(10_000 + i))
            P = cell_ridge([Kt + a * Kg[np.ix_(q, q)] for a in WEIGHTS])
            null.append(dict(set=s, fold=fold, perm=i,
                             **{f"{r}|r_within": fast_r_within(Y, P, m[r, "test"]) for r in cold},
                             **{f"{r}|r_controls": fast_r_within(Y, P, m[r, "test"] & ctl) for r in cold}))
        print(f"fold {fold} {s}: {time.time() - t0:.0f} s", flush=True)
    return rows, null


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _smoke")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    Y, cells, treat = load()
    fb, fn = OUT / f"baselines{a.tag}.csv", OUT / f"ridge_null{a.tag}.csv"
    sets, rows, null = available_genomic(), [], []
    if fb.exists() and fn.exists() and fn.stat().st_size > 5:   # resume: keep folds finished with these settings
        B, N = pd.read_csv(fb), pd.read_csv(fn)
        for f in a.folds:
            n = N[N.fold == f].groupby("set").perm.nunique()
            if set(n.index) == set(sets) and (n == a.n_perm).all() and (B.fold == f).any():
                rows += B[B.fold == f].to_dict("records")
                null += N[N.fold == f].to_dict("records")
                print(f"fold {f}: already done", flush=True)
    done = {r["fold"] for r in rows}
    for f in a.folds:
        if f in done:
            continue
        r, n = run_fold(f, Y, cells, treat, sets, a.n_perm)
        rows += r
        null += n
        atomic_write(fb, lambda p: pd.DataFrame(rows).to_csv(p, index=False))
        atomic_write(fn, lambda p: pd.DataFrame(null).to_csv(p, index=False))
