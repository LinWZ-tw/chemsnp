"""EXPLORATORY: how much of the pooled SNP embedding is genome-wide heterozygosity?

Check 1  share of embedding variance on PC1, and its R2 with heterozygosity (PRISM; GDSC new lines)
Check 2  cold-cell ridge, same folds, penalties and scores as the main analyses:
         tissue | tissue+het | tissue+snp | tissue+het+snp | tissue+mutations | tissue+het+mutations
         Does the embedding add anything to tissue plus this single number?
Refitted models that were in the main analysis must reproduce its saved scores.
Usage: python 10_heterozygosity.py prism | gdsc_new [embedding, default snp_lm_fixed]
"""
import os
import sys

WHICH, EMB = sys.argv[1], (sys.argv[2:] or ["snp_lm_fixed"])[0]
if WHICH == "gdsc_new":
    os.environ["V6_DATA"], os.environ["V6_OUT"] = "data/v6_gdsc", "results/v6_gdsc"

import importlib

import numpy as np
import pandas as pd

from common import (DATA, N_FOLDS, OUT, ROOT, _group_folds, control_columns, evaluate, genomic_features, load, make_split,
                    tissue_index)

ridge, corrected_t = importlib.import_module("03_baselines"), importlib.import_module("05_report").corrected_t
W = ridge.WEIGHTS
DIR = ROOT / "results/v6/heterozygosity"
TAG = WHICH if EMB == "snp_lm_fixed" else f"{WHICH}_{EMB}"


def composition(sub):
    X, h = np.load(DATA / f"cell_{EMB}.npy")[sub].astype(float), np.load(DATA / "cell_ploidy.npy")[sub, 2].astype(float)
    h = (h - h.mean()) / h.std()
    out = []
    for scaled in (True, False):
        Z = X - X.mean(0)
        if scaled:
            Z = Z / (Z.std(0) + 1e-8)
        U, s, _ = np.linalg.svd(Z, full_matrices=False)
        r2 = [np.corrcoef(U[:, j], h)[0, 1] ** 2 for j in range(3)]
        total = ((h @ Z / len(h)) ** 2).sum() / Z.var(0).sum()         # share of ALL embedding variance
        out.append(dict(data=WHICH, n=len(h), standardised=scaled, pc1_share=s[0] ** 2 / (s ** 2).sum(),
                        pc2_share=s[1] ** 2 / (s ** 2).sum(), r2_pc1_het=r2[0], r2_pc2_het=r2[1], r2_pc3_het=r2[2],
                        variance_explained_by_het=total))
    return pd.DataFrame(out)


def setup_prism():
    Y, cells, treat = load()
    ctl, tissue = control_columns(treat), cells.primary_tissue.values
    for f in range(N_FOLDS):
        m, c, d = make_split(cells, treat, f)
        tr, va, te = (np.where(c[p])[0] for p in ("train", "val", "test"))
        dt = np.where(d["train"])[0]
        obs = ~np.isnan(Y)
        T = np.where(m["train"] & obs, Y, np.nan).astype(np.float64)
        mu = (np.nansum(T, 0) + np.nanmean(T)) / ((~np.isnan(T)).sum(0) + 1)
        group = np.unique(treat.compound_group.values[dt], return_inverse=True)[1]
        yield dict(f=f, Y=Y, sub=np.arange(len(cells)), tissue=tissue, tr=tr, va=va, te=te, dt=dt, mu=mu, group=group, ctl=ctl,
                   R=np.nan_to_num(T[np.ix_(tr, dt)] - mu[dt]), Yv=Y[np.ix_(va, dt)],
                   Mv=(m["cold_cell", "val"] & obs)[np.ix_(va, dt)], mask=m["cold_cell", "test"], n_all=len(cells))


def setup_gdsc():
    g = importlib.import_module("07_gdsc")
    Y, cells, treat = np.load(DATA / "response.npz")["Y"], pd.read_csv(DATA / "cells.csv"), pd.read_csv(DATA / "treatments.csv")
    sub, n_all = np.where(cells.new)[0], len(cells)
    ok = (~np.isnan(Y[sub])).sum(0) >= g.MIN_LINES
    Y, c, treat = Y[sub][:, ok].astype(np.float64), cells.iloc[sub].reset_index(drop=True), treat[ok].reset_index(drop=True)
    tissue, obs = c.primary_tissue.values, ~np.isnan(Y)
    for f in range(g.REPEATS * N_FOLDS):
        r, k = divmod(f, N_FOLDS)
        cf = _group_folds(c.donor_group.values, g.SEED + r, tissue)
        test, val = cf == k, cf == (k + 1) % N_FOLDS
        tr, va, te = np.where(~(test | val))[0], np.where(val)[0], np.where(test)[0]
        mu = (np.nansum(Y[tr], 0) + np.nanmean(Y[tr])) / (obs[tr].sum(0) + 1)
        yield dict(f=f, Y=Y, sub=sub, tissue=tissue, tr=tr, va=va, te=te, dt=np.arange(Y.shape[1]), mu=mu,
                   group=np.unique(treat.name.values, return_inverse=True)[1], ctl=treat.control.values,
                   R=np.nan_to_num(Y[tr] - mu), Yv=Y[va], Mv=obs[va], mask=test[:, None] & obs, n_all=n_all)


def run_fold(s):
    train = np.zeros(len(s["sub"]), bool)
    train[s["tr"]] = True
    in_train = np.zeros(s["n_all"], bool)
    in_train[s["sub"][s["tr"]]] = True

    def kern(X):
        K = X @ X.T
        return K / np.mean(np.diag(K)[s["tr"]])

    ti, nt = tissue_index(s["tissue"], train)
    onehot = np.eye(nt)[ti]
    onehot[ti == 0] = 0
    h = np.load(DATA / "cell_ploidy.npy")[s["sub"], 2:].astype(np.float64)
    Kt, Kh = kern(onehot), kern((h - h[s["tr"]].mean()) / h[s["tr"]].std())
    K = {n: kern(genomic_features(n, in_train)[s["sub"]].astype(np.float64)) for n in (EMB, "mutations")}
    models = {"tissue": [Kt], "tissue+het": [Kt + b * Kh for b in W]}
    for n, Kg in K.items():
        models[f"tissue+{n}"] = [Kt + a * Kg for a in W]
        models[f"tissue+het+{n}"] = [Kt + b * Kh + a * Kg for b in W for a in W]
    rows = []
    for name, ks in models.items():
        P = np.array(np.broadcast_to(s["mu"], s["Y"].shape), np.float64)
        P[np.ix_(s["te"], s["dt"])] += ridge.fit_cell(ks, s["R"], s["Yv"], s["mu"][s["dt"]], s["Mv"], s["group"], s["tr"], s["va"], s["te"])
        e = evaluate(s["Y"], P, s["mask"], s["ctl"])
        rows.append(dict(model=name, fold=s["f"], r_within=e["r_within"], r_controls=e["r_controls"]))
    return rows


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    sub = np.where(pd.read_csv(DATA / "cells.csv").new)[0] if WHICH == "gdsc_new" else np.arange(len(pd.read_csv(DATA / "cells.csv")))
    C = composition(sub)
    C.to_csv(DIR / f"{TAG}_composition.csv", index=False)
    print(C.round(3).T.to_string(), flush=True)
    rows = []
    for s in (setup_gdsc if WHICH == "gdsc_new" else setup_prism)():
        rows += run_fold(s)
        print("fold", s["f"], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(DIR / f"{TAG}_per_fold.csv", index=False)
    old = pd.read_csv(OUT / ("new/per_fold.csv" if WHICH == "gdsc_new" else "baselines.csv"))
    old = old[old.regime == "cold_cell"].assign(model=old.model.str.replace("ridge_", ""))
    j = R.merge(old, on=["model", "fold"], suffixes=("", "_old"))
    print(f"check against the main analysis: {len(j)} scores, largest difference "
          f"{max((j[e] - j[e + '_old']).abs().max() for e in ('r_within', 'r_controls')):.1e}")
    print(R.groupby("model", sort=False)[["r_within", "r_controls"]].mean().round(4).to_string())
    out = []
    for a, b in (("tissue+het", "tissue"), (f"tissue+{EMB}", "tissue"), (f"tissue+{EMB}", "tissue+het"),
                 (f"tissue+het+{EMB}", "tissue+het"), ("tissue+mutations", "tissue"), ("tissue+het+mutations", "tissue+het")):
        for e in ("r_within", "r_controls"):
            d = R[R.model == a].set_index("fold")[e] - R[R.model == b].set_index("fold")[e]
            p, lo, hi = corrected_t(d.sort_index())
            out.append(dict(model=a, versus=b, endpoint=e, gain=d.mean(), lo=lo, hi=hi, p=p, folds_better=f"{(d > 0).sum()}/{len(d)}"))
    T = pd.DataFrame(out)
    T.to_csv(DIR / f"{TAG}_gains.csv", index=False)
    print(T.round(4).to_string(index=False))
