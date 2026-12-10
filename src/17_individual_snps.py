"""Individual-SNP model (checklist C3): do SELECTED variants help where pooled SNP features did not?

Exploratory: the PRISM and GDSC results were known when this was designed. Same folds, ridge code, endpoints and
thresholds as the pooled sets; the shuffle test is run only if size and Holm criteria are met (it cannot change a
negative verdict).
Per fold, using TRAINING lines only:
  1. SNPs with call rate >= 95% and minor allele frequency >= 5%; missing genotypes set to the training mean.
  2. Responses (residuals from each treatment's training mean) and genotypes are adjusted for tissue.
  3. Each SNP is scored per compound as the mean squared correlation over the compound's columns (doses or screens),
     and the top 300 SNPs per compound are kept.
  4. Ridge per compound with the kernel  tissue + a * (top-k SNPs), k in KS, a in WEIGHTS; k, a and the penalty are
     chosen per compound on the validation lines, with "no cell effect" as an option, as in 03_baselines.fit_cell.
Compared with the tissue-only ridge of the same fold (recomputed and checked against the saved result).
Positive control: whether rs1800566 (NQO1) is selected for tanespimycin (17-AAG), and the gain on its columns.
Usage (crunch env, GPU):
  python 17_individual_snps.py prism|gdsc_new [--smoke] [--perm N]
  --smoke  scrambled responses (lines permuted) with a planted NQO1 effect on tanespimycin; two folds; no real result
"""
import argparse
import importlib
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=("prism", "gdsc_new"))
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--perm", type=int, default=0)
A = ap.parse_args()
sys.argv = sys.argv[:1]
if A.which != "prism":
    os.environ["V6_DATA"], os.environ["V6_OUT"] = "data/v6_gdsc", "results/v6_gdsc"

import numpy as np
import pandas as pd
import torch

from common import (DATA, N_FOLDS, OUT, _group_folds, atomic_write, control_columns, evaluate, load, make_split,
                    permute_within_tissue, tissue_index)

base, rep = importlib.import_module("03_baselines"), importlib.import_module("05_report")
KS, KMAX, CHUNK = (10, 30, 100, 300), 300, 20_000
NQO1_PROBE, DEV = "SNP_A-2252005", "cuda"
# OUT is already results/v6 or results/v6_gdsc, set from A.which above, so the screen needs no further level
DEST = OUT / "individual_snps" / ("smoke" if A.smoke else "")


# ---------------------------------------------------------------- data and folds
def setup():
    """Responses, metadata, genotype dosage (0/1/2, 3 = missing) and a fold function, for PRISM or GDSC new lines."""
    snp = pd.read_csv(DATA / "snps.csv.gz")
    G = np.load(DATA / "dosage.npy", mmap_mode="r")
    if A.which == "prism":
        Y, cells, treat = load()
        aag = (treat.name.str.lower() == "tanespimycin").values
        ctl = control_columns(treat)
        n_folds = N_FOLDS

        def fold(f, Y):
            m, c, d = make_split(cells, treat, f)
            obs = ~np.isnan(Y)
            tr, va, te = (np.where(c[p])[0] for p in ("train", "val", "test"))
            dt = np.where(d["train"])[0]
            T = np.where(m["train"] & obs, Y, np.nan).astype(np.float64)
            gm, nT, sT = np.nanmean(T), (~np.isnan(T)).sum(0), np.nansum(T, 0)
            col = (sT + gm) / (nT + 1)
            R = np.nan_to_num(T[np.ix_(tr, dt)] - col[dt])
            group = np.unique(treat.compound_group.values[dt], return_inverse=True)[1]
            Yv, Mv = Y[np.ix_(va, dt)], (m["cold_cell", "val"] & obs)[np.ix_(va, dt)]
            P0 = np.array(np.broadcast_to(col, Y.shape), np.float64)
            return dict(tr=tr, va=va, te=te, cols=dt, R=R, group=group, Yv=Yv, muv=col[dt], Mv=Mv, P0=P0,
                        mask=m["cold_cell", "test"], train=c["train"])
        Gsub = np.arange(len(cells))
    else:
        g = importlib.import_module("07_gdsc")
        Y = np.load(DATA / "response.npz")["Y"]
        cells, treat = pd.read_csv(DATA / "cells.csv"), pd.read_csv(DATA / "treatments.csv")
        Gsub = np.where(cells.new)[0]
        ok = (~np.isnan(Y[Gsub])).sum(0) >= g.MIN_LINES
        Y, treat = Y[Gsub][:, ok].astype(np.float64), treat[ok].reset_index(drop=True)
        cells = cells.iloc[Gsub].reset_index(drop=True)
        aag, ctl = (treat.name == "Tanespimycin").values, treat.control.values
        n_folds = g.REPEATS * N_FOLDS

        def fold(f, Y):
            r, k = divmod(f, N_FOLDS)
            cf = _group_folds(cells.donor_group.values, g.SEED + r, cells.primary_tissue.values)
            test, val = cf == k, cf == (k + 1) % N_FOLDS
            train = ~(test | val)
            tr, va, te = np.where(train)[0], np.where(val)[0], np.where(test)[0]
            obs = ~np.isnan(Y)
            n, gm = obs[tr].sum(0), np.nanmean(Y[tr])
            mu = (np.nansum(Y[tr], 0) + gm) / (n + 1)
            P0 = np.array(np.broadcast_to(mu, Y.shape), np.float64)
            return dict(tr=tr, va=va, te=te, cols=np.arange(Y.shape[1]), R=np.nan_to_num(Y[tr] - mu),
                        group=np.unique(treat.name.values, return_inverse=True)[1], Yv=Y[va], muv=mu, Mv=obs[va],
                        P0=P0, mask=test[:, None] & obs, train=train)
    j = int(np.where(snp["Probe.Set.ID"] == NQO1_PROBE)[0][0])
    return Y, cells, treat, G, Gsub, aag, ctl, n_folds, fold, j


# ---------------------------------------------------------------- selection (GPU)
def standardise(G, Gsub, tr):
    """QC and standardisation from training lines; returns lines x kept SNPs (float32) and the kept SNP indices."""
    keep, parts = [], []
    for s in range(0, G.shape[1], 100_000):
        g = np.asarray(G[Gsub, s:s + 100_000])
        ok = g != 3
        call = ok[tr].mean(0)
        x = np.where(ok, g, 0).astype(np.float32)
        p = x[tr].sum(0) / np.maximum(ok[tr].sum(0), 1) / 2
        maf = np.minimum(p, 1 - p)
        k = (call >= 0.95) & (maf >= 0.05)
        x = np.where(ok[:, k], x[:, k], 2 * p[k])                  # missing -> training mean
        sd = x[tr].std(0)
        k2 = sd > 1e-6
        parts.append(((x[:, k2] - x[tr][:, k2].mean(0)) / sd[k2]).astype(np.float32))
        keep.append(s + np.where(k)[0][k2])
    return np.concatenate(parts, 1), np.concatenate(keep)


def select(Z, tr, R, group, tissue_train):
    """Top KMAX SNPs per compound by mean squared tissue-adjusted correlation over its columns (training lines)."""
    D = torch.tensor(pd.get_dummies(tissue_train).to_numpy(float), device=DEV, dtype=torch.float64)
    Q = torch.linalg.qr(D)[0].float()
    Rt = torch.tensor(R, device=DEV, dtype=torch.float32)
    Rt = Rt - Q @ (Q.T @ Rt)
    Rt = Rt / Rt.norm(dim=0).clamp_min(1e-8)
    nG = group.max() + 1
    H = torch.zeros(len(group), nG, device=DEV)
    H[torch.arange(len(group)), torch.tensor(group, device=DEV)] = 1
    H = H / H.sum(0)
    best_v = torch.full((nG, KMAX), -1.0, device=DEV)
    best_i = torch.zeros((nG, KMAX), dtype=torch.long, device=DEV)
    for s in range(0, Z.shape[1], CHUNK):
        g = torch.tensor(Z[tr, s:s + CHUNK], device=DEV)
        g = g - Q @ (Q.T @ g)
        g = g / g.norm(dim=0).clamp_min(1e-8)
        score = ((g.T @ Rt) ** 2) @ H                              # SNPs x compounds: mean r^2
        v = torch.cat([best_v, score.T], 1)
        i = torch.cat([best_i, torch.arange(s, s + g.shape[1], device=DEV).expand(nG, -1)], 1)
        best_v, o = v.topk(KMAX, dim=1)
        best_i = i.gather(1, o)
    return best_i.cpu().numpy()


# ---------------------------------------------------------------- ridge with one kernel per compound (CPU)
def fit_isnp(Kt, Z, idx, F):
    tr, va, te, R, group = F["tr"], F["va"], F["te"], F["R"], F["group"]
    V0 = np.where(F["Mv"], F["Yv"] - F["muv"], 0)
    D = np.zeros((len(te), R.shape[1]))
    chosen = np.zeros(group.max() + 1, int)
    for gi in range(group.max() + 1):
        J = np.where(group == gi)[0]
        Rg, Vg, Mg = R[:, J], V0[:, J], F["Mv"][:, J]
        best = (Vg ** 2).sum()
        Xg = Z[:, idx[gi]].astype(np.float64)
        for k in KS:
            Kg = Xg[:, :k] @ Xg[:, :k].T
            Kg /= np.mean(np.diag(Kg)[tr])
            for a in base.WEIGHTS:
                K = Kt + a * Kg
                w, V = np.linalg.eigh(K[np.ix_(tr, tr)])
                w = np.maximum(w, 0)
                VR, Kv, Ke = V.T @ Rg, K[np.ix_(va, tr)] @ V, K[np.ix_(te, tr)] @ V
                for lam in base.LAM_C:
                    sse = (np.where(Mg, Vg - (Kv / (w + lam)) @ VR, 0) ** 2).sum()
                    if sse < best:
                        best, chosen[gi] = sse, k
                        D[:, J] = (Ke / (w + lam)) @ VR
    return D, chosen


def run_fold(f, Y, cells, G, Gsub, aag, ctl, fold, jn, q=None):
    t0 = time.time()
    F = fold(f, Y)
    tr, te, cols = F["tr"], F["te"], F["cols"]
    Z, kept = standardise(G, Gsub, tr)
    if q is not None:                                              # within-tissue shuffle of whole genotypes
        Z = Z[q]
    tissue = cells.primary_tissue.values
    ti, nt = tissue_index(tissue, F["train"])
    onehot = np.eye(nt)[ti]
    onehot[ti == 0] = 0
    Kt = onehot @ onehot.T
    Kt /= np.mean(np.diag(Kt)[tr])
    idx = select(Z, tr, F["R"], F["group"], tissue[tr])
    out = {}
    D0 = base.fit_cell([Kt], F["R"], F["Yv"], F["muv"], F["Mv"], F["group"], tr, F["va"], te)
    D1, chosen = fit_isnp(Kt, Z, idx, F)
    for name, Dm in (("ridge_tissue", D0), ("ridge_tissue+isnp", D1)):
        P = F["P0"].copy()
        P[np.ix_(te, cols)] += Dm
        e = evaluate(Y, P, F["mask"], ctl)
        e["r_17aag"] = evaluate(Y, P, F["mask"], aag)["r_controls"]
        out[name] = e
    ga = np.unique(F["group"][aag[cols]])                          # tanespimycin's compound group(s)
    pos = [np.where(kept[idx[g]] == jn)[0] for g in ga]
    info = dict(n_snps=int(len(kept)), k_chosen=pd.Series(chosen).value_counts().sort_index().to_dict(),
                nqo1_rank=[int(p[0]) + 1 if len(p) else None for p in pos],
                nqo1_k=[int(chosen[g]) for g in ga], seconds=round(time.time() - t0))
    return out, info


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    Y, cells, treat, G, Gsub, aag, ctl, n_folds, fold, jn = setup()
    tissue = cells.primary_tissue.values
    if A.smoke:                                                    # no line keeps its own responses
        Y = Y[np.random.default_rng(0).permutation(len(Y))]
        d = np.asarray(G[Gsub, jn]).astype(float)
        snp = pd.read_csv(DATA / "snps.csv.gz")
        if snp["Allele.B"][jn] not in "AT":
            d = 2 - d
        d[d > 2] = np.nan
        d = np.nan_to_num(d - np.nanmean(d))
        Y = Y.copy()
        Y[:, aag] += 0.5 * np.nanstd(Y[:, aag], 0) * d[:, None]
        n_folds = 2
    saved = None
    if A.which == "prism" and not A.smoke:
        saved = pd.read_csv(OUT / "baselines.csv").query("model == 'ridge_tissue' and regime == 'cold_cell'").set_index("fold")
    rows = []
    for f in range(n_folds):
        part = DEST / f"fold{f}.json"
        want = dict(ks=list(KS), kmax=KMAX)
        res = json.loads(part.read_text()) if part.exists() else {}
        if res.get("settings") != want:
            out, info = run_fold(f, Y, cells, G, Gsub, aag, ctl, fold, jn)
            res = dict(settings=want, out=out, info=info)
            atomic_write(part, lambda p: p.write_text(json.dumps(res, default=float)))
        out, info = res["out"], res["info"]
        if saved is not None:
            gap = abs(out["ridge_tissue"]["r_within"] - saved.r_within[f]) + abs(out["ridge_tissue"]["r_controls"] - saved.r_controls[f])
            assert gap < 1e-6, f"tissue-only model differs from the saved one in fold {f} ({gap})"
        for m, e in out.items():
            rows.append(dict(model=m, fold=f, **{k: e[k] for k in ("r_within", "r_controls", "r_17aag", "r_pooled", "rmse")}))
        d = {k: out["ridge_tissue+isnp"][k] - out["ridge_tissue"][k] for k in ("r_within", "r_controls", "r_17aag")}
        print(f"fold {f}: gain r_within {d['r_within']:+.4f}  r_controls {d['r_controls']:+.4f}  17-AAG {d['r_17aag']:+.4f}  "
              f"| NQO1 rank {info['nqo1_rank']} k {info['nqo1_k']} | {info['n_snps']} SNPs, k chosen {info['k_chosen']}, "
              f"{info['seconds']} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "per_fold.csv", index=False)
    w = df.pivot(index="fold", columns="model")
    tests = []
    for m in ("r_within", "r_controls", "r_17aag"):
        diff = (w[m]["ridge_tissue+isnp"] - w[m]["ridge_tissue"]).dropna()
        p, lo, hi = rep.corrected_t(diff)
        tests.append(dict(endpoint=m, folds=len(diff), delta=diff.mean(), lo=lo, hi=hi, p=p,
                          folds_better=f"{(diff > 0).sum()}/{len(diff)}"))
    T = pd.DataFrame(tests)
    main = T.endpoint.isin(rep.MIN_EFFECT)
    T.loc[main, "p_holm"] = rep.holm(T.p[main].values)
    T["meets_size_and_holm"] = main & (T.delta >= T.endpoint.map(rep.MIN_EFFECT)) & (T.p_holm < rep.ALPHA)
    T.to_csv(DEST / "tests.csv", index=False)
    print(w[["r_within", "r_controls", "r_17aag"]].mean().round(4).to_string())
    print(T.round(4).to_string(index=False))
    if T.meets_size_and_holm.any() and not A.smoke:
        print("size and Holm criteria met: run the shuffle test (--perm) before drawing a conclusion")
