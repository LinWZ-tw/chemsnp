"""EXPLORATORY: does performance differ between clusters of cell lines (SNP embedding) or drugs (MolFormer)?

Clusters use the embeddings only, never the response. All scores are on held-out data:
  line score  correlation, over treatments, of predicted and observed deviation from the training mean
              of each treatment (cold_cell: the line is unseen)
  drug score  correlation across unseen lines for each treatment (cold_cell), averaged over folds and doses
  new-drug    skill on unseen compounds (cold_drug): 1 - SSE / SSE of the training global mean
Step 1 refits the ridge and reruns the saved seed-0 networks (cached); step 2 clusters and tests.
Run with the GPU environment (crunch): python 08_clusters.py
"""
import importlib
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import kruskal, rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import DATA, N_FOLDS, OUT, _col_r, load, make_split
from model import FusionModel

base, train = importlib.import_module("03_baselines"), importlib.import_module("04_train")
DIR = OUT / "clusters"
SETS, ARMS, N_PERM, KS = ["snp_lm_fixed", "mutations"], ["snp_lm_fixed", "snp_lm_fixed__shuf"], 5000, range(2, 9)


def ridge_predictions(Y, cells, treat):
    f = DIR / "pred_ridge.npz"
    if f.exists():
        return dict(np.load(f))
    out, calls, check, orig = {}, [], [], base.evaluate
    keep = {("cold_cell", m) for m in ("drug_dose_mean", "ridge_tissue", *(f"ridge_tissue+{s}" for s in SETS))}
    keep |= {("cold_drug", m) for m in ("global_mean", "ridge_chem_dose+cell")}

    def spy(Y_, P, mask, ctl=None):                     # run_fold returns scores only; keep the predictions too
        calls.append((P.astype(np.float32), mask))
        return orig(Y_, P, mask, ctl)

    base.evaluate = spy
    for fold in range(N_FOLDS):
        calls.clear()
        rows, _ = base.run_fold(fold, Y, cells, treat, SETS, 0)
        assert len(rows) == len(calls)
        for r, (P, mask) in zip(rows, calls):
            check.append({k: r[k] for k in ("model", "fold", "regime", "r_within")})
            if (r["regime"], r["model"]) in keep:
                out.setdefault(f"{r['regime']}|{r['model']}", np.full(Y.shape, np.nan, np.float32))[mask] = P[mask]
    base.evaluate = orig
    old = pd.read_csv(OUT / "baselines.csv")[["model", "fold", "regime", "r_within"]]
    j = pd.DataFrame(check).merge(old, on=["model", "fold", "regime"], suffixes=("", "_old"))
    print(f"ridge refit vs saved run: {len(j)} scores, largest difference {(j.r_within - j.r_within_old).abs().max():.1e}", flush=True)
    np.savez_compressed(f, **out)
    return out


def network_predictions(Y, cells, treat):
    f = DIR / "pred_nn.npz"
    if f.exists():
        return dict(np.load(f))
    assert train.DEV == "cuda", "run this step in the GPU environment"
    out = {}
    for arm in ARMS:
        O, diff = np.full(Y.shape, np.nan, np.float32), []
        for fold in range(N_FOLDS):
            m, c, d = make_split(cells, treat, fold)
            mask = m["cold_cell", "test"] & ~np.isnan(Y)
            ck = torch.load(OUT / f"runs/{arm}_f{fold}_s0.pt", map_location="cpu", weights_only=False)
            G, D, ti, _, Q = train.build_inputs(arm, 0, cells, treat, c, d)
            net = FusionModel(ck["p_gen"], ck["p_drug"], ck["n_tissue"], ck["p_dose"]).to(train.DEV)
            net.load_state_dict(ck["state"])
            X = [torch.as_tensor(x, device=train.DEV) for x in (G, D, ti, Q)]
            i, k = np.where(mask)
            rc = tuple(torch.as_tensor(x, device=train.DEV) for x in (i, k))
            P = np.full(Y.shape, np.nan, np.float32)
            P[i, k] = train.predict(net, X, rc, ck["scale"]).cpu().numpy()
            O[mask] = P[mask]
            saved = json.loads((OUT / f"runs/{arm}_f{fold}_s0.json").read_text())["regimes"]["cold_cell"]["r_within"]
            diff.append(abs(train.evaluate(Y, P, mask)["r_within"] - saved))
        print(f"{arm} vs saved run: largest difference {max(diff):.1e}", flush=True)
        out[f"cold_cell|nn_{arm}"] = O
    np.savez_compressed(f, **out)
    return out


def cluster(X, name):
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    p = PCA(50, random_state=0).fit(X)
    Z = p.transform(X)
    rng, rows, lab = np.random.default_rng(0), [], {}
    for k in KS:
        lab[k] = KMeans(k, n_init=20, random_state=0).fit_predict(Z)
        o = np.argsort(np.argsort(-np.bincount(lab[k])))            # cluster 0 is the largest
        lab[k] = o[lab[k]]
        st = []
        for _ in range(20):
            b = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
            st.append(adjusted_rand_score(lab[k][b], KMeans(k, n_init=5, random_state=0).fit_predict(Z[b])))
        rows.append(dict(space=name, k=k, silhouette=silhouette_score(Z, lab[k]), stability_ari=np.mean(st),
                         sizes=" ".join(map(str, np.bincount(lab[k])))))
    T = pd.DataFrame(rows)
    print(f"\n{name}: PC1-3 explain {p.explained_variance_ratio_[:3].round(2)}, 50 PCs {p.explained_variance_ratio_.sum():.2f}")
    print(T.round(3).to_string(index=False))
    return Z, lab, T


def perm_p(x, g, strata=None, n=N_PERM):
    """Kruskal-Wallis statistic against shuffled labels, optionally shuffled within strata."""
    ok = ~np.isnan(x)
    r, g = rankdata(x[ok]), g[ok]
    s = np.zeros(len(r), int) if strata is None else np.unique(strata[ok], return_inverse=True)[1]
    if len(np.unique(g)) < 2:
        return np.nan
    size, rng = np.maximum(np.bincount(g), 1), np.random.default_rng(1)

    def stat(r_):
        return (np.bincount(g, r_, len(size)) ** 2 / size).sum()

    obs, order, hit = stat(r), np.argsort(s, kind="stable"), 0
    for _ in range(n):
        q = np.empty(len(r), int)
        q[order] = np.lexsort((rng.random(len(r)), s))
        hit += stat(r[q]) >= obs - 1e-6
    return (hit + 1) / (n + 1)


def row_r(A, B):
    """Correlation along rows, ignoring missing pairs."""
    M = ~np.isnan(A) & ~np.isnan(B)
    return _col_r(np.where(M, A, 0).T.astype(float), np.where(M, B, 0).T.astype(float), M.T)[0]


def summarize(S, lab, strata, name):
    cols, tests = list(S.columns), []
    for k in KS:
        for c in cols:
            tests.append(dict(space=name, k=k, score=c, p=perm_p(S[c].values, lab[k]),
                              p_adj=np.nan if strata is None else perm_p(S[c].values, lab[k], strata)))
    return pd.DataFrame(tests)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    Y, cells, treat = load()
    P = {**network_predictions(Y, cells, treat), **ridge_predictions(Y, cells, treat)}
    mu = P["cold_cell|drug_dose_mean"]
    Yc = np.where(np.isnan(mu), np.nan, Y)
    models = {"tissue": "ridge_tissue", "snp": "ridge_tissue+snp_lm_fixed", "mut": "ridge_tissue+mutations",
              "nn_snp": "nn_snp_lm_fixed", "nn_shuf": "nn_snp_lm_fixed__shuf"}

    # ---- cell lines
    S = pd.DataFrame({f"r_{a}": row_r(Yc - mu, P["cold_cell|" + m] - mu) for a, m in models.items()})
    S["gain_snp"], S["gain_mut"], S["gain_nn"] = S.r_snp - S.r_tissue, S.r_mut - S.r_tissue, S.r_nn_snp - S.r_nn_shuf
    S["response_sd"] = np.nanstd(Yc - mu, axis=1)
    _, lab, T1 = cluster(np.load(DATA / "cell_snp_lm_fixed.npy").astype(float), "cell lines")
    tissue, pl = cells.primary_tissue.values, np.load(DATA / "cell_ploidy.npy")
    ti = np.unique(tissue, return_inverse=True)[1]
    print("ploidy columns", pl.shape, pl[:2])
    for k in KS:
        print(k, "ARI with tissue %.3f" % adjusted_rand_score(ti, lab[k]), "| Kruskal p of ploidy columns",
              [f"{kruskal(*(pl[lab[k] == g, j] for g in range(k))).pvalue:.1e}" for j in range(pl.shape[1])])
    S1 = S.copy()
    for j in range(pl.shape[1]):
        S1[f"ploidy{j}"] = pl[:, j]
    A = summarize(S, lab, tissue, "cell lines")
    by_tissue = perm_p(S.r_tissue.values, ti), perm_p(S.r_snp.values, ti)
    print("line score differs by tissue: p =", by_tissue)

    # ---- drugs
    from common import _group_folds
    cf = _group_folds(cells.donor_group.values, 2026, cells.primary_tissue.values)
    g = treat.compound_group.values
    D = {}
    for a, m in models.items():
        acc = []
        for f in range(N_FOLDS):
            y, p = Yc[cf == f], P["cold_cell|" + m][cf == f]
            M = ~np.isnan(y) & ~np.isnan(p)
            ok = M.sum(0) >= 10
            v = np.full(Y.shape[1], np.nan)
            v[ok] = _col_r(np.where(M, y, 0)[:, ok].astype(float), np.where(M, p, 0)[:, ok].astype(float), M[:, ok])[0]
            acc.append(v)
        D[f"r_{a}"] = np.nanmean(acc, 0)
    D["response_sd"] = np.nanstd(Y, axis=0)
    D = pd.DataFrame(D).groupby(g).mean()
    D["gain_snp"], D["gain_mut"], D["gain_nn"] = D.r_snp - D.r_tissue, D.r_mut - D.r_tissue, D.r_nn_snp - D.r_nn_shuf
    pn, gm = P["cold_drug|ridge_chem_dose+cell"], P["cold_drug|global_mean"]
    sse, ss0 = np.nansum((Y - pn) ** 2, 0), np.nansum((Y - gm) ** 2, 0)
    e = pd.DataFrame(dict(sse=sse, ss0=ss0)).groupby(g).sum()
    D["newdrug_rmse"] = np.sqrt(e.sse / pd.Series((~np.isnan(Y - pn)).sum(0)).groupby(g).sum())
    first = treat.groupby("compound_group").first()
    _, labd, T2 = cluster(np.load(DATA / "drug_molformer.npy")[first.smiles_idx.values].astype(float), "drugs")
    sdq = pd.qcut(D.response_sd, 10, labels=False).values             # compounds of similar response spread
    B = summarize(D, labd, sdq, "drugs")

    tests = pd.concat([A, B])
    tests.to_csv(DIR / "tests.csv", index=False)
    pd.concat([T1, T2]).to_csv(DIR / "cluster_quality.csv", index=False)
    out = cells[["depmap_id", "ccle_name", "primary_tissue"]].join(S1)
    dout = first[["name", "smiles"]].join(D).join(e)
    for k in KS:
        out[f"k{k}"], dout[f"k{k}"] = lab[k], labd[k]
    out.to_csv(DIR / "cell_lines.csv", index=False)
    dout.to_csv(DIR / "drugs.csv")
    pd.set_option("display.width", 250)
    for n, t in (("p", "unadjusted"), ("p_adj", "shuffled within tissue / within response-spread decile")):
        print("\n", t)
        print(tests.pivot_table(index=["space", "score"], columns="k", values=n).round(4).to_string())
    for nm, X, L, Tq in (("cell lines", S1, lab, T1), ("drugs", D.join(e), labd, T2)):
        for k in sorted({int(Tq.loc[Tq.silhouette.idxmax(), "k"]), 4, 6}):
            print(f"\n{nm}, k={k}: cluster means")
            t = X.groupby(L[k]).mean()
            t.insert(0, "n", np.bincount(L[k]))
            if "sse" in t:
                s = X.groupby(L[k])[["sse", "ss0"]].sum()
                t["newdrug_skill"] = 1 - s.sse / s.ss0
                t = t.drop(columns=["sse", "ss0"])
            print(t.round(3).to_string())
            if nm == "drugs":
                for q in range(k):
                    print(q, ", ".join(first.name[L[k] == q].sample(12, random_state=0)))
            else:
                print(pd.crosstab(L[k], tissue).to_string())


if __name__ == "__main__":
    main()
