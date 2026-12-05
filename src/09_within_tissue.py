"""EXPLORATORY: do SNP features predict response among lines of the SAME tissue?

One kernel ridge per tissue (at least 20 lines), trained and tested inside that tissue, so tissue cannot
contribute. "ALL" trains on every tissue with at least 10 lines after removing each tissue's mean.
Score: for each treatment, correlation across lines of held-out prediction and response (5 folds x 3
random partitions, donors kept together), averaged over treatments. Null: response rows shuffled among the
lines of a tissue, which keeps the correlation between drugs. gain = score - mean of the null (the null is
slightly negative because of fold means). The penalty is fixed in advance at 1 (kernels have mean diagonal 1);
0.1 and 10 are reported as a sensitivity check.
Usage (GPU env): python 09_within_tissue.py prism | gdsc_new [followup]
"followup" repeats ALL within DepMap primary disease instead of tissue, and adds the SNP embedding with
heterozygosity regressed out (snp_no_het).
"""
import os
import sys

WHICH = sys.argv[1]
if WHICH == "gdsc_new":
    os.environ["V6_DATA"], os.environ["V6_OUT"] = "data/v6_gdsc", "results/v6_gdsc"

import numpy as np
import pandas as pd
import torch

from common import DATA, N_FOLDS, ROOT, control_columns, load

FOLLOWUP = "followup" in sys.argv
LAMS, N_PERM, REPS, SETS = (0.1, 1.0, 10.0), 1000, 3, ("snp_lm_fixed", "geno_pc", "heterozygosity", "mutations")
if FOLLOWUP:
    SETS += ("snp_no_het",)
DEV = "cuda"


def kernel(name, idx, tissue):
    """Centred within tissue; no response is used."""
    def centre(X):
        for t in np.unique(tissue):
            X[tissue == t] -= X[tissue == t].mean(0)
        return X
    if name == "geno_pc":                                   # full genomic relationship matrix
        K = np.load(DATA / "cell_geno_pc.npy")[np.ix_(idx, idx)].astype(np.float64)
        K = centre(centre(K).T.copy())
    else:
        if name == "heterozygosity":
            X = np.load(DATA / "cell_ploidy.npy")[idx][:, 2:].astype(np.float64)
        else:
            X = np.load(DATA / f"cell_{name.replace('snp_no_het', 'snp_lm_fixed')}.npy")[idx].astype(np.float64)
        if name == "mutations":
            X = X[:, np.nansum(X, 0) >= 3]
            X = np.where(np.isnan(X), np.nanmean(X, 0), X)
        X = centre(X)
        if name == "snp_no_het":
            h = centre(np.load(DATA / "cell_ploidy.npy")[idx][:, 2:].astype(np.float64))
            X -= h @ (h.T @ X) / (h ** 2).sum()
        if name != "mutations":
            X /= X.std(0) + 1e-8
        K = X @ X.T
    return K / np.mean(np.diag(K))


def run(label, idx, Y, tissue, donor, ctl):
    ok = (~np.isnan(Y[idx])).sum(0) >= max(10, 0.5 * len(idx))
    y, t, c = torch.as_tensor(Y[idx][:, ok], device=DEV, dtype=torch.float32), tissue[idx], ctl[ok]
    n, (tid, g) = len(idx), (lambda u: (torch.as_tensor(u, device=DEV), u.max() + 1))(np.unique(t, return_inverse=True)[1])
    onehot = torch.eye(g, device=DEV)[tid]
    Ks = [kernel(s, idx, t) for s in SETS]
    folds = []
    for r in range(REPS):
        rng = np.random.default_rng(100 + r)
        u, inv = np.unique(donor[idx], return_inverse=True)
        key = pd.Series(t).groupby(inv).first().reindex(range(len(u))).values      # folds balanced by tissue
        o = np.lexsort((rng.random(len(u)), key))
        f = np.empty(len(u), int)
        f[o] = np.arange(len(u)) % N_FOLDS
        for k in range(N_FOLDS):
            te, tr = np.where(f[inv] == k)[0], np.where(f[inv] != k)[0]
            H = np.stack([K[np.ix_(te, tr)] @ np.linalg.inv(K[np.ix_(tr, tr)] + l * np.eye(len(tr))) for K in Ks for l in LAMS])
            folds.append((r, *(torch.as_tensor(x, device=DEV) for x in (te, tr)), torch.as_tensor(H, device=DEV, dtype=torch.float32)))

    def residual(v, rows):
        """Response minus the mean of the same tissue in `rows`; missing = 0."""
        m, o = ~torch.isnan(v), onehot[rows]
        mean = (o.T @ torch.nan_to_num(v[rows])) / (o.T @ m[rows].float()).clamp(min=1)
        return torch.where(m, v - mean[tid], 0.0)

    def score(v):
        m, full = (~torch.isnan(v)).float(), torch.arange(n, device=DEV)
        Z, out = residual(v, full), torch.zeros(len(SETS) * len(LAMS), v.shape[1], device=DEV)
        P = torch.zeros(REPS, len(out), n, v.shape[1], device=DEV)
        for r, te, tr, H in folds:
            P[r][:, te] = H @ residual(v, tr)[tr]
        cnt = (onehot.T @ m).clamp(min=1)
        for r in range(REPS):
            p = P[r] * m
            p = (p - ((onehot.T @ p) / cnt)[:, tid]) * m
            sp, sz = (p ** 2).sum(1), (Z ** 2).sum(0)
            out += torch.where((sp > 1e-9) & (sz > 1e-9), (p * Z).sum(1) / (sp * sz).clamp(min=1e-18).sqrt(), 0.0) / REPS
        return np.c_[out.mean(1).cpu().numpy(), out[:, torch.as_tensor(c, device=DEV)].mean(1).cpu().numpy()]

    obs, null, rng = score(y), [], np.random.default_rng(7)
    for _ in range(N_PERM):
        q = np.arange(n)
        for a in np.unique(t):
            w = np.where(t == a)[0]
            q[w] = rng.permutation(w)
        null.append(score(y[torch.as_tensor(q, device=DEV)]))
    null = np.array(null)                                       # perm x model x endpoint
    rows = []
    for e, ep in enumerate(("all drugs", "control drugs")):
        for i, (s, l) in enumerate((s, l) for s in SETS for l in LAMS):
            z = null[:, i, e]
            rows.append(dict(data=WHICH, tissue=label, n=n, endpoint=ep, n_cols=int(c.sum() if e else len(c)), set=s, lam=l,
                             score=obs[i, e], null_mean=z.mean(), gain=obs[i, e] - z.mean(), null_sd=z.std(),
                             p=(1 + (z >= obs[i, e]).sum()) / (N_PERM + 1)))
    return rows


def holm(p):
    o, q, m = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        m = max(m, (len(p) - i) * p[j])
        q[j] = min(1, m)
    return q


if __name__ == "__main__":
    Y, cells, treat = load()
    tissue, donor = cells.primary_tissue.values.astype(str), cells.donor_group.values
    ctl = treat.control.values.astype(bool) if "control" in treat else control_columns(treat)
    use = cells.new.values if WHICH == "gdsc_new" else np.ones(len(cells), bool)
    d = ROOT / "results/v6/within_tissue"
    d.mkdir(exist_ok=True)
    if FOLLOWUP:
        info = pd.read_csv(ROOT / "data/v6_gdsc/Model_24Q4.csv").set_index("ModelID").OncotreePrimaryDisease
        disease = cells.depmap_id.map(info).fillna("unknown").values.astype(str)
        blood = np.isin(tissue, ["Lymphoid", "Myeloid"])
        rows = []
        for lab, g, u in (("ALL by tissue", tissue, use), ("solid only, by tissue", tissue, use & ~blood),
                          ("ALL by disease", disease, use & (disease != "unknown")),
                          ("solid only, by disease", disease, use & ~blood & (disease != "unknown")),
                          ("Lymphoid by disease", disease, use & (tissue == "Lymphoid"))):
            c = pd.Series(g[u]).value_counts()
            i = np.where(u & np.isin(g, c.index[c >= 10]))[0]
            if len(i) < 20 or (WHICH == "prism" and "solid" in lab):
                continue
            rows += run(lab, i, Y, g, donor, ctl)
            print(lab, c[c >= 10].to_dict(), flush=True)
        R = pd.DataFrame(rows)
        R.to_csv(d / f"{WHICH}_followup.csv", index=False)
        pd.set_option("display.width", 250)
        print(R[R.lam == 1].pivot_table(index=["endpoint", "tissue", "n"], columns="set", values=["gain", "p"], sort=False).round(4).to_string())
        sys.exit()
    n = pd.Series(tissue[use]).value_counts()
    rows = run("ALL", np.where(use & np.isin(tissue, n.index[n >= 10]))[0], Y, tissue, donor, ctl)
    for a in n.index[n >= 20]:
        rows += run(a, np.where(use & (tissue == a))[0], Y, tissue, donor, ctl)
        print(a, flush=True)
    R = pd.DataFrame(rows)
    main = (R.lam == 1) & (R.tissue != "ALL")
    for _, j in R[main].groupby(["endpoint", "set"]).groups.items():
        R.loc[j, "p_holm_tissues"] = holm(R.loc[j, "p"].values)
    R.to_csv(d / f"{WHICH}.csv", index=False)
    pd.set_option("display.width", 250)
    for ep in ("all drugs", "control drugs"):
        X = R[(R.lam == 1) & (R.endpoint == ep)]
        print(f"\n{WHICH}, {ep}")
        for v in ("gain", "null_sd", "p", "p_holm_tissues"):
            print(v)
            print(X.pivot_table(index=["tissue", "n", "n_cols"], columns="set", values=v, sort=False).round(4).to_string())
    print("\nsensitivity to the penalty, ALL")
    print(R[R.tissue == "ALL"].pivot_table(index=["endpoint", "set"], columns="lam", values=["gain", "p"]).round(4).to_string())
