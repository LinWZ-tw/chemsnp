"""Does the SNP gain depend on a compound's chemistry? A direct interaction test, not model attribution.

EXPLORATORY, outside the decision rule, and designed after the main results were known. It answers a question the
reported analysis does not: the SNP embedding adds nothing ON AVERAGE (Table 3), but the average could hide a gain
confined to one chemical class. Two tests, both pre-specified here before any output was read:

  A  Functional-group screen. Per-compound gain of ridge(tissue + corrected SNP embedding) over ridge(tissue) on
     unseen cell lines, contrasted between compounds that match a SMARTS pattern and those that do not, for the 63
     groups in data/functional_groups.json. As in 06_attribution.py, significance needs BOTH a compound-label
     permutation within potency x size strata AND replication across the independently fitted folds; the larger
     p-value counts, with BH-FDR over the groups tested. A group needs >= 15 compounds on each side.
  B  NQO1 x quinone, the one case with a mechanism known in advance. NQO1 is the two-electron quinone reductase that
     bioactivates 17-AAG, and rs1800566 (NQO1*2) is loss of function, so the loss-of-function allele should give
     RESISTANCE (a positive LFC effect) to NQO1-bioactivated quinones AS A CLASS, not only to 17-AAG. Per treatment:
     LFC ~ allele count + tissue, as in 15_nqo1_prism.py; then the mean effect over quinone columns against
     non-quinone columns, with the same stratified permutation. Reported with and without the two ansamycins
     (tanespimycin, alvespimycin), because 17-AAG is the compound the hypothesis came from and the class claim must
     not rest on it.

This script does NOT attribute predictions to functional groups. 06_attribution.py does that and is gated on a neural
arm passing 05_report.py, which did not happen; attention weights and gradients of a model with no detectable signal
rank noise. A contrast of held-out gains needs no such gate, because a null result is interpretable and a positive one
is a hypothesis for a new fold set, not an explanation of a fitted model.

Writes results/v6/fg_interaction/: fg_gain.csv, nqo1_quinone.csv, per_compound.csv, fold*.json (cached gains).
Usage: python 18_fg_interaction.py [--shuffle] [--n-perm 5000] [--smoke]
  --shuffle   negative control: genotypes permuted within tissue before the gain is computed; nothing should pass.
"""
import argparse
import importlib
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import stats

from common import (DATA, N_FOLDS, OUT, ROOT, atomic_write, genomic_features, load, make_split,
                    permute_within_tissue, tissue_index)

RDLogger.DisableLog("rdApp.*")
base, rep = importlib.import_module("03_baselines"), importlib.import_module("05_report")
nqo1 = importlib.import_module("15_nqo1_prism")
SNP, WEIGHTS, MIN_SIDE = "snp_native", base.WEIGHTS, 15
# named in advance: the 1,4-quinone core, substituted or fused, which is the NQO1 substrate motif
QUINONE = "[OX1]=[#6]1[#6]~[#6][#6](=[OX1])[#6]~[#6]1"
ANSAMYCIN = ("tanespimycin", "alvespimycin")            # 17-AAG and 17-DMAG: where the hypothesis came from
# quinones whose accepted primary target is topoisomerase II, not NQO1 bioactivation: the class is not homogeneous
ANTHRACYCLINE = ("daunorubicin", "doxorubicin", "epirubicin", "idarubicin", "nemorubicin", "valrubicin",
                 "mitoxantrone", "pixantrone", "amrubicin", "aclarubicin")
DEST = OUT / "fg_interaction"


def column_r(Y, P, mask, min_cells=10):
    """Correlation across cell lines for every treatment column; NaN where fewer than min_cells are scored.

    Same rule as common._col_r, which drops the columns instead of keeping their position.
    """
    M = mask & ~np.isnan(Y) & ~np.isnan(P)
    n, r = M.sum(0), np.full(Y.shape[1], np.nan)
    ok = n >= min_cells
    if ok.any():
        Yo, Po, Mo, no = np.where(M, Y, 0)[:, ok], np.where(M, P, 0)[:, ok], M[:, ok], n[ok]
        y, p = np.where(Mo, Yo - Yo.sum(0) / no, 0), np.where(Mo, Po - Po.sum(0) / no, 0)
        sy, sp = np.sqrt((y ** 2).sum(0) / no), np.sqrt((p ** 2).sum(0) / no)
        # a constant prediction cannot rank cells: scored 0, not dropped
        r[ok] = np.where((sp > 1e-5) & (sy > 1e-8), (y * p).sum(0) / (no * np.maximum(sy * sp, 1e-12)), 0.0)
    return r


def fold_gain(fold, Y, cells, treat, shuffle):
    """Per-column gain of tissue + SNP over tissue alone, on this fold's unseen lines (cold_cell).

    The cold_cell block is test cells x TRAINING compounds, where the reference prediction is the treatment mean,
    so the chemistry ridge of 03_baselines.py (which serves unseen compounds only) is not needed here.
    """
    m, c, d = make_split(cells, treat, fold)
    obs = ~np.isnan(Y)
    tr, va, te = (np.where(c[p])[0] for p in ("train", "val", "test"))
    dt = np.where(d["train"])[0]
    T = np.where(m["train"] & obs, Y, np.nan).astype(np.float64)
    gm, nT, sT = np.nanmean(T), (~np.isnan(T)).sum(0), np.nansum(T, 0)
    col = (sT + gm) / (nT + 1)                          # treatment mean, one pseudo-count, as in 03_baselines.py
    R = np.nan_to_num(T[np.ix_(tr, dt)] - col[dt])
    ti, nt = tissue_index(cells.primary_tissue.values, c["train"])
    onehot = np.eye(nt)[ti]
    onehot[ti == 0] = 0                                 # 'other' lines share no tissue
    Kt = onehot @ onehot.T
    Kt /= np.mean(np.diag(Kt)[tr])
    X = genomic_features(SNP, c["train"]).astype(np.float64)
    if shuffle is not None:
        X = X[shuffle]
    Kg = X @ X.T
    Kg /= np.mean(np.diag(Kg)[tr])
    cgroup = np.unique(treat.compound_group.values[dt], return_inverse=True)[1]
    Yc, Mc = Y[np.ix_(va, dt)], (m["cold_cell", "val"] & obs)[np.ix_(va, dt)]
    out = {}
    for name, kernels in (("tissue", [Kt]), ("snp", [Kt + a * Kg for a in WEIGHTS])):
        P = np.array(np.broadcast_to(col, Y.shape), np.float64)
        P[np.ix_(te, dt)] += base.fit_cell(kernels, R, Yc, col[dt], Mc, cgroup, tr, va, te)
        out[name] = column_r(Y, P, m["cold_cell", "test"])
    return out["snp"] - out["tissue"]


def by_compound(gain, treat):
    """Mean gain per compound over its doses and folds; NaN where the compound was never scored."""
    g = pd.DataFrame({"compound_group": treat.compound_group.values, "gain": gain})
    return g.groupby("compound_group").gain.mean()


def strata(Y, treat, top):
    """Permutation strata: compound potency (5 bins) x heavy-atom count (3 bins), as in 06_attribution.py."""
    mols = [Chem.MolFromSmiles(s) for s in treat.smiles.values[top]]
    with np.errstate(invalid="ignore"):
        pot = np.nanmean(np.where(np.isnan(Y[:, top]), np.nan, Y[:, top]), 0)
    pot = np.where(np.isnan(pot), np.nanmedian(pot), pot)       # a never-scored compound still needs a stratum
    size = np.array([m.GetNumHeavyAtoms() if m else 0 for m in mols])
    st = (np.asarray(pd.qcut(pot, 5, labels=False, duplicates="drop")) * 3
          + np.asarray(pd.qcut(size, 3, labels=False, duplicates="drop")))
    return mols, [np.where(st == s)[0] for s in np.unique(st)]


def permutations(groups, n, n_perm, seed=0):
    rng, out = np.random.default_rng(seed), np.empty((n_perm, n), int)
    for i in range(n_perm):
        q = np.arange(n)
        for g in groups:
            q[g] = rng.permutation(g)
        out[i] = q
    return out


def contrast(x, has, perms):
    """Mean difference between matching and non-matching compounds, its stratified permutation p, and the null mean."""
    def stat(z):
        return np.nanmean(z[..., has], -1) - np.nanmean(z[..., ~has], -1)

    s, z = stat(x), stat(x[perms])
    p = (1 + (np.abs(z - z.mean()) >= abs(s - z.mean())).sum()) / (1 + len(perms))
    return s - z.mean(), p, z.mean()


def allele_effects(Y, cells, d):
    """Per-allele LFC effect of rs1800566 for every treatment column: positive means resistance."""
    tissue = pd.get_dummies(cells.primary_tissue).to_numpy(float)
    eff = np.full(Y.shape[1], np.nan)
    for k in range(Y.shape[1]):
        ok = ~np.isnan(d) & ~np.isnan(Y[:, k])
        if ok.sum() >= 50 and np.nanstd(d[ok]) > 0:
            eff[k] = nqo1.fit(Y[ok, k], d[ok], tissue[ok])[0]
        if k % 2000 == 0:
            print(f"  allele effects {k}/{Y.shape[1]}", flush=True)
    return eff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuffle", action="store_true", help="negative control: genotypes permuted within tissue")
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    tag = "_shuffled" if a.shuffle else ""
    n_perm = 200 if a.smoke else a.n_perm
    DEST.mkdir(parents=True, exist_ok=True)
    Y, cells, treat = load()
    q = permute_within_tissue(cells.primary_tissue.values, np.random.default_rng(10_000)) if a.shuffle else None

    # ---- per-compound gain, cached per fold
    folds = range(1 if a.smoke else N_FOLDS)
    per_fold = []
    for f in folds:
        part = DEST / f"fold{f}{tag}.json"
        want = dict(set=SNP, shuffled=bool(a.shuffle))
        res = json.loads(part.read_text()) if part.exists() else {}
        if res.get("settings") != want:
            g = fold_gain(f, Y, cells, treat, q)
            res = dict(settings=want, gain=[None if np.isnan(v) else float(v) for v in g])
            atomic_write(part, lambda p: p.write_text(json.dumps(res)))
        per_fold.append(np.array([np.nan if v is None else v for v in res["gain"]]))
        print(f"fold {f} done", flush=True)
    G = np.array([by_compound(g, treat) for g in per_fold])                  # folds x compounds
    gain = np.nanmean(G, 0)
    cg = by_compound(per_fold[0], treat).index.values

    # one row per compound, its highest dose, in the order by_compound returns (sorted compound_group)
    top = treat.sort_values("dose").groupby("compound_group").tail(1).sort_values("compound_group").index.values
    name = treat.name.values[top]
    assert (treat.compound_group.values[top] == cg).all(), "compound order"
    mols, groups = strata(Y, treat, top)
    perms = permutations(groups, len(cg), n_perm)

    # ---- A: functional-group screen
    spec = json.loads((ROOT / "data/functional_groups.json").read_text(encoding="utf-8"))["groups"]
    spec = spec + [dict(id="Quinone_1_4", smarts=QUINONE)]
    rows = []
    for fg in spec:
        patt = Chem.MolFromSmarts(fg["smarts"])
        if patt is None:
            print("invalid SMARTS skipped:", fg["id"], flush=True)
            continue
        has = np.array([bool(m) and m.HasSubstructMatch(patt) for m in mols])
        if min(has.sum(), (~has).sum()) < MIN_SIDE:
            continue
        excess, p_perm, null = contrast(gain, has, perms)
        p_fold = np.nan_to_num(rep.corrected_t([contrast(v, has, perms[:200])[0] for v in G])[0], nan=1.0)
        rows.append(dict(functional_group=fg["id"], n_compounds=int(has.sum()), gain_with=np.nanmean(gain[has]),
                         gain_without=np.nanmean(gain[~has]), excess=excess, p_perm=p_perm, p_fold=p_fold,
                         p=max(p_perm, p_fold)))
    A = pd.DataFrame(rows)
    A["q"] = importlib.import_module("06_attribution").bh(A.p.values)
    A = A.sort_values("p")
    A.to_csv(DEST / f"fg_gain{tag}.csv", index=False)

    # ---- B: NQO1 x quinone
    d = nqo1.alleles()
    eff = allele_effects(Y, cells, d)
    patt = Chem.MolFromSmarts(QUINONE)
    hasq = np.array([bool(m) and m.HasSubstructMatch(patt) for m in mols])
    ec = by_compound(eff, treat).values
    high = by_compound(np.where(treat.dose.values >= 0.5, eff, np.nan), treat).values
    low = pd.Series(name).str.lower()
    rows = []
    for label, keep in (("all compounds", np.ones(len(cg), bool)),
                        ("ansamycins removed", ~low.isin(ANSAMYCIN).values),
                        ("ansamycins + anthracyclines removed", ~low.isin(ANSAMYCIN + ANTHRACYCLINE).values)):
        for dose_set, x in (("all doses", ec), (">= 0.5 uM", high)):
            z = np.where(keep, x, np.nan)
            excess, p_perm, null = contrast(z, hasq, perms)
            n = int((hasq & keep & ~np.isnan(z)).sum())
            rows.append(dict(compounds=label, doses=dose_set, n_quinone=n, effect_quinone=np.nanmean(z[hasq]),
                             effect_other=np.nanmean(z[~hasq]), excess=excess, p_perm=p_perm,
                             one_sided_resistance=p_perm / 2 if excess > 0 else 1 - p_perm / 2))
    B = pd.DataFrame(rows)
    B.to_csv(DEST / f"nqo1_quinone{tag}.csv", index=False)

    pd.DataFrame(dict(compound_group=cg, name=name, quinone=hasq, gain=gain,
                      nqo1_effect=ec)).to_csv(DEST / f"per_compound{tag}.csv", index=False)
    with pd.option_context("display.width", 220):
        print("\n--- A: SNP gain by functional group (top 12 of %d tested) ---" % len(A))
        print(A.head(12).round(4).to_string(index=False))
        print("\n--- B: rs1800566 effect, quinones against the rest ---")
        print(B.round(4).to_string(index=False))
        print("\nquinones:", sorted(name[hasq].tolist()))
    print("\npassing BH q < 0.05:", A.functional_group[A.q < 0.05].tolist() or "none")
