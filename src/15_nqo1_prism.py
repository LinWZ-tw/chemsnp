"""rs1800566 (NQO1) against tanespimycin (17-AAG) in PRISM: the GDSC check of 07_gdsc.py, repeated in the other assay.

Exploratory, outside the decision rule. 341 of the 346 PRISM lines are also GDSC lines, so this tests the assay, not
the cell lines. Response is LFC (lower = more killing), so the loss-of-function allele should give a POSITIVE effect.
Model per dose: LFC ~ allele count + tissue (as in GDSC); secondary: also adjusted for the line's mean LFC over all
treatments (general sensitivity, as in Table 2). Reported: two-sided p (as in 07_gdsc.py) and one-sided p for
resistance. 2.5 uM is the dose named in advance, as in Table 2; the other doses are shown for completeness.
Writes results/v6/nqo1_tanespimycin.csv.  Usage: python 15_nqo1_prism.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, OUT, load


def alleles():
    """Copies per line of the loss-of-function allele (T; A on the other strand), NaN if missing."""
    snp = pd.read_csv(DATA / "snps.csv.gz")
    j = int(np.where(snp["Probe.Set.ID"] == "SNP_A-2252005")[0][0])
    d = np.load(DATA / "dosage.npy", mmap_mode="r")[:, j].astype(float)
    d[d == 3] = np.nan
    if snp["Allele.B"][j] not in "AT":
        d = 2 - d
    return d


def fit(y, d, Z):
    X = np.c_[d, Z]
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    df = len(y) - rank
    se = np.sqrt(((y - X @ b) ** 2).sum() / df * np.linalg.pinv(X.T @ X)[0, 0])
    t = b[0] / se
    return b[0], se, df, 2 * stats.t.sf(abs(t), df), stats.t.sf(t, df)


if __name__ == "__main__":
    Y, cells, treat = load()
    d = alleles()
    print("allele counts:", pd.Series(d).value_counts(dropna=False).sort_index().to_dict())
    tissue = pd.get_dummies(cells.primary_tissue).to_numpy(float)
    general = np.nanmean(Y, 1)
    rows = []
    for k in np.where(treat.name.str.lower() == "tanespimycin")[0]:
        ok = ~np.isnan(d) & ~np.isnan(Y[:, k])
        for adj, Z in (("tissue", tissue), ("tissue + general sensitivity", np.c_[tissue, general])):
            b, se, df, p2, p1 = fit(Y[ok, k], d[ok], Z[ok])
            h = stats.t.ppf(0.975, df) * se
            rows.append(dict(dose_uM=treat.dose[k], adjusted_for=adj, n=int(ok.sum()), effect_per_allele=b,
                             lo=b - h, hi=b + h, p_two_sided=p2, p_one_sided=p1, named_in_advance=treat.dose[k] == 2.5))
    R = pd.DataFrame(rows).sort_values(["adjusted_for", "dose_uM"])
    R.to_csv(OUT / "nqo1_tanespimycin.csv", index=False)
    with pd.option_context("display.width", 200):
        print(R.round(4).to_string(index=False))
