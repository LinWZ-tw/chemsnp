"""How much of the GDSC log IC50 signal needs no cell-line information at all.

Exploratory, outside the decision rule, and not part of the PRISM or GDSC replication analyses.

The manuscript's minimum baseline is a mean by drug and dose, which reaches a pooled correlation of 0.877 in PRISM
without any information about the cell line. PRISM LFC carries a dose axis that the published GDSC response does not,
so that figure cannot be set against pooled figures reported on GDSC log IC50. This script supplies the comparable
quantity: each held-out log IC50 is predicted by the mean log IC50 of its own treatment, computed on training rows
only, so the model knows which drug was given in which screen and nothing whatever about the cell line.

Two cross-validation schemes, following Menden et al. 2013 (PLoS One 8:e61318):
  cell-random  8 folds over individual IC50 values, so one line can fall in both training and test
  grouped      8 folds over cell lines, so a line falls in exactly one fold
They must agree, because the predictor ignores cell lines. That they agree is the point of the comparison.

Response is LN_IC50 of release 8.5, a positive affine transform of the log10(IC50 in M) of the 2013 study, so Pearson
r and R2 are invariant and comparable. RMSE is not, and is converted to log10 units where it is printed.

This is NOT a reproduction of any published model: the features, folds, model and data release all differ. Release
v1.0 of June 2012 held 608 lines by 111 drugs, 38,930 values, 58% filled; release 8.5 holds 575,197 values, 84%
filled, with a different drug panel, different lines and a different curve fit. The comparison is about what a
pooled correlation across drugs can distinguish, not about the merit of any model.

Writes results/gdsc_drug_mean/results.txt.  Usage: python 19_gdsc_drug_mean.py
"""
import numpy as np
import pandas as pd

from common import ROOT

SRC = ROOT / "data/GDSC/release_8.5"
OUT = ROOT / "results/gdsc_drug_mean"
COLS = ["DATASET", "SANGER_MODEL_ID", "DRUG_ID", "LN_IC50"]
K, SEEDS, LN10 = 8, (1, 2026, 77), np.log(10)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def load():
    d = pd.concat([pd.read_csv(SRC / f"GDSC{k}_fitted_dose_response_27Oct23.csv", usecols=COLS) for k in (1, 2)],
                  ignore_index=True)
    return d.dropna(subset=COLS)


def matrix(df, key):
    """One value per cell line and treatment. key 'screen' keeps GDSC1 and GDSC2 apart, as 07_gdsc.py does."""
    d = df.copy()
    d["treat"] = d.DATASET + ":" + d.DRUG_ID.astype(str) if key == "screen" else d.DRUG_ID.astype(str)
    return d.groupby(["SANGER_MODEL_ID", "treat"], as_index=False).LN_IC50.mean()


def cv(d, grouped, seed):
    """Pooled r, R2 and RMSE of the treatment mean on held-out values."""
    rng = np.random.default_rng(seed)
    if grouped:
        u = d.SANGER_MODEL_ID.unique()
        f = d.SANGER_MODEL_ID.map(pd.Series(rng.integers(0, K, len(u)), index=u)).values
    else:
        f = rng.integers(0, K, len(d))
    y, pred = d.LN_IC50.values, np.full(len(d), np.nan)
    for i in range(K):
        te, tr = f == i, f != i
        m = d.loc[tr].groupby("treat").LN_IC50.mean()
        pred[te] = d.loc[te, "treat"].map(m).fillna(y[tr].mean()).values
    assert not np.isnan(pred).any()
    r = np.corrcoef(y, pred)[0, 1]
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return r, r2, np.sqrt(((y - pred) ** 2).mean())


def between(d):
    """Share of total variance in log IC50 that lies between treatments."""
    g, mu = d.groupby("treat").LN_IC50, d.LN_IC50.mean()
    return (g.count() * (g.mean() - mu) ** 2).sum() / ((d.LN_IC50 - mu) ** 2).sum()


def report(d, label):
    fill = len(d) / (d.SANGER_MODEL_ID.nunique() * d.treat.nunique())
    say(f"\n=== {label}")
    say(f"    {d.SANGER_MODEL_ID.nunique()} lines, {d.treat.nunique()} treatments, {len(d)} values, "
        f"fill {fill:.1%}, SD {d.LN_IC50.std():.3f} ({d.LN_IC50.std() / LN10:.3f} in log10 units)")
    b = between(d)
    say(f"    between-treatment variance share {b:.3f}, square root {np.sqrt(b):.3f}")
    for grouped, nm in ((False, "cell-random"), (True, "grouped by line")):
        v = np.array([cv(d, grouped, s) for s in SEEDS])
        say(f"    {nm:<15} r {v[:, 0].min():.3f}-{v[:, 0].max():.3f}   R2 {v[:, 1].min():.3f}-{v[:, 1].max():.3f}"
            f"   RMSE(log10) {v[:, 2].min() / LN10:.3f}-{v[:, 2].max() / LN10:.3f}")


def main():
    raw = load()
    say("Treatment-mean baseline on GDSC log IC50: no cell-line information. Exploratory.")
    say(f"Ranges are over {len(SEEDS)} fold seeds, {K} folds each.")

    d = matrix(raw, "screen")
    report(d, "release 8.5, one treatment per drug and screen (primary)")
    report(matrix(raw, "drug"), "release 8.5, drugs pooled across the two screens")
    for k in (1, 2):
        report(matrix(raw[raw.DATASET == f"GDSC{k}"], "drug"), f"GDSC{k} only")

    # a submatrix of the shape Menden et al. 2013 used (608 x 111). Shape only: release 8.5 is far denser,
    # so this is 100% filled where theirs was 58% filled. It is not their data.
    s = d[d.treat.isin(d.treat.value_counts().head(111).index)]
    s = s[s.SANGER_MODEL_ID.isin(s.SANGER_MODEL_ID.value_counts().head(608).index)]
    report(s, "608 lines by 111 treatments, the 2013 matrix shape only")

    say("\nA within-treatment correlation is undefined for this baseline: the prediction is constant for each")
    say("treatment. That is the measure which separates it from a model that uses the cell line.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"\nwrote {OUT / 'results.txt'}")


if __name__ == "__main__":
    main()
