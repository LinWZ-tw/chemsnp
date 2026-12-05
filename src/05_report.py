"""Combine baselines and neural runs, test the pre-specified hypotheses and write the decision gate.

Question: on unseen cell lines, does a genomic model beat its tissue-only counterpart?
Endpoints: r_within (all treatments) and r_controls (drugs with a textbook genetic determinant).
A null result for SNP features counts only if the mutation arm passes on r_controls.
Folds share training data, so paired differences use the Nadeau-Bengio corrected t-test.
Usage: python 05_report.py [--smoke]     (--smoke reads *_smoke inputs, writes to smoke_report/)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import N_FOLDS, REGIMES
from common import OUT as ROOT_OUT

SMOKE = "--smoke" in sys.argv
OUT = ROOT_OUT / "smoke_report" if SMOKE else ROOT_OUT
SNP_SETS = ("snp_lm_fixed", "geno_pc")
PRIMARY, ALPHA = SNP_SETS + ("mutations",), 0.05
MIN_EFFECT = {"r_within": 0.02, "r_controls": 0.05}     # smallest gain worth claiming, per endpoint
METRICS = ["r_within", "r_controls", "r_within_variable", "rho_within", "r_pooled", "rmse", "mae", "r2"]


def corrected_t(diff, test_train=1 / 3):
    """Two-sided Nadeau-Bengio test on per-fold differences (20% test / 60% train): p, lo, hi."""
    d = np.asarray(diff, float)
    J = len(d)
    if J < 2 or d.std(ddof=1) == 0:
        return np.nan, np.nan, np.nan
    se = np.sqrt((1 / J + test_train) * d.var(ddof=1))
    h = stats.t.ppf(0.975, J - 1) * se
    return 2 * stats.t.sf(abs(d.mean() / se), J - 1), d.mean() - h, d.mean() + h


def holm(p):
    p = np.where(np.isnan(p), 1.0, p)
    o, out = np.argsort(p), np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


def load_results():
    sfx = "_smoke" if SMOKE else ""
    base = pd.read_csv(ROOT_OUT / f"baselines{sfx}.csv")
    runs = [json.loads(f.read_text()) for f in sorted((ROOT_OUT / ("smoke" if SMOKE else "runs")).glob("*.json"))]
    nn = pd.DataFrame([dict(model="nn_" + r["arm"], fold=r["fold"], seed=r["seed"], regime=k, **v)
                       for r in runs for k, v in r["regimes"].items()])
    if len(nn):
        n = nn.drop_duplicates(["model", "fold", "seed"]).groupby("model").size()
        print("neural runs per arm:", n.to_dict())
        nn = nn.drop(columns="seed").groupby(["model", "fold", "regime"], as_index=False).mean()
    f = ROOT_OUT / f"ridge_null{sfx}.csv"
    null = pd.read_csv(f) if f.exists() and f.stat().st_size > 5 else pd.DataFrame()
    return pd.concat([base, nn], ignore_index=True), null


def run_tests(df, null):
    def fold_r(model, regime, metric):
        return df[(df.model == model) & (df.regime == regime)].set_index("fold")[metric]

    tests = []
    families = (("ridge", "ridge_tissue", "ridge_tissue+{}"), ("nn", "nn_tissue_only", "nn_{}"))
    for regime in ("cold_cell", "cold_cold"):
        for metric in MIN_EFFECT:
            for fam, ref, name in families:
                for s in ("snp_lm_old", "ploidy") + PRIMARY:
                    x, y = fold_r(name.format(s), regime, metric), fold_r(ref, regime, metric)
                    diff = (x - y).dropna()
                    if len(diff) < 2:
                        continue
                    p, lo, hi = corrected_t(diff)
                    row = dict(regime=regime, endpoint=metric, family=fam, set=s, folds=len(diff),
                               delta=diff.mean(), lo=lo, hi=hi, p=p, p_null=np.nan, above_null=False)
                    if fam == "ridge" and len(null):
                        z = null[null.set == s].pivot(index="perm", columns="fold",
                                                      values=f"{regime}|{metric}").dropna()
                        if len(z):
                            obs = x[z.columns].mean()
                            row["p_null"] = (1 + (z.mean(axis=1) >= obs).sum()) / (1 + len(z))
                            row["above_null"] = bool(obs > z.mean(axis=1).mean())
                    if fam == "nn":
                        sh = (x - fold_r(f"nn_{s}__shuf", regime, metric)).dropna()
                        if len(sh) > 1:
                            row["p_null"], row["above_null"] = corrected_t(sh)[0], bool(sh.mean() > 0)
                    tests.append(row)
    T = pd.DataFrame(tests)
    T["p_holm"] = np.nan                                # over primary sets x endpoints, within a family
    for _, i in T[T.set.isin(PRIMARY)].groupby(["regime", "family"]).groups.items():
        T.loc[i, "p_holm"] = holm(T.loc[i, "p"].values)
    T["signal"] = (T.set.isin(PRIMARY) & (T.delta >= T.endpoint.map(MIN_EFFECT)) & (T.p_holm < ALPHA)
                   & (T.p_null < ALPHA) & T.above_null)
    return T


def decide(C):
    """C: tests on unseen cell lines (cold_cell)."""
    hit = C[C.signal]
    complete = all(((C.family == f) & (C.set == s) & (C.folds == N_FOLDS) & C.p_null.notna()).sum()
                   == len(MIN_EFFECT) for f in ("ridge", "nn") for s in PRIMARY)
    sens = bool(((hit.set == "mutations") & (hit.endpoint == "r_controls")).any())
    if not complete:
        verdict = "incomplete: some planned runs are missing, do not interpret"
    elif hit.set.isin(SNP_SETS).any():
        verdict = "SNP features carry signal beyond tissue"
    elif sens:
        verdict = "SNP features add nothing detectable, although known mutation signal was detected"
    else:
        verdict = "uninterpretable: even known mutation signal was not detected"
    return dict(complete=complete, assay_sensitivity=sens, verdict=verdict,
                passing=hit[["family", "set", "endpoint"]].to_dict("records"))


def plot(C):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    labels = list(dict.fromkeys(C.family + ": " + C.set))
    titles = {"r_within": "All treatments", "r_controls": "Drugs with a known genetic determinant"}
    for ax, (metric, cut) in zip(axes, MIN_EFFECT.items()):
        P = C[C.endpoint == metric]
        y = [labels.index(v) for v in P.family + ": " + P.set]
        ax.errorbar(P.delta, y, xerr=[P.delta - P.lo, P.hi - P.delta], fmt="o", color="#2a6f97", capsize=3)
        ax.axvline(0, color="k", lw=.8)
        ax.axvline(cut, color="grey", lw=.8, ls="--")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(titles[metric])
        ax.set_xlabel("Gain in r over tissue-only (95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "genomic_gain.png", dpi=200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, null = load_results()
    df.to_csv(OUT / "per_fold.csv", index=False)
    T = run_tests(df, null)
    T.to_csv(OUT / "tests.csv", index=False)
    C = T[T.regime == "cold_cell"]
    gate = decide(C)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=1))

    g = df.groupby(["regime", "model"])[METRICS]
    mean, tab = g.mean(), g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    md = ["# v6 results", "", f"**Verdict:** {gate['verdict']}", "",
          "Mean ± SD over folds (neural arms averaged over seeds first). `r_within` is the correlation across "
          "cell lines within a compound and dose; a constant prediction scores 0. `r_controls` is the same for "
          "drugs with a known genetic determinant."]
    for r in REGIMES:
        md += ["", f"## {r}", "", "| model | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
        md += [f"| {m} | " + " | ".join(tab.loc[(r, m)]) + " |" for m in mean.loc[r].sort_values("rmse").index]
    ctl = ROOT_OUT / "positive_controls.csv"
    if ctl.exists():
        md += ["", "## Positive controls (known mutation-drug links)", "", "```",
               pd.read_csv(ctl).round(4).to_string(index=False), "```"]
    cols = ["regime", "endpoint", "family", "set", "folds", "delta", "lo", "hi", "p", "p_holm", "p_null", "signal"]
    md += ["", "## Does genotype add anything beyond tissue? (gain over tissue-only)", "",
           "| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    md += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |"
           for r in T[cols].itertuples(index=False)]
    md += ["", f"Signal = gain of at least {MIN_EFFECT}, Holm p < {ALPHA}, and better than genotypes shuffled "
           f"within tissue (p_null < {ALPHA})."]
    (OUT / "report.md").write_text("\n".join(md), encoding="utf-8")
    plot(C)
    show = ["endpoint", "family", "set", "folds", "delta", "p_holm", "p_null", "signal"]
    print(C[show].round(4).to_string(index=False))
    print("VERDICT:", gate["verdict"])


if __name__ == "__main__":
    main()
