"""Tables and Figures 3 and 4 of the report with the corrected SNP embedding (native encoding).

Same tests and rule as 05_report.py and 07_gdsc.py. The old SNP embedding is replaced by the corrected one in both the
ridge and neural families, and the preliminary embedding (snp_lm_old) is left out. Needs 13_corrected_rule.py (native)
and the neural runs snp_native and snp_native__shuf in results/v6/corrected/runs.
Writes results/v6/corrected/ and results/v6_gdsc/corrected/; the original results are not changed.
Usage: python 14_corrected_report.py [ridge]      (ridge: before the neural runs are ready; prints only)
"""
import importlib
import json
import sys

PARTIAL = "ridge" in sys.argv[1:]
sys.argv = sys.argv[:1]

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import N_FOLDS, ROOT

rep = importlib.import_module("05_report")
V6, GD = ROOT / "results/v6", ROOT / "results/v6_gdsc"
OLD, NEW = "snp_lm_fixed", "snp_native"
NAMES = {"mutations": "Mutations", NEW: "SNP embedding", "geno_pc": "Genotype principal components", "ploidy": "Ploidy"}


def neural():
    files = [f for f in sorted((V6 / "runs").glob("*.json")) if not f.name.startswith("snp_lm_")]
    files += sorted((V6 / "corrected/runs").glob("snp_native*.json"))
    runs = [json.loads(f.read_text()) for f in files]
    nn = pd.DataFrame([dict(model="nn_" + r["arm"], fold=r["fold"], seed=r["seed"], regime=k, **v)
                       for r in runs for k, v in r["regimes"].items()])
    n = nn.drop_duplicates(["model", "fold", "seed"]).groupby("model").size()
    print("neural runs per version:", n.to_dict())
    assert PARTIAL or ((n == 15).all() and len(n) == 7), "neural runs missing"
    return nn.drop(columns="seed").groupby(["model", "fold", "regime"], as_index=False).mean()


def corrected(df, null, folds):
    """Scores and shuffles with the corrected ridge embedding in the place (and under the name) of the old one."""
    res = [json.loads(f.read_text()) for f in folds]
    new = pd.DataFrame([r for x in res for r in x["rows"]])
    new = new[new.model == f"ridge_tissue+{NEW}"].assign(model=f"ridge_tissue+{OLD}")
    z = pd.DataFrame([r for x in res for r in x["null"]]).assign(set=OLD)
    keep = ~df.model.str.contains(f"{OLD}|snp_lm_old")
    return (pd.concat([df[keep], new], ignore_index=True),
            pd.concat([null[~null.set.isin([OLD, "snp_lm_old"])], z], ignore_index=True))


def forest(T, path, families):
    rows = [(f, s) for f in families for s in NAMES if ((T.family == f) & (T.set == s)).any()]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.34 * len(rows) + 1.2), sharey=True, layout="constrained")
    for ax, (m, cut, title) in zip(axes, (("r_controls", 0.05, "Control drugs"), ("r_within", 0.02, "All drugs"))):
        for y, (f, s) in enumerate(rows):
            r = T[(T.family == f) & (T.set == s) & (T.endpoint == m)].iloc[0]
            ax.errorbar(r.delta, y, xerr=[[r.delta - r.lo], [r.hi - r.delta]], fmt="o", ms=5, lw=1.5, color="#2a6f97", capsize=2.5)
        ax.axvline(0, color="#333333", lw=.8)
        ax.axvline(cut, color="#777777", lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Gain in r over tissue only (95% CI)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.spines[["top", "right"]].set_visible(False)
    pre = {"ridge": "Ridge: ", "nn": "Neural: "} if len(families) > 1 else {"ridge": ""}
    axes[0].set_yticks(range(len(rows)), [pre[f] + NAMES[s] for f, s in rows])
    axes[0].invert_yaxis()
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def finish(df, T, dest, complete, families):
    df = df.assign(model=df.model.str.replace(OLD, NEW))
    T["set"] = T.set.replace(OLD, NEW)
    C = T[T.regime == "cold_cell"]
    hit = C[C.signal]
    snp, sens = hit.set.isin([NEW, "geno_pc"]).any(), ((hit.set == "mutations") & (hit.endpoint == "r_controls")).any()
    gate = dict(complete=bool(complete), snp_signal=bool(snp), assay_sensitivity=bool(sens),
                passing=hit[["family", "set", "endpoint"]].to_dict("records"))
    print(C[["family", "set", "endpoint", "folds", "delta", "lo", "hi", "p_holm", "p_null", "signal"]].round(4).to_string(index=False))
    print(json.dumps(gate))
    print(df.groupby(["regime", "model"])[["r_within", "r_controls", "r_pooled", "rmse"]].mean().round(3).to_string())
    if not PARTIAL:
        df.to_csv(dest / "per_fold.csv", index=False)
        T.to_csv(dest / "tests.csv", index=False)
        (dest / "gate.json").write_text(json.dumps(gate, indent=1))
    forest(C, dest / ("genomic_gain_partial" if PARTIAL else "genomic_gain"), families)
    return T


print("==== PRISM")
df, null = corrected(pd.read_csv(V6 / "baselines.csv"), pd.read_csv(V6 / "ridge_null.csv"),
                     [V6 / f"corrected/{NEW}_fold{f}.json" for f in range(N_FOLDS)])
nn = neural()
nn["model"] = nn.model.str.replace(NEW, OLD)                      # the test code knows the set under its old name
df = pd.concat([df, nn], ignore_index=True)
T = rep.run_tests(df, null)
C = T[(T.regime == "cold_cell") & T.set.isin(rep.PRIMARY)]
T = finish(df, T, V6 / "corrected", len(C) == 12 and (C.folds == N_FOLDS).all() and C.p_null.notna().all(), ("ridge", "nn"))
print("passing when line and compound are both unseen:", T[(T.regime == "cold_cold") & T.signal][["family", "set", "endpoint"]].values.tolist())

for which in ("new", "all"):
    print(f"==== GDSC {which}")
    dest = GD / "corrected" / which
    df, null = corrected(pd.read_csv(GD / which / "per_fold.csv"), pd.read_csv(GD / which / "ridge_null.csv"),
                         [dest / f"{NEW}_fold{f}.json" for f in range(25)])
    T = rep.run_tests(df, null)
    C = T[T.set.isin(rep.PRIMARY)]
    finish(df, T, dest, len(C) == 6 and (C.folds == 25).all() and C.p_null.notna().all(), ("ridge",))
