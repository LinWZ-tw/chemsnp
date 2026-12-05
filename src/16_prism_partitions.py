"""Stability of the PRISM ridge result: the five-fold analysis repeated with four more random partitions (checklist C4).

Exploratory; reported NEXT TO the original result, which is unchanged. Partition 0 is the original split (seed 2026,
saved results reused); partitions 1-4 use seeds 2027-2030 for both cell lines and compounds, as GDSC used
SEED + repeat. Same ridge code, sets (corrected SNP embedding, genotype PCs, mutations; ploidy as a control),
200 within-tissue shuffles, thresholds and Holm family as 03_baselines.py, 13_corrected_rule.py and 05_report.py.
The 25 folds are tested with the same corrected t-test as GDSC (07_gdsc.py). Folds are numbered partition * 5 + k.
Writes results/v6/partitions/; finished folds are kept.
Usage: python 16_prism_partitions.py [--smoke]
"""
import importlib
import json
import sys

import numpy as np
import pandas as pd

import common
from common import N_FOLDS, OUT, atomic_write, load

SMOKE = "--smoke" in sys.argv
sys.argv = sys.argv[:1]
base, rep = importlib.import_module("03_baselines"), importlib.import_module("05_report")
SETS, SNP = ("snp_native", "geno_pc", "mutations", "ploidy"), "snp_native"
REPEATS, N_PERM = 5, (2 if SMOKE else 200)
DEST = OUT / "partitions" / ("smoke" if SMOKE else "")
KEY = ["model", "fold", "regime"]


def original():
    """Partition 0: the saved results, with the corrected SNP embedding in place of snp_lm_fixed."""
    b, z = pd.read_csv(OUT / "baselines.csv"), pd.read_csv(OUT / "ridge_null.csv")
    rows, null = [], []
    for f in range(N_FOLDS):
        r = json.loads((OUT / "corrected" / f"{SNP}_fold{f}.json").read_text())
        rows += [x for x in r["rows"] if x["model"] == f"ridge_tissue+{SNP}"]
        null += r["null"]
    b = b[b.model.str.startswith("ridge_tissue") & ~b.model.str.contains("snp_lm")]
    z = z[z.set.isin(SETS)]
    return pd.concat([b, pd.DataFrame(rows)], ignore_index=True), pd.concat([z, pd.DataFrame(null)], ignore_index=True)


def partition(r, Y, cells, treat):
    seed = 2026 + r
    base.make_split = lambda c, t, f: common.make_split(c, t, f, seed=seed)
    rows, null = [], []
    for k in range(1 if SMOKE else N_FOLDS):
        f = r * N_FOLDS + k
        part = DEST / f"fold{f}.json"
        want = dict(seed=seed, sets=list(SETS), n_perm=N_PERM)
        res = json.loads(part.read_text()) if part.exists() else {}
        if res.get("settings") != want:
            x, z = base.run_fold(k, Y, cells, treat, list(SETS), N_PERM)
            x = [dict(d, fold=f) for d in x if d["model"].startswith("ridge_tissue")]
            z = [dict(d, fold=f) for d in z]
            res = dict(settings=want, rows=x, null=z)
            atomic_write(part, lambda p: p.write_text(json.dumps(res, default=float)))
        rows += res["rows"]
        null += res["null"]
        print(f"partition {r} fold {k} done", flush=True)
    return rows, null


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    Y, cells, treat = load()
    # a different seed must give a different split, and seed 2026 the original one
    a, b = common.make_split(cells, treat, 0)[1]["test"], common.make_split(cells, treat, 0, seed=2027)[1]["test"]
    assert (a != b).any()
    df, null = original()
    rows, z = [], []
    for r in range(1, 2 if SMOKE else REPEATS):
        x, n = partition(r, Y, cells, treat)
        rows += x
        z += n
    if SMOKE:
        print(pd.DataFrame(rows).query("regime == 'cold_cell'")[KEY + ["r_within", "r_controls"]].to_string(index=False))
        sys.exit()
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    null = pd.concat([null, pd.DataFrame(z)], ignore_index=True)
    # the tests: SNP embedding under the name of the Holm family's SNP set, as in 13_corrected_rule.py
    ren = {f"ridge_tissue+{SNP}": "ridge_tissue+snp_lm_fixed"}
    T = rep.run_tests(df.replace({"model": ren}), null.replace({"set": {SNP: "snp_lm_fixed"}}))
    T["set"] = T.set.replace("snp_lm_fixed", SNP)
    T = T[T.family == "ridge"]
    T.to_csv(DEST / "tests.csv", index=False)
    df.to_csv(DEST / "per_fold.csv", index=False)
    null.to_csv(DEST / "ridge_null.csv", index=False)
    C = T[T.regime == "cold_cell"]
    assert ((C.folds == REPEATS * N_FOLDS) | C.set.eq("ploidy")).all(), "incomplete"
    # per partition, to show how much one five-fold split varies
    d = df[df.regime == "cold_cell"].assign(partition=lambda x: x.fold // N_FOLDS)
    ref = d[d.model == "ridge_tissue"].set_index("fold")[["r_within", "r_controls"]]
    per = []
    for s in SETS:
        g = d[d.model == f"ridge_tissue+{s}"].set_index("fold")[["r_within", "r_controls"]] - ref
        for p, x in g.groupby(g.index // N_FOLDS):
            for m in ("r_within", "r_controls"):
                pv, lo, hi = rep.corrected_t(x[m].values)
                per.append(dict(set=s, partition=p, endpoint=m, delta=x[m].mean(), lo=lo, hi=hi, p=pv))
    pd.DataFrame(per).to_csv(DEST / "per_partition.csv", index=False)
    with pd.option_context("display.width", 200):
        print(C[["endpoint", "set", "folds", "delta", "lo", "hi", "p", "p_holm", "p_null", "signal"]].round(4).to_string(index=False))
        print(pd.DataFrame(per).round(4).to_string(index=False))
    print("passing:", C[C.signal][["set", "endpoint"]].to_dict("records"))
