"""The unchanged decision rule, with the corrected SNP embeddings (12_embed_encodings.py) in place of snp_lm_fixed.

Same folds, ridge code, 200 within-tissue shuffles, thresholds and Holm family (three primary sets x two endpoints) as
03_baselines.py, 07_gdsc.py and 05_report.py. Only the new SNP set is computed; the other sets are the saved results.
Each encoding replaces snp_lm_fixed in turn, so the Holm family keeps its size. Ridge only.
Stops if the refitted tissue-only model or the recomputed original tests differ from the saved ones.
Writes results/<set>/corrected/; finished folds are kept, nothing existing is overwritten.
Usage: python 13_corrected_rule.py prism|gdsc_new|gdsc_all encoding [encoding ...] [--smoke]   (encoding: native, n, hap)
"""
import hashlib
import importlib
import json
import os
import sys

args = [a for a in sys.argv[1:] if a != "--smoke"]
SMOKE, WHICH, ENC = "--smoke" in sys.argv, args[0], args[1:]
sys.argv = sys.argv[:1]
assert WHICH in ("prism", "gdsc_new", "gdsc_all") and ENC
if WHICH != "prism":
    os.environ["V6_DATA"], os.environ["V6_OUT"] = "data/v6_gdsc", "results/v6_gdsc"

import numpy as np
import pandas as pd

from common import DATA, OUT, N_FOLDS, atomic_write, load

rep = importlib.import_module("05_report")
N_PERM = 3 if SMOKE else 200
KEY = ["model", "fold", "regime"]

if WHICH == "prism":
    base = importlib.import_module("03_baselines")
    old, old_null = pd.read_csv(OUT / "baselines.csv"), pd.read_csv(OUT / "ridge_null.csv")
    saved = pd.read_csv(OUT / "tests.csv").query("family == 'ridge'")
    Y, cells, treat = load()
    n_folds, dest = N_FOLDS, OUT / "corrected"

    def fit(f, s):
        return base.run_fold(f, Y, cells, treat, [s], N_PERM)
else:
    g = importlib.import_module("07_gdsc")
    src = OUT / WHICH[5:]
    old, old_null = pd.read_csv(src / "per_fold.csv"), pd.read_csv(src / "ridge_null.csv")
    saved = pd.read_csv(src / "tests.csv")
    Y, cells, treat = np.load(DATA / "response.npz")["Y"], pd.read_csv(DATA / "cells.csv"), pd.read_csv(DATA / "treatments.csv")
    g.N_ALL = len(cells)
    sub = np.where(cells.new)[0] if WHICH == "gdsc_new" else np.arange(len(cells))
    ok = (~np.isnan(Y[sub])).sum(0) >= g.MIN_LINES                # as in 07_gdsc.analyse
    Y, treat = Y[sub][:, ok].astype(np.float64), treat[ok].reset_index(drop=True)
    cells = cells.iloc[sub].reset_index(drop=True)
    n_folds, dest = g.REPEATS * N_FOLDS, OUT / "corrected" / WHICH[5:]

    def fit(f, s):
        return g.run_fold(f, Y, cells, treat, sub, [s], N_PERM)

if SMOKE:
    n_folds, dest = 2, dest / "smoke"
dest.mkdir(parents=True, exist_ok=True)

# the test code must reproduce the saved tests from the saved scores
k = ["regime", "endpoint", "set"]
T0 = rep.run_tests(old, old_null).set_index(k)
S0 = saved.set_index(k).loc[T0.index]
gap = max(np.nanmax(np.abs(T0[c] - S0[c])) for c in ("delta", "p", "p_holm", "p_null"))
assert len(T0) == len(saved) and gap < 1e-9, f"saved tests not reproduced ({gap})"
print(f"saved tests reproduced, largest difference {gap:.1e}", flush=True)

for e in ENC:
    s = f"snp_{e}"
    want = dict(n_perm=N_PERM, md5=hashlib.md5((DATA / f"cell_{s}.npy").read_bytes()).hexdigest())
    rows, null = [], []
    for f in range(n_folds):
        part = dest / f"{s}_fold{f}.json"
        res = json.loads(part.read_text()) if part.exists() else {}
        if res.get("settings") != want:
            r, z = fit(f, s)
            res = dict(settings=want, rows=r, null=z)
            atomic_write(part, lambda p: p.write_text(json.dumps(res, default=float)))
        rows += res["rows"]
        null += res["null"]
    new, null = pd.DataFrame(rows), pd.DataFrame(null)
    a = new[new.model == "ridge_tissue"].set_index(KEY)[["r_within", "r_controls"]]
    gap = np.abs(a - old.set_index(KEY)[["r_within", "r_controls"]].loc[a.index]).max().max()
    assert gap < 1e-6, f"tissue-only model differs from the saved one ({gap})"
    print(f"{s}: tissue-only model reproduced, largest difference {gap:.1e}", flush=True)
    if SMOKE:
        print(new[new.model.str.contains(s)][KEY + ["r_within", "r_controls"]].to_string(index=False), len(null), "shuffles")
        continue
    new = new[new.model == f"ridge_tissue+{s}"].assign(model="ridge_tissue+snp_lm_fixed")
    T = rep.run_tests(pd.concat([old[old.model != "ridge_tissue+snp_lm_fixed"], new], ignore_index=True),
                      pd.concat([old_null[old_null.set != "snp_lm_fixed"], null.assign(set="snp_lm_fixed")], ignore_index=True))
    T["set"] = T.set.replace("snp_lm_fixed", s)
    T.to_csv(dest / f"{s}_tests.csv", index=False)
    null.to_csv(dest / f"{s}_null.csv", index=False)
    C = T[T.regime == "cold_cell"]
    P = C[C.set.isin([s, "geno_pc", "mutations"])]
    assert len(P) == 6 and (P.folds == n_folds).all() and P.p_null.notna().all(), "incomplete"
    print(f"\n== {WHICH}, {s}: unseen lines, gain over tissue")
    print(C[["endpoint", "set", "folds", "delta", "lo", "hi", "p", "p_holm", "p_null", "signal"]].round(4).to_string(index=False))
    print("passing:", C[C.signal][["set", "endpoint"]].to_dict("records"), flush=True)
