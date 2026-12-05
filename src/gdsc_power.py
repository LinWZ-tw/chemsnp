"""How many repeated partitions does the GDSC analysis need? Uses scrambled responses only, never a real outcome.

Responses are shuffled between lines, a mutation effect of known size is added to the control drugs, and the mutation
arm is tested on the new lines. `pass` applies the size and significance parts of the decision rule, with the
strictest Holm threshold (0.05 / 6). Size 0 gives the false-positive rate. About 15 min; writes power_simulation.csv.
"""
import contextlib
import importlib
import io

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

g = importlib.import_module("07_gdsc")
from common import DATA, OUT

N_SIM, SIZES, REPEATS = 40, (0, 0.5, 0.75, 1, 1.5), (1, 5, 10)


def simulate(size, seed, Y0, cells, treat, sub):
    Y = g.plant(Y0[np.random.default_rng(seed + 100).permutation(len(Y0))], treat, size)[sub].astype(float)
    c, rows = cells.iloc[sub].reset_index(drop=True), []
    for f in range(5 * max(REPEATS)):
        rows += g.run_fold(f, Y, c, treat, sub, ("mutations",), 0)[0]
    d = pd.DataFrame(rows).pivot(index="fold", columns="model", values="r_controls")
    d = (d["ridge_tissue+mutations"] - d["ridge_tissue"]).values
    return [dict(size=size, repeats=k, gain=d[:5 * k].mean(),
                 passed=bool(g.rep.corrected_t(d[:5 * k])[0] < 0.05 / 6 and d[:5 * k].mean() >= 0.05)) for k in REPEATS]


if __name__ == "__main__":
    cells, treat = pd.read_csv(DATA / "cells.csv"), pd.read_csv(DATA / "treatments.csv")
    ctl = treat.control.values
    Y0, treat = np.load(DATA / "response.npz")["Y"][:, ctl].astype(float), treat[ctl].reset_index(drop=True)
    g.N_ALL, sub = len(cells), np.where(cells.new)[0]
    with contextlib.redirect_stdout(io.StringIO()):
        res = Parallel(6, backend="threading")(delayed(simulate)(e, s, Y0, cells, treat, sub)
                                               for e in SIZES for s in range(N_SIM))
    R = pd.DataFrame([r for x in res for r in x]).groupby(["size", "repeats"]).agg(
        mean_gain=("gain", "mean"), pass_rate=("passed", "mean")).round(3).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "power_simulation.csv", index=False)
    print(R.to_string(index=False))
