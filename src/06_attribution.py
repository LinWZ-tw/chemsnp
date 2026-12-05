"""Functional-group attribution with correct attention and a null model (base env, CPU).

Runs only if a NEURAL genomic arm passed the gate in 05_report.py (--force overrides, for debugging).
Two per-compound scores on unseen cell lines, at the compound's highest dose:
  attention  drug->genomic attention weight, from the true post-norm forward pass
  effect     |prediction(line's genotype) - prediction(training-mean genotype)|
             (equals the summed integrated gradients of the genomic token for this baseline)
Each score has the same score from the arm trained on shuffled genotypes subtracted. Functional
groups are tested by permuting compounds within potency x size strata AND for replication across
the independently trained folds; the larger p-value counts, with BH-FDR. Permutation alone is not
enough: one network's random quirks look "significant" even when genotype carries no signal.

There is no SNP-level (rsID) step: a pooled embedding or a PC cannot identify a variant.
"""
import argparse
import importlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from common import N_FOLDS, OUT, ROOT, load, make_split
from model import FusionModel

train = importlib.import_module("04_train")
corrected_t = importlib.import_module("05_report").corrected_t


def scores(arm, fold, Y, cells, treat, top, run_dir):
    ck = torch.load(run_dir / f"{arm}_f{fold}_s0.pt", map_location="cpu", weights_only=False)
    _, c, d = make_split(cells, treat, fold)
    G, D, ti, nt, Q = train.build_inputs(arm, 0, cells, treat, c, d)
    net = FusionModel(ck["p_gen"], ck["p_drug"], ck["n_tissue"], ck["p_dose"]).eval()
    net.load_state_dict(ck["state"])
    G, D, ti, Q = (torch.as_tensor(x) for x in (G, D, ti, Q))
    te, att, eff = np.where(c["test"])[0], [], []
    with torch.no_grad():
        for k in top:
            n = len(te)
            a = (G[te], D[k].expand(n, -1), ti[te], Q[k].expand(n, -1))
            _, W = net.attention(*a)
            att.append(np.mean([w[:, 0, 3].mean().item() for w in W]))      # query drug, key genomic
            eff.append((net(*a) - net(torch.zeros_like(a[0]), *a[1:])).abs().mean().item() * ck["scale"][1])
    return np.array(att), np.array(eff)


def bh(p):
    o = np.argsort(p)[::-1]
    q = np.empty(len(p))
    q[o] = np.minimum.accumulate(np.asarray(p)[o] * len(p) / (len(p) - np.arange(len(p))))
    return np.minimum(q, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", help="default: the passing neural arm")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--n-perm", type=int, default=5000)
    a = ap.parse_args()
    if not a.force:
        if not (OUT / "gate.json").exists():
            sys.exit("No gate.json: run 05_report.py on the full results first.")
        gate = json.loads((OUT / "gate.json").read_text())
        ok = sorted({g["set"] for g in gate["passing"] if g["family"] == "nn"})
        if not gate["complete"] or not ok:
            sys.exit("Gate not passed: no neural genomic signal to attribute. Remove the attribution section.")
        a.arm = a.arm or ok[0]
        if a.arm not in ok:
            sys.exit(f"{a.arm} did not pass the gate (passing: {ok})")
    elif not a.arm:
        sys.exit("--force needs --arm")

    Y, cells, treat = load()
    top = treat.sort_values("dose").groupby("compound_group").tail(1).index.values    # highest dose
    real, shuf = [], []
    for f in a.folds:
        real.append(scores(a.arm, f, Y, cells, treat, top, OUT / a.run_dir))
        shuf.append(scores(a.arm + "__shuf", f, Y, cells, treat, top, OUT / a.run_dir))
        print("fold", f, "done", flush=True)
    by_fold = np.array(real) - np.array(shuf)                                # folds x 2 x compounds
    diff = by_fold.mean(0)

    mols = [Chem.MolFromSmiles(s) for s in treat.smiles[top]]
    strata = pd.DataFrame({"pot": np.nanmean(Y[:, top], 0), "size": [m.GetNumHeavyAtoms() for m in mols]})
    st = (pd.qcut(strata["pot"], 5, labels=False) * 3 + pd.qcut(strata["size"], 3, labels=False)).values
    groups = [np.where(st == s)[0] for s in np.unique(st)]
    rng, perms = np.random.default_rng(0), []
    for _ in range(a.n_perm):
        q = np.arange(len(top))
        for g in groups:
            q[g] = rng.permutation(g)
        perms.append(q)
    perms, rows = np.array(perms), []
    for fg in json.loads((ROOT / "data/functional_groups.json").read_text(encoding="utf-8"))["groups"]:
        patt = Chem.MolFromSmarts(fg["smarts"])
        if patt is None:
            print("invalid SMARTS skipped:", fg["id"])
            continue
        has = np.array([m.HasSubstructMatch(patt) for m in mols])
        if not 15 <= has.sum() <= len(has) - 15:
            continue
        for j, kind in enumerate(("attention", "effect")):
            x = diff[j]

            def stat(z):
                return z[..., has].mean(-1) - z[..., ~has].mean(-1)

            s, z = stat(x), stat(x[perms])
            p_perm = (1 + (np.abs(z - z.mean()) >= abs(s - z.mean())).sum()) / (1 + a.n_perm)
            f = [stat(v) - stat(v[perms[:500]]).mean() for v in by_fold[:, j]]
            p_fold = np.nan_to_num(corrected_t(f)[0], nan=1.0)               # one fold: not testable
            rows.append(dict(functional_group=fg["id"], score=kind, n_compounds=int(has.sum()),
                             excess=s - z.mean(), p_perm=p_perm, p_fold=p_fold, p=max(p_perm, p_fold)))
    R = pd.DataFrame(rows)
    R["q"] = R.groupby("score").p.transform(lambda p: bh(p.values))
    R = R.sort_values(["score", "p"])
    R.to_csv(OUT / f"attribution_{a.arm}{'_FORCED' if a.force else ''}.csv", index=False)
    print(R.groupby("score").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
