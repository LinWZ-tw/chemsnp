"""Train the fusion model for every arm x fold x seed (GPU env). Finished runs are skipped.

Arms: tissue_only, one per genomic feature set, and <set>__shuf, which is trained on genotypes
shuffled within tissue. The checkpoint for each regime is chosen on that regime's validation
block; test blocks are scored once, at the end.
"""
import argparse
import json
import time

import numpy as np
import torch

from common import (DATA, N_FOLDS, OUT, REGIMES, atomic_write, available_genomic, control_columns, dose_features, evaluate, fast_r_within,
                    genomic_features, load, make_split, permute_within_tissue, tissue_index)
from model import FusionModel

SHUFFLED = ("snp_lm_fixed", "geno_pc", "mutations")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def drug_features(treat, train_treat):
    """One row per treatment; standardised over training compounds (each counted once)."""
    E, i = np.load(DATA / "drug_molformer.npy"), treat.smiles_idx.values
    t = np.unique(i[train_treat])
    return ((E - E[t].mean(0)) / (E[t].std(0) + 1e-6))[i].astype(np.float32)


def build_inputs(arm, seed, cells, treat, c, d):
    tissue = cells.primary_tissue.values
    ti, nt = tissue_index(tissue, c["train"])
    name, _, shuf = arm.partition("__")
    G = np.zeros((len(cells), 0), np.float32) if name == "tissue_only" else genomic_features(name, c["train"])
    if shuf:
        G = G[permute_within_tissue(tissue, np.random.default_rng(20_000 + seed))]
    return G, drug_features(treat, d["train"]), ti, nt, dose_features(treat.dose.values)


def predict(net, X, rc, scale, batch=32768):
    """Predictions for (row, col) index pairs."""
    net.eval()
    G, D, T, Q = X
    out = []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for s in range(0, len(rc[0]), batch):
            r, k = rc[0][s:s + batch], rc[1][s:s + batch]
            out.append(net(G[r], D[k], T[r], Q[k]).float())
    return torch.cat(out) * scale[1] + scale[0]


def train_run(arm, fold, seed, Y, cells, treat, a):
    t0 = time.time()
    torch.manual_seed(1000 * fold + seed)
    m, c, d = make_split(cells, treat, fold)
    G, D, ti, nt, Q = build_inputs(arm, seed, cells, treat, c, d)
    X = [torch.as_tensor(x, device=DEV) for x in (G, D, ti, Q)]
    obs, Yt = ~np.isnan(Y), torch.as_tensor(Y, device=DEV)

    def pairs(mask):
        return tuple(torch.as_tensor(i, device=DEV) for i in np.where(mask & obs))

    tr, val = pairs(m["train"]), {r: pairs(m[r, "val"]) for r in REGIMES}
    ytr = Yt[tr]
    scale = (ytr.mean().item(), ytr.std().item())
    net = FusionModel(G.shape[1], D.shape[1], nt, Q.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    best, state, at, hist = {r: np.inf for r in REGIMES}, {}, {}, []
    for ep in range(a.epochs):
        net.train()
        order, tot = torch.randperm(len(ytr), device=DEV), 0.0
        for s in range(0, len(order) - a.batch + 1, a.batch):
            i = order[s:s + a.batch]
            r, k = tr[0][i], tr[1][i]
            with torch.autocast(DEV, dtype=torch.bfloat16):
                p = net(X[0][r], X[1][k], X[2][r], X[3][k])
            loss = ((p.float() - (ytr[i] - scale[0]) / scale[1]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            warm.step()
            tot += loss.detach()
        v = {r: ((predict(net, X, val[r], scale) - Yt[val[r]]) ** 2).mean().item() for r in REGIMES}
        hist.append(dict(train=float(tot) / max(1, len(order) // a.batch) * scale[1] ** 2, **v))
        for r in REGIMES:
            if v[r] < best[r]:
                best[r], at[r] = v[r], ep
                state[r] = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
        if ep - max(at.values()) >= a.patience:
            break
    train_s = time.time() - t0

    res = dict(arm=arm, fold=fold, seed=seed, epochs=len(hist), best_epoch=at, history=hist, regimes={})
    tissue = cells.primary_tissue.values
    for r in REGIMES:
        net.load_state_dict(state[r])
        mask = m[r, "test"] & obs
        rc, (i, k) = pairs(mask), np.where(mask)
        P = np.full(Y.shape, np.nan, np.float32)
        P[i, k] = predict(net, X, rc, scale).cpu().numpy()
        res["regimes"][r] = evaluate(Y, P, mask, control_columns(treat))
        # genotype swapped between same-tissue test lines at inference; tissue, drug and dose fixed
        if r in ("cold_cell", "cold_cold") and G.shape[1] and "__" not in arm:
            null = []
            for b in range(a.n_shuffle):
                q = permute_within_tissue(tissue, np.random.default_rng(30_000 + b), c["test"])
                S = P.copy()
                S[i, k] = predict(net, [X[0][torch.as_tensor(q, device=DEV)], *X[1:]], rc, scale).cpu().numpy()
                null.append(fast_r_within(Y, S, mask))
            res["regimes"][r]["r_within_shuffled_inference"] = float(np.mean(null))
            res["regimes"][r]["frac_lines_moved"] = float((q != np.arange(len(q)))[c["test"]].mean())
    if seed == 0 and arm != "tissue_only":              # for 06_attribution.py
        torch.save(dict(state=state["cold_cell"], scale=scale, p_gen=G.shape[1], p_drug=D.shape[1],
                        n_tissue=nt, p_dose=Q.shape[1]), a.dir / f"{arm}_f{fold}_s{seed}.pt")
    res["seconds"], res["train_seconds"] = time.time() - t0, train_s
    atomic_write(a.dir / f"{arm}_f{fold}_s{seed}.json", lambda f: f.write_text(json.dumps(res)))
    cc = res["regimes"]["cold_cell"]
    print(f"{arm:20s} fold {fold} seed {seed}: {len(hist)} epochs, {res['seconds']:.0f} s | cold_cell "
          f"r_within {cc['r_within']:.3f} rmse {cc['rmse']:.3f} | cold_drug rmse "
          f"{res['regimes']['cold_drug']['rmse']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-shuffle", type=int, default=20)
    ap.add_argument("--run-dir", default="runs")
    a = ap.parse_args()
    a.dir = OUT / a.run_dir
    a.dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    sets = [g for g in available_genomic() if g != "ploidy"]        # ploidy is a ridge-only control
    if "snp_lm_fixed" not in sets:
        print("NOTE: snp_lm_fixed is missing; run 02_embed.py snps, then rerun this script")
    arms = a.arms or ["tissue_only"] + sets + [f"{g}__shuf" for g in SHUFFLED if g in sets]
    Y, cells, treat = load()
    todo = [(s, f, arm) for s in a.seeds for f in a.folds for arm in arms
            if not (a.dir / f"{arm}_f{f}_s{s}.json").exists()]      # seed 0 completes across all arms first
    print(f"{len(todo)} runs to do on {DEV}", flush=True)
    for s, f, arm in todo:
        train_run(arm, f, s, Y, cells, treat, a)
