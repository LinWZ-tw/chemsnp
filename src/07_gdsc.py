"""Replication of the v6 ridge analysis in GDSC, an independent drug screen.

Question: on unseen cell lines, do SNP features improve prediction beyond tissue, in other lines and another assay?
Same ridge code, feature sets, shuffle test and decision thresholds as the PRISM analysis. Differences:
  folds      five-fold cross-validation repeated five times. One partition detected a true gain of 0.10 in only 43% of
             simulations on scrambled data, five in all of them (gdsc_power.py). Fixed before any real result was seen
  response   published AUC of release 8.5, one column per drug and screen (GDSC1, GDSC2); there is no dose axis
  tissue     DepMap Oncotree lineage for every line (GDSC includes blood cancers, the PRISM set does not)
  models     ridge only: the neural model failed its positive control in PRISM
Analyses:
  new  PRIMARY    GDSC lines that are not in, or from the same donor as, the 346 PRISM lines
  all  secondary  every GDSC line; larger, but it includes the PRISM lines
Extra check, not part of the rule: rs1800566 (NQO1) against 17-AAG, the strongest inherited association in
Menden et al. 2018. It asks whether these genotypes can show a known SNP effect at all.

Usage: python 07_gdsc.py prep            build data/v6_gdsc (about 1 GB)
       python 07_gdsc.py smoke           test on scrambled responses with planted mutation and NQO1 effects; no real result
       python 07_gdsc.py run             after 02_embed.py snps (see run_gdsc.ps1); finished folds are kept
"""
import os
os.environ.setdefault("V6_DATA", "data/v6_gdsc")
os.environ.setdefault("V6_OUT", "results/v6_gdsc")

import hashlib
import importlib
import json
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import (DATA, N_FOLDS, OUT, ROOT, _group_folds, atomic_write, evaluate, fast_r_within, genomic_features,
                    permute_within_tissue, tissue_index)

ridge, rep = importlib.import_module("03_baselines"), importlib.import_module("05_report")
PRISM = ROOT / "data/v6"
MODEL = ("51065297", "675210d17675f3517b0ce39a3c274f16")         # DepMap Public 24Q4 Model.csv: figshare id, md5
GDSC = {1: "b316e41cbc7c5294c0f52485ea2836f4", 2: "9fb8b4fa73dc57a80f0fd2ca2773b0fe"}   # release 8.5 (Oct 2023), md5
# the PRISM control drugs that GDSC also tested, under their GDSC names
CONTROLS = ("Dabrafenib", "PLX-4720", "AZ628", "Trametinib", "Selumetinib", "PD0325901", "Nutlin-3a (-)",
            "Alpelisib", "Taselisib", "Pictilisib")
SETS = ("snp_lm_fixed", "geno_pc", "mutations", "ploidy")
MIN_LINES, SEED = 100, 2026
REPEATS = 5                                                       # five-fold partitions; chosen by gdsc_power.py


# ---------------------------------------------------------------- data
def prep():
    prepare = importlib.import_module("01_prepare_data")          # needs rdkit and anndata (base environment)
    DATA.mkdir(parents=True, exist_ok=True)
    g = []
    for k, md5 in GDSC.items():
        f = ROOT / f"data/GDSC/release_8.5/GDSC{k}_fitted_dose_response_27Oct23.csv"
        if hashlib.md5(f.read_bytes()).hexdigest() != md5:
            sys.exit(f"checksum mismatch: download {f.name} again")
        g.append(pd.read_csv(f, usecols=["DATASET", "COSMIC_ID", "SANGER_MODEL_ID", "DRUG_ID", "DRUG_NAME", "AUC"]))
    g = pd.concat(g)
    f = DATA / "Model_24Q4.csv"
    if not f.exists():
        urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{MODEL[0]}", f)
    if hashlib.md5(f.read_bytes()).hexdigest() != MODEL[1]:
        sys.exit(f"checksum mismatch: delete {f} and rerun")
    model = pd.read_csv(f)

    # ---- cell lines: PRISM lines first, in their original order
    old = pd.read_csv(PRISM / "cells.csv")
    c = pd.DataFrame({"cosmic_id": g.COSMIC_ID.unique()})
    c["in_prism"] = c.cosmic_id.isin(old.cosmic_id)
    rank = {k: i for i, k in enumerate(old.cosmic_id)}
    c["rank"] = c.cosmic_id.map(rank).fillna(len(old))
    c = c.sort_values(["rank", "cosmic_id"]).drop(columns="rank")
    sanger = c.cosmic_id.map(g.drop_duplicates("COSMIC_ID").set_index("COSMIC_ID").SANGER_MODEL_ID)
    by_sanger, by_cosmic = (model.dropna(subset=[k]).drop_duplicates(k).set_index(k).ModelID
                            for k in ("SangerModelID", "COSMICID"))
    c["depmap_id"] = c.cosmic_id.map(old.set_index("cosmic_id").depmap_id).fillna(
        sanger.map(by_sanger)).fillna(c.cosmic_id.map(by_cosmic))
    info = model.set_index("ModelID")
    c["primary_tissue"], c["patient"] = c.depmap_id.map(info.OncotreeLineage), c.depmap_id.map(info.PatientID)
    c["ccle_name"] = c.depmap_id.map(info.CCLEName)
    n0 = len(c)
    c = c[c.primary_tissue.notna()]
    print(f"{n0} GDSC lines; {n0 - len(c)} without a DepMap lineage dropped")
    has = c.cosmic_id.map(lambda k: (prepare.RAW / f"{k}_complexGenotypes.csv.gz").exists())
    print(f"{(~has).sum()} lines without a genotype file dropped")
    c = c[has].drop_duplicates("depmap_id").reset_index(drop=True)

    # ---- genotypes, on the PRISM probe list so that the SNP embeddings are comparable
    snp = pd.read_csv(PRISM / "snps.csv.gz")
    snp.to_csv(DATA / "snps.csv.gz", index=False)
    index = pd.Index(snp["Probe.Set.ID"])
    Gp, cov_p = np.load(PRISM / "dosage.npy", mmap_mode="r"), np.load(PRISM / "cell_ploidy.npy")
    G, cov, bad, t0 = np.full((len(c), len(index)), 3, np.uint8), np.zeros((len(c), 3), np.float32), [], time.time()
    for i, (cid, known) in enumerate(zip(c.cosmic_id, c.in_prism)):
        if known:
            G[i], cov[i] = Gp[rank[cid]], cov_p[rank[cid]]
            continue
        G[i], cov[i], found = prepare.encode(prepare.read_genotype(prepare.RAW / f"{cid}_complexGenotypes.csv.gz"), index)
        if found < 0.85:
            print(f"  {cid}: only {found:.0%} of probes, dropped")
            bad.append(i)
        if i % 50 == 0:
            print(f"  genotypes {i}/{len(c)}  {time.time() - t0:.0f} s", flush=True)
    keep = np.setdiff1d(np.arange(len(c)), bad)
    c, cov = c.iloc[keep].reset_index(drop=True), cov[keep]
    if bad:
        G = G[keep]
    np.save(DATA / "cell_ploidy.npy", cov)

    # ---- donors: same genotype or same DepMap patient
    K, m = prepare.relatedness(G)
    np.save(DATA / "cell_geno_pc.npy", K)
    d = np.sqrt(np.diag(K))
    R = K / np.outer(d, d)
    print(f"GRM from {m} SNPs; pairwise correlations just above and below the donor threshold {prepare.DONOR_R}:")
    r = np.sort(R[np.triu_indices(len(c), 1)])
    j = np.searchsorted(r, prepare.DONOR_R)
    print("  below", r[max(0, j - 5):j].round(2), "above", r[j:j + 5].round(2), f"({len(r) - j} pairs above)")
    p = pd.factorize(c.patient.fillna("line " + c.cosmic_id.astype(str)))[0]
    c["donor_group"] = connected_components(coo_matrix((R > prepare.DONOR_R) | (p[:, None] == p[None])), directed=False)[1]
    # the second test also covers the PRISM lines that this GDSC release does not contain
    c["new"] = ~(c.donor_group.isin(c.donor_group[c.in_prism]) | c.depmap_id.isin(old.depmap_id)
                 | c.patient.isin(info.PatientID.reindex(old.depmap_id).dropna()))
    print(f"{len(c)} lines: {c.in_prism.sum()} PRISM, {c.new.sum()} new, "
          f"{(~c.in_prism & ~c.new).sum()} other lines from a PRISM donor")

    # ---- response
    y = g.groupby(["DATASET", "DRUG_ID", "COSMIC_ID"]).AUC.mean().unstack("COSMIC_ID").reindex(columns=c.cosmic_id)
    names = g.drop_duplicates(["DATASET", "DRUG_ID"]).set_index(["DATASET", "DRUG_ID"]).DRUG_NAME
    t = y.index.to_frame(index=False)
    t["name"] = names.reindex(y.index).fillna("id " + t.DRUG_ID.astype(str).set_axis(y.index)).values
    t["control"] = t.name.isin(CONTROLS)
    missing = set(CONTROLS) - set(t.name)
    if missing:
        sys.exit(f"control drugs not found: {missing}")
    np.savez_compressed(DATA / "response.npz", Y=y.to_numpy(np.float32).T)
    t.to_csv(DATA / "treatments.csv", index=False)
    print(f"{len(t)} drug columns, {t.name.nunique()} drugs, {t.control.sum()} control columns")

    prepare.mutations(c)
    # the SNP embedding of the PRISM lines is reused: same model, probes and genotypes
    E = np.full((len(c), 768), np.nan, np.float32)
    src = c.cosmic_id[c.in_prism].map(rank).values
    E[c.in_prism.values] = np.load(PRISM / "cell_snp_lm_fixed.npy")[src]
    (DATA / "cell_snp_lm_fixed.npy").unlink(missing_ok=True)      # the line list may have changed: never reuse by position
    np.save(DATA / "snp_lm_fixed_partial.npy", E)
    np.save(DATA / "dosage.npy", G)
    c.to_csv(DATA / "cells.csv", index=False)                     # last: marks the step as complete


# ---------------------------------------------------------------- one fold
def run_fold(fold, Y, cells, treat, sub, sets, n_perm):
    """Rows of Y, cells: the analysed lines; sub: their positions among all GDSC lines.

    Folds 0-4 are the first five-fold partition, 5-9 the second (new random partition), and so on."""
    rep_, k = divmod(fold, N_FOLDS)
    cf = _group_folds(cells.donor_group.values, SEED + rep_, cells.primary_tissue.values)
    test, val = cf == k, cf == (k + 1) % N_FOLDS
    train = ~(test | val)
    tr, va, te = np.where(train)[0], np.where(val)[0], np.where(test)[0]
    obs, tissue, ctl = ~np.isnan(Y), cells.primary_tissue.values, treat.control.values
    n, gm = obs[tr].sum(0), np.nanmean(Y[tr])
    mu = (np.nansum(Y[tr], 0) + gm) / (n + 1)
    R = np.nan_to_num(Y[tr] - mu)
    group = np.unique(treat.name.values, return_inverse=True)[1]  # penalties are tuned per drug
    mask = test[:, None] & obs
    in_train = np.zeros(N_ALL, bool)
    in_train[sub[tr]] = True
    rows, null = [], []

    def predict(kernels):
        P = np.array(np.broadcast_to(mu, Y.shape), np.float64)
        P[te] += ridge.fit_cell(kernels, R, Y[va], mu, obs[va], group, tr, va, te)
        return P

    def score(model, P):
        rows.append(dict(model=model, fold=fold, regime="cold_cell", **evaluate(Y, P, mask, ctl)))

    ti, nt = tissue_index(tissue, train)
    onehot = np.eye(nt)[ti]
    onehot[ti == 0] = 0
    Kt = onehot @ onehot.T
    Kt /= np.mean(np.diag(Kt)[tr])
    score("drug_mean", predict([]))
    score("ridge_tissue", predict([Kt]))
    for s in sets:
        t0 = time.time()
        X = genomic_features(s, in_train)[sub].astype(np.float64)
        Kg = X @ X.T
        Kg /= np.mean(np.diag(Kg)[tr])
        score(f"ridge_tissue+{s}", predict([Kt + a * Kg for a in ridge.WEIGHTS]))
        for i in range(n_perm):                                   # permutation i is the same shuffle in every fold
            q = permute_within_tissue(tissue, np.random.default_rng(10_000 + i))
            P = predict([Kt + a * Kg[np.ix_(q, q)] for a in ridge.WEIGHTS])
            null.append({"set": s, "fold": fold, "perm": i, "cold_cell|r_within": fast_r_within(Y, P, mask),
                         "cold_cell|r_controls": fast_r_within(Y, P, mask & ctl)})
        print(f"  fold {fold} {s}: {time.time() - t0:.0f} s", flush=True)
    return rows, null


def plant(Y, treat, size):
    """Add a mutation effect of `size` SD to each control drug: TP53 for MDM2, PIK3CA for PI3K, BRAF for the rest."""
    cols = pd.read_csv(DATA / "mutation_columns.csv").feature.tolist()
    M = np.nan_to_num(np.load(DATA / "cell_mutations.npy"))
    gene = np.where(treat.name.str.startswith("Nutlin"), "TP53_Hotspot",
                    np.where(treat.name.isin(CONTROLS[-3:]), "PIK3CA_Hotspot", "BRAF_Hotspot"))
    X = M[:, [cols.index(g) for g in gene]] * treat.control.values
    return (Y - size * np.nanstd(Y, 0) * X).astype(np.float32)


# ---------------------------------------------------------------- decision, same rule as 05_report.py
def decide(C):
    C = C[C.family == "ridge"]
    hit = C[C.signal]
    complete = all(((C.set == s) & (C.folds == REPEATS * N_FOLDS) & C.p_null.notna()).sum() == len(rep.MIN_EFFECT)
                   for s in rep.PRIMARY)
    sens = bool(((hit.set == "mutations") & (hit.endpoint == "r_controls")).any())
    if not complete:
        verdict = "incomplete: some planned runs are missing, do not interpret"
    elif hit.set.isin(rep.SNP_SETS).any():
        verdict = "SNP features carry signal beyond tissue"
    elif sens:
        verdict = "SNP features add nothing detectable, although known mutation signal was detected"
    else:
        verdict = "uninterpretable: even known mutation signal was not detected"
    return dict(complete=complete, assay_sensitivity=sens, verdict=verdict,
                passing=hit[["set", "endpoint"]].to_dict("records"))


def analyse(name, Y, cells, treat, sub, sets, n_perm, out):
    out.mkdir(parents=True, exist_ok=True)
    ok = (~np.isnan(Y[sub])).sum(0) >= MIN_LINES
    y, c, t = Y[sub][:, ok].astype(np.float64), cells.iloc[sub].reset_index(drop=True), treat[ok].reset_index(drop=True)
    head = (f"{len(c)} lines, {t.name.nunique()} drugs in {len(t)} columns, "
            f"{t.name[t.control].nunique()} control drugs in {t.control.sum()} columns")
    print(f"== {name}: {head}", flush=True)
    data = hashlib.md5(y.tobytes() + t.control.values.tobytes() + pd.util.hash_pandas_object(c).values.tobytes())
    for s in sets:
        data.update((DATA / f"cell_{s}.npy").read_bytes())
    rows, null = [], []
    for f in range(REPEATS * N_FOLDS):
        part = out / f"fold{f}.json"
        want = dict(sets=list(sets), n_perm=n_perm, data=data.hexdigest())   # changed inputs are never mixed
        res = json.loads(part.read_text()) if part.exists() else {}
        if res.get("settings") != want:
            r, z = run_fold(f, y, c, t, sub, sets, n_perm)
            res = dict(settings=want, rows=r, null=z)
            atomic_write(part, lambda p: p.write_text(json.dumps(res)))
        rows += res["rows"]
        null += res["null"]
    df, null = pd.DataFrame(rows), pd.DataFrame(null)
    T = rep.run_tests(df, null)
    gate = decide(T)
    df.to_csv(out / "per_fold.csv", index=False)
    null.to_csv(out / "ridge_null.csv", index=False)
    T.to_csv(out / "tests.csv", index=False)
    (out / "gate.json").write_text(json.dumps(gate, indent=1))
    rep.OUT = out
    rep.plot(T)
    m = df.groupby("model")[["r_within", "r_controls", "r_pooled", "rmse"]].mean().round(3)
    show = T[["endpoint", "set", "folds", "delta", "lo", "hi", "p", "p_holm", "p_null", "signal"]].round(4)
    text = "\n".join([f"# GDSC replication: {name}", "", f"**Verdict:** {gate['verdict']}", "", head, "", "```",
                      m.to_string(), "", show.to_string(index=False), "```"])
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return gate


def nqo1_alleles():
    """Copies per line of the rs1800566 loss-of-function allele (T; A on the forward strand), NaN if missing."""
    snp = pd.read_csv(DATA / "snps.csv.gz")
    j = int(np.where(snp["Probe.Set.ID"] == "SNP_A-2252005")[0][0])
    d = np.load(DATA / "dosage.npy", mmap_mode="r")[:, j].astype(float)
    d[d == 3] = np.nan
    if snp["Allele.B"][j] not in "AT":
        d = 2 - d
    return d


def nqo1(Y, cells, treat, out):
    """Additive effect of the NQO1 loss-of-function allele on 17-AAG AUC, adjusted for tissue."""
    d, rows = nqo1_alleles(), []
    for k in np.where(treat.name == "Tanespimycin")[0]:
        for name, sub in (("new", cells.new.values), ("all", np.ones(len(cells), bool))):
            ok = sub & ~np.isnan(d) & ~np.isnan(Y[:, k])
            X = np.c_[d[ok], pd.get_dummies(cells.primary_tissue[ok]).to_numpy(float)]
            b, _, rank, _ = np.linalg.lstsq(X, Y[ok, k], rcond=None)
            df = ok.sum() - rank
            se = np.sqrt(((Y[ok, k] - X @ b) ** 2).sum() / df * np.linalg.pinv(X.T @ X)[0, 0])
            rows.append(dict(screen=treat.DATASET[k], lines=name, n=int(ok.sum()), effect_per_allele=b[0], se=se,
                             p=2 * stats.t.sf(abs(b[0] / se), df), expected="positive (more resistant)"))
    R = pd.DataFrame(rows)
    R.to_csv(out / "nqo1_17aag.csv", index=False)
    print(R.to_string(index=False), flush=True)
    return R


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "prep":
        prep()
        sys.exit()
    if mode not in ("smoke", "run"):
        sys.exit(__doc__)
    Y = np.load(DATA / "response.npz")["Y"]
    cells, treat = pd.read_csv(DATA / "cells.csv"), pd.read_csv(DATA / "treatments.csv")
    N_ALL, new = len(cells), np.where(cells.new)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        rng = np.random.default_rng(0)
        Y = Y[rng.permutation(len(Y))]                            # no line keeps its own responses
        Y = plant(Y, treat, 1.5)
        aag = (treat.name == "Tanespimycin").values
        Y[:, aag] += 0.1 * np.nan_to_num(nqo1_alleles())[:, None].astype(np.float32)
        gate = analyse("smoke (scrambled data)", Y, cells, treat, new, ("geno_pc", "mutations"), 20, OUT / "smoke")
        good = gate["passing"] and all(p["set"] == "mutations" for p in gate["passing"])
        effect = nqo1(Y, cells, treat, OUT / "smoke").effect_per_allele
        good = good and len(effect) and (abs(effect - 0.1) < 0.04).all()
        sys.exit(0 if good else "smoke test FAILED: expected the planted mutation and NQO1 effects, and no others")
    need = [s for s in SETS if not (DATA / f"cell_{s}.npy").exists()]
    if need:
        sys.exit(f"missing features {need}: use run_gdsc.ps1")
    analyse("new lines (primary)", Y, cells, treat, new, SETS, 200, OUT / "new")
    analyse("all lines (secondary)", Y, cells, treat, np.arange(N_ALL), SETS, 200, OUT / "all")
    nqo1(Y, cells, treat, OUT)
