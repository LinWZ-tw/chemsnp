"""Build clean inputs in data/v6 (CPU, base conda env: needs rdkit and anndata).

Fixes relative to the original pipeline:
  * genotypes: 0/1/2 dosage from BOTH allele copy numbers. COSMIC_genotypes.h5ad stores only
    B-allele copies (0-14), which the original encoder read as if they were 0/1/2.
  * mutation features from DepMap, matched on DepMap ID.
  * donor groups and compound groups for leak-free splitting.
"""
import hashlib
import sys
import time
import urllib.request

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem.SaltRemover import SaltRemover
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import DATA, ROOT

RDLogger.DisableLog("rdApp.*")
RAW = ROOT / "data" / "COSMIC_genotypes" / "genotypes"
DONOR_R = 0.80   # genotype correlation above which two lines count as one donor; check the printed gap
# DepMap Public 24Q4 on figshare (file id, md5)
DEPMAP = {"Hotspot": ("51065750", "a5aeb1deef897ead3c955c372148d840"),
          "Damaging": ("51065747", "cb20fdbe1cf3b9b0d8ed4f53e1f399b6")}
SUPPRESSORS = """TP53 RB1 PTEN CDKN2A APC SMAD4 STK11 KEAP1 NF1 NF2 VHL BRCA1 BRCA2 ATM ARID1A ARID1B
ARID2 SMARCA4 SMARCB1 PBRM1 BAP1 SETD2 KMT2C KMT2D KDM6A CREBBP EP300 FBXW7 RNF43 AXIN1 TSC1 TSC2
MSH2 MSH6 MLH1 PMS2 POLE CDH1 PIK3R1 TGFBR2 ACVR2A MAP2K4 MAP3K1 NOTCH1 NOTCH2 FAT1 LATS1 LATS2
PTCH1 CASP8 B2M ATRX DAXX MEN1 CHEK2 PALB2 STAG2 ASXL1 TET2 DNMT3A""".split()


def response():
    a = ad.read_h5ad(ROOT / "data/PRISM_emb_secondary.h5ad")
    np.savez_compressed(DATA / "response.npz", Y=np.asarray(a.X, np.float32))
    np.save(DATA / "cell_snp_lm_old.npy", np.asarray(a.obsm["snp_emb"], np.float32))
    cells = pd.DataFrame({"depmap_id": a.obs_names, "cosmic_id": a.obs.COSMIC_ID.astype(int).values,
                          "ccle_name": a.obs.ccle_name.astype(str).values,
                          "primary_tissue": a.obs.primary_tissue.astype(str).values})
    v = a.var
    treat = pd.DataFrame({"treatment_id": a.var_names, "broad_id": v.broad_id.astype(str).values,
                          "name": v.name.astype(str).values, "dose": v.dose.astype(float).values,
                          "smiles": [next(x.strip() for x in str(s).split(",") if x.strip()) for s in v.smiles]})
    return cells, treat


def compounds(treat):
    strip, gen = SaltRemover(), rfg.GetMorganGenerator(radius=2, fpSize=2048)
    uniq = treat.smiles.drop_duplicates().reset_index(drop=True)
    key, fp = [], []
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        if m is None:
            sys.exit(f"unparseable SMILES: {s}")
        m = strip.StripMol(m, dontRemoveEverything=True)
        key.append(Chem.MolToInchiKey(m)[:14])
        fp.append(gen.GetFingerprintAsNumPy(m))
    treat["smiles_idx"] = treat.smiles.map({s: i for i, s in enumerate(uniq)})
    # one group = connected set of names and skeletons (merges salts, stereoisomers, re-screens)
    n = pd.factorize(treat.name)[0]
    sk = pd.factorize(np.array(key)[treat.smiles_idx])[0]
    N = n.max() + 1
    S = N + sk.max() + 1
    graph = coo_matrix((np.ones(len(n)), (n, N + sk)), (S, S))
    treat["compound_group"] = connected_components(graph, directed=False)[1][n]
    np.save(DATA / "drug_morgan.npy", np.array(fp, np.uint8))
    print(f"{len(treat)} treatments, {treat.name.nunique()} names, "
          f"{treat.compound_group.nunique()} compound groups", flush=True)


def read_genotype(path, tries=4):
    cols = ["ncopies.A", "ncopies.B", "Probe.Set.ID", "Allele.A", "Allele.B", "chr_b37"]
    for k in range(tries):
        try:
            x = pd.read_csv(path, usecols=cols)
            return x.dropna(subset=["Allele.A", "Allele.B"]).drop_duplicates("Probe.Set.ID")
        except (OSError, EOFError):                     # Google Drive occasionally fails a read
            if k == tries - 1:
                raise
            time.sleep(5)


def encode(x, index):
    """One line: 0/1/2 B-allele dosage aligned to `index` (3 = missing), ploidy covariates, share of probes found."""
    g = np.full(len(index), 3, np.uint8)
    # align by probe: some lines have a slightly smaller probe set, and NUGC4 is truncated
    # at chr17 in the COSMIC archive itself. Absent probes stay missing (3), not 0.
    pos = index.get_indexer(x["Probe.Set.ID"])
    x, pos = x[pos >= 0], pos[pos >= 0]
    A, B = x["ncopies.A"].values, x["ncopies.B"].values
    ok = (A + B) > 0                                    # NaN and homozygous deletion -> missing
    g[pos[ok]] = np.where(B[ok] == 0, 0, np.where(A[ok] == 0, 2, 1))
    tot = (A + B)[ok]
    return g, [tot.mean(), tot.std(), (g == 1).sum() / ok.sum()], len(x) / len(index)


def relatedness(G):
    """Genetic relationship matrix from common SNPs, and the number of SNPs used."""
    n = len(G)
    K, m = np.zeros((n, n)), 0
    for s in range(0, G.shape[1], 50000):
        g = np.array(G[:, s:s + 50000], np.float32)
        g[g == 3] = np.nan
        miss = np.isnan(g).mean(0)
        g = g[:, miss < .05]
        p = np.nanmean(g, 0) / 2
        keep = (p > .05) & (p < .95)
        g, p = g[:, keep], p[keep]
        z = np.nan_to_num((g - 2 * p) / np.sqrt(2 * p * (1 - p)))
        K += z @ z.T
        m += z.shape[1]
    return K / m, m


def genotypes(cells):
    """0/1/2 B-allele dosage, 3 = missing; plus per-line ploidy covariates and donor groups."""
    f = DATA / "dosage.npy"
    if not f.exists():
        G, cov, ref, index = None, [], None, None
        for i, cid in enumerate(cells.cosmic_id):
            x = read_genotype(RAW / f"{cid}_complexGenotypes.csv.gz")
            if ref is None:
                ref = x[["Probe.Set.ID", "Allele.A", "Allele.B", "chr_b37"]]
                index = pd.Index(ref["Probe.Set.ID"])
                G = np.full((len(cells), len(x)), 3, np.uint8)
            G[i], c, found = encode(x, index)
            if found < 0.85:
                sys.exit(f"{cid}: only {found:.0%} of probes")
            if found < 0.99:
                print(f"  WARNING {cells.ccle_name[i]}: {1 - found:.0%} of probes absent", flush=True)
            cov.append(c)
            if i % 50 == 0:
                print(f"  genotypes {i}/{len(cells)}", flush=True)
        ref.to_csv(DATA / "snps.csv.gz", index=False)
        np.save(DATA / "cell_ploidy.npy", np.array(cov, np.float32))
        np.save(f, G)
    G = np.load(f, mmap_mode="r")
    n = len(cells)
    K, m = relatedness(G)
    np.save(DATA / "cell_geno_pc.npy", K)
    d = np.sqrt(np.diag(K))
    R = K / np.outer(d, d)
    top = np.sort(R[np.triu_indices(n, 1)])[::-1]
    print(f"GRM from {m} SNPs; top pairwise correlations:", top[:30].round(2))
    cells["donor_group"] = connected_components(coo_matrix(R > DONOR_R), directed=False)[1]
    for _, g in cells.groupby("donor_group"):
        if len(g) > 1:
            print("  same donor:", ", ".join(g.ccle_name))
    # what does the original SNP embedding actually encode?
    E = np.load(DATA / "cell_snp_lm_old.npy").astype(float)
    U, s_, _ = np.linalg.svd(E - E.mean(0), full_matrices=False)
    print(f"original SNP embedding: PC1 holds {s_[0] ** 2 / (s_ ** 2).sum():.0%} of variance")
    c = np.load(DATA / "cell_ploidy.npy")
    for j, lab in enumerate(["mean copy number", "copy-number SD", "heterozygosity"]):
        print(f"  |r| of PC1 with {lab}: {abs(np.corrcoef(U[:, 0], c[:, j])[0, 1]):.3f}")


def mutations(cells):
    parts = []
    for kind, (fid, md5) in DEPMAP.items():
        f = ROOT / f"data/v6/OmicsSomaticMutationsMatrix{kind}_24Q4.csv"
        if not f.exists():
            print("downloading", f.name, flush=True)
            urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{fid}", f)
        if hashlib.md5(f.read_bytes()).hexdigest() != md5:
            sys.exit(f"checksum mismatch: delete {f} and rerun")
        x = pd.read_csv(f, index_col=0)
        x.columns = [c.split(" ")[0] for c in x.columns]
        if kind == "Damaging":
            x = x[[g for g in SUPPRESSORS if g in x.columns]]
        parts.append((x > 0).astype(np.float32).add_suffix(f"_{kind}").reindex(cells.depmap_id))
    M = pd.concat(parts, axis=1)
    pd.Series(M.columns, name="feature").to_csv(DATA / "mutation_columns.csv", index=False)
    np.save(DATA / "cell_mutations.npy", M.to_numpy(np.float32))
    print(f"mutations: {M.shape[1]} features; {int(M.isna().all(axis=1).sum())} of {len(cells)} "
          "lines absent from DepMap omics")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    cells, treat = response()
    compounds(treat)
    treat.to_csv(DATA / "treatments.csv", index=False)
    genotypes(cells)
    cells.to_csv(DATA / "cells.csv", index=False)
    mutations(cells)
