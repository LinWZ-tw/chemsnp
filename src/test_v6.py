"""Checks for the errors found in the original pipeline. Run after 01_prepare_data.py: pytest test_v6.py"""
import numpy as np
import pytest
import torch

from common import (DATA, N_FOLDS, REGIMES, evaluate, genomic_features, load, make_split,
                    permute_within_tissue, tissue_index)
from model import FusionModel


@pytest.fixture(scope="module")
def data():
    return load()


@pytest.mark.parametrize("fold", range(N_FOLDS))
def test_no_leakage(data, fold):
    Y, cells, treat = data
    m, c, d = make_split(cells, treat, fold)
    donor, comp = cells.donor_group.values, treat.compound_group.values
    for p, q in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(donor[c[p]]) & set(donor[c[q]])
        assert not set(comp[d[p]]) & set(comp[d[q]])
        assert not set(treat.name[d[p]]) & set(treat.name[d[q]])
    blocks = [m["train"]] + [m[r, p] for r in REGIMES for p in ("val", "test")]
    assert np.sum(blocks, axis=0).max() == 1                     # no pair is used twice
    assert not m["train"][:, d["test"]].any() and not m["train"][c["test"]].any()
    # a warm test pair has no dose of the same compound in training
    i, k = np.where(m["warm", "test"])
    for a, b in list(zip(i, k))[::5000]:
        assert not m["train"][a, comp == comp[b]].any()
    assert 0.15 < c["test"].mean() < 0.25 and 0.15 < d["test"].mean() < 0.25


def test_every_cell_and_compound_tested_once(data):
    _, cells, treat = data
    s = [make_split(cells, treat, f) for f in range(N_FOLDS)]
    assert (sum(x[1]["test"].astype(int) for x in s) == 1).all()
    assert (sum(x[2]["test"].astype(int) for x in s) == 1).all()


def test_genotypes_are_dosages():
    assert set(np.unique(np.load(DATA / "dosage.npy", mmap_mode="r")[:20])) <= {0, 1, 2, 3}


@pytest.mark.parametrize("name", ["snp_lm_old", "snp_lm_fixed"])
def test_snp_embeddings_differ_between_lines(name):
    f = DATA / f"cell_{name}.npy"
    if not f.exists():
        pytest.skip("not computed yet")
    X = np.load(f)
    assert np.isfinite(X).all() and len(np.unique(X.round(5), axis=0)) == len(X)


def test_one_embedding_per_compound(data):
    _, _, treat = data
    assert len(np.load(DATA / "drug_molformer.npy")) == treat.smiles.nunique()


def test_geno_pc_uses_training_cells_only(data):
    """Changing a test line's genotype must not move any training line's features."""
    _, cells, treat = data
    _, c, _ = make_split(cells, treat, 0)
    X = genomic_features("geno_pc", c["train"])
    assert np.isfinite(X).all() and np.allclose(X[c["train"]].mean(0), 0, atol=1e-3)
    K, orig = np.load(DATA / "cell_geno_pc.npy"), np.load
    i = np.where(c["test"])[0][0]
    K[i], K[:, i] = 0, 0
    np.load = lambda *a, **k: K
    try:
        X2 = genomic_features("geno_pc", c["train"])
    finally:
        np.load = orig
    assert np.allclose(X[c["train"]], X2[c["train"]], atol=1e-5)


def test_shuffle_stays_within_tissue(data):
    _, cells, _ = data
    t = cells.primary_tissue.values
    q = permute_within_tissue(t, np.random.default_rng(0))
    assert (t[q] == t).all() and sorted(q) == list(range(len(t)))
    n = cells.primary_tissue.map(cells.primary_tissue.value_counts()).values
    assert (q[n > 1] != np.arange(len(t))[n > 1]).all()


def test_metric_ignores_potency():
    """A perfect potency predictor has high pooled r but zero within-treatment r."""
    rng = np.random.default_rng(0)
    pot = rng.normal(size=300) * 3
    Y = pot + rng.normal(size=(60, 300))
    M = np.ones_like(Y, bool)
    e = evaluate(Y, np.broadcast_to(pot, Y.shape), M)
    assert e["r_pooled"] > 0.9 and abs(e["r_within"]) < 1e-9 and abs(e["rho_within"]) < 1e-9
    assert evaluate(Y, Y, M)["r_within"] > 0.999
    Y[rng.random(Y.shape) < .2] = np.nan                         # agrees with scipy under missing data
    P = rng.normal(size=Y.shape) + np.nan_to_num(Y)
    ref = np.mean([np.corrcoef(Y[k, j], P[k, j])[0, 1] for j in range(300) for k in [~np.isnan(Y[:, j])]])
    assert np.isclose(evaluate(Y, P, M)["r_within"], ref)


def test_attention_is_the_models_own():
    torch.manual_seed(0)
    net = FusionModel(20, 30, 5, 15, dim=32, heads=4).eval()
    x = (torch.randn(8, 20), torch.randn(8, 30), torch.randint(0, 5, (8,)), torch.randn(8, 15))
    out, W = net.attention(*x)
    with torch.no_grad():
        assert torch.allclose(out, net.encoder(net.tokens(*x)), atol=1e-5)
    assert len(W) == 2 and torch.allclose(W[0].sum(-1), torch.ones(8, 4), atol=1e-5)


def test_dose_changes_prediction():
    net = FusionModel(0, 30, 5, 15, dim=32, heads=4).eval()
    d, t = torch.randn(1, 30), torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        assert net(None, d, t, torch.zeros(1, 15)) != net(None, d, t, torch.ones(1, 15))


def test_rare_tissue_pooled(data):
    _, cells, treat = data
    _, c, _ = make_split(cells, treat, 0)
    ti, n = tissue_index(cells.primary_tissue.values, c["train"])
    assert ti.max() < n and all((ti[c["train"]] == k).sum() >= 5 for k in range(1, n))
