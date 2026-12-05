"""Recompute language-model embeddings (GPU env: needs CUDA and transformers>=5).

drugs  MoLFormer, one vector per compound with no padding in the mean. The original averaged over
       padding tokens, so a compound's vector changed with its batch (and hence with its dose).
snps   SNP language model on corrected genotypes with all 22 layers (the original used 12); resumable.
       Tokenizer, chunking and pooling match src/extract_ibm_embeddings.py.
Usage: python 02_embed.py drugs | snps | smoke      (smoke embeds one line and saves nothing)
"""
import json
import pickle
import sys
import time
import types

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer, ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from common import DATA, ROOT, atomic_write

MODEL_ID, L = "ibm-research/biomed.dna.snp.modernbert.113m.v1", 512
LIB = ROOT / "biomed-multi-omic"


def drugs():
    smiles = pd.read_csv(DATA / "treatments.csv").drop_duplicates("smiles_idx").sort_values("smiles_idx").smiles
    mid = "ibm-research/MoLFormer-XL-both-10pct"
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    net = AutoModel.from_pretrained(mid, trust_remote_code=True, deterministic_eval=True).cuda().eval()
    E = []
    with torch.no_grad():
        for s in smiles:                                # one at a time: no padding can enter the mean
            h = net(**tok(s, return_tensors="pt", truncation=True).to("cuda")).last_hidden_state
            E.append(h.mean(1)[0].float().cpu().numpy())
    E = np.array(E, np.float32)
    if not np.isfinite(E).all():
        sys.exit("non-finite MoLFormer embeddings")
    np.save(DATA / "drug_molformer.npy", E)
    print("MoLFormer embeddings", E.shape)


class _Stub:
    """Stands in for training-config classes pickled in the checkpoint; only the weights are used."""
    def __new__(cls, *a, **k):
        return object.__new__(cls)

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("torch", "collections", "numpy", "builtins", "_codecs"):
            return super().find_class(module, name)
        return type(name, (_Stub,), {})


WeightsOnlyPickle = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, __name__="pickle")


def load_snp_model():
    with open(hf_hub_download(MODEL_ID, "config.json")) as fh:
        cfg = json.load(fh)
    ckpt = torch.load(hf_hub_download(MODEL_ID, "last.ckpt"), map_location="cpu", weights_only=False,
                      pickle_module=WeightsOnlyPickle)
    p, new = "model.scmodernbert.", {}
    for k, v in ckpt["state_dict"].items():
        if k == p + "embeddings.dna_chunks_embeddings.weight":
            new["embeddings.tok_embeddings.weight"] = v
        elif k == p + "embeddings.LayerNorm.weight":    # the HF module has no bias term here
            new["embeddings.norm.weight"] = v
        elif k.startswith((p + "layers.", p + "final_norm.")):
            new[k[len(p):]] = v
    # config.json says 12 layers but the checkpoint holds 22; the original extraction trusted the
    # config and dropped the last 10 layers (its log reads "Unexpected: 61")
    depth = 1 + max(int(k.split(".")[1]) for k in new if k.startswith("layers."))
    cfg.update(model_type="modernbert", vocab_size=4096, pad_token_id=0, num_hidden_layers=depth)
    if "hidden_activation" in cfg:
        cfg["hidden_act"] = cfg.pop("hidden_activation")
    net = ModernBertModel(ModernBertConfig.from_dict(cfg))
    net.load_state_dict(new, strict=True)
    print(f"SNP model: {depth} layers, all weights loaded", flush=True)
    return net


def snps(smoke=False):
    # not AutoTokenizer: in transformers 5 it applies BERT word rules here and turns every chunk into one [UNK]
    tok = PreTrainedTokenizerFast.from_pretrained(str(LIB / "bmfm_targets/tokenization/pretrained/snp2vec_tokenizer"))
    probe = tok("ACGTTGCANGGATATTC" * 30)["input_ids"]
    if len(probe) < 50 or probe.count(tok.unk_token_id) > 2:
        sys.exit("SNP tokenizer is not reading the sequence")
    net = load_snp_model().cuda().eval()
    G = np.load(DATA / "dosage.npy", mmap_mode="r")
    snp = pd.read_csv(DATA / "snps.csv.gz")
    A, B = (snp[c].astype(str).to_numpy("U1") for c in ("Allele.A", "Allele.B"))
    part = DATA / "snp_lm_fixed_partial.npy"
    E = np.load(part) if part.exists() else np.full((len(G), 768), np.nan, np.float32)
    for i in range(len(G)):
        if not np.isnan(E[i, 0]):
            continue
        t0 = time.time()
        g = np.asarray(G[i])
        seq = "".join(np.where(g == 0, A, np.where(g == 2, B, "N")))   # het and missing -> N
        out = []
        with torch.no_grad():
            for j in range(0, len(seq), L):
                x = tok(seq[j:j + L], return_tensors="pt", truncation=True, max_length=L).to("cuda")
                x.pop("token_type_ids", None)
                out.append(net(**x).last_hidden_state.mean(1))
        E[i] = torch.cat(out).mean(0).float().cpu().numpy()
        dt = time.time() - t0
        if smoke:
            print(f"smoke ok: {dt:.1f} s/line, about {dt * len(G) / 3600:.1f} h in total", E[i, :3])
            return
        if i % 10 == 9:
            atomic_write(part, lambda f: np.save(f, E))
            print(f"{i + 1}/{len(G)}  {dt:.1f} s/line", flush=True)
    if not np.isfinite(E).all() or len(np.unique(E.round(5), axis=0)) < len(E):
        sys.exit("SNP embeddings are non-finite or identical between lines; not saved")
    atomic_write(DATA / "cell_snp_lm_fixed.npy", lambda f: np.save(f, E))
    part.unlink(missing_ok=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        sys.exit("CUDA required")
    {"drugs": drugs, "snps": snps, "smoke": lambda: snps(smoke=True)}[sys.argv[1]]()
