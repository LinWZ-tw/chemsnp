"""SNP embeddings with the CHECKPOINT'S OWN tokenizer and three ways of writing heterozygous sites.

02_embed.py used the tokenizer bundled with the library, whose token numbers do not match this checkpoint
(24 of 4096 agree; see 11_tokenizer_check.py), so `snp_lm_fixed` does not test the model as published.
  native   heterozygous -> the model's own two-allele symbol (for example A/G), as in its training data
  hap      heterozygous -> one of the two alleles at random (fixed seed per line); nothing marks the site
  n        heterozygous -> N, as before; only the tokenizer changes
Missing sites are N in all three. Chunks of 512 sites, mean over tokens, then over chunks, as before.
Writes data/<set>/cell_snp_<encoding>.npy; resumable, nothing existing is overwritten.
Usage (bulkformer env): python 12_embed_encodings.py smoke | native hap n     (V6_DATA selects the data set)
"""
import importlib
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import PreTrainedTokenizerFast

from common import DATA, atomic_write

m = importlib.import_module("02_embed")
L, BATCH = m.L, 64
tok = PreTrainedTokenizerFast(tokenizer_file=m.hf_hub_download(m.MODEL_ID, "tokenizers/dna_chunks/tokenizer.json"),
                              pad_token="[PAD]", unk_token="[UNK]")
lex = json.loads((m.LIB / "bmfm_targets/datasets/SNPdb/resources/biallele_lexicon.json").read_text(encoding="utf8"))
PAIR = {}
for a, b in ("AG", "AT", "AC", "GT", "CG", "CT"):           # the orientation that the vocabulary contains
    PAIR[a + b] = PAIR[b + a] = lex[f"{a}_{b}"]
    assert tok.convert_tokens_to_ids(lex[f"{a}_{b}"]) != tok.unk_token_id


def sequence(g, A, B, H, encoding, i):
    if encoding == "native":
        het = H
    elif encoding == "hap":
        het = np.where(np.random.default_rng(50_000 + i).random(len(g)) < 0.5, A, B)
    else:
        het = "N"
    return "".join(np.where(g == 0, A, np.where(g == 2, B, np.where(g == 1, het, "N"))))


@torch.no_grad()
def embed(net, seq, batch=BATCH):
    x = [tok(seq[j:j + L])["input_ids"] for j in range(0, len(seq), L)]
    order, out = np.argsort([len(v) for v in x]), np.zeros((len(x), 768), np.float32)
    for s in range(0, len(x), batch):
        k = order[s:s + batch]
        n = max(len(x[j]) for j in k)
        ids = torch.full((len(k), n), tok.pad_token_id)
        for r, j in enumerate(k):
            ids[r, :len(x[j])] = torch.tensor(x[j])
        mask = torch.arange(n)[None] < torch.tensor([len(x[j]) for j in k])[:, None]
        ids, mask = ids.cuda(), mask.cuda()
        h = net(input_ids=ids, attention_mask=mask.long()).last_hidden_state
        w = mask[..., None].float()
        out[k] = ((h * w).sum(1) / w.sum(1)).float().cpu().numpy()
    return out.mean(0, dtype=np.float64).astype(np.float32), np.mean([tok.unk_token_id in v for v in x])


def main(todo):
    torch.backends.cuda.matmul.allow_tf32 = False
    net = m.load_snp_model().cuda().eval()
    G, snp = np.load(DATA / "dosage.npy", mmap_mode="r"), pd.read_csv(DATA / "snps.csv.gz")
    A, B = (snp[c].astype(str).to_numpy("U1") for c in ("Allele.A", "Allele.B"))
    H = np.array([PAIR[a + b] for a, b in zip(A, B)])
    if todo == ["smoke"]:
        for e in ("native", "hap", "n"):
            s = sequence(np.asarray(G[0]), A, B, H, e, 0)
            t = time.time()
            v, unk = embed(net, s)
            dt = time.time() - t
            u, _ = embed(net, s[:L * 60], 1)
            w, _ = embed(net, s[:L * 60], 30)
            print(f"{e}: {dt:.1f} s/line, {dt * len(G) / 3600:.2f} h for {len(G)} lines, unknown tokens in {unk:.1%} of chunks, "
                  f"batched vs single {np.abs(u - w).max():.1e} (embedding SD {v.std():.2f})", s[:60], flush=True)
        return
    for e in todo:
        f, part = DATA / f"cell_snp_{e}.npy", DATA / f"snp_{e}_partial.npy"
        if f.exists():
            continue
        E = np.load(part) if part.exists() else np.full((len(G), 768), np.nan, np.float32)
        for i in range(len(G)):
            if np.isnan(E[i, 0]):
                t = time.time()
                E[i], unk = embed(net, sequence(np.asarray(G[i]), A, B, H, e, i))
                if unk:
                    sys.exit(f"{e}, line {i}: unknown tokens")
                if i % 10 == 9:
                    atomic_write(part, lambda p: np.save(p, E))
                    print(f"{e} {i + 1}/{len(G)}  {time.time() - t:.1f} s/line", flush=True)
        if not np.isfinite(E).all() or len(np.unique(E.round(6), axis=0)) < len(E):
            sys.exit(f"{e}: embeddings are non-finite or identical between lines; not saved")
        atomic_write(f, lambda p: np.save(p, E))
        part.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
