"""Which tokenizer belongs to the SNP language model? Masked-token prediction on real human DNA (hg38).
The right one should beat chance clearly; the wrong one should not. Args: UCSC getData/sequence JSON files."""
import importlib
import json
import sys

import torch
from transformers import PreTrainedTokenizerFast

m = importlib.import_module("02_embed")
ck = torch.load(m.hf_hub_download(m.MODEL_ID, "last.ckpt"), map_location="cpu", weights_only=False, pickle_module=m.WeightsOnlyPickle)
sd = ck["state_dict"]
head = {k: v for k, v in sd.items() if "scmodernbert." not in k}
print({k: tuple(v.shape) for k, v in head.items()})
emb = sd["model.scmodernbert.embeddings.dna_chunks_embeddings.weight"].cuda()
net = m.load_snp_model().cuda().eval()


def pick(*words):
    k = [k for k in head if all(w in k for w in words)]
    return head[k[0]].cuda() if k else None


dense, dbias = pick("dense", "weight"), pick("dense", "bias")
norm, nbias = next((v.cuda() for k, v in head.items() if "norm" in k.lower() and k.endswith("weight")), None), next((v.cuda() for k, v in head.items() if "norm" in k.lower() and k.endswith("bias")), None)
dec = next((v.cuda() for k, v in head.items() if v.ndim == 2 and v.shape == (4096, 768)), emb)
bias = next((v.cuda() for k, v in head.items() if v.shape == (4096,)), 0)
seqs = [json.load(open(f))["dna"].upper() for f in sys.argv[1:]]
for name, t in (("library file (used so far)", PreTrainedTokenizerFast.from_pretrained(str(m.LIB / "bmfm_targets/tokenization/pretrained/snp2vec_tokenizer"))),
                ("checkpoint's own", PreTrainedTokenizerFast(tokenizer_file=m.hf_hub_download(m.MODEL_ID, "tokenizers/dna_chunks/tokenizer.json")))):
    g, hit, top, loss, n, freq = torch.Generator().manual_seed(0), 0, 0, 0.0, 0, torch.zeros(4096)
    with torch.no_grad():
        for s in seqs:
            for j in range(0, len(s), 2000):
                x = torch.tensor(t(s[j:j + 2000])["input_ids"])
                mask = torch.rand(len(x), generator=g) < 0.15
                mask[0] = mask[-1] = False
                z = x.clone()
                z[mask] = 4
                h = net(input_ids=z[None].cuda()).last_hidden_state[0][mask]
                if dense is not None:
                    h = torch.nn.functional.gelu(h @ dense.T + (0 if dbias is None else dbias))
                    if norm is not None:
                        h = torch.nn.functional.layer_norm(h, (768,), norm, nbias)
                p, y = h @ dec.T + bias, x[mask].cuda()
                hit += (p.argmax(1) == y).sum().item()
                top += (p.topk(50, 1).indices == y[:, None]).any(1).sum().item()
                loss += torch.nn.functional.cross_entropy(p, y, reduction="sum").item()
                n += len(y)
                freq += torch.bincount(x[mask], minlength=4096)
    f = freq[freq > 0] / freq.sum()
    print(f"{name}: {n} masked tokens, loss {loss / n:.2f} (uniform guess 8.32, sample token frequencies {-(f * f.log()).sum():.2f}), "
          f"top-1 {hit / n:.1%} (most common token {f.max():.1%}), top-50 {top / n:.1%}")
