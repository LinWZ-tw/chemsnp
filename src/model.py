"""Token-fusion model: [genomic] + drug + tissue + dose tokens -> Transformer encoder -> LFC.

Differences from Model 5: dose is an input; the Gene-Ontology/PCA bottleneck is gone (its outputs
were never trained against GO targets); tokens are concatenated rather than averaged before the
head; the tissue-only arm has no genomic token at all.
"""
import torch
import torch.nn as nn


class FusionModel(nn.Module):
    def __init__(self, p_gen, p_drug, n_tissue, p_dose, dim=256, heads=8, layers=2, drop=0.1):
        super().__init__()
        self.has_gen = p_gen > 0
        self.gen = nn.Sequential(nn.Dropout(drop), nn.Linear(p_gen, dim)) if self.has_gen else None
        self.drug = nn.Linear(p_drug, dim)
        self.tissue = nn.Embedding(n_tissue, dim)
        self.dose = nn.Sequential(nn.Linear(p_dose, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, heads, 2 * dim, drop, batch_first=True), layers,
            enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear((3 + self.has_gen) * dim, 256), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(256, 1))

    def tokens(self, g, d, t, q):
        """Token order: drug 0, tissue 1, dose 2, genomic 3 (absent in the tissue-only arm)."""
        x = [self.drug(d), self.tissue(t), self.dose(q)]
        return torch.stack(x + [self.gen(g)] if self.has_gen else x, 1)

    def forward(self, g, d, t, q):
        return self.head(self.encoder(self.tokens(g, d, t, q)).flatten(1)).squeeze(-1)

    @torch.no_grad()
    def attention(self, g, d, t, q):
        """(encoder output, [weights per layer: batch x query x key]) from the true post-norm
        computation. The original script applied pre-norm, so its weights were not the model's.
        Call in eval mode."""
        x, W = self.tokens(g, d, t, q), []
        for l in self.encoder.layers:
            assert not l.norm_first
            a, w = l.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
            x = l.norm1(x + a)
            x = l.norm2(x + l.linear2(l.activation(l.linear1(x))))
            W.append(w)
        return x, W
