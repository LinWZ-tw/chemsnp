"""Draw the figure of the data splits (report_v4, Section 2.4). Counts are read from the real splits.

Usage: python fig_splits.py      writes results/v6/data_splits.png and data_splits.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from common import N_FOLDS, OUT, ROOT, load, make_split

TRAIN, VAL, TEST, UNUSED = "#2a78d6", "#eda100", "#1baf7a", "#f0efec"
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "pdf.fonttype": 42})


def box(ax, x, y, w, h, color, text="", size=8, bold=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="white", linewidth=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, color="white" if color == TRAIN else INK,
            weight="bold" if bold else "normal", linespacing=1.35)


def span(v):
    return f"{min(v):,}" if min(v) == max(v) else f"{min(v):,}–{max(v):,}"


def counts():
    Y, cells, treat = load()
    obs, n = ~np.isnan(Y), {}
    for f in range(N_FOLDS):
        m, c, d = make_split(cells, treat, f)
        for p in ("train", "val", "test"):
            n.setdefault(("lines", p), []).append(int(c[p].sum()))
            n.setdefault(("drugs", p), []).append(int(treat.compound_group[d[p]].nunique()))
        for k, v in m.items():
            n.setdefault(k, []).append(int((v & obs).sum()))
    return n


def main():
    n = counts()
    k = lambda *key: f"{np.mean(n[key[0] if len(key) == 1 else key]) / 1000:,.0f}k"
    g = pd.read_csv(ROOT / "data/v6_gdsc/cells.csv").new.sum()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10, 4.3), width_ratios=[5.2, 2.2, 2.6])

    # a. PRISM: lines x compounds, one round
    X, W = dict(train=0, val=5.2, test=7.6), dict(train=5.2, val=2.4, test=2.4)
    Yp, H = dict(train=4.4, val=2.2, test=0), dict(train=5.6, val=2.2, test=2.2)
    cell = lambda r, q, color, text, **kw: box(a, X[q], Yp[r], W[q], H[r], color, text, **kw)
    box(a, 0, 4.4, 3.4, 5.6, TRAIN, f"Training\n90% of pairs\n{k('train')}", bold=True)
    box(a, 3.4, 7.2, 1.8, 2.8, VAL, f"Warm\nvalidation\n5%, {k('warm', 'val')}", size=7)
    box(a, 3.4, 4.4, 1.8, 2.8, TEST, f"Warm\ntest\n5%, {k('warm', 'test')}", size=7)
    cell("train", "val", VAL, f"Cold-drug\nvalidation\n{k('cold_drug', 'val')}")
    cell("train", "test", TEST, f"Cold-drug\ntest\n{k('cold_drug', 'test')}")
    cell("val", "train", VAL, f"Cold-cell validation\n{k('cold_cell', 'val')}")
    cell("val", "val", VAL, f"Cold-cold\nvalidation\n{k('cold_cold', 'val')}")
    cell("val", "test", UNUSED, "Not used")
    cell("test", "train", TEST, f"Cold-cell test\n(main question)\n{k('cold_cell', 'test')}", bold=True)
    cell("test", "val", UNUSED, "Not used")
    cell("test", "test", TEST, f"Cold-cold\ntest\n{k('cold_cold', 'test')}")
    for p, name in (("train", "Training"), ("val", "Validation"), ("test", "Test")):
        a.text(X[p] + W[p] / 2, 10.15, f"{name}\n{span(n['drugs', p])}", ha="center", va="bottom", color=MUTED, size=7.5)
        a.text(-0.15, Yp[p] + H[p] / 2, f"{name}\n{span(n['lines', p])}", ha="right", va="center", color=MUTED, size=7.5)
    a.text(5, 11.45, "Compounds", ha="center", va="bottom", color=INK)
    a.text(-2.1, 5, "Cell lines", rotation=90, ha="center", va="center", color=INK)
    a.set_xlim(-2.4, 10.1)
    a.set_title("a  PRISM, one round", loc="left", weight="bold", size=9, pad=12)

    # b. GDSC: lines only, one round
    for p, color, name in (("train", TRAIN, "Training"), ("val", VAL, "Validation"), ("test", TEST, "Test")):
        size = g * (3 if p == "train" else 1) // N_FOLDS
        box(b, 0, Yp[p], 6, H[p], color, f"{name}\nabout {size} lines", bold=p != "val")
    b.text(3, 10.15, "All drugs\n(690 columns)", ha="center", va="bottom", color=MUTED, size=7.5)
    b.set_xlim(-0.3, 6.3)
    b.set_title("b  GDSC, one round", loc="left", weight="bold", size=9, pad=12)

    # c. rotation of the folds
    for r in range(N_FOLDS):
        y = 8 - 2 * r
        for f in range(N_FOLDS):
            role = (TEST, "Test") if f == r else (VAL, "Val.") if f == (r + 1) % N_FOLDS else (TRAIN, "Train")
            box(c, 2 * f, y, 2, 2, *role, size=7)
        c.text(-0.2, y + 1, f"Round {r + 1}", ha="right", va="center", color=MUTED, size=7.5)
    for f in range(N_FOLDS):
        c.text(2 * f + 1, 10.15, f + 1, ha="center", va="bottom", color=MUTED, size=7.5)
    c.text(5, 10.95, "Fold", ha="center", va="bottom", color=INK)
    c.set_xlim(-2.9, 10.1)
    c.set_title("c  Rotation of the folds", loc="left", weight="bold", size=9, pad=12)
    for ax in (a, b, c):
        ax.set_ylim(-0.1, 12.2)
        ax.axis("off")
    fig.tight_layout(w_pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"data_splits.{ext}", dpi=300, facecolor="white")
    print({str(q): (span(v), round(np.mean(v))) for q, v in n.items()})


if __name__ == "__main__":
    main()
