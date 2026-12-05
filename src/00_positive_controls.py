"""Do textbook mutation-drug links appear in this data? Run after 01_prepare_data.py.

If they do, cell lines and genotypes are aligned and a null result for SNP features is informative.
If they do not, stop: no downstream negative result can be interpreted.
Effect = mean LFC in mutant minus wild-type lines at the dose nearest 2.5 uM, adjusted for each
line's mean LFC over all treatments. Directions are fixed in advance, so tests are one-sided.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, OUT, load

# mutation, expected sign (-1 = mutants more sensitive, +1 = mutants more resistant), drugs
CONTROLS = [("BRAF_Hotspot", -1, ["dabrafenib", "vemurafenib", "PLX-4720", "encorafenib", "AZ-628"]),
            ("BRAF_Hotspot", -1, ["trametinib", "selumetinib", "cobimetinib", "PD-0325901"]),
            ("TP53_Hotspot", 1, ["idasanutlin", "AMG-232", "nutlin-3", "SAR405838", "RG7112"]),
            ("TP53_Damaging", 1, ["idasanutlin", "AMG-232", "nutlin-3", "SAR405838", "RG7112"]),
            ("PIK3CA_Hotspot", -1, ["alpelisib", "taselisib", "GDC-0941", "pictilisib"]),
            ("KRAS_Hotspot", 1, ["erlotinib", "gefitinib", "afatinib", "lapatinib"])]

if __name__ == "__main__":
    Y, cells, treat = load()
    cols = pd.read_csv(DATA / "mutation_columns.csv").feature.tolist()
    M = np.load(DATA / "cell_mutations.npy")
    general = np.nanmean(Y - np.nanmean(Y, 0), 1)
    names, rows = treat.name.str.lower(), []
    for mut, sign, drugs in CONTROLS:
        for drug in drugs:
            hit = np.where(names == drug.lower())[0]
            if mut not in cols or not len(hit):
                continue
            k = hit[np.argmin(np.abs(np.log(treat.dose.values[hit] / 2.5)))]
            y, g = Y[:, k] - general, M[:, cols.index(mut)]
            ok = ~np.isnan(y) & ~np.isnan(g)
            a, b = y[ok & (g == 1)], y[ok & (g == 0)]
            p = stats.mannwhitneyu(a, b, alternative="less" if sign < 0 else "greater").pvalue
            rows.append(dict(mutation=mut, drug=drug, dose=treat.dose[k], n_mut=len(a), n_wt=len(b),
                             expected="sensitive" if sign < 0 else "resistant", effect=a.mean() - b.mean(), p=p))
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "positive_controls.csv", index=False)
    print(R.round(5).to_string(index=False))
