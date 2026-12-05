# Pooled SNP representations and drug-response prediction in unseen cancer cell lines

Analysis code and result tables for a controlled negative result: pooled representations of SNP-array
genotypes do not detectably improve drug-response prediction beyond tissue, drug and dose in cancer cell
lines the model has never seen. The finding is obtained in the PRISM secondary screen (346 lines, 10,409
compound-dose treatments) and replicated in 630 independent lines from GDSC. Somatic driver mutations pass
the same test on 14 pathway-matched control drugs, which is the positive control that makes the negative
interpretable.

Two further results come out of the same analysis and are, in our view, the more transferable ones. First,
the SNP language-model embedding reduces almost entirely to genome-wide heterozygosity: that single scalar
accounts for 85 percent of its variance in both screens, and adding the full 768-dimensional embedding on
top of tissue plus heterozygosity changes correlation by at most 0.007. Second, on cell lines that were
seen during training, a genomic vector acts as a line identifier: real and shuffled genotypes both reach an
all-drug correlation of 0.268 against 0.077 for tissue alone, and the advantage disappears on unseen lines.

## The decision rule

The rule was fixed before the full run and is enforced in code (`src/05_report.py`, function `decide`),
which can and does return `uninterpretable`. A feature set was judged to carry signal only if all three
conditions held on unseen cell lines:

1. a gain of at least 0.02 in all-drug correlation, or 0.05 in control-drug correlation, over tissue alone;
2. a Holm-adjusted p below 0.05, by the corrected t-test of Nadeau and Bengio for resampled data;
3. better performance than genotypes shuffled within tissue (200 refits).

A negative SNP result was treated as interpretable only if mutations passed on the control drugs. The rule
was set after small pilot runs and was not registered externally; `src/analysis_plan.md` is the plan as
written at the time.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | the analysis, numbered in run order, plus `common.py`, `model.py` and the two PowerShell drivers |
| `src/analysis_plan.md` | the analysis plan and decision rule, as fixed before the full run |
| `src/gdsc_plan.md` | the GDSC replication plan, as fixed before any real GDSC result was seen |
| `data/` | `functional_groups.json` only. The source data are third-party and are not redistributed here; see [Data](#data) below |
| `results/v6/` | PRISM result tables |
| `results/v6_gdsc/` | GDSC replication result tables |

Scripts run in numeric order. `src/run_all.ps1` runs the PRISM analysis end to end and `src/run_gdsc.ps1`
the replication; both skip completed steps, so they are safe to stop and restart.

| Script | Purpose |
| --- | --- |
| `00_positive_controls.py` | known mutation-drug associations, the data-alignment check |
| `01_prepare_data.py` | genotype coding, relationship matrix, donor grouping, response matrix |
| `02_embed.py` | SNP and compound embeddings |
| `03_baselines.py` | mean baselines and kernel ridge, with the within-tissue shuffle |
| `04_train.py`, `model.py` | the neural model |
| `05_report.py` | tests, Holm adjustment and the decision gate |
| `06_attribution.py` | functional-group attribution. Gated: it refuses to run unless a neural arm passes |
| `07_gdsc.py`, `gdsc_power.py` | the GDSC replication and the simulations that set the number of partitions |
| `08_clusters.py`, `09_within_tissue.py`, `10_heterozygosity.py` | exploratory analyses of where the signal is not |
| `11_tokenizer_check.py` to `14_corrected_report.py` | the tokenizer correction and the reruns it required |
| `15_nqo1_prism.py` | rs1800566 against tanespimycin in PRISM |
| `16_prism_partitions.py` | the PRISM analysis over five further divisions into folds |
| `17_individual_snps.py` | per-compound selection of individual SNPs |
| `18_fg_interaction.py` | whether the SNP gain depends on compound chemistry, and NQO1 against quinones as a class |

## Reproducing

Three conda environments were used, because the embedding step needs a newer `transformers` than the rest
and one environment has an OpenMP conflict with PyTorch. The paths are set at the top of `run_all.ps1`.

- base: CPU, with `rdkit` and `anndata`, for data preparation, ridge, tests and figures
- `bulkformer`: CUDA, for the SNP and compound embeddings
- `crunch`: CUDA, for training the neural model

Versions used for the reported results: Python 3.13.9, numpy 2.3.4, pandas 2.3.3, scipy 1.16.3,
scikit-learn 1.8.0, rdkit 2026.03.2, PyTorch 2.15.0.

```powershell
powershell -ExecutionPolicy Bypass -File src/run_all.ps1     # PRISM
powershell -ExecutionPolicy Bypass -File src/run_gdsc.ps1    # GDSC replication
```

`src/test_v6.py` holds the unit tests and runs as part of `run_all.ps1`.

The ridge analyses are CPU-bound and fast: one fold of the cold-cell comparison takes under a second, and a
fold with 200 shuffle refits takes about 45 seconds. The embedding and neural steps need a GPU.

## Data

None of the source data are redistributed here. Each is public, and each carries its own terms, which in
several cases forbid redistribution or require registration. Obtain each from its own source and place it
as shown. Paths are relative to the repository root.

| Input | Source | Release used | Placed at |
| --- | --- | --- | --- |
| Drug response | PRISM Repurposing secondary screen, via DepMap | 19Q4 secondary screen | `data/v6/` (see `src/01_prepare_data.py`) |
| Drug response, replication | GDSC, fitted dose-response AUC | release 8.5, October 2023 | `data/GDSC/` |
| SNP-array genotypes | COSMIC Cell Lines Project, complete genotypes | per cell line, `<cosmic_id>_complexGenotypes.csv.gz` | `data/COSMIC_genotypes/` |
| Somatic mutations | DepMap, hotspot and damaging matrices | Public 24Q4 | `data/v6/Omics*24Q4.csv` |
| Cell-line annotation | DepMap, lineage and identifiers | Public 24Q4 | `data/v6/` |

COSMIC requires a registered account and its licence does not permit redistribution. DepMap and GDSC are
released under their own open terms; check the version in force when you download.

Pretrained checkpoints are pulled from Hugging Face at run time and are not stored here:

- `ibm-research/biomed.dna.snp.modernbert.113m.v1` for SNP genotypes, used with the tokenizer released
  alongside the checkpoint rather than the one bundled with the software library, for the reason given
  under Known corrections below.
- `ibm-research/MoLFormer-XL-both-10pct` for compound SMILES.

`src/01_prepare_data.py` writes the derived matrices into `data/v6/`. Those are large, are fully
reproducible from the sources above, and are deliberately not committed. The largest is the genotype
dosage matrix at roughly 290 MB.

The one data file written for this project is `data/functional_groups.json`: 63 functional groups with
SMARTS patterns, used by `src/06_attribution.py` and `src/18_fg_interaction.py`. It is covered by this
repository's licence rather than by any third-party terms.

## Known corrections

Two software faults affected the SNP embedding and each was followed by a partial rerun. In the first full
run a library incompatibility made the tokenizer collapse every sequence segment to a single unknown token,
so the embedding was identical for every cell line; this was caught because real and shuffled genotypes gave
identical results. A later check found that the embedding still used the tokenizer shipped with the software
library rather than the one released with the checkpoint. Only 24 of 4,096 token identifiers agreed, and on
the human reference genome the masked-token loss was at chance with the library tokenizer (8.31) and well
below chance with the checkpoint's own (5.23). The embedding was recomputed and the affected models refit.
Unaffected baselines reproduced exactly. No version of the embedding met the decision rule. All results here
use the corrected embedding; `13_corrected_rule.py` asserts that saved results reproduce to within 1e-9
before computing anything new.

The outputs of the first, faulty run are committed in `results/v6/invalid_snp_tokenizer_20261203/` so that
the fault and its detection can be checked rather than taken on trust. They are superseded and should not
be cited.

## Licence

Not yet chosen. Until a licence file is added, default copyright applies and others have no permission to
reuse this code. Add one before making the repository public.

## Citation

A manuscript describing this work is in preparation. Citation details will be added here on acceptance.
