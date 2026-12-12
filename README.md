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

This is the only README in the repository. Every committed file is listed either under
[The code](#the-code) or under [Results](#results).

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
| `src/` | the whole analysis: numbered steps in run order, plus shared code, the drivers, the tests and the plans |
| `data/functional_groups.json` | the one data file written for this project. The source data are third-party and are not redistributed here; see [Data](#data) |
| `results/v6/` | PRISM result tables |
| `results/v6_gdsc/` | GDSC replication result tables |
| `results/result_gdsc_drug_mean.md` | one exploratory result that belongs to neither analysis |
| `LICENSE` | the MIT licence this repository is released under |

## The code

A number means the file is a step in the run order, and the steps run in numeric order.
`src/run_all.ps1` runs the PRISM analysis end to end and `src/run_gdsc.ps1` the replication; both skip
completed steps, so they are safe to stop and restart. Each driver ends with the corrected SNP embedding
(step 12) and the corrected decision rule (step 13); `14_corrected_report.py` is run once after both and
writes the reported tables and figures. The embedding built by `02_embed.py snps` is kept in both drivers,
because `07_gdsc.py` reuses it for the GDSC lines that are also in PRISM and `13_corrected_rule.py`
checks the saved tables against it before computing anything new. The other steps from 06 onward are
run by hand, one at a time, as the manuscript describes.

| Step | Purpose |
| --- | --- |
| `00_positive_controls.py` | known mutation-drug associations, the data-alignment check |
| `01_prepare_data.py` | genotype coding, relationship matrix, donor grouping, response matrix |
| `02_embed.py` | SNP and compound embeddings |
| `03_baselines.py` | mean baselines and kernel ridge, with the within-tissue shuffle |
| `04_train.py` | the neural model, defined in `model.py` |
| `05_report.py` | tests, Holm adjustment and the decision gate |
| `06_attribution.py` | functional-group attribution. Gated: it refuses to run unless a neural arm passes |
| `07_gdsc.py` | the GDSC replication; the number of partitions comes from `gdsc_power.py` |
| `08_clusters.py`, `09_within_tissue.py`, `10_heterozygosity.py` | exploratory analyses of where the signal is not |
| `11_tokenizer_check.py` | which of the two tokenizers belongs to the checkpoint, by masked-token loss on hg38 |
| `12_embed_encodings.py` | the SNP embedding with the checkpoint's own tokenizer, in three heterozygous encodings. Run by both drivers |
| `13_corrected_rule.py` | the unchanged decision rule on that embedding, ridge. Run by both drivers |
| `14_corrected_report.py` | the reported tables, gate and Figures 3 and 4. Run once, after both drivers |
| `15_nqo1_prism.py` | rs1800566 against tanespimycin in PRISM |
| `16_prism_partitions.py` | the PRISM analysis over five further divisions into folds |
| `17_individual_snps.py` | per-compound selection of individual SNPs |
| `18_fg_interaction.py` | whether the SNP gain depends on compound chemistry, and NQO1 against quinones as a class |
| `19_gdsc_drug_mean.py` | exploratory: how much of the GDSC response needs no cell-line information at all |

The files without a number are not further analyses and hold no place in the run order. They are the code
the numbered steps import, the drivers that call them, the tests, the two figure and document scripts, and
the plans as written before the run.

| File | Purpose |
| --- | --- |
| `common.py` | splits, features, metrics and paths, imported by every step. `V6_DATA` and `V6_OUT` redirect its input and output folders, which is how the replication keeps its results apart |
| `model.py` | the token-fusion network trained by `04_train.py` |
| `run_all.ps1`, `run_gdsc.ps1` | the two drivers, with the conda environments set at the top |
| `test_v6.py` | unit tests for the faults found in the earlier pipeline. Run by `run_all.ps1`, or on its own with `pytest test_v6.py` |
| `gdsc_power.py` | the simulations, on scrambled responses only, that set the number of repeated partitions used by `07_gdsc.py` |
| `fig_splits.py` | draws the figure of the data splits, with the counts read from the real splits |
| `export_docx.py` | built an earlier draft of the manuscript from Markdown, and also renders the model diagram. It is kept for provenance; the current manuscript is edited as a Word document and no result depends on this file |
| `analysis_plan.md` | the analysis plan and decision rule, as fixed before the full run |
| `gdsc_plan.md` | the GDSC replication plan, as fixed before any real GDSC result was seen |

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
python src/14_corrected_report.py                            # the reported tables and figures
```

The third command needs both drivers to have finished, because it tests PRISM and GDSC in one pass. It
writes `results/v6/corrected/` and `results/v6_gdsc/corrected/`, and leaves the tables written by
`05_report.py` and `07_gdsc.py` unchanged.

The ridge analyses are CPU-bound and fast: one fold of the cold-cell comparison takes under a second, and a
fold with 200 shuffle refits takes about 45 seconds. The embedding and neural steps need a GPU.

## Results

Only the tables that back the manuscript are committed. Model checkpoints, per-fold prediction arrays and
the derived embeddings are reproducible from `src/` and are not stored here.

| Path | Contents |
| --- | --- |
| `v6/report.md` | all PRISM tables as generated |
| `v6/tests.csv` | every model comparison: gain, confidence interval, Holm-adjusted p, shuffle p, verdict |
| `v6/per_fold.csv` | per-fold scores for every model and regime |
| `v6/baselines.csv` | mean baselines and the tissue-only ridge |
| `v6/ridge_null.csv` | the within-tissue genotype shuffle, 200 refits, which is condition 3 of the rule |
| `v6/positive_controls.csv` | known mutation-drug associations |
| `v6/gate.json` | the decision gate's verdict and which arms passed |
| `v6/corrected/` | results recomputed with the checkpoint's own tokenizer; these supersede the originals. `tests.csv`, `per_fold.csv` and `gate.json` are the reported PRISM result, and `genomic_gain.png` is manuscript Figure 3, with the same plot as `.pdf` beside it |
| `v6/heterozygosity/` | variance decomposition of the embedding, and gains over tissue plus heterozygosity |
| `v6/partitions/` | the PRISM analysis over five divisions into folds (25 folds) |
| `v6/individual_snps/` | per-compound selection of individual SNPs |
| `v6/fg_interaction/` | functional-group screen and the NQO1 against quinones test |
| `v6/nqo1_tanespimycin.csv` | rs1800566 against tanespimycin in PRISM, by dose |
| `v6/data_splits.png`, `v6/neural_model.png` | manuscript Figures 2 and 1, from `fig_splits.py` and `export_docx.py` |
| `v6/genomic_gain.png` | the gain plot as `05_report.py` draws it, over the arms of that table. Superseded: it shows `snp_lm_fixed` and `snp_lm_old`, and is not a manuscript figure |
| `v6_gdsc/new/` | the primary replication, 630 lines not in PRISM and sharing no donor with it |
| `v6_gdsc/all/` | the secondary replication, all 971 lines |
| `v6_gdsc/corrected/new/`, `v6_gdsc/corrected/all/` | both replications recomputed with the checkpoint's own tokenizer; these supersede the two above. `corrected/new/genomic_gain.png` is manuscript Figure 4, with the same plot as `.pdf` beside it |
| `v6_gdsc/individual_snps/` | per-compound selection of individual SNPs in the new GDSC lines |
| `v6_gdsc/nqo1_17aag.csv` | rs1800566 against 17-AAG in GDSC |
| `v6_gdsc/power_simulation.csv` | the simulations that set the number of partitions |
| `result_gdsc_drug_mean.md` | exploratory: a treatment-mean baseline on GDSC log IC50, with no cell-line information |

### The exploratory GDSC baseline

`results/result_gdsc_drug_mean.md` is written by `src/19_gdsc_drug_mean.py` and stands outside the
decision rule. Each held-out log IC50 is predicted by the mean log IC50 of its own treatment, computed on
training rows only, so the model knows which drug was given in which screen and nothing about the cell
line. The response is `LN_IC50` of release 8.5, a positive affine transform of log10(IC50 in M), so
Pearson r and R2 are comparable to figures published on that scale. That baseline reaches a pooled r of
0.852 and an R2 of 0.726 over 978 lines and 697 treatments, and stays between 0.847 and 0.855 across each
screen alone, drugs pooled across screens, a 608 by 111 submatrix and three fold seeds.

Eight-fold cross-validation over individual values and over whole cell lines give the same figure to three
decimals, which is the content of the comparison rather than a coincidence: the predictor ignores cell
lines, so grouping the folds by cell line cannot change it. A pooled correlation across drugs sits close to
the square root of the between-drug variance share, here 0.727, whether or not the model uses the cell line
at all. A within-treatment correlation is undefined for this baseline, because the prediction is constant
within each treatment, which is why the manuscript measures within each drug and dose.

The manuscript's own minimum baseline, a mean by drug and dose, reaches a pooled correlation of 0.877 in
PRISM. That figure is on LFC and carries a dose axis which the published GDSC response does not, so it
cannot be set against pooled figures reported on GDSC log IC50. This file supplies the comparable quantity
on the GDSC scale.

### The superseded run

`v6/invalid_snp_tokenizer_20261203/` holds the outputs of the first, faulty embedding run. They are
committed on purpose, as evidence that the fault was caught and what it looked like, and they are
superseded: do not cite them. The `SUPERSEDED.txt` in that folder states the fault. The 1 MB embedding
array and the per-run dumps are excluded. See [Known corrections](#known-corrections) below.

### Fields added by hand

The `status` column in `v6/tests.csv`, `v6_gdsc/new/tests.csv` and `v6_gdsc/all/tests.csv`, and the warning
at the top of `v6/report.md`, were added by hand after the run to mark which rows the tokenizer correction
supersedes. They are not written by `05_report.py` or `07_gdsc.py`, and rerunning either removes them. No
other field of any of those files was changed, and `13_corrected_rule.py` still reads each `tests.csv` by
column name, so the extra column does not affect its check that the saved tests are reproduced. In the GDSC
tables the status text gives the full repository path of the corrected file, because `corrected/` has a
further level there.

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

Two software faults affected the SNP embedding and nothing else. Each was caught by a check in the
pipeline, and each was followed by a partial rerun. In the first full run a library incompatibility made
the tokenizer collapse every sequence segment to a single unknown token, so the embedding was identical
for every cell line; real and shuffled genotypes then gave identical results, which is how it was found.
A later check, `11_tokenizer_check.py`, found that the embedding still used the tokenizer shipped with
the software library rather than the one released with the checkpoint: 24 of 4,096 token identifiers
agreed, and on the human reference genome the masked-token loss was at chance with the library tokenizer
(8.31) and well below chance with the checkpoint's own (5.23). The embedding was recomputed, and the
ridge models in both screens and the 30 neural runs that use it were repeated, with the rule, folds,
seeds and model settings unchanged. The unaffected baselines reproduced exactly. No version of the
embedding met the decision rule, before or after.

Every SNP-embedding result in the manuscript comes from `results/v6/corrected/` and
`results/v6_gdsc/corrected/`, under the arm name `snp_native`. The superseded numbers are kept on
purpose. `results/v6/invalid_snp_tokenizer_20261203/` holds the first run, and `snp_lm_fixed` and
`snp_lm_old` remain in the primary tables, marked in their `status` column; so are the Holm-adjusted
p-values of every other arm in those tables, because the family of comparisons changed when the SNP arm
did.

Both drivers still build the superseded embedding with `02_embed.py snps`, as an input to a check rather
than as a reported result. `13_corrected_rule.py` reproduces the saved tables from it to within 1e-9
before computing anything new, and `07_gdsc.py` reuses it for the GDSC lines that are also in PRISM, so
that only the new ones are embedded again. Two exploratory scripts outside the drivers, `08_clusters.py`
and `09_within_tissue.py`, also read it; neither has a committed output and no reported result rests on
them.

## Licence

MIT, in `LICENSE`. The scripts, the committed result tables and `data/functional_groups.json` are all
covered by it, so they may be reused, modified and redistributed provided the copyright notice is kept.
No source data are redistributed here, and nothing in this licence extends to the PRISM, GDSC, COSMIC or
DepMap data or to the pretrained checkpoints, each of which carries its own terms; see [Data](#data).

## Citation

A manuscript describing this work is in preparation. Citation details will be added here on acceptance.
