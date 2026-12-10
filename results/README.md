# Results

Only the tables that back the manuscript are committed. Model checkpoints, per-fold prediction arrays and
the derived embeddings are reproducible from `src/` and are not stored here.

| Path | Contents |
| --- | --- |
| `v6/report.md` | all PRISM tables as generated |
| `v6/tests.csv` | every model comparison: gain, confidence interval, Holm-adjusted p, shuffle p, verdict |
| `v6/per_fold.csv` | per-fold scores for every model and regime |
| `v6/baselines.csv` | mean baselines and the tissue-only ridge |
| `v6/positive_controls.csv` | known mutation-drug associations |
| `v6/gate.json` | the decision gate's verdict and which arms passed |
| `v6/corrected/` | results recomputed with the checkpoint's own tokenizer; these supersede the originals |
| `v6/heterozygosity/` | variance decomposition of the embedding, and gains over tissue plus heterozygosity |
| `v6/partitions/` | the PRISM analysis over five divisions into folds (25 folds) |
| `v6/individual_snps/` | per-compound selection of individual SNPs |
| `v6/fg_interaction/` | functional-group screen and the NQO1 against quinones test |
| `v6/nqo1_tanespimycin.csv` | rs1800566 against tanespimycin in PRISM, by dose |
| `v6_gdsc/new/` | the primary replication, 630 lines not in PRISM and sharing no donor with it |
| `v6_gdsc/all/` | the secondary replication, all 971 lines |
| `v6_gdsc/nqo1_17aag.csv` | rs1800566 against 17-AAG in GDSC |
| `v6_gdsc/power_simulation.csv` | the simulations that set the number of partitions |
| `gdsc_drug_mean/` | exploratory: a treatment-mean baseline on GDSC log IC50, with no cell-line information |

`v6/invalid_snp_tokenizer_20261203/` holds the outputs of the first, faulty embedding run. They are
committed on purpose, as evidence that the fault was caught and what it looked like, and they are
superseded: do not cite them. Its `README.txt` states the fault. The 1 MB embedding array and the per-run
dumps are excluded. See the correction note in the top-level README.

The `status` column in `v6/tests.csv`, `v6_gdsc/new/tests.csv` and `v6_gdsc/all/tests.csv`, and the warning
at the top of `v6/report.md`, were added by hand after the run to mark which rows the tokenizer correction
supersedes. They are not written by `05_report.py` or `07_gdsc.py`, and rerunning either removes them. No
other field of any of those files was changed, and `13_corrected_rule.py` still reads each `tests.csv` by
column name, so the extra column does not affect its check that the saved tests are reproduced. In the GDSC
tables the status text gives the full repository path of the corrected file, because `corrected/` has a
further level there.
