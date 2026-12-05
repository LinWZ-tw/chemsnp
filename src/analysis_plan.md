# Retraining plan (v6)

**Question.** On cell lines the model has never seen, do SNP features improve drug-response prediction beyond tissue, drug and dose?

**Code:** `src/v6/`. **Inputs:** `data/v6/`. **Results:** `results/v6/`. Nothing from the original pipeline is overwritten.

## How to run

```powershell
cd src\v6
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

Turn off Windows sleep first. To pause, press Ctrl+C; to resume, run the same command again. Finished work is kept, and only the unit in progress is lost: one training run (up to about 4.5 min), ten SNP-embedded lines (about 3 min) or one baseline fold (about 5 min). Training goes through all arms and folds for seed 0 before starting seed 1, so a complete one-seed result exists after about a third of the training time.

| Step | Script | Environment | Time on this PC (RTX 3070 Ti) |
| :--- | :--- | :--- | :--- |
| Data preparation | `01_prepare_data.py` | base | 6.5 min (done) |
| Compound embeddings | `02_embed.py drugs` | bulkformer | 0.5 min (done) |
| Positive controls | `00_positive_controls.py` | base | seconds (done) |
| SNP embeddings | `02_embed.py snps` | bulkformer | about 1.9 h |
| Baselines, 200 permutations | `03_baselines.py` | base | about 25 min |
| Neural training, 120 runs | `04_train.py` | crunch | about 5 to 8 h |
| Report and decision | `05_report.py` | base | under 1 min |
| Attribution, only if justified | `06_attribution.py` | base | minutes |

Total: about 8 to 10 hours. Times are measured on short runs and extrapolated.

## Input errors found while preparing the data

These were not in the first review. All are corrected in v6.

1. **Genotypes were misread.** `COSMIC_genotypes.h5ad` stores the number of B-allele copies (0 to 14), not a 0/1/2 genotype. The original encoder treated every value above 1 as homozygous B. In four lines sampled, 0%, 3%, 73% and 78% of heterozygous sites were read as homozygous. v6 rebuilds 0/1/2 from both allele copy numbers in the raw files.
2. **Ten layers of the SNP language model were dropped.** The checkpoint has 22 layers; its config file says 12. The original log shows the symptom ("Unexpected: 61"). v6 loads all 22 and stops if any layer weight is unused.
3. **Compound embeddings depended on batch.** Averaging included padding tokens, so most compounds had two or more different vectors across their doses. v6 has one vector per compound.
4. **One raw genotype file is incomplete.** NUGC4 (stomach) is truncated in the COSMIC archive and lacks 11% of its probes. They are marked missing.

## Task 1. Splits, validation set and seeds

- Five folds on cell lines and five on compounds. Fold k is the test set, fold k+1 is validation, and the other three are training. Every line and compound is tested once.
- Compounds are grouped by chemical skeleton and name, so doses, salts, stereoisomers and re-screens stay together (1,448 names, 1,442 groups). Cell lines would be grouped by donor, but no two of the 346 lines share one (highest genotype correlation 0.31).
- Four test settings: warm (new pairs of known lines and compounds), cold-cell, cold-drug, cold-cold. The training block excludes all of them.
- The checkpoint for each setting is chosen on that setting's own validation block. Test data are scored once, at the end.
- Three seeds per arm and fold.

## Task 2. Dose as an input

Dose enters as its own token (log10 dose plus radial basis functions). The Gene Ontology bottleneck is removed, because its outputs were never trained against GO data. Tokens are concatenated before the output head instead of averaged.

## Task 3. Metrics and baselines

- **Endpoint A, `r_within`:** for each compound and dose, the correlation between predicted and observed response across cell lines, then averaged. Drug potency and dose cannot inflate it. A constant prediction scores 0.
- **Endpoint B, `r_controls`:** the same, restricted to 14 drugs with a textbook genetic determinant (BRAF/MEK, MDM2, PI3K inhibitors) at 0.5 uM or above.
- Pooled r, RMSE, MAE and R2 are reported as secondary metrics.
- **Baselines:** global mean, dose mean, drug mean, drug-by-dose mean, chemistry-and-dose ridge (for unseen compounds), tissue-only ridge, and tissue plus each genomic feature set. Ridge penalties are tuned per compound on validation cells.

## Task 4. Is there a genomic signal?

| Feature set | Purpose |
| :--- | :--- |
| `snp_lm_old` | The original embedding, for reference (trained, but removed from the paper) |
| `snp_lm_fixed` | Corrected genotypes, all 22 layers; replaced by `snp_native` (see the second rerun below) |
| `geno_pc` | 50 genotype principal components, fitted on training lines only |
| `mutations` | DepMap 24Q4 hotspot mutations plus damaging mutations in tumour suppressors |
| `ploidy` | Copy number and heterozygosity, a control (ridge only) |

Genotypes are shuffled **within tissue**, so tissue information stays intact. This is done three ways: refitting the ridge 200 times, retraining the neural model on shuffled genotypes, and swapping genotypes between test lines at inference.

**Decision rule.** A feature set carries signal if, on cold-cell data, all three hold:

1. It gains at least 0.02 in `r_within` or 0.05 in `r_controls` over the tissue-only model.
2. The Holm-corrected p-value is below 0.05 (Nadeau-Bengio corrected test across folds).
3. It beats the within-tissue shuffle (p < 0.05).

| Outcome | Meaning |
| :--- | :--- |
| An SNP set passes | There is an SNP signal worth pursuing |
| No SNP set passes, mutations pass on `r_controls` | An interpretable negative result: the method can detect known biology, and SNP features add nothing detectable |
| Nothing passes | The experiment is not sensitive enough; no conclusion about SNPs |

**Disclosure for the paper.** The rule was set after small test runs of the ridge baselines on these folds (using `snp_lm_old`, `geno_pc`, `mutations`, `ploidy`) and short neural runs on folds 0 and 1. Per-compound tuning, the mutation scaling and endpoint B were added because the first ridge version missed known BRAF and TP53 effects. `snp_lm_fixed` had not been computed at that point. The control drugs were chosen for their mutation links, so endpoint B favours the mutation arm by design; it tests sensitivity, not which feature type is best overall. Do not change the rule after the full run.

**Rerun, 3 December 2026.** The first full run had an error in `02_embed.py`: under transformers 5 the SNP tokenizer turned every chunk into one unknown token, so `snp_lm_fixed` was identical for all lines. Only that feature set was recomputed (embedding, ridge, and its 30 neural runs). The results of the other sets had been seen by then; the decision rule, folds, seeds and hyper-parameters were not changed. The invalid outputs are in `results/v6/invalid_snp_tokenizer_20261203/`.

**Second rerun, 4 to 5 December 2026.** `snp_lm_fixed` still used the tokenizer of the library, not the one released with the checkpoint (`tokenizers/dna_chunks`): 24 of 4,096 token ids agree, and the masked-token loss on hg38 was 8.31 (chance) against 5.23 (`11_tokenizer_check.py`). The embedding was recomputed with the checkpoint's tokenizer (`12_embed_encodings.py`; primary encoding `native`, heterozygous sites as the model's own two-allele symbols; `n` and `hap` exploratory), the ridge rule rerun in PRISM and GDSC (`13_corrected_rule.py`), and the 30 neural runs retrained as `snp_native` and `snp_native__shuf`. Rule, folds, seeds and hyper-parameters unchanged; every other result had been seen. Outputs: `results/v6/corrected/` and `results/v6_gdsc/corrected/` (`14_corrected_report.py`). Verdict unchanged: no SNP set passes, mutations pass on control drugs.

## Task 5. Attribution

**Recommendation: remove the section from the manuscript now.** Restore it only if a neural genomic arm passes the rule above. `06_attribution.py` checks this and refuses to run otherwise.

If it does run, it differs from the original in four ways:

- Attention weights come from the model's real forward pass; a test confirms they reproduce its output.
- The score from a model trained on shuffled genotypes is subtracted.
- A functional group must pass a permutation test matched on potency and size, and also replicate across independently trained folds. Permutation alone gave false positives on a model with no genomic signal.
- There is no SNP-level (rsID) step. A pooled embedding cannot identify a variant. The rs10186695 claim should be withdrawn.

## What the checks show so far

- **Positive controls work.** BRAF-mutant lines are more sensitive to BRAF and MEK inhibitors, PIK3CA-mutant lines to PI3K inhibitors, and TP53-mutant lines are more resistant to MDM2 inhibitors. KRAS with EGFR inhibitors is weak or absent. Lines and genotypes are therefore correctly aligned.
- **The ridge baseline detects known signal.** On control drugs, cold-cell correlation is 0.26 with tissue only and 0.36 with mutations, higher in all five folds. The original SNP embedding gives 0.26 and genotype PCs 0.26.
- **These are preliminary.** They do not include the corrected SNP embedding or the full neural runs.

## Remaining limits

- Array genotypes of cancer lines mix inherited variants with tumour copy-number changes. There is no matched normal DNA, so they cannot be called purely germline or purely somatic.
- The SNP language model was not trained on sequences made of concatenated array alleles, even with heterozygotes written as its own two-allele symbols. A null result applies to this way of using it, not to SNP language models in general.
- With 346 lines, small effects cannot be excluded. Report confidence intervals, not only p-values.
