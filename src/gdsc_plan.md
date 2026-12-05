# GDSC replication: the plan, as fixed before the run

This is the replication plan as written before any real GDSC result was seen. It is reproduced here
unchanged in substance so that the design can be checked against what was actually run in `07_gdsc.py`.

The plan was **not** registered with an external registry. The honest description is that it was fixed
before any real GDSC result was looked at, which is weaker than pre-registration and should not be
described as pre-registration. Before the real data were touched, the pipeline was tested on scrambled
responses with planted effects, and the number of repeated partitions was chosen by simulation on those
scrambled responses (`gdsc_power.py`).

## Design

| Item | Choice |
| :--- | :--- |
| Primary analysis | the 630 GDSC lines that are not among the 346 PRISM lines and share no donor with them |
| Secondary analysis | all 971 GDSC lines with genotype and lineage, including 341 of the 346 PRISM lines; release 8.5 has no data for the other five |
| Response | published AUC of release 8.5, for each drug in each screen (GDSC1 and GDSC2) tested on at least 100 lines |
| Model | ridge regression only, because the neural model failed its positive control |
| Feature sets | SNP embedding, genotype components, mutations; ploidy as a control |
| Control drugs | the 10 of the 14 PRISM control drugs that GDSC also tested |
| Cross-validation | five folds, repeated over five random partitions |
| Passing | a gain of at least 0.02 (all drugs) or 0.05 (control drugs), Holm-adjusted p below 0.05, and better than the within-tissue shuffle (p below 0.05) |

The thresholds are the ones already used in PRISM and were not changed. The repeated partitions are the one
addition. In simulations with a true gain of about 0.10, a single five-fold partition passed 43 percent of
the time and five partitions passed every time. Neither gave a false positive in 40 simulations run without
an effect.

## Outcomes, and what each would have meant

Fixing this mapping in advance is what stops the result being read after the fact.

| Outcome on the 630 new lines | Meaning for the paper |
| :--- | :--- |
| Mutations pass, SNP sets do not | the negative result is replicated; the strongest version of the paper |
| An SNP set passes | the PRISM result does not generalize, and the conclusion is rewritten |
| Mutations do not pass | no conclusion about SNPs can be drawn from GDSC, and it is reported as such |

GDSC differs from the PRISM set in assay, response measure and cancer types, since it includes blood
cancers. A difference between the two screens would therefore not have had a single explanation.

## What happened

The first row of the mapping. Gains over the tissue-only model on the 630 new lines, with 95 percent
confidence intervals:

| Feature set | Control drugs (needs 0.05) | All drugs (needs 0.02) | Passes |
| :--- | :--- | :--- | :--- |
| Mutations | +0.080 (0.044 to 0.116), Holm p < 0.001 | +0.005 (−0.002 to 0.012) | yes, on control drugs |
| SNP embedding, corrected tokenizer | +0.009 (−0.001 to 0.020) | −0.004 (−0.011 to 0.002) | no |
| Genotype components | −0.003 (−0.011 to 0.004) | −0.005 (−0.008 to −0.001) | no |

The secondary analysis over all 971 lines gave the same verdict. Both SNP feature sets did better than
genotypes shuffled within tissue, so the correct wording is "no detectable gain beyond tissue" rather than
"no information".

The design was fixed at this point. Any further GDSC analysis is labelled exploratory.

## Reproducing

```powershell
powershell -ExecutionPolicy Bypass -File run_gdsc.ps1
```

Data: GDSC release 8.5, October 2023, the newest on the Sanger server at the time of the run. The run takes
roughly six hours.
