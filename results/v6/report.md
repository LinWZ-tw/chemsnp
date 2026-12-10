# v6 results

> **Part of this file is superseded.** Every row labelled `snp_lm_fixed` or `snp_lm_old` below was
> computed from the SNP embedding built with the wrong tokenizer. Those numbers are not the reported
> ones and must not be cited. The reported SNP-embedding results are in `corrected/`, under the arm
> name `snp_native`. `corrected/tests.csv` also supersedes the Holm-adjusted p-values of every other
> arm in this file, because the adjustment is computed across the whole family of comparisons and the
> family changed. Everything else here is current: the mean baselines, the tissue-only ridge,
> mutations, genotype principal components, ploidy, and the warm, cold-drug and cold-cold tables.
> See "Known corrections" in the top-level README.

**Verdict:** SNP features add nothing detectable, although known mutation signal was detected

Mean ± SD over folds (neural arms averaged over seeds first). `r_within` is the correlation across cell lines within a compound and dose; a constant prediction scores 0. `r_controls` is the same for drugs with a known genetic determinant.

## warm

| model | r_within | r_controls | r_within_variable | rho_within | r_pooled | rmse | mae | r2 |
|---|---|---|---|---|---|---|---|---|
| nn_geno_pc | 0.276 ± 0.012 | 0.576 ± 0.135 | 0.444 ± 0.028 | 0.255 ± 0.01 | 0.902 ± 0.004 | 0.488 ± 0.009 | 0.339 ± 0.006 | 0.813 ± 0.008 |
| nn_geno_pc__shuf | 0.273 ± 0.016 | 0.592 ± 0.128 | 0.437 ± 0.032 | 0.252 ± 0.015 | 0.902 ± 0.004 | 0.489 ± 0.01 | 0.339 ± 0.006 | 0.812 ± 0.008 |
| nn_snp_lm_old | 0.275 ± 0.016 | 0.555 ± 0.131 | 0.437 ± 0.038 | 0.255 ± 0.014 | 0.902 ± 0.005 | 0.489 ± 0.009 | 0.34 ± 0.006 | 0.812 ± 0.009 |
| nn_snp_lm_fixed | 0.265 ± 0.018 | 0.547 ± 0.108 | 0.421 ± 0.036 | 0.244 ± 0.015 | 0.9 ± 0.005 | 0.494 ± 0.009 | 0.342 ± 0.005 | 0.809 ± 0.009 |
| nn_snp_lm_fixed__shuf | 0.261 ± 0.02 | 0.491 ± 0.167 | 0.411 ± 0.034 | 0.241 ± 0.016 | 0.899 ± 0.004 | 0.496 ± 0.01 | 0.344 ± 0.006 | 0.807 ± 0.008 |
| nn_mutations | 0.25 ± 0.015 | 0.583 ± 0.11 | 0.404 ± 0.028 | 0.232 ± 0.013 | 0.897 ± 0.004 | 0.5 ± 0.012 | 0.346 ± 0.007 | 0.804 ± 0.007 |
| nn_mutations__shuf | 0.244 ± 0.012 | 0.51 ± 0.14 | 0.389 ± 0.029 | 0.225 ± 0.01 | 0.896 ± 0.004 | 0.503 ± 0.011 | 0.347 ± 0.007 | 0.801 ± 0.007 |
| drug_dose_mean+cell_mean | 0.189 ± 0.016 | 0.095 ± 0.191 | 0.278 ± 0.031 | 0.173 ± 0.016 | 0.881 ± 0.004 | 0.534 ± 0.015 | 0.362 ± 0.009 | 0.776 ± 0.008 |
| drug_dose_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.875 ± 0.005 | 0.546 ± 0.017 | 0.368 ± 0.009 | 0.766 ± 0.008 |
| nn_tissue_only | 0.077 ± 0.006 | 0.329 ± 0.105 | 0.142 ± 0.009 | 0.069 ± 0.006 | 0.874 ± 0.005 | 0.549 ± 0.015 | 0.371 ± 0.009 | 0.763 ± 0.009 |
| drug_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.529 ± 0.009 | 0.958 ± 0.034 | 0.595 ± 0.023 | 0.28 ± 0.009 |
| dose_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.458 ± 0.004 | 1.004 ± 0.038 | 0.613 ± 0.023 | 0.21 ± 0.004 |
| global_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.129 ± 0.044 | 0.677 ± 0.028 | -0.0 ± 0.0 |

## cold_cell

| model | r_within | r_controls | r_within_variable | rho_within | r_pooled | rmse | mae | r2 |
|---|---|---|---|---|---|---|---|---|
| ridge_tissue+mutations | 0.031 ± 0.002 | 0.362 ± 0.04 | 0.098 ± 0.009 | 0.029 ± 0.002 | 0.879 ± 0.004 | 0.543 ± 0.009 | 0.368 ± 0.007 | 0.772 ± 0.007 |
| ridge_tissue | 0.029 ± 0.004 | 0.264 ± 0.021 | 0.09 ± 0.011 | 0.026 ± 0.003 | 0.879 ± 0.004 | 0.544 ± 0.009 | 0.368 ± 0.007 | 0.771 ± 0.007 |
| ridge_tissue+ploidy | 0.028 ± 0.003 | 0.289 ± 0.039 | 0.085 ± 0.012 | 0.026 ± 0.004 | 0.878 ± 0.004 | 0.544 ± 0.009 | 0.368 ± 0.007 | 0.771 ± 0.007 |
| ridge_tissue+geno_pc | 0.027 ± 0.005 | 0.255 ± 0.019 | 0.085 ± 0.012 | 0.024 ± 0.004 | 0.878 ± 0.004 | 0.544 ± 0.009 | 0.368 ± 0.007 | 0.771 ± 0.007 |
| ridge_tissue+snp_lm_fixed | 0.025 ± 0.004 | 0.278 ± 0.04 | 0.08 ± 0.01 | 0.022 ± 0.004 | 0.878 ± 0.004 | 0.545 ± 0.009 | 0.368 ± 0.007 | 0.771 ± 0.007 |
| ridge_tissue+snp_lm_old | 0.025 ± 0.004 | 0.263 ± 0.031 | 0.078 ± 0.009 | 0.023 ± 0.005 | 0.878 ± 0.004 | 0.545 ± 0.009 | 0.368 ± 0.007 | 0.77 ± 0.008 |
| drug_dose_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.877 ± 0.005 | 0.547 ± 0.009 | 0.369 ± 0.007 | 0.769 ± 0.008 |
| nn_tissue_only | 0.038 ± 0.016 | 0.274 ± 0.037 | 0.099 ± 0.027 | 0.036 ± 0.015 | 0.874 ± 0.004 | 0.555 ± 0.01 | 0.375 ± 0.007 | 0.762 ± 0.008 |
| nn_geno_pc | 0.032 ± 0.014 | 0.196 ± 0.041 | 0.084 ± 0.023 | 0.032 ± 0.012 | 0.864 ± 0.004 | 0.577 ± 0.008 | 0.389 ± 0.006 | 0.743 ± 0.008 |
| nn_snp_lm_old | 0.032 ± 0.03 | 0.228 ± 0.021 | 0.073 ± 0.049 | 0.028 ± 0.028 | 0.862 ± 0.008 | 0.579 ± 0.016 | 0.389 ± 0.01 | 0.741 ± 0.014 |
| nn_mutations__shuf | 0.026 ± 0.006 | 0.207 ± 0.04 | 0.064 ± 0.034 | 0.023 ± 0.006 | 0.861 ± 0.005 | 0.582 ± 0.011 | 0.391 ± 0.006 | 0.738 ± 0.008 |
| nn_mutations | 0.014 ± 0.013 | 0.305 ± 0.077 | 0.071 ± 0.016 | 0.008 ± 0.012 | 0.86 ± 0.005 | 0.584 ± 0.004 | 0.391 ± 0.004 | 0.736 ± 0.007 |
| nn_snp_lm_fixed | 0.007 ± 0.016 | 0.189 ± 0.041 | 0.057 ± 0.019 | 0.01 ± 0.01 | 0.858 ± 0.003 | 0.588 ± 0.007 | 0.396 ± 0.003 | 0.732 ± 0.004 |
| nn_snp_lm_fixed__shuf | 0.013 ± 0.004 | 0.181 ± 0.048 | 0.051 ± 0.018 | 0.013 ± 0.007 | 0.858 ± 0.005 | 0.589 ± 0.013 | 0.396 ± 0.006 | 0.732 ± 0.01 |
| nn_geno_pc__shuf | 0.024 ± 0.02 | 0.203 ± 0.045 | 0.05 ± 0.027 | 0.021 ± 0.017 | 0.857 ± 0.005 | 0.59 ± 0.012 | 0.395 ± 0.007 | 0.731 ± 0.011 |
| drug_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.53 ± 0.005 | 0.965 ± 0.017 | 0.599 ± 0.011 | 0.281 ± 0.006 |
| dose_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.46 ± 0.007 | 1.01 ± 0.013 | 0.617 ± 0.011 | 0.211 ± 0.007 |
| global_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.138 ± 0.019 | 0.681 ± 0.016 | -0.0 ± 0.0 |

## cold_drug

| model | r_within | r_controls | r_within_variable | rho_within | r_pooled | rmse | mae | r2 |
|---|---|---|---|---|---|---|---|---|
| ridge_chem_dose+cell | 0.234 ± 0.009 | 0.411 ± 0.205 | 0.359 ± 0.006 | 0.225 ± 0.007 | 0.559 ± 0.035 | 0.945 ± 0.043 | 0.593 ± 0.016 | 0.309 ± 0.042 |
| ridge_chem_dose | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.538 ± 0.036 | 0.961 ± 0.042 | 0.602 ± 0.016 | 0.286 ± 0.042 |
| nn_mutations | 0.193 ± 0.012 | 0.34 ± 0.162 | 0.255 ± 0.013 | 0.187 ± 0.011 | 0.508 ± 0.047 | 1.006 ± 0.044 | 0.597 ± 0.02 | 0.215 ± 0.075 |
| nn_geno_pc | 0.199 ± 0.016 | 0.338 ± 0.162 | 0.262 ± 0.018 | 0.192 ± 0.015 | 0.505 ± 0.044 | 1.008 ± 0.039 | 0.596 ± 0.018 | 0.212 ± 0.073 |
| nn_tissue_only | 0.064 ± 0.005 | 0.208 ± 0.111 | 0.097 ± 0.009 | 0.059 ± 0.006 | 0.494 ± 0.047 | 1.009 ± 0.04 | 0.603 ± 0.018 | 0.21 ± 0.072 |
| nn_mutations__shuf | 0.194 ± 0.008 | 0.318 ± 0.167 | 0.252 ± 0.018 | 0.185 ± 0.009 | 0.503 ± 0.046 | 1.009 ± 0.044 | 0.6 ± 0.02 | 0.21 ± 0.068 |
| nn_snp_lm_old | 0.181 ± 0.027 | 0.324 ± 0.166 | 0.238 ± 0.02 | 0.172 ± 0.025 | 0.503 ± 0.047 | 1.01 ± 0.043 | 0.599 ± 0.021 | 0.209 ± 0.083 |
| nn_geno_pc__shuf | 0.179 ± 0.02 | 0.325 ± 0.164 | 0.243 ± 0.025 | 0.171 ± 0.02 | 0.503 ± 0.045 | 1.01 ± 0.045 | 0.599 ± 0.02 | 0.208 ± 0.075 |
| nn_snp_lm_fixed__shuf | 0.169 ± 0.02 | 0.274 ± 0.137 | 0.221 ± 0.016 | 0.158 ± 0.019 | 0.499 ± 0.05 | 1.012 ± 0.046 | 0.599 ± 0.02 | 0.205 ± 0.078 |
| nn_snp_lm_fixed | 0.172 ± 0.018 | 0.318 ± 0.149 | 0.227 ± 0.02 | 0.161 ± 0.018 | 0.498 ± 0.042 | 1.018 ± 0.04 | 0.602 ± 0.018 | 0.196 ± 0.07 |
| dose_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.438 ± 0.028 | 1.026 ± 0.046 | 0.623 ± 0.013 | 0.187 ± 0.03 |
| global_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.138 ± 0.057 | 0.681 ± 0.018 | -0.001 ± 0.001 |

## cold_cold

| model | r_within | r_controls | r_within_variable | rho_within | r_pooled | rmse | mae | r2 |
|---|---|---|---|---|---|---|---|---|
| ridge_tissue | 0.017 ± 0.012 | 0.165 ± 0.125 | 0.071 ± 0.024 | 0.016 ± 0.009 | 0.537 ± 0.037 | 0.961 ± 0.055 | 0.602 ± 0.023 | 0.283 ± 0.046 |
| ridge_tissue+ploidy | 0.019 ± 0.011 | 0.194 ± 0.124 | 0.069 ± 0.023 | 0.018 ± 0.011 | 0.537 ± 0.037 | 0.961 ± 0.055 | 0.602 ± 0.023 | 0.283 ± 0.046 |
| ridge_tissue+mutations | 0.016 ± 0.01 | 0.21 ± 0.126 | 0.068 ± 0.022 | 0.013 ± 0.007 | 0.537 ± 0.037 | 0.961 ± 0.055 | 0.602 ± 0.023 | 0.283 ± 0.046 |
| ridge_tissue+snp_lm_old | 0.016 ± 0.015 | 0.169 ± 0.138 | 0.066 ± 0.021 | 0.015 ± 0.014 | 0.537 ± 0.037 | 0.961 ± 0.055 | 0.602 ± 0.023 | 0.283 ± 0.046 |
| ridge_tissue+geno_pc | 0.013 ± 0.011 | 0.157 ± 0.117 | 0.064 ± 0.024 | 0.012 ± 0.01 | 0.537 ± 0.037 | 0.961 ± 0.055 | 0.602 ± 0.023 | 0.283 ± 0.046 |
| ridge_tissue+snp_lm_fixed | 0.011 ± 0.015 | 0.183 ± 0.141 | 0.064 ± 0.018 | 0.009 ± 0.014 | 0.537 ± 0.037 | 0.961 ± 0.055 | 0.602 ± 0.023 | 0.283 ± 0.046 |
| ridge_chem_dose | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.536 ± 0.037 | 0.962 ± 0.055 | 0.602 ± 0.023 | 0.282 ± 0.045 |
| nn_tissue_only | 0.014 ± 0.017 | 0.147 ± 0.101 | 0.039 ± 0.029 | 0.015 ± 0.015 | 0.488 ± 0.05 | 1.014 ± 0.049 | 0.606 ± 0.024 | 0.199 ± 0.083 |
| nn_geno_pc | 0.015 ± 0.016 | 0.146 ± 0.111 | 0.042 ± 0.019 | 0.016 ± 0.014 | 0.487 ± 0.047 | 1.021 ± 0.05 | 0.61 ± 0.024 | 0.189 ± 0.07 |
| nn_snp_lm_old | 0.013 ± 0.037 | 0.128 ± 0.101 | 0.036 ± 0.04 | 0.012 ± 0.031 | 0.484 ± 0.05 | 1.023 ± 0.053 | 0.609 ± 0.026 | 0.184 ± 0.095 |
| nn_geno_pc__shuf | 0.012 ± 0.018 | 0.099 ± 0.12 | 0.022 ± 0.025 | 0.011 ± 0.013 | 0.481 ± 0.044 | 1.024 ± 0.049 | 0.61 ± 0.023 | 0.184 ± 0.078 |
| nn_mutations__shuf | 0.013 ± 0.007 | 0.099 ± 0.093 | 0.034 ± 0.031 | 0.012 ± 0.006 | 0.48 ± 0.047 | 1.026 ± 0.05 | 0.613 ± 0.025 | 0.181 ± 0.078 |
| nn_mutations | 0.005 ± 0.013 | 0.123 ± 0.09 | 0.028 ± 0.016 | 0.001 ± 0.011 | 0.485 ± 0.044 | 1.026 ± 0.052 | 0.613 ± 0.025 | 0.181 ± 0.076 |
| dose_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.436 ± 0.031 | 1.026 ± 0.06 | 0.623 ± 0.02 | 0.183 ± 0.035 |
| nn_snp_lm_fixed | 0.001 ± 0.019 | 0.096 ± 0.072 | 0.033 ± 0.02 | 0.003 ± 0.015 | 0.483 ± 0.051 | 1.028 ± 0.055 | 0.613 ± 0.025 | 0.176 ± 0.096 |
| nn_snp_lm_fixed__shuf | 0.004 ± 0.008 | 0.102 ± 0.09 | 0.032 ± 0.017 | 0.005 ± 0.007 | 0.484 ± 0.05 | 1.028 ± 0.056 | 0.613 ± 0.025 | 0.176 ± 0.096 |
| global_mean | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.137 ± 0.076 | 0.681 ± 0.028 | -0.002 ± 0.002 |

## Positive controls (known mutation-drug links)

```
      mutation        drug  dose  n_mut  n_wt  expected  effect      p
  BRAF_Hotspot  dabrafenib   2.5     31   270 sensitive -1.2643 0.0000
  BRAF_Hotspot vemurafenib   2.5     23   232 sensitive -0.7799 0.0000
  BRAF_Hotspot    PLX-4720   2.5     38   304 sensitive -0.8287 0.0002
  BRAF_Hotspot      AZ-628   2.5     37   298 sensitive -1.1531 0.0000
  BRAF_Hotspot  trametinib   2.5     38   299 sensitive -0.8531 0.0009
  BRAF_Hotspot selumetinib   2.5     39   307 sensitive -1.1207 0.0000
  BRAF_Hotspot cobimetinib   2.5     34   259 sensitive -0.5042 0.0084
  BRAF_Hotspot  PD-0325901   2.5     39   302 sensitive -0.8343 0.0003
  TP53_Hotspot idasanutlin   2.5    181   156 resistant  1.2437 0.0000
  TP53_Hotspot     AMG-232   2.5    179   155 resistant  1.4966 0.0000
  TP53_Hotspot    nutlin-3   2.5    181   154 resistant  0.5334 0.0000
 TP53_Damaging idasanutlin   2.5    226   111 resistant  1.6923 0.0000
 TP53_Damaging     AMG-232   2.5    226   108 resistant  2.2589 0.0000
 TP53_Damaging    nutlin-3   2.5    228   107 resistant  0.8498 0.0000
PIK3CA_Hotspot   alpelisib   2.5     36   226 sensitive -0.5704 0.0000
PIK3CA_Hotspot   taselisib   2.5     47   290 sensitive -1.2383 0.0000
PIK3CA_Hotspot    GDC-0941   2.5     47   292 sensitive -0.5259 0.0000
  KRAS_Hotspot   erlotinib   2.5     70   268 resistant  0.1785 0.0296
  KRAS_Hotspot   gefitinib   2.5     58   211 resistant  0.0828 0.2821
  KRAS_Hotspot    afatinib   2.5     60   239 resistant -0.0064 0.7582
  KRAS_Hotspot   lapatinib   2.5     70   272 resistant  0.0618 0.1719
```

## Does genotype add anything beyond tissue? (gain over tissue-only)

| regime | endpoint | family | set | folds | delta | lo | hi | p | p_holm | p_null | signal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cold_cell | r_within | ridge | snp_lm_old | 5 | -0.0039 | -0.0109 | 0.0031 | 0.1939 | nan | 0.2289 | False |
| cold_cell | r_within | ridge | ploidy | 5 | -0.0005 | -0.0047 | 0.0038 | 0.7647 | nan | 0.0149 | False |
| cold_cell | r_within | ridge | snp_lm_fixed | 5 | -0.0044 | -0.0107 | 0.0020 | 0.1274 | 0.3823 | 0.4726 | False |
| cold_cell | r_within | ridge | geno_pc | 5 | -0.0020 | -0.0035 | -0.0006 | 0.0164 | 0.0822 | 0.5970 | False |
| cold_cell | r_within | ridge | mutations | 5 | 0.0021 | -0.0027 | 0.0068 | 0.2915 | 0.5830 | 0.0448 | False |
| cold_cell | r_within | nn | snp_lm_old | 5 | -0.0054 | -0.0480 | 0.0372 | 0.7422 | nan | nan | False |
| cold_cell | r_within | nn | snp_lm_fixed | 5 | -0.0304 | -0.0591 | -0.0017 | 0.0423 | 0.1877 | 0.6103 | False |
| cold_cell | r_within | nn | geno_pc | 5 | -0.0053 | -0.0268 | 0.0161 | 0.5273 | 1.0000 | 0.5278 | False |
| cold_cell | r_within | nn | mutations | 5 | -0.0235 | -0.0552 | 0.0081 | 0.1082 | 0.3246 | 0.2348 | False |
| cold_cell | r_controls | ridge | snp_lm_old | 5 | -0.0009 | -0.0333 | 0.0315 | 0.9443 | nan | 0.0348 | False |
| cold_cell | r_controls | ridge | ploidy | 5 | 0.0256 | -0.0390 | 0.0902 | 0.3331 | nan | 0.0050 | False |
| cold_cell | r_controls | ridge | snp_lm_fixed | 5 | 0.0148 | -0.0433 | 0.0729 | 0.5186 | 0.5830 | 0.0050 | False |
| cold_cell | r_controls | ridge | geno_pc | 5 | -0.0082 | -0.0185 | 0.0020 | 0.0899 | 0.3598 | 0.5771 | False |
| cold_cell | r_controls | ridge | mutations | 5 | 0.0989 | 0.0431 | 0.1547 | 0.0079 | 0.0475 | 0.0050 | True |
| cold_cell | r_controls | nn | snp_lm_old | 5 | -0.0455 | -0.1143 | 0.0232 | 0.1398 | nan | nan | False |
| cold_cell | r_controls | nn | snp_lm_fixed | 5 | -0.0850 | -0.1620 | -0.0080 | 0.0375 | 0.1877 | 0.7706 | False |
| cold_cell | r_controls | nn | geno_pc | 5 | -0.0779 | -0.1295 | -0.0264 | 0.0137 | 0.0824 | 0.8008 | False |
| cold_cell | r_controls | nn | mutations | 5 | 0.0313 | -0.1060 | 0.1686 | 0.5609 | 1.0000 | 0.1379 | False |
| cold_cold | r_within | ridge | snp_lm_old | 5 | -0.0003 | -0.0113 | 0.0106 | 0.9380 | nan | 0.2736 | False |
| cold_cold | r_within | ridge | ploidy | 5 | 0.0021 | -0.0067 | 0.0109 | 0.5397 | nan | 0.1642 | False |
| cold_cold | r_within | ridge | snp_lm_fixed | 5 | -0.0059 | -0.0237 | 0.0120 | 0.4120 | 1.0000 | 0.9353 | False |
| cold_cold | r_within | ridge | geno_pc | 5 | -0.0033 | -0.0090 | 0.0025 | 0.1913 | 0.9565 | 0.8060 | False |
| cold_cold | r_within | ridge | mutations | 5 | -0.0012 | -0.0079 | 0.0055 | 0.6506 | 1.0000 | 0.6617 | False |
| cold_cold | r_within | nn | snp_lm_old | 5 | -0.0016 | -0.0455 | 0.0424 | 0.9261 | nan | nan | False |
| cold_cold | r_within | nn | snp_lm_fixed | 5 | -0.0136 | -0.0484 | 0.0212 | 0.3398 | 1.0000 | 0.7945 | False |
| cold_cold | r_within | nn | geno_pc | 5 | 0.0013 | -0.0173 | 0.0198 | 0.8594 | 1.0000 | 0.7371 | False |
| cold_cold | r_within | nn | mutations | 5 | -0.0096 | -0.0560 | 0.0368 | 0.5967 | 1.0000 | 0.4183 | False |
| cold_cold | r_controls | ridge | snp_lm_old | 5 | 0.0033 | -0.0626 | 0.0692 | 0.8955 | nan | 0.1791 | False |
| cold_cold | r_controls | ridge | ploidy | 5 | 0.0289 | -0.0150 | 0.0727 | 0.1420 | nan | 0.0199 | False |
| cold_cold | r_controls | ridge | snp_lm_fixed | 5 | 0.0181 | -0.0278 | 0.0640 | 0.3353 | 1.0000 | 0.0249 | False |
| cold_cold | r_controls | ridge | geno_pc | 5 | -0.0086 | -0.0380 | 0.0209 | 0.4644 | 1.0000 | 0.7164 | False |
| cold_cold | r_controls | ridge | mutations | 5 | 0.0451 | -0.0031 | 0.0933 | 0.0603 | 0.3621 | 0.0050 | False |
| cold_cold | r_controls | nn | snp_lm_old | 5 | -0.0188 | -0.1188 | 0.0812 | 0.6291 | nan | nan | False |
| cold_cold | r_controls | nn | snp_lm_fixed | 5 | -0.0511 | -0.1294 | 0.0271 | 0.1439 | 0.8637 | 0.8727 | False |
| cold_cold | r_controls | nn | geno_pc | 5 | -0.0011 | -0.0380 | 0.0357 | 0.9352 | 1.0000 | 0.1208 | False |
| cold_cold | r_controls | nn | mutations | 5 | -0.0233 | -0.1314 | 0.0848 | 0.5818 | 1.0000 | 0.6864 | False |

Signal = gain of at least {'r_within': 0.02, 'r_controls': 0.05}, Holm p < 0.05, and better than genotypes shuffled within tissue (p_null < 0.05).