Treatment-mean baseline on GDSC log IC50. Exploratory, outside the decision rule.

Written by src/19_gdsc_drug_mean.py. See that file's docstring for the design and for the
reasons this is not a reproduction of any published model.

What it measures
  Each held-out log IC50 is predicted by the mean log IC50 of its own treatment, computed
  on training rows only. The model knows which drug was given in which screen and nothing
  about the cell line. Response is LN_IC50 of GDSC release 8.5, a positive affine transform
  of log10(IC50 in M), so Pearson r and R2 are comparable to figures published on that scale.

Result
  978 lines, 697 drug-by-screen treatments, 575,197 values.
  pooled r 0.852, R2 0.726, both under 8-fold cross-validation over values and over cell lines.
  Stable at r 0.847 to 0.855 and R2 0.717 to 0.731 across each screen alone, drugs pooled
  across screens, a 608 by 111 submatrix, and three fold seeds.

Why the two split schemes agree exactly
  The predictor ignores cell lines, so grouping the folds by cell line cannot change it. That
  is the content of the comparison: a pooled correlation across drugs is close to the square
  root of the between-drug variance share, here 0.727, and stays high whether or not the model
  uses the cell line. A within-treatment correlation is undefined for this baseline, because
  the prediction is constant for each treatment, which is why the manuscript measures within
  each drug and dose.

Relation to the manuscript
  The manuscript's minimum baseline, a mean by drug and dose, reaches a pooled correlation of
  0.877 in PRISM. That figure is on LFC and carries a dose axis which the published GDSC
  response does not, so it cannot be set against pooled figures reported on GDSC log IC50.
  This directory supplies the comparable quantity on the GDSC scale.
