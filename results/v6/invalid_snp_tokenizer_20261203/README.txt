SUPERSEDED. DO NOT CITE OR REUSE THESE FILES.

These are the outputs of the first full run of the SNP embedding, kept on purpose as a record of a
fault and of how it was caught. They are not the results reported in the paper.

The fault: under transformers 5 the tokenizer collapsed every sequence segment to a single unknown
token, so the arm named snp_lm_fixed here is identical for every cell line. It was detected because
real and shuffled genotypes gave identical results. Every other feature set in the run was
unaffected.

What to use instead: results/v6/corrected/ for PRISM and results/v6_gdsc/corrected/ for GDSC, where
the embedding arm is named snp_native. Those were produced with the tokenizer released alongside the
checkpoint. src/11_tokenizer_check.py is the check that compares the two tokenizers, and
src/13_corrected_rule.py asserts that the unaffected saved results reproduce to within 1e-9 before
computing anything new.

Background: "Known corrections" in the top-level README, and the rerun note in src/analysis_plan.md.
No script in this repository reads this directory.
