# Data

None of the source data are redistributed here. Each is public, and each carries its own terms, which
in several cases forbid redistribution or require registration. Obtain each from its own source and
place it as shown. Paths are relative to the repository root unless noted.

| Input | Source | Release used | Placed at |
| --- | --- | --- | --- |
| Drug response | PRISM Repurposing secondary screen, via DepMap | 19Q4 secondary screen | `data/v6/` (see `01_prepare_data.py`) |
| Drug response, replication | GDSC, fitted dose-response AUC | release 8.5, October 2023 | `data/GDSC/` |
| SNP-array genotypes | COSMIC Cell Lines Project, complete genotypes | per cell line, `<cosmic_id>_complexGenotypes.csv.gz` | `data/COSMIC_genotypes/` |
| Somatic mutations | DepMap, hotspot and damaging matrices | Public 24Q4 | `data/v6/Omics*24Q4.csv` |
| Cell-line annotation | DepMap, lineage and identifiers | Public 24Q4 | `data/v6/` |

COSMIC requires a registered account and its licence does not permit redistribution. DepMap and GDSC are
released under their own open terms; check the version in force when you download.

Pretrained model checkpoints are pulled from Hugging Face at run time and are not stored here:

- `ibm-research/biomed.dna.snp.modernbert.113m.v1` for SNP genotypes, used with the tokenizer released
  alongside the checkpoint rather than the one bundled with the software library. See the note in the
  top-level README.
- `ibm-research/MoLFormer-XL-both-10pct` for compound SMILES.

`01_prepare_data.py` writes the derived matrices into `data/v6/`. Those are large, are fully reproducible
from the sources above, and are deliberately not committed. The largest is the genotype dosage matrix at
roughly 290 MB.

## functional_groups.json

The one data file written for this project: 63 functional groups with SMARTS patterns, used by
`06_attribution.py` and `18_fg_interaction.py`. Covered by this repository's licence.
