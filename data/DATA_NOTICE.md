# Data notice

The modelling tables in this release are curated derivatives of bioactivity records retrieved from **ChEMBL release 36**, accessed **19 February 2026**, for human EGFR target **CHEMBL203**. The release includes the curated input table, processed ligand-mutation-context tables, and exact split definitions used for the reported analyses.

Only IC50 records with valid ChEMBL pChEMBL values were retained for modelling. Values are treated as pIC50. The initial broader retrieval also included Ki and Kd records only to identify ligands associated with C797S-containing assays for conservative ligand-level exclusion from Stage 1 pretraining. Ki and Kd measurements were not pooled with IC50 values and were not used as model labels.

Users must comply with the applicable ChEMBL data terms and cite the relevant ChEMBL reference when using the source or curated data. The code license does not replace or alter the terms that apply to source data.
