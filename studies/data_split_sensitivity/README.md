# Data-split sensitivity study

This separate study tests whether the seed-42 conclusion is stable when the data partition changes and compares Bemis–Murcko scaffold splitting with compound-grouped random splitting.

## Controlled design

- Split methods: scaffold and compound-grouped random.
- Split seeds: 42, 123 and 2024.
- Training randomness is fixed at seed 42 for every split.
- Split fractions remain unchanged.
- Existing SDF conformers are reused unchanged.
- The model architecture is selected after the seed-42 pharmacophore-improvement comparison.
- Split seed 42 is reused as the baseline; only split seeds 123 and 2024 require new training.

Keeping the training seed fixed separates data-partition sensitivity from optimization-seed variability.

The compound-grouped random split prevents the same compound from crossing partitions, but related Bemis–Murcko scaffolds may still occur in both training and test sets. The scaffold split also separates those frameworks and is therefore the more stringent chemical-generalization test. Group-random performance may consequently be higher; both are reported rather than treated as interchangeable estimates.

The folder contains split generation, Stage-1 pretraining, Stage-2 fine-tuning, evaluation, across-seed comparison and scaffold-versus-random comparison scripts.
