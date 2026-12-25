# CrossPhaseIR-Bench v2.0.3

- [manifest.csv](manifest.csv) lists 10,213 NIST measurement IDs and split assignments. The ID includes the spectrum index, which distinguishes measurements of the same species. The `block` and `split_cluster` fields are project-specific group IDs. Only `gas_train` is used for source training.
- [splits.csv](splits.csv) lists ordered, zero-based training indices within each target phase. Test rows have the matching fold in the manifest. Solid budgets are 5, 10, 25, 50 and 100%. Liquid uses 100%. Draws 1016–1020 apply to partial budgets. Full budgets use draw 1016.
- [pairs.csv](pairs.csv) identifies held-out gas/solid, gas/liquid and pellet/mull pairs. The 61 additional mull spectra in `arm_2` are diagnostic only.

## Local inputs

Obtain the measurements and structures independently from the [NIST Chemistry WebBook](https://webbook.nist.gov/chemistry/). Keep both CSV files in `raw/` on your machine.

- `spectra.csv` needs `filename`, `x_coords`, `y_coords`, `xunits` and `yunits`. Use the record ID without its `nist:` prefix as the filename. Store each coordinate array as a bracketed, comma-separated list.
- `structures.csv` needs `record_id` and `smiles`. Use the complete ID for each measurement. RDKit generates 16 labels from the [SMARTS rules](smarts.json) and 30 auxiliary targets from [labeling.py](labeling.py).

Preparation checks the combined spectra and targets for each phase against a single reference checksum. Historical measurements may differ from current records. For solid experiments alone, add `--phase solid` to the preparation command.

## Local experiments

`python train.py --phase solid --budget 5 --fold 0 --smoke` runs a short pipeline check. Smoke results are excluded from evaluation.

Use seeds 1016–1018 with every applicable draw. Evaluation defaults to seed and draw 1016. Once all runs exist, `python evaluate.py --phase solid --budget 5 --all --against DualHead` compares against the three-stage DualHead with 10,000 paired block resamples.

`python predict.py runs/PhaseBridge-IR/solid_p5_d1016/fold0/final_1016.pt spectra.npz` returns probabilities from a locally trained model. Supply `grid` (700–3700 cm⁻¹ in ascending 2 cm⁻¹ steps) and absorbance `X` of shape `(n, 1501)`. The decision threshold is 0.5.
