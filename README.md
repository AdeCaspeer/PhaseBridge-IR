# PhaseBridge-IR

PhaseBridge-IR identifies 16 functional groups from a single infrared spectrum after gas-phase pretraining and solid- or liquid-phase adaptation.

## Environment

Python 3.12 · PyTorch 2.7.1 · RDKit 2026.03.6

```bash
python -m pip install -r requirements.txt
```

## Data

[CrossPhaseIR-Bench](data/) lists NIST record IDs and split assignments. Obtain the spectra and molecular structures independently from the [NIST Chemistry WebBook](https://webbook.nist.gov/chemistry/). The code computes labels locally.

## Usage

```bash
python prepare.py raw/spectra.csv --structures raw/structures.csv
python train.py --phase solid --budget 5
python evaluate.py --phase solid --budget 5
```

The example runs five folds for one seed and draw. Use `python train.py --help` for baselines and other budgets. Model weights are trained locally.

## License

The PhaseBridge-IR source code is released under the [MIT License](LICENSE). The original NIST spectra and molecular structures are outside the scope of this license.
