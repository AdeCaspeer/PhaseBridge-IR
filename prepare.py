"""Prepare spectra and targets from local inputs. No network access."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from data import GRID, manifest
from data.labeling import label
from scipy.interpolate import PchipInterpolator

# Cohort-level fingerprints check reproducibility without publishing individual
# spectrum hashes, structures or labels. The gas fingerprint covers training only.
REFERENCE = {
    "gas": "0016dcdf6c82befd2c13be50b35362a50e451f2602e9398a0eab77d4b01062b8",
    "solid": "efea3bfc630083a12ba470b14faa9f82f2011d3f20e75ab7e5c7b6e837b23122",
    "liquid": "a8300f818766a962a2c9a9ea89fa275680674847d35696f8d9d1f63848c259b4",
}


def normalize(x, y, xunit="1/CM", yunit="ABSORBANCE"):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xunit.upper().strip() not in ("1/CM", "CM-1", "MICROMETERS"):
        raise ValueError("Unknown unit of wavenumber or wavelength")
    if yunit.upper().strip() not in ("TRANSMITTANCE", "ABSORBANCE"):
        raise ValueError("Unknown intensity unit")
    if (
        x.ndim != 1
        or x.shape != y.shape
        or len(x) < 400
        or not np.isfinite([x, y]).all()
        or x.min() <= 0
    ):
        raise ValueError("Invalid coordinates")
    if xunit.upper().strip() == "MICROMETERS":
        x = 10000.0 / x
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    if np.diff(x).min() <= 0 or np.diff(x).max() > 20 or x[0] > GRID[0] or x[-1] < GRID[-1]:
        raise ValueError("Expected monotone coverage of 700-3700 cm^-1 without gaps >20 cm^-1")
    if yunit.upper().strip() == "TRANSMITTANCE":
        if y.min() <= 0 or y.max() > 1.2:
            raise ValueError("Expected fractional transmittance")
        y = -np.log10(y)
    a = PchipInterpolator(x, y, extrapolate=False)(GRID)
    if not np.isfinite(a).all() or np.ptp(a) <= 1e-6:
        raise ValueError("Invalid intensity range")
    scaled = ((a - a.min()) / np.ptp(a)).astype("<f4")
    if (
        scaled.std() < 0.02
        or np.quantile(scaled, 0.99) < 0.05
        or np.median(scaled) > 0.85
        or np.mean(np.abs(np.diff(scaled)) < 1e-7) > 0.50
    ):
        raise ValueError("Failed spectral quality check")
    return scaled


def signals(path, needed):
    """Read the original export or a WebBook CSV with species and spectrum indices."""
    csv.field_size_limit(20_000_000)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        old = "filename" in reader.fieldnames
        keys = (
            ("x_coords", "y_coords", "xunits", "yunits")
            if old
            else ("x_values_json", "y_values_json", "x_units", "y_units")
        )
        if not set(keys).issubset(reader.fieldnames):
            raise ValueError("The export must contain coordinate arrays and both units.")
        for row in reader:
            name = (
                row["filename"]
                if old
                else row["species_id"] + "_IR_" + row["spectrum_index"] + ".jdx"
            )
            rid = "nist:" + name
            if rid not in needed:
                continue
            arrays = [np.fromstring(row[k].strip()[1:-1], sep=",", dtype=float) for k in keys[:2]]
            yield rid, normalize(*arrays, row[keys[2]], row[keys[3]])


def local_structures(path, needed):
    """Join locally held structures by spectrum ID, never by row position."""
    structures = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"record_id", "smiles"}.issubset(reader.fieldnames or []):
            raise ValueError("The local structure file needs record_id and smiles columns.")
        for row in reader:
            rid = row["record_id"]
            if rid not in needed:
                continue
            value = (row["smiles"] or "").strip()
            if not value or rid in structures:
                raise ValueError(f"Missing or duplicate structure for {rid}")
            structures[rid] = value
    missing = needed.difference(structures)
    if missing:
        raise ValueError(f"{len(missing)} structures missing, including {sorted(missing)[:5]}")
    return structures


def prepare(paths, out, phase, structures):
    records = manifest().copy()
    target_blocks = {r["block"] for p in ("solid", "liquid") for r in records[p]}
    records["gas"] = [r for r in records["gas"] if r["role"] == "gas_train"]
    if len(records["gas"]) != 5473 or target_blocks.intersection(
        r["block"] for r in records["gas"]
    ):
        raise ValueError("Gas training membership changed")
    if phase != "both":
        records.pop("liquid" if phase == "solid" else "solid")
    needed = {r["record_id"] for group in records.values() for r in group}
    smiles = local_structures(structures, needed)
    spectra = {}
    for path in paths:
        for rid, x in signals(path, needed):
            if rid in spectra and not np.array_equal(spectra[rid], x):
                raise ValueError(f"Conflicting local spectra for {rid}")
            spectra[rid] = x
    missing = set(needed) - set(spectra)
    if missing:
        raise ValueError(f"{len(missing)} spectra missing, including {sorted(missing)[:5]}")
    result = {"grid": GRID}
    for p, group in records.items():
        ids = [r["record_id"] for r in group]
        Y, A = [], []
        for rid in ids:
            y, aux = label(smiles[rid])
            Y.append(y)
            A.append(aux)
        result[p + "_ids"] = np.array(ids)
        result[p + "_X"] = np.stack([spectra[k] for k in ids]).astype("<f4", copy=False)
        result[p + "_Y"] = np.array(Y, dtype=np.uint8)
        result[p + "_aux"] = np.array(A, dtype=np.uint8)
        digest = hashlib.sha256()
        for key in ("_X", "_Y", "_aux"):
            digest.update(result[p + key].tobytes())
        if digest.hexdigest() != REFERENCE[p]:
            raise ValueError(
                f"{p} differs from the benchmark. Check local spectra, units, "
                "structure assignments and RDKit version."
            )
        print(p, len(ids), "spectra and local targets validated")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as stream:
        np.savez_compressed(stream, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="+", type=Path, help="NIST IR export(s) with coordinates and units"
    )
    parser.add_argument("--phase", choices=["solid", "liquid", "both"], default="both")
    parser.add_argument(
        "--structures", type=Path, required=True, help="Local CSV with record_id and smiles columns"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/data.npz"))
    args = parser.parse_args()
    prepare(args.csv, args.out, args.phase, args.structures)
