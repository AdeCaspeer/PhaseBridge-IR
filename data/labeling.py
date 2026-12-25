"""Ordered SMARTS targets and structure-derived auxiliary supervision."""

import json
from pathlib import Path

import numpy as np
from rdkit import Chem

SMARTS = json.loads(Path(__file__).with_name("smarts.json").read_text(encoding="utf-8"))
LABELS = tuple(SMARTS)
PATTERNS = [Chem.MolFromSmarts(s) for s in SMARTS.values()]


def label(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    y = [int(mol.HasSubstructMatch(p)) for p in PATTERNS]
    return y, annotate(mol, y)


PATS = {
    "CX_F": "[#6]F",
    "CX_Cl": "[#6]Cl",
    "CX_Br": "[#6]Br",
    "CX_I": "[#6]I",
    "arylX": "[c][F,Cl,Br,I]",
    "alkylX": "[CX4][F,Cl,Br,I]",
    "alkyne": "[#6]#[#6]",
    "terminal_alkyne": "[#6]#[CH]",
    "aryl_CN": "[c][CX2]#[NX1]",
    "nonaryl_CN": "[!c][CX2]#[NX1]",
    "NNN": "[#7]~[#7]~[#7]",
    "cumulated": "[*]=[*]=[*]",
    "phenol": "[c][OX2H]",
    "alcohol_sp3": "[CX4][OX2H]",
    "NH_amide": "[NX3;!H0][CX3](=[OX1])[#6]",
    "sub_amide": "[NX3;H0][CX3](=[OX1])[#6]",
    "diacyl_N": "[#6][CX3](=[OX1])[NX3][CX3](=[OX1])[#6]",
    "nonamide_NH": "[NX3;!H0;!$(NC=O)]",
    "ether_aryl": "[c][OX2;!$(OC=O)][#6]",
    "aryl_CO": "c[CX3](=O)",
    "aryl_acid": "c[CX3](=O)[OX2H1]",
    "aldehyde": "[CX3H1](=O)[#6]",
}
MOL = {k: Chem.MolFromSmarts(v) for k, v in PATS.items()}
RING = [Chem.MolFromSmarts(v) for v in ["*-!:aa-!:*", "*-!:aaa-!:*", "*-!:aaaa-!:*"]]
NAMES = list(PATS) + [
    "multi_aryl",
    "polycyclic_aromatic",
    "ortho_repeat",
    "meta_repeat",
    "para_repeat",
    "multiple_CX",
    "HAC>=15",
    "HAC>=21",
]


def annotate(mol, y):
    if mol is None:
        raise ValueError("Bad molecule")
    a = [int(mol.HasSubstructMatch(v)) for v in MOL.values()]
    cnt = [len(mol.GetSubstructMatches(q)) for q in RING]
    rings = sum(
        all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ids)
        for ids in mol.GetRingInfo().AtomRings()
    )
    n = mol.GetNumHeavyAtoms()
    n_x = sum(len(mol.GetSubstructMatches(MOL[k])) for k in NAMES[:4])
    assert bool(n_x) == bool(y[4])
    assert bool(a[14] or a[15]) == bool(y[10])
    assert np.array_equal(np.array(cnt) > 0, y[13:])
    return a + [rings >= 2, rings >= 3, *[v > 1 for v in cnt], n_x >= 2, n >= 15, n >= 21]
