"""Implicit-solvent registry: canonical key → ORCA and Gaussian 16 solvent names."""
from __future__ import annotations

from typing import Dict, Tuple

_SOLVENTS: Dict[str, Tuple[str, str]] = {
    "water":           ("water",           "Water"),
    "acetonitrile":    ("acetonitrile",    "Acetonitrile"),
    "dmf":             ("DMF",             "N,N-DiMethylFormamide"),
    "dmso":            ("DMSO",            "DiMethylSulfoxide"),
    "methanol":        ("methanol",        "Methanol"),
    "ethanol":         ("ethanol",         "Ethanol"),
    "thf":             ("THF",             "TetraHydroFuran"),
    "dichloromethane": ("CH2Cl2",          "DiChloroMethane"),
    "chloroform":      ("chloroform",      "Chloroform"),
    "toluene":         ("toluene",         "Toluene"),
    "benzene":         ("benzene",         "Benzene"),
    "acetone":         ("acetone",         "Acetone"),
    "hexane":          ("hexane",          "n-Hexane"),
}

_ALIASES: Dict[str, str] = {
    "h2o":                    "water",
    "mecn":                   "acetonitrile",
    "acn":                    "acetonitrile",
    "ch3cn":                  "acetonitrile",
    "n,n-dimethylformamide":  "dmf",
    "dimethylformamide":      "dmf",
    "dimethylsulfoxide":      "dmso",
    "dimethyl sulfoxide":     "dmso",
    "meoh":                   "methanol",
    "etoh":                   "ethanol",
    "tetrahydrofuran":        "thf",
    "ch2cl2":                 "dichloromethane",
    "dcm":                    "dichloromethane",
    "methylene chloride":     "dichloromethane",
    "chcl3":                  "chloroform",
    "n-hexane":               "hexane",
    "propanone":              "acetone",
}

VALID_SOLVATION = ("smd", "cpcm")


def canonical_solvent(name: str) -> str:
    """Canonical key for *name* (case-insensitive, aliases accepted); ValueError lists the valid ones."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _SOLVENTS:
        raise ValueError(f"unknown solvent '{name}'; choose one of {sorted(_SOLVENTS)}")
    return key


def orca_solvent(name: str) -> str:
    """ORCA CPCM/SMD solvent name for *name*."""
    return _SOLVENTS[canonical_solvent(name)][0]


def gaussian_solvent(name: str) -> str:
    """Gaussian 16 SCRF solvent name for *name*."""
    return _SOLVENTS[canonical_solvent(name)][1]
