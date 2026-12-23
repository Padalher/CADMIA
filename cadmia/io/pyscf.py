"""Reader for the outputs of the CADMIA PySCF engine (:mod:`cadmia.calculators.pyscf_engine`).

The output is a text log whose last lines hold one record, a JSON object after
:data:`RESULT_TAG`. Everything CADMIA reads comes from that record, never from the log.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from cadmia.core import ElectronicState, Structure

BANNER = "CADMIA PySCF engine"
RESULT_TAG = "CADMIA-PYSCF-RESULT "
TERMINATED = "CADMIA PySCF engine terminated normally"

_THERMOCHEMISTRY = ("frequencies_cm1", "zpe_correction_hartree", "enthalpy_hartree",
                    "entropy_term_hartree", "gibbs_free_energy_hartree", "temperature_kelvin",
                    "entropy_scheme", "rotational_symmetry_number")
_REQUIRED = ("atoms", "positions_angstrom", "charge", "multiplicity", "functional", "basis",
             "dispersion", "converged", "energy_hartree", "alpha_eigenvalues_ev", "n_alpha",
             "n_beta", "charges")


def is_pyscf_output(path: "str | Path") -> bool:
    """True when the file opens with the banner of the CADMIA PySCF engine."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(len(BANNER)) == BANNER
    except OSError:
        return False


def read_pyscf_record(path: "str | Path") -> dict:
    """The result record of an output; ``ValueError`` when it is absent or incomplete."""
    name = Path(path).name
    if not is_pyscf_output(path):
        raise ValueError(f"{name}: not an output of the CADMIA PySCF engine")
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.startswith(RESULT_TAG)]
    if not lines:
        raise ValueError(f"{name}: the PySCF run left no result (it stopped before the end)")
    try:
        record = json.loads(lines[-1][len(RESULT_TAG):])
    except ValueError as exc:
        raise ValueError(f"{name}: the PySCF result cannot be read: {exc}") from exc
    missing = [k for k in _REQUIRED if k not in record] if isinstance(record, dict) else _REQUIRED
    if missing:
        raise ValueError(f"{name}: the PySCF result lacks {', '.join(missing)}")
    return record


def parse_pyscf_geometry(path: "str | Path") -> Structure:
    """Geometry, charge and multiplicity of a PySCF engine output."""
    record = read_pyscf_record(path)
    atoms = [str(a) for a in record["atoms"]]
    return Structure(
        atoms=atoms,
        positions=np.array(record["positions_angstrom"], dtype=float),
        labels=[f"{a}{i}" for i, a in enumerate(atoms, start=1)],
        structure_id=Path(path).stem,
        source_file=str(Path(path).resolve()),
        charge=int(record["charge"]),
        multiplicity=int(record["multiplicity"]),
        energy=record["energy_hartree"],
        point_group=record.get("point_group"),
    )


def parse_pyscf_electronic(
    path: "str | Path",
    structure: Optional[Structure] = None,
    prefer_hirshfeld: bool = True,
) -> ElectronicState:
    """Energy, orbitals, charges, dipole, ⟨S²⟩ and thermochemistry of a PySCF engine output.

    An SCF that did not converge raises ``ValueError``: its numbers are not a result.
    """
    from cadmia.io.electronic import _frontier_from_eigenvalues

    record = read_pyscf_record(path)
    if not record["converged"]:
        raise ValueError(f"{Path(path).name}: the SCF did not converge")
    structure = structure or parse_pyscf_geometry(path)
    alpha, beta = record["alpha_eigenvalues_ev"], record.get("beta_eigenvalues_ev")
    n_alpha, n_beta = record["n_alpha"], record["n_beta"]
    homo, lumo = _frontier_from_eigenvalues(alpha, beta, n_alpha, n_beta)
    homo_a, lumo_a = _frontier_from_eigenvalues(alpha, None, n_alpha, 0)
    homo_b, lumo_b = _frontier_from_eigenvalues(beta, None, n_beta, 0)

    scheme = "hirshfeld" if prefer_hirshfeld and "hirshfeld" in record["charges"] else "mulliken"
    charges = record["charges"].get(scheme)
    if charges is not None and len(charges) != structure.n_atoms:
        raise ValueError(f"{Path(path).name}: {len(charges)} {scheme} charges for "
                         f"{structure.n_atoms} atoms")
    dipole = record.get("dipole_debye")
    return ElectronicState(
        structure=structure,
        homo_ev=homo,
        lumo_ev=lumo,
        energy_hartree=record["energy_hartree"],
        charges=charges,
        charge_scheme=scheme,
        dipole_debye=None if dipole is None else np.array(dipole, dtype=float),
        source_file=str(Path(path).resolve()),
        spin_sq=record.get("spin_sq"),
        alpha_eigenvalues_ev=alpha,
        beta_eigenvalues_ev=beta,
        homo_alpha_ev=homo_a,
        lumo_alpha_ev=lumo_a,
        homo_beta_ev=homo_b,
        lumo_beta_ev=lumo_b,
        **{key: record.get(key) for key in _THERMOCHEMISTRY},
    )
