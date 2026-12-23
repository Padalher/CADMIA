"""Ideal-gas thermochemistry against the values ORCA printed for the same frequencies."""
from __future__ import annotations

from pathlib import Path

import pytest

from cadmia.electronic.thermo import thermochemistry
from cadmia.io.electronic import load_electronic
from cadmia.io.vibrational import parse_orca_vibrational

MASSES = {"C": 12.011, "O": 15.999, "Al": 26.982, "Ti": 47.867}
ORCA = Path(__file__).resolve().parents[1] / "fixtures" / "1tial_d4"


@pytest.mark.parametrize("name", ["co2", "1tial", "1tial_CO2", "TiO2", "Al2O3"])
def test_thermochemistry_matches_orca(name):
    path = ORCA / f"{name}.out"
    state, _ = load_electronic(path)
    s = state.structure
    ours = thermochemistry(
        state.energy_hartree, [m.frequency_cm1 for m in parse_orca_vibrational(path).modes],
        [MASSES[a] for a in s.atoms], s.positions, multiplicity=s.multiplicity,
        sigma=state.rotational_symmetry_number, temperature=state.temperature_kelvin)
    for key, value in ours.items():
        assert value == pytest.approx(getattr(state, key), abs=2e-6), key
