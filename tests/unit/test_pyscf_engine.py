"""PySCF engine: inputs, outputs, and the state search of the open-shell SCF.

The outputs in ``fixtures/water_pyscf`` were written by the engine (water, PBE0-D4/def2-SVP), so
everything but the last test runs without PySCF.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from cadmia.agents import calculation_agent, cdft_agent, validation_agent
from cadmia.calculators import local_runner, pyscf_engine
from cadmia.calculators.params import CalcParams
from cadmia.cli import main
from cadmia.io import final_energy_from_file, structure_from_file
from cadmia.io.electronic import engine_keywords, load_electronic, parse_level_of_theory
from cadmia.io.pyscf import RESULT_TAG, TERMINATED, read_pyscf_record

WATER = Path(__file__).resolve().parents[1] / "fixtures" / "water_pyscf"
N, ANION, CATION = (WATER / f"water_{s}.out" for s in ("N", "anion", "cation"))
ATOMS = ["O", "H", "H"]
POSITIONS = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]


def _edited(tmp_path, source=CATION, **changes):
    """A copy of an output with some keys of its record replaced."""
    record = {**read_pyscf_record(source), **changes}
    lines = [RESULT_TAG + json.dumps(record) if line.startswith(RESULT_TAG) else line
             for line in source.read_text().splitlines()]
    out = tmp_path / "edited.out"
    out.write_text("\n".join(lines))
    return out


def test_input_round_trip_and_engine_detection(tmp_path):
    inp = pyscf_engine.write_pyscf_input(
        ATOMS, POSITIONS, CalcParams(task="sp", charge=1, auto_multiplicity=True, nprocs=4),
        tmp_path / "w.inp", title='a "quoted": title')
    job = pyscf_engine.read_pyscf_input(inp)
    assert (job["atoms"], job["positions"]) == (ATOMS, POSITIONS)
    assert (job["charge"], job["multiplicity"], job["memory_mb"]) == (1, 2, 8000)
    assert job["title"] == 'a "quoted": title'
    inp.write_text(inp.read_text().replace('dispersion: "d4"', "dispersion: D4"))
    assert pyscf_engine.read_pyscf_input(inp)["dispersion"] == "d4"
    assert calculation_agent._engine_from_input(inp) == "pyscf"


@pytest.mark.parametrize("kwargs, reason", [
    ({"task": "opt"}, "single points"),
    ({"functional": "wB97X-D3"}, "not available"),
    ({"dispersion": "d3bj"}, "d3bj"),
    ({"functional": "M06-2X", "dispersion": "d4"}, "no parameters"),
    ({"solvent": "water"}, "gas phase"),
])
def test_what_the_engine_cannot_do_is_refused_when_writing(tmp_path, kwargs, reason):
    with pytest.raises(ValueError, match=reason):
        pyscf_engine.write_pyscf_input(ATOMS, POSITIONS, CalcParams(**{"task": "sp", **kwargs}),
                                       tmp_path / "w.inp")
    assert not (tmp_path / "w.inp").exists()


def test_a_damaged_input_says_which_file(tmp_path):
    bad = tmp_path / "bad.inp"
    bad.write_text(f"{pyscf_engine.INPUT_MARK} PBE0\ncharge: 0\n")
    with pytest.raises(ValueError, match="bad.inp"):
        pyscf_engine.read_pyscf_input(bad)


def test_prepare_cdft_writes_the_three_states(tmp_path):
    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\nwater\n" + "\n".join(
        f"{a} {x} {y} {z}" for a, (x, y, z) in zip(ATOMS, POSITIONS)))
    out = tmp_path / "in"
    done = CliRunner().invoke(main, ["prepare", "cdft", str(xyz), "--engine", "pyscf",
                                     "-o", str(out)])
    assert done.exit_code == 0, done.output
    states = {s: pyscf_engine.read_pyscf_input(out / f"w_{s}.inp") for s in ("N", "anion", "cation")}
    assert {s: (j["charge"], j["multiplicity"]) for s, j in states.items()} == {
        "N": (0, 1), "anion": (-1, 2), "cation": (1, 2)}


def test_every_reader_recognizes_the_output():
    state, engine = load_electronic(CATION)
    assert engine == "pyscf" == cdft_agent._detect_engine(CATION)
    assert (state.structure.charge, state.structure.multiplicity) == (1, 2)
    assert state.charge_scheme == "hirshfeld"
    assert sum(state.charges) == pytest.approx(1.0, abs=1e-3)
    assert state.spin_sq == pytest.approx(0.7525, abs=1e-3)
    assert state.homo_ev == max(state.homo_alpha_ev, state.homo_beta_ev)
    assert structure_from_file(CATION).atoms == ATOMS
    assert final_energy_from_file(CATION) == state.energy_hartree
    assert parse_level_of_theory(CATION) == {
        "basis": "def2svp", "dispersion": "d4", "functional": "pbe0", "solvent": "gas"}
    assert engine_keywords(CATION) == "PySCF PBE0 def2-SVP d4"


def test_cdft_runs_on_the_outputs(tmp_path):
    result = cdft_agent.run(N, ANION, CATION)
    energies = {p: read_pyscf_record(p)["energy_hartree"] for p in (N, CATION)}
    assert result.global_descriptors["ip_eV"] == pytest.approx(
        (energies[CATION] - energies[N]) * 27.2114, abs=1e-3)
    assert result.sites[0].atom_symbol == "O"
    assert sum(s.fukui_minus for s in result.sites) == pytest.approx(1.0, abs=2e-3)
    report = tmp_path / "r.txt"
    done = CliRunner().invoke(main, ["cdft", "--n", str(N), "--np1", str(ANION), "--nm1",
                                     str(CATION), "--no-db", "-r", str(report)])
    assert done.exit_code == 0, done.output
    assert "basis def2svp" in report.read_text()


def test_cdft_agrees_with_orca_on_al2tio5():
    """Same geometry and level, PBE0-D4/def2-TZVP. The cation is the demanding state: from the
    default guess PySCF converges 10 mEh above ORCA and the ionization potential is 0.26 eV off."""
    orca, pyscf = (cdft_agent.run(*(WATER.parent / folder / f"1tial_{s}.out"
                                    for s in ("N", "anion", "cation")))
                   for folder in ("1tial_d4", "1tial_pyscf"))
    for key in ("ip_eV", "ea_eV", "hardness_eV", "mu_eV", "omega_eV", "gap_eV"):
        assert pyscf.global_descriptors[key] == pytest.approx(
            orca.global_descriptors[key], abs=0.01), key
    assert [s.atom_index for s in pyscf.sites] == [s.atom_index for s in orca.sites]
    assert [s.character for s in pyscf.sites] == [s.character for s in orca.sites]
    for a, b in zip(pyscf.sites, orca.sites):
        assert a.fukui_plus == pytest.approx(b.fukui_plus, abs=0.01)
        assert a.fukui_minus == pytest.approx(b.fukui_minus, abs=0.01)
        assert a.delta_f == pytest.approx(b.delta_f, abs=0.005)
    assert read_pyscf_record(WATER.parent / "1tial_pyscf" / "1tial_cation.out")[
        "stability_restarts"] == 1


def test_validation_reads_the_record(tmp_path):
    assert validation_agent.run(CATION).overall == "pass"
    unstable = validation_agent.run(_edited(tmp_path, stable=False))
    assert unstable.checks["scf_convergence"].status == "warning"
    failed = validation_agent.run(_edited(tmp_path, converged=False))
    assert failed.checks["scf_convergence"].status == "fail"


def test_an_unfinished_run_is_not_a_result(tmp_path):
    cut = tmp_path / "cut.out"
    cut.write_text(CATION.read_text().split(RESULT_TAG)[0])
    assert validation_agent.run(cut).overall == "fail"
    with pytest.raises(ValueError, match="left no result"):
        load_electronic(cut)
    with pytest.raises(ValueError, match="did not converge"):
        load_electronic(_edited(tmp_path, converged=False))


def test_import_and_diagnose_accept_the_output(tmp_path):
    db = tmp_path / "c.db"
    done = CliRunner().invoke(main, ["import", str(N), "--db-path", str(db)])
    assert done.exit_code == 0, done.output
    import sqlite3
    row = sqlite3.connect(db).execute(
        "SELECT engine, functional, basis, dispersion, solvent, status FROM calculations").fetchone()
    assert row == ("pyscf", "pbe0", "def2svp", "d4", "gas", "done")
    done = CliRunner().invoke(main, ["diagnose", str(CATION), "--no-llm"])
    assert done.exit_code == 0 and "mult = 2" in done.output, done.output


class _FakeSCF:
    """An SCF whose first solution is an excited state."""

    def __init__(self, spin):
        self.mol, self.energies, self.guesses = SimpleNamespace(spin=spin), iter([-1.0, -2.0]), []
        self.converged, self.mo_occ = True, None

    def kernel(self, guess):
        self.guesses.append(guess)
        self.e_tot = next(self.energies)

    def make_rdm1(self, orbitals, _):
        return f"density of {orbitals}"


def test_an_open_shell_restarts_until_the_state_is_stable(monkeypatch):
    monkeypatch.setattr(pyscf_engine, "_internal_stability",
                        lambda mf: ("lower orbitals", mf.e_tot < -1.5))
    mf = _FakeSCF(spin=1)
    assert pyscf_engine._stable_scf(mf, None, "SCF") == (True, 1)
    assert mf.e_tot == -2.0 and mf.guesses == [None, "density of lower orbitals"]
    closed = _FakeSCF(spin=0)
    assert pyscf_engine._stable_scf(closed, None, "SCF") == (None, 0)


def test_run_without_pyscf_says_how_to_install_it(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(local_runner.LocalRunnerError, match=r"cadmia\[scf\]"):
        local_runner.find_engine("pyscf")


def test_the_engine_reproduces_the_reference(tmp_path):
    pytest.importorskip("pyscf")
    pytest.importorskip("dftd4")
    record = read_pyscf_record(CATION)
    inp = pyscf_engine.write_pyscf_input(
        record["atoms"], record["positions_angstrom"],
        CalcParams(basis="def2-SVP", task="sp", charge=1, multiplicity=2, nprocs=1),
        tmp_path / "w.inp")
    ok, _ = local_runner.run_job(inp, "pyscf", tmp_path / "w.out")
    assert ok, (tmp_path / "w.out").read_text()
    assert TERMINATED in (tmp_path / "w.out").read_text()
    new = read_pyscf_record(tmp_path / "w.out")
    assert new["energy_hartree"] == pytest.approx(record["energy_hartree"], abs=1e-6)
    assert new["charges"]["hirshfeld"] == pytest.approx(record["charges"]["hirshfeld"], abs=1e-4)
    assert new["stable"] is True


def test_run_command_executes_a_pyscf_batch(tmp_path, monkeypatch):
    def fake_run_job(inp, engine, output, *, engine_path=None, timeout_s=None):
        assert engine == "pyscf"
        shutil.copy(N, output)
        return True, 1.0

    monkeypatch.setattr(local_runner, "run_job", fake_run_job)
    pyscf_engine.write_pyscf_input(ATOMS, POSITIONS, CalcParams(task="sp"), tmp_path / "w.inp")
    result = calculation_agent.run_local(tmp_path / "w.inp", output_dir=tmp_path)
    assert (result.n_done, result.n_failed) == (1, 0), result.warnings
