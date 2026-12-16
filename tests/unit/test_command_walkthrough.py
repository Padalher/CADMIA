"""Regressions found by running every command on the demonstration outputs."""
from pathlib import Path

import pytest
from click.testing import CliRunner

from cadmia.cli import main

_FX = Path(__file__).parent.parent / "fixtures"
_D4 = _FX / "1tial_d4"


def _run(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


@pytest.fixture
def h2(tmp_path):
    path = tmp_path / "h2.xyz"
    path.write_text("2\nmult=1 site=3\nH 0 0 0\nH 0 0 0.74\n")
    return path


def test_swapped_charged_states_are_a_one_line_error():
    r = _run("cdft", "--n", _D4 / "1tial_N.out", "--np1", _D4 / "1tial_cation.out",
             "--nm1", _D4 / "1tial_anion.out", "--no-db")
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit)
    assert "--np1 is the anion" in r.output


def test_unknown_hpc_profile_is_a_one_line_error(h2, tmp_path):
    r = _run("submit", "--jobs", tmp_path, "--hpc", "no_such_profile")
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit)


def test_prepare_cdft_for_gaussian_with_d4_is_a_one_line_error(h2, tmp_path):
    r = _run("prepare", "cdft", h2, "--engine", "gaussian", "-o", tmp_path / "g")
    assert r.exit_code and isinstance(r.exception, SystemExit)


def test_xyz_never_overwrites_its_own_input(h2):
    before = h2.read_text()
    r = _run("xyz", h2)
    assert r.exit_code == 2 and "overwritten" in r.output
    assert h2.read_text() == before


def test_import_asks_the_shared_resolver_for_the_database(tmp_path, monkeypatch):
    from cadmia.db import session

    project_db = tmp_path / "project.db"
    monkeypatch.setattr(session, "resolve_db_path", lambda explicit=None: explicit or project_db)
    r = _run("import", _D4 / "co2.out")
    assert r.exit_code == 0 and project_db.exists() and str(project_db) in r.output


def test_no_adsorption_energy_when_the_atoms_do_not_add_up():
    from cadmia.agents.analysis_agent import analyze

    r = analyze(_D4 / "1tial.out", _D4 / "1tial.out", _D4 / "co2.out")
    assert r.e_ads_kcal is None and r.delta_g_ads_kcal is None
    assert any("do not add up" in w for w in r.warnings)


def test_no_relative_stability_nor_bde_when_the_atoms_do_not_balance():
    from cadmia.agents.bde_agent import compute_bde
    from cadmia.agents.stability_agent import compute_stability

    s = compute_stability(_D4 / "1tial.out", [_D4 / "Al2O3.out"])
    assert s.balanced is False and s.e_rel_kcal is None and not s.e_rel_by_basis_kcal
    b = compute_bde(_D4 / "1tial_CO2.out", [_D4 / "1tial.out"])
    assert b.atoms_conserved is False and b.bde_kcal is None


def test_kept_input_at_another_level_names_both_levels(h2, tmp_path):
    out = tmp_path / "inp"
    assert _run("prepare", "opt", h2, "--solvent", "water", "-o", out).exit_code == 0
    same = _run("prepare", "opt", h2, "--solvent", "water", "-o", out)
    assert "ANOTHER level" not in same.output and "already exists" in same.output
    other = _run("prepare", "opt", h2, "-o", out)
    assert "ANOTHER level" in other.output and "CPCM(water)" in other.output


def test_ecn_table_is_the_same_from_the_json_and_the_text_report(tmp_path):
    from cadmia.structure.visualization.plot_generator import prepare_ecn_table

    files = [_FX / "Al2TiO5_cluster.xyz", _FX / "Al2O3_cluster.xyz", _FX / "TiO2_monomer.xyz"]
    tables = []
    for name in ("r.json", "r.txt"):
        assert _run("structure", "report", *files, "-o", tmp_path / name).exit_code == 0
        tables.append(prepare_ecn_table(tmp_path / name))
    assert [r["n"] for r in tables[0]] == [1, 2, 3]
    for a, b in zip(*tables):
        assert a["atom_count"] == b["atom_count"]
        assert a.keys() == b.keys()
        for column in a:
            assert a[column] == pytest.approx(b[column], abs=1e-3, nan_ok=True), column


def test_benchmark_compare_flags_a_different_level():
    from cadmia.agents.benchmark_agent import compare

    r = compare(_FX / "1tial_cdft" / "N.out", _D4 / "1tial_N.out")
    assert any("dispersion" in f for f in r.comparison.flags)


@pytest.mark.parametrize("content", ['{"a": 1}', "[1, 2]"])
@pytest.mark.parametrize("stage", ["cdft", "analysis", "stability", "structure"])
def test_report_rejects_a_json_of_another_kind(tmp_path, stage, content):
    other = tmp_path / "other.json"
    other.write_text(content)
    r = _run("report", f"--{stage}", other, "-o", tmp_path / "r.md")
    assert r.exit_code == 2 and f"is not a CADMIA {stage} result" in r.output


def test_geometry_rejects_a_cdft_json_without_sites(h2, tmp_path):
    other = tmp_path / "other.json"
    other.write_text("[1, 2]")
    r = _run("geometry", "--cdft", other, "--xyz", h2, "--probe", "CO2", "-o", tmp_path / "g")
    assert r.exit_code == 1 and "no 'sites'" in r.output


def test_db_status_on_a_file_that_is_not_a_database(h2):
    r = _run("db", "status", "--path", h2)
    assert r.exit_code == 1 and "not a database" in r.output
