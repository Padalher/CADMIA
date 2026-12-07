"""Implicit solvent and the functional registry (CADMIA-CALC-009)."""
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from cadmia.calculators.gaussian import write_gjf
from cadmia.calculators.orca import write_inp
from cadmia.calculators.params import CalcParams
from cadmia.calculators.stages import apply_stage
from cadmia.cli import main

_WATER = """3
water
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
"""

_ATOMS = ["O", "H", "H"]
_POS = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]


@pytest.fixture
def water_xyz(tmp_path) -> Path:
    p = tmp_path / "mol.xyz"
    p.write_text(_WATER)
    return p


def _prepare(water_xyz, tmp_path, *args):
    out = tmp_path / "out"
    res = CliRunner().invoke(main, ["prepare", "opt", str(water_xyz), "-o", str(out), *args])
    return res, out / "mol.inp"


def test_prepare_orca_smd_default(water_xyz, tmp_path):
    res, inp = _prepare(water_xyz, tmp_path, "--solvent", "water")
    assert res.exit_code == 0, res.output
    text = inp.read_text()
    assert "CPCM(water)" in text.splitlines()[0]
    assert '%cpcm\n  smd true\n  SMDsolvent "water"\nend' in text


def test_prepare_orca_cpcm_has_no_smd_block(water_xyz, tmp_path):
    res, inp = _prepare(water_xyz, tmp_path, "--solvent", "MeCN", "--solvation", "cpcm")
    assert res.exit_code == 0, res.output
    text = inp.read_text()
    assert "CPCM(acetonitrile)" in text and "%cpcm" not in text


def test_prepare_gaussian_scrf(water_xyz, tmp_path):
    res, inp = _prepare(water_xyz, tmp_path, "--engine", "gaussian", "--dispersion", "d3bj",
                        "--solvent", "water")
    assert res.exit_code == 0, res.output
    assert "SCRF=(SMD,Solvent=Water)" in inp.read_text()


def test_solvation_without_solvent_is_an_error(water_xyz, tmp_path):
    res, _ = _prepare(water_xyz, tmp_path, "--solvation", "cpcm")
    assert res.exit_code != 0 and "requires a solvent" in res.output


def test_unknown_solvent_lists_the_valid_ones(water_xyz, tmp_path):
    res, _ = _prepare(water_xyz, tmp_path, "--solvent", "lava")
    assert res.exit_code != 0 and "unknown solvent" in res.output and "water" in res.output


def test_solvent_alias_is_canonicalized():
    assert CalcParams(solvent="H2O").solvent == "water"
    assert CalcParams(solvent="N,N-dimethylformamide").solvent == "dmf"
    assert CalcParams(solvent="water").solvation == "smd"


def test_solvent_survives_the_manifest_round_trip():
    from dataclasses import asdict, fields
    p = CalcParams(solvent="thf", solvation="cpcm")
    known = {f.name for f in fields(CalcParams)}
    assert CalcParams(**{k: v for k, v in asdict(p).items() if k in known}) == p


def test_dispersion_auto_by_functional():
    assert CalcParams().dispersion == "d4"
    assert CalcParams(functional="M062X").dispersion == "none"
    assert CalcParams(functional="wB97X-D3").dispersion == "none"
    assert CalcParams(functional="r2SCAN-3c").dispersion == "none"
    assert CalcParams(functional="M062X", dispersion="d3bj").dispersion == "d3bj"


@pytest.mark.parametrize("disp", ["d4", "d3bj"])
def test_double_dispersion_is_rejected(disp):
    with pytest.raises(ValueError, match="double dispersion"):
        CalcParams(functional="wB97X-D3", dispersion=disp)


def test_cli_rejects_double_dispersion(water_xyz, tmp_path):
    res, _ = _prepare(water_xyz, tmp_path, "--functional", "wB97X-D3", "--dispersion", "d4")
    assert res.exit_code != 0 and "double dispersion" in res.output


def test_orca_header_without_d4_for_m062x_and_wb97xd3(tmp_path):
    for functional in ("M062X", "wB97X-D3"):
        inp = write_inp(_ATOMS, _POS, CalcParams(functional=functional, task="sp"),
                        tmp_path / "a.inp")
        header = inp.read_text().splitlines()[0]
        assert "D4" not in header and functional in header


def test_composite_in_orca_has_no_basis_nor_dispersion_even_after_a_stage(tmp_path):
    params = CalcParams(functional="r2SCAN-3c")
    params, _ = apply_stage(params, "screen-opt")
    header = write_inp(_ATOMS, _POS, params, tmp_path / "a.inp").read_text().splitlines()[0]
    assert header.startswith("! r2SCAN-3c ")
    assert "def2" not in header.replace("def2/J", "") and "D4" not in header


@pytest.mark.parametrize("functional", ["r2SCAN-3c", "wB97X-D3", "wB97X-V"])
def test_gaussian_refuses_unavailable_methods(tmp_path, functional):
    with pytest.raises(ValueError, match="Gaussian 16"):
        write_gjf(_ATOMS, _POS, CalcParams(functional=functional), tmp_path / "a.gjf")
    assert not (tmp_path / "a.gjf").exists()


def test_benchmark_generate_rejects_double_dispersion(water_xyz, tmp_path):
    res = CliRunner().invoke(main, ["benchmark", "generate", "--xyz", str(water_xyz),
                                    "--functional", "wB97X-D3", "-o", str(tmp_path / "b")])
    assert res.exit_code != 0 and "double dispersion" in res.output


def test_replace_keeps_resolved_dispersion():
    p = CalcParams(functional="wB97X-D3")
    assert replace(p, task="sp").dispersion == "none"


def test_stage_keeps_only_tightscf_for_composites(tmp_path):
    params, _ = apply_stage(CalcParams(functional="r2SCAN-3c"), "opt")
    assert params.extra_orca == "TightSCF"
    plain, _ = apply_stage(CalcParams(), "opt")
    assert "RIJCOSX" in plain.extra_orca


def test_benchmark_generate_gaussian_refusal_is_a_usage_error(water_xyz, tmp_path):
    res = CliRunner().invoke(main, ["benchmark", "generate", "--xyz", str(water_xyz),
                                    "--functional", "r2SCAN-3c", "--dispersion", "none",
                                    "-o", str(tmp_path / "b")])
    assert res.exit_code == 2 and "Gaussian 16" in res.output
    assert "Traceback" not in res.output


def test_double_dispersion_message_does_not_promise_auto_everywhere():
    with pytest.raises(ValueError, match="where available"):
        CalcParams(functional="wB97X-D3", dispersion="d4")


def test_io_solvent_names_stay_in_sync_with_the_registry():
    from cadmia.calculators import solvents
    from cadmia.io.electronic import _canonical_solvent, _norm_level
    for key, (orca, gaussian) in solvents._SOLVENTS.items():
        expected = _norm_level(key)
        assert _canonical_solvent(orca) == expected, key
        assert _canonical_solvent(gaussian) == expected, key
        assert _canonical_solvent(key) == expected, key


def test_io_known_functionals_cover_the_registry():
    from cadmia.calculators import methods
    from cadmia.io.electronic import _KNOWN_FUNCTIONALS, _canonical_functional
    for name in methods.OWN_DISPERSION | methods.COMPOSITE | methods.MINNESOTA:
        assert _canonical_functional(name, strip_spin_prefix=False) in _KNOWN_FUNCTIONALS, name


def test_accurate_preset_adds_no_rijcosx_to_a_composite():
    from cadmia.calculators.params import CalcParams
    from cadmia.calculators.presets import apply_preset

    updated = apply_preset(CalcParams(functional="r2SCAN-3c"), "accurate")
    assert "RIJCOSX" not in updated.extra_orca
    assert "DefGrid3" not in updated.extra_orca
    assert "CHELPG" in updated.extra_orca



@pytest.mark.parametrize("functional, keyword", [("M06-2X", "M062X"), ("M06-L", "M06L")])
def test_orca_writes_its_own_keyword_for_minnesota(tmp_path, functional, keyword):
    inp = write_inp(_ATOMS, _POS, CalcParams(functional=functional, task="sp"), tmp_path / "m.inp")
    assert inp.read_text().splitlines()[0].split()[1] == keyword


@pytest.mark.parametrize("functional", ["wB97X-D", "MN15"])
def test_orca_rejects_functionals_it_lacks(tmp_path, functional):
    with pytest.raises(ValueError, match="does not exist in ORCA"):
        write_inp(_ATOMS, _POS, CalcParams(functional=functional, task="sp"), tmp_path / "m.inp")
