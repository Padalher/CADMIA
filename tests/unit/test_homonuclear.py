"""Homonuclear mode of the structural report: single-element clusters such as boron B_n."""
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cadmia.core import Structure
from cadmia.io.xyz import parse_xyz
from cadmia.structure.reports import write_batch_report, write_report
from cadmia.structure.structural import shape
from cadmia.structure.structural.analyzer import analyze_structure
from cadmia.structure.structural.polyhedra import compute_polyhedron
from cadmia.structure.structural.shape import continuous_shape_measure, shape_measures

N1_XYZ = Path(__file__).parent.parent / "fixtures" / "1tial_orca" / "1tial_opt.xyz"

PHI = (1 + 5 ** 0.5) / 2
B_B_BOND = 1.75


def _boron(positions, structure_id):
    positions = np.asarray(positions, dtype=float)
    return Structure(atoms=["B"] * len(positions), positions=positions,
                     labels=[f"B{i + 1}" for i in range(len(positions))],
                     structure_id=structure_id, source_file="memory")


def _icosahedron():
    vertices = []
    for a, b in itertools.product((-1.0, 1.0), (-PHI, PHI)):
        vertices += [(0.0, a, b), (a, b, 0.0), (b, 0.0, a)]
    return _boron(np.array(vertices) * B_B_BOND / 2.0, "b12")


def _grid_cluster():
    return _boron(1.7 * np.array(list(itertools.product(range(3), range(3), range(5))), float),
                  "b45_grid")


def test_icosahedral_b12_uses_every_bond_for_polyhedra_and_rings(tmp_path):
    result = analyze_structure(_icosahedron())
    assert result.homonuclear
    assert [d.cn for d in result.local_descriptors] == [5] * 12

    path = write_report(result, tmp_path / "b12.json", output_format="json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["mode"] == "homonuclear"
    assert payload["bond_graph"] == {"bonds": 30, "mean_cn": 5.0, "cn_distribution": {"5": 12}}
    assert "polyhedra_connectivity" not in payload and "cation_neighbors" not in payload
    assert payload["rings"]["statistics"]["by_size"] == {"3": 20}
    assert payload["rings"]["topology"]["is_complete"]

    polyhedra = payload["polyhedra"]
    assert len(polyhedra) == 12
    assert {poly["cn"] for poly in polyhedra} == {5}
    assert {poly["shape"] for poly in polyhedra} == {"PPY-5"}
    assert {poly["polyhedron_type"] for poly in polyhedra} == {"PPY-5"}
    assert [poly["shape_measure"] for poly in polyhedra] == pytest.approx([0.0] * 12, abs=1e-6)
    assert all(poly["angle_distortion"] is None for poly in polyhedra)
    assert all(poly["quadratic_elongation"] is None for poly in polyhedra)


def _icosahedron_vertex():
    structure = _icosahedron()
    center = structure.positions[0]
    distances = np.linalg.norm(structure.positions - center, axis=1)
    neighbors = [int(i) for i in np.argsort(distances)[1:6]]
    return structure, center, neighbors


def test_pentagonal_pyramid_reference_is_offered_only_in_homonuclear_mode():
    structure, center, neighbors = _icosahedron_vertex()
    ligands = structure.positions[neighbors]

    standard = shape_measures(center, ligands)
    assert "PPY-5" not in standard.measures
    assert standard.best_value > 1.0

    homonuclear = shape_measures(center, ligands, homonuclear=True)
    assert homonuclear.best_shape == "PPY-5"
    assert homonuclear.best_value == pytest.approx(0.0, abs=1e-6)
    assert set(homonuclear.measures) == set(standard.measures) | {"PPY-5"}

    heteronuclear = compute_polyhedron(0, neighbors, structure)
    assert heteronuclear.polyhedron_type in ("square_pyramid", "trigonal_bipyramid")
    assert "PPY-5" not in heteronuclear.shape_measures
    assert compute_polyhedron(0, neighbors, structure, homonuclear=True).polyhedron_type == "PPY-5"


def test_pentagonal_pyramid_constant_matches_an_independent_construction():
    """Five ligands at equal distance on a regular pentagon whose edge equals that distance."""
    structure, center, neighbors = _icosahedron_vertex()
    ligands = structure.positions[neighbors]
    alpha = math.acos(1 / math.sqrt(1 + PHI ** 2))
    angles = np.arange(5) * 2 * np.pi / 5
    pyramid = np.column_stack((np.sin(alpha) * np.cos(angles), np.sin(alpha) * np.sin(angles),
                               np.full(5, np.cos(alpha))))
    assert shape._HOMONUCLEAR_SHAPES[5]["PPY-5"] == pytest.approx(pyramid)
    reference = shape._HOMONUCLEAR_SHAPES[5]["PPY-5"]
    assert continuous_shape_measure(center, ligands, reference) == pytest.approx(0.0, abs=1e-6)


def test_text_report_names_the_mode_and_summarises_the_bond_graph(tmp_path):
    content = write_report(analyze_structure(_icosahedron()),
                           tmp_path / "b12.txt").read_text(encoding="utf-8")
    assert "Analysis mode: homonuclear (B only)" in content
    assert "Bond Graph Connectivity (all bonds)" in content
    assert "30 bond(s); mean CN 5.000." in content
    assert "Atoms per CN: CN 5: 12" in content
    assert "Rings (all bonds)" in content
    assert "20 ring(s): 20 of size 3." in content
    assert "Cation Neighborhood (via shared ligand)" not in content


def test_larger_boron_cluster_reports_completely(tmp_path):
    result = analyze_structure(_grid_cluster())
    content = write_report(result, tmp_path / "b45.txt").read_text(encoding="utf-8")
    assert "Analysis mode: homonuclear (B only)" in content
    assert "Coordination Polyhedra" in content and "CN 6: 3" in content
    assert "(complete)" in content


def test_heteronuclear_report_does_not_mention_the_mode(tmp_path):
    structure = Structure(atoms=["Ti", "O", "O"],
                          positions=np.array([[0.0, 0, 0], [1.8, 0, 0], [-0.6, 1.7, 0]]),
                          labels=["Ti1", "O2", "O3"], structure_id="tio2", source_file="memory")
    content = write_report(analyze_structure(structure),
                           tmp_path / "r.txt").read_text(encoding="utf-8")
    assert "Analysis mode" not in content
    assert "Cation Neighborhood (via shared ligand)" in content


def test_center_with_more_ligands_than_any_reference_reports_nan_without_failing(tmp_path):
    vertices = _icosahedron().positions
    hub = _boron(np.vstack(([0.0, 0.0, 0.0], vertices * 1.7 / np.linalg.norm(vertices[0]))), "b13")
    result = analyze_structure(hub)
    assert result.local_descriptors[0].cn == 12
    path = write_report(result, tmp_path / "b13.json", output_format="json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    center = payload["polyhedra"][0]
    assert center["cn"] == 12
    assert center["polyhedron_type"] == "n/a" and center["shape"] == ""
    assert center["shape_measure"] is None and center["shape_measures"] is None


def test_eighty_atom_dense_cluster_reports_completely(tmp_path):
    cells = np.array(list(itertools.product(range(4), repeat=3)), float)
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    points = (cells[:, None, :] + basis[None]).reshape(-1, 3) * 2.55
    points = points[np.argsort(np.linalg.norm(points - points.mean(axis=0), axis=1))][:80]
    result = analyze_structure(_boron(points, "b80_fcc"))
    assert max(d.cn for d in result.local_descriptors) > 8

    content = write_report(result, tmp_path / "b80.txt").read_text(encoding="utf-8")
    assert "Analysis mode: homonuclear (B only)" in content
    assert " n/a " in content


def _strict_json(path):
    def refuse(token):
        raise ValueError(f"non-standard JSON constant {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


@pytest.mark.parametrize("positions,bonds,mean_cn,distribution", [
    ([[0.0, 0.0, 0.0], [1.7, 0.0, 0.0]], 1, 1.0, {"1": 2}),
    ([[0.0, 0.0, 0.0]], 0, 0.0, {"0": 1}),
    ([[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [10.0, 0.0, 0.0]], 1, 2 / 3, {"0": 1, "1": 2}),
], ids=["dimer", "single_atom", "dimer_plus_isolated_atom"])
def test_tiny_boron_structures_give_valid_reports(tmp_path, positions, bonds, mean_cn,
                                                  distribution):
    result = analyze_structure(_boron(positions, "tiny"))
    payload = _strict_json(write_report(result, tmp_path / "tiny.json", output_format="json"))
    assert payload["mode"] == "homonuclear"
    assert payload["polyhedra"] == []
    assert payload["bond_graph"] == {"bonds": bonds, "mean_cn": pytest.approx(mean_cn),
                                     "cn_distribution": distribution}
    content = write_report(result, tmp_path / "tiny.txt").read_text(encoding="utf-8")
    assert "Analysis mode: homonuclear (B only)" in content
    assert f"{bonds} bond(s); mean CN {mean_cn:.3f}." in content
    assert "No atom with 3 or more bonded neighbors." in content


def test_homonuclear_csv_has_no_cation_rows_and_nan_where_undefined(tmp_path):
    path = write_report(analyze_structure(_icosahedron()), tmp_path / "b12.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    types = {row["record_type"] for row in rows}
    assert {"polyhedron", "ring"} <= types
    assert not {"cation_neighbors", "cation_neighbor_center", "cation_bridge"} & types
    polyhedra = [row for row in rows if row["record_type"] == "polyhedron"]
    assert len(polyhedra) == 12
    assert {row["polyhedron_type"] for row in polyhedra} == {"PPY-5"}
    assert {row["angle_distortion"] for row in polyhedra} == {"nan"}
    assert {row["quadratic_elongation"] for row in polyhedra} == {"nan"}


def test_heteronuclear_json_keeps_its_blocks_and_has_no_homonuclear_keys(tmp_path):
    result = analyze_structure(parse_xyz(N1_XYZ))
    assert not result.homonuclear
    payload = _strict_json(write_report(result, tmp_path / "n1.json", output_format="json"))
    assert "polyhedra_connectivity" in payload and "cation_neighbors" in payload
    assert "mode" not in payload and "bond_graph" not in payload


def test_batch_reports_mix_homonuclear_and_heteronuclear_structures(tmp_path):
    results = [analyze_structure(_icosahedron()), analyze_structure(parse_xyz(N1_XYZ))]

    text = write_batch_report(results, tmp_path / "batch.txt",
                              include_details=True).read_text(encoding="utf-8")
    assert text.count("Analysis mode: homonuclear (B only)") == 1
    assert text.count("Bond Graph Connectivity (all bonds)") == 1
    assert text.count("Cation Neighborhood (via shared ligand)") == 1

    batch = _strict_json(write_batch_report(results, tmp_path / "batch.json"))
    by_id = {entry["structure"]["structure_id"]: entry for entry in batch["reports"]}
    homonuclear = by_id["b12"]
    assert homonuclear["mode"] == "homonuclear" and "cation_neighbors" not in homonuclear
    other = next(entry for key, entry in by_id.items() if key != "b12")
    assert "cation_neighbors" in other and "mode" not in other

    with write_batch_report(results, tmp_path / "batch.csv").open(encoding="utf-8",
                                                                  newline="") as handle:
        rows = list(csv.DictReader(handle))
    cation_rows = [row for row in rows if row["record_type"].startswith("cation_")]
    assert cation_rows and all(row["structure_id"] != "b12" for row in cation_rows)
