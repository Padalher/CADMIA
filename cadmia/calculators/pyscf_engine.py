"""PySCF engine — DFT energies, geometries and frequencies with free software (``cadmia[scf]``).

Writes the input (:func:`write_pyscf_input`) and runs it: ``cadmia run`` calls this module as
``python -m cadmia.calculators.pyscf_engine JOB.inp`` and keeps its standard output as the
``.out``. Only that execution needs PySCF; writing inputs and reading outputs
(:mod:`cadmia.io.pyscf`) do not.

An open-shell SCF is checked for stability and restarted while a lower state exists. The
default guess can converge to an excited state of an ion, which shifts the ionization energy
and every descriptor built on it, and nothing else in the output shows it. An optimization
follows one state, so the check is repeated on the final geometry.

Frequencies come from the analytic Hessian of the functional plus the numerical one of D4, and
the thermochemistry from :func:`cadmia.electronic.thermo.thermochemistry`, with the conventions
of ORCA 6.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from cadmia.calculators.methods import normalize
from cadmia.calculators.params import CalcParams, resolve_multiplicity

INPUT_MARK = "# CADMIA-PySCF"

FUNCTIONALS = {
    "pbe0": "pbe0", "pbe": "pbe", "b3lyp": "b3lyp", "blyp": "blyp", "bp86": "bp86",
    "tpss": "tpss", "tpssh": "tpssh", "r2scan": "r2scan", "revpbe": "revpbe", "rpbe": "rpbe",
    "camb3lyp": "camb3lyp", "m062x": "m062x", "m06l": "m06l", "m06": "m06", "mn15": "mn15",
}
"""CADMIA functional name (normalized) → PySCF name."""

_WITHOUT_D4 = {"m062x", "mn15"}

GRID_LEVEL = 4
GUESS_BASIS = "def2-SVP"
GUESS_GRID_LEVEL = 1
STABILITY_GRID_LEVEL = 0
SCF_TOL = 1e-9
MAX_RESTARTS = 4
MAX_REOPTIMIZATIONS = 2
TASKS = ("sp", "opt", "freq", "opt+freq")
OPT_CONVERGENCE = {
    "convergence_energy": 5e-6, "convergence_grms": 1e-4, "convergence_gmax": 3e-4,
    "convergence_drms": 1.06e-3, "convergence_dmax": 2.12e-3,
}
"""ORCA's default thresholds: Eh, Eh/bohr and, for the displacements, Å."""

RESPONSE_GRID_LEVEL = 2
RESPONSE_TOL = 1e-5
"""Grid and threshold of the coupled-perturbed equations only: against the grid of the energy and
1e-8 the frequencies of CO2 move less than 0.05 cm⁻¹, at a tenth of the cost. With 1e-6 PySCF
cannot converge all the displacements of a TiO2–CO2 adduct together and solves them one by one:
eight times slower, for the same frequencies within 0.01 cm⁻¹."""

TEMPERATURE_K = 298.15
_D4_HESSIAN_STEP_BOHR = 5e-3
_KM_MOL_PER_E2_AMU = 974.8801
_LAST_ALL_ELECTRON_Z = 36


def pyscf_unavailable(params: CalcParams) -> str:
    """Why the PySCF engine cannot run *params*, or an empty string when it can."""
    if params.task not in TASKS:
        return f"task '{params.task}' is not available in the pyscf engine (it has {', '.join(TASKS)})."
    if normalize(params.functional) not in FUNCTIONALS:
        return (f"functional '{params.functional}' is not available in the pyscf engine "
                f"(it has {', '.join(sorted(FUNCTIONALS))}).")
    if params.dispersion not in ("d4", "none", ""):
        return f"dispersion '{params.dispersion}' is not available in the pyscf engine: use d4 or none."
    if params.dispersion == "d4" and normalize(params.functional) in _WITHOUT_D4:
        return f"D4 has no parameters for '{params.functional}': use --dispersion none."
    if params.solvent:
        return "the pyscf engine runs in the gas phase only: remove --solvent."
    return ""


def write_pyscf_input(
    atoms: List[str],
    positions: "list | np.ndarray",
    params: CalcParams,
    output_path: "str | Path",
    title: str = "",
) -> Path:
    """Write the YAML input of a PySCF calculation; same signature as the ORCA writer."""
    unavailable = pyscf_unavailable(params)
    if unavailable:
        raise ValueError(unavailable)
    dispersion = params.dispersion or "none"
    lines = [
        f"{INPUT_MARK} {params.functional} {params.basis} {dispersion} {params.task}",
        f"title: {json.dumps(title)}",
        f"task: {json.dumps(params.task)}",
        f"functional: {json.dumps(params.functional)}",
        f"basis: {json.dumps(params.basis)}",
        f"dispersion: {json.dumps(dispersion)}",
        f"charge: {params.charge}",
        f"multiplicity: {resolve_multiplicity(params, atoms)}",
        f"nprocs: {params.nprocs}",
        f"memory_mb: {params.nprocs * params.mem_orca_mb_core}",
        f"scf_maxiter: {params.scf_maxiter}",
        f"geom_maxiter: {params.geom_maxiter}",
        "geometry: |",
    ]
    lines += [f"  {a:<2} {x:16.10f} {y:16.10f} {z:16.10f}"
              for a, (x, y, z) in zip(atoms, np.asarray(positions, dtype=float))]
    out = Path(output_path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def read_pyscf_input(path: "str | Path") -> dict:
    """The job of an input file: its YAML keys, with ``atoms`` and ``positions`` parsed."""
    import yaml

    name = Path(path).name
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith(INPUT_MARK):
        raise ValueError(f"{name}: not a CADMIA PySCF input (its first line starts with "
                         f"'{INPUT_MARK}')")
    try:
        job = yaml.safe_load(text)
        rows = [line.split() for line in job["geometry"].splitlines() if line.strip()]
        job["atoms"] = [row[0] for row in rows]
        job["positions"] = [[float(v) for v in row[1:4]] for row in rows]
        params = CalcParams(functional=job["functional"], basis=job["basis"],
                            dispersion=job["dispersion"], task=job.setdefault("task", "sp"), charge=job["charge"],
                            multiplicity=job["multiplicity"])
    except (yaml.YAMLError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"{name}: incomplete PySCF input ({exc})") from exc
    unavailable = pyscf_unavailable(params)
    if unavailable:
        raise ValueError(f"{name}: {unavailable}")
    job["dispersion"] = params.dispersion or "none"
    return job


def _molecule(job: dict, basis: str):
    from pyscf import gto
    from pyscf.data.elements import charge as atomic_number

    ecp = {}
    if normalize(basis).startswith("def2"):
        ecp = {a: basis for a in set(job["atoms"]) if atomic_number(a) > _LAST_ALL_ELECTRON_Z}
    return gto.M(atom=list(zip(job["atoms"], job["positions"])), basis=basis, ecp=ecp,
                 charge=job["charge"], spin=job["multiplicity"] - 1, verbose=0,
                 max_memory=job.get("memory_mb") or 4000)


def _mean_field(mol, job: dict, grid_level: int):
    from pyscf import dft

    mf = (dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)).density_fit()
    mf.xc = FUNCTIONALS[normalize(job["functional"])]
    mf.grids.level = grid_level
    mf.conv_tol = SCF_TOL
    mf.max_cycle = job.get("scf_maxiter") or 200
    mf.callback = lambda env: print(f"  {env['cycle'] + 1:4d} {env['e_tot']:20.10f} "
                                    f"{env['norm_gorb']:12.2e}", flush=True)
    if job["dispersion"] == "d4":
        from dftd4.pyscf import energy
        mf = energy(mf)
    return mf


def _run_scf(mf, guess, label: str) -> None:
    print(f"\n{label}\n  iter         energy (Eh)     gradient", flush=True)
    start = time.monotonic()
    mf.kernel(guess)
    print(f"  {'converged' if mf.converged else 'NOT converged'}: {mf.e_tot:.10f} Eh "
          f"in {time.monotonic() - start:.0f} s", flush=True)


def _internal_stability(mf) -> "tuple[object, bool]":
    """Orbitals of a lower state (or the same ones) and whether the solution of *mf* is stable.

    Only the sign of the lowest eigenvalue of the orbital Hessian matters here, so one root on
    a coarse grid is enough; the energy keeps the grid of the calculation.
    """
    from pyscf import dft

    probe = mf.copy()
    probe.grids = dft.gen_grid.Grids(mf.mol)
    probe.grids.level = STABILITY_GRID_LEVEL
    orbitals, _, stable, _ = probe.stability(return_status=True, nroots=1)
    return orbitals, bool(stable)


def _stable_scf(mf, guess, label: str) -> "tuple[bool | None, int]":
    """Converge *mf* and, for an open shell, restart it while the solution is unstable.

    Returns ``(stable, restarts)``; ``stable`` is None for a closed shell (not checked) and
    for an SCF that did not converge.
    """
    _run_scf(mf, guess, label)
    if mf.mol.spin == 0:
        return None, 0
    for restarts in range(MAX_RESTARTS + 1):
        if not mf.converged:
            return None, restarts
        start = time.monotonic()
        orbitals, stable = _internal_stability(mf)
        print(f"  stability: {'stable' if stable else 'a lower state exists'} "
              f"({time.monotonic() - start:.0f} s)", flush=True)
        if stable or restarts == MAX_RESTARTS:
            return stable, restarts
        _run_scf(mf, mf.make_rdm1(orbitals, mf.mo_occ), f"{label}, restart {restarts + 1}")


def _open_shell_guess(job: dict, mol) -> "tuple[object, int]":
    """Density of the stable state in a small basis, projected on *mol*, and its restarts.

    Leaving an excited state costs several SCF and stability runs; they are cheap here and the
    large basis then starts from the right state. ``(None, 0)`` when it does not apply.
    """
    from pyscf import scf

    if mol.spin == 0:
        return None, 0
    small = _molecule(job, GUESS_BASIS)
    if small.nao >= mol.nao:
        return None, 0
    mf = _mean_field(small, job, GUESS_GRID_LEVEL)
    _, restarts = _stable_scf(mf, None, f"Starting state in {GUESS_BASIS}")
    if not mf.converged:
        return None, restarts
    return scf.addons.project_dm_nr2nr(small, mf.make_rdm1(), mol), restarts


def hirshfeld_charges(mf, dm: np.ndarray) -> List[float]:
    """Hirshfeld charges of the total density *dm* on the integration grid of *mf*.

    The reference is the spherically averaged neutral atom, computed with the functional and
    the basis of the molecule.
    """
    from pyscf.scf import atom_ks

    mol, ni = mf.mol, mf._numint
    free = atom_ks.get_atm_nrks(mol, xc=mf.xc)
    slices = mol.aoslice_by_atom()
    blocks = []
    for ia in range(mol.natm):
        _, _, orbitals, occupations = free[mol.atom_symbol(ia)]
        blocks.append((slice(*slices[ia, 2:]), (orbitals * occupations) @ orbitals.T))
    population = np.zeros(mol.natm)
    for ao, _, weights, _ in ni.block_loop(mol, mf.grids, mol.nao, 0):
        rho = np.einsum("gi,ij,gj->g", ao, dm, ao, optimize=True)
        atomic = np.array([np.einsum("gi,ij,gj->g", ao[:, s], d, ao[:, s], optimize=True)
                           for s, d in blocks])
        total = atomic.sum(axis=0)
        share = np.divide(atomic, total, out=np.zeros_like(atomic), where=total > 1e-14)
        population += share @ (weights * rho)
    return (mol.atom_charges() - population).tolist()


def _optimize(mf, job: dict) -> "tuple[bool, object, object, list]":
    """Optimize the geometry of *mf*; returns ``(converged, molecule, density, steps)``.

    The density is that of the last geometry: *mf* itself stays at the first one.

    A step is ``{energy_hartree, positions_angstrom, forces_eh_bohr}``. geomeTRIC logs the
    command line and paths of the machine, so its log is silenced and the steps printed here.
    """
    from pyscf import lib
    from pyscf.geomopt import geometric_solver

    steps: list = []

    def record_step(env):
        gradient = np.asarray(env["gradients"])
        energy = float(env["energy"])
        change = energy - steps[-1]["energy_hartree"] if steps else 0.0
        steps.append({"energy_hartree": energy,
                      "positions_angstrom": (np.asarray(env["coords"]) * lib.param.BOHR).tolist(),
                      "forces_eh_bohr": (-gradient).tolist()})
        print(f"  {len(steps):4d} {energy:20.10f} {change:12.2e} {abs(gradient).max():12.2e}",
              flush=True)

    print("\nGeometry optimization\n  step         energy (Eh)       change max gradient", flush=True)
    mf.callback = None
    scanner = mf.nuc_grad_method().as_scanner()
    limit = job.get("geom_maxiter") or max(100, 3 * mf.mol.natm)
    with tempfile.TemporaryDirectory() as tmp:
        quiet = Path(tmp) / "log.ini"
        quiet.write_text("[loggers]\nkeys=root\n[handlers]\nkeys=none\n[formatters]\nkeys=\n"
                         "[logger_root]\nlevel=CRITICAL\nhandlers=none\n"
                         "[handler_none]\nclass=NullHandler\nargs=()\n")
        converged, mol = geometric_solver.kernel(scanner, callback=record_step, maxsteps=limit,
                                                 logIni=str(quiet), **OPT_CONVERGENCE)
    print(f"  {'converged' if converged else 'NOT converged'} after {len(steps)} steps", flush=True)
    return converged, mol, scanner.base.make_rdm1(), steps


def _d4_hessian(mf) -> "np.ndarray | float":
    """Second derivatives of the D4 energy, ``(natm, natm, 3, 3)``, from its gradient."""
    if not hasattr(mf, "with_dftd4"):
        return 0.0
    from dftd4.pyscf import DFTD4Dispersion

    mol = mf.mol.copy()
    start = mol.atom_coords()
    n = mol.natm
    hessian = np.zeros((n, n, 3, 3))
    for a in range(n):
        for x in range(3):
            sides = []
            for sign in (1, -1):
                moved = start.copy()
                moved[a, x] += sign * _D4_HESSIAN_STEP_BOHR
                mol.set_geom_(moved, unit="Bohr")
                sides.append(DFTD4Dispersion(mol, xc=mf.xc).kernel()[1])
            hessian[a, :, x, :] = (sides[0] - sides[1]) / (2 * _D4_HESSIAN_STEP_BOHR)
    return hessian


def _dipole_derivatives(mf, first_order_orbitals) -> np.ndarray:
    """d(dipole)/d(nuclei) in units of e, ``(natm, 3, 3)``: atom, displacement, component."""
    mol = mf.mol
    open_shell = mol.spin != 0
    dm = mf.make_rdm1()
    total = dm[0] + dm[1] if open_shell else dm
    if open_shell:
        channels = [(1.0, mf.mo_coeff[s][:, mf.mo_occ[s] > 0], first_order_orbitals[s])
                    for s in (0, 1)]
    else:
        channels = [(2.0, mf.mo_coeff[:, mf.mo_occ > 0], first_order_orbitals)]
    r = mol.intor("int1e_r")
    r_nabla = mol.intor("int1e_irp").reshape(3, 3, mol.nao, mol.nao)
    result = np.einsum("a,xt->axt", mol.atom_charges().astype(float), np.eye(3))
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        result[a] += 2 * np.einsum("txpq,pq->xt", r_nabla[:, :, :, p0:p1], total[:, p0:p1])
        for occupation, occupied, response in channels:
            result[a] -= 2 * occupation * np.einsum("tpq,xpi,qi->xt", r, response[a], occupied,
                                                    optimize=True)
    return result


def _frequencies(mf) -> dict:
    """Harmonic frequencies (cm⁻¹, imaginary ones negative), IR intensities and thermochemistry."""
    from pyscf import dft
    from pyscf.hessian import thermo

    from cadmia.electronic.thermo import thermochemistry
    from cadmia.structure.structural.symmetry import detect_symmetry

    print("\nFrequencies: analytic Hessian", flush=True)
    start = time.monotonic()
    mol = mf.mol
    hessian = mf.Hessian()
    solve, response = hessian.solve_mo1, {}
    mf.conv_tol_cpscf = RESPONSE_TOL
    coarse = dft.gen_grid.Grids(mol)
    coarse.level = RESPONSE_GRID_LEVEL

    def keep_response(*args, **kwargs):
        fine, mf.grids = mf.grids, coarse
        response["mo1"], energies = solve(*args, **kwargs)
        mf.grids = fine
        return response["mo1"], energies

    hessian.solve_mo1 = keep_response
    second = hessian.kernel() + _d4_hessian(mf)
    modes = thermo.harmonic_analysis(mol, second, imaginary_freq=False)
    along = np.einsum("axt,iax->it", _dipole_derivatives(mf, response["mo1"]), modes["norm_mode"])
    freqs = [float(f) for f in modes["freq_wavenumber"]]
    atoms = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    positions = mol.atom_coords(unit="Angstrom")
    symmetry = detect_symmetry(atoms, positions)
    print(f"  done in {time.monotonic() - start:.0f} s", flush=True)
    return {
        "frequencies_cm1": freqs,
        "ir_intensities_km_mol": (_KM_MOL_PER_E2_AMU * (along ** 2).sum(axis=1)).tolist(),
        "point_group": symmetry.point_group,
        "rotational_symmetry_number": symmetry.sigma,
        "temperature_kelvin": TEMPERATURE_K,
        "entropy_scheme": "grimme",
        **thermochemistry(float(mf.e_tot), freqs, mol.atom_mass_list(isotope_avg=True), positions,
                          multiplicity=mol.spin + 1, sigma=symmetry.sigma,
                          temperature=TEMPERATURE_K),
    }


def _record(mf, job: dict, stable, restarts: int) -> dict:
    from importlib.metadata import version

    from cadmia.core.units import HARTREE_TO_EV

    mol = mf.mol
    open_shell = mol.spin != 0
    dm = mf.make_rdm1()
    total_dm = dm[0] + dm[1] if open_shell else dm
    alpha, beta = mf.mo_energy if open_shell else (mf.mo_energy, None)
    record = {
        "engine_version": f"PySCF {version('pyscf')}",
        "title": job.get("title", ""),
        "atoms": job["atoms"],
        "positions_angstrom": mol.atom_coords(unit="Angstrom").tolist(),
        "charge": job["charge"],
        "multiplicity": job["multiplicity"],
        "functional": job["functional"],
        "basis": job["basis"],
        "dispersion": job["dispersion"],
        "task": job["task"],
        "converged": bool(mf.converged),
        "stable": stable,
        "stability_restarts": restarts,
        "energy_hartree": float(mf.e_tot),
        "dispersion_hartree": (float(mf.with_dftd4.kernel()[0]) if hasattr(mf, "with_dftd4")
                               else 0.0),
        "spin_sq": float(mf.spin_square()[0]) if open_shell else None,
        "n_alpha": int(mol.nelec[0]),
        "n_beta": int(mol.nelec[1]),
        "alpha_eigenvalues_ev": (alpha * HARTREE_TO_EV).tolist(),
        "beta_eigenvalues_ev": None if beta is None else (beta * HARTREE_TO_EV).tolist(),
        "charges": {},
    }
    if mf.converged:
        record["charges"] = {"hirshfeld": hirshfeld_charges(mf, total_dm),
                             "mulliken": mf.mulliken_pop(verbose=0)[1].tolist()}
        masses = mol.atom_mass_list()
        center = masses @ mol.atom_coords() / masses.sum()
        record["dipole_debye"] = np.asarray(mf.dip_moment(origin=center, verbose=0)).tolist()
    return record


def run_input(path: "str | Path") -> dict:
    """Run the calculation of an input, printing the log; returns the result record."""
    from pyscf import lib

    job = read_pyscf_input(path)
    lib.num_threads(int(job.get("nprocs") or 1))
    mol = _molecule(job, job["basis"])
    print(f"{job.get('title') or Path(path).stem}\n"
          f"task: {job['task']}\n"
          f"level: {job['functional']} {job['basis']} {job['dispersion']}, density fitting, "
          f"grid level {GRID_LEVEL}\n"
          f"Charge = {job['charge']}  Multiplicity = {job['multiplicity']}\n"
          f"{mol.nelectron} electrons, "
          f"{mol.nao} basis functions, {lib.num_threads()} threads", flush=True)
    mf = _mean_field(mol, job, GRID_LEVEL)
    guess, guess_restarts = _open_shell_guess(job, mol)
    stable, restarts = _stable_scf(mf, guess, f"SCF in {job['basis']}")
    restarts += guess_restarts
    if not mf.converged:
        return _record(mf, job, stable, restarts)

    optimized: Optional[bool] = None
    steps: list = []
    if "opt" in job["task"]:
        for _ in range(MAX_REOPTIMIZATIONS):
            optimized, final, guess, more = _optimize(mf, job)
            steps += more
            mf = _mean_field(final, job, GRID_LEVEL)
            stable, left_state = _stable_scf(mf, guess, "SCF at the final geometry")
            restarts += left_state
            if not (optimized and left_state):
                break
            print("  the optimization followed a higher state: optimizing again from the lower one")
            optimized = False
    record = _record(mf, job, stable, restarts)
    if optimized is not None:
        record.update(geometry_converged=optimized, optimization_steps=steps)
    if "freq" in job["task"] and optimized is not False and mf.converged:
        if optimized:
            _print_result(record)
        record.update(_frequencies(mf))
    return record


def _print_result(record: dict) -> None:
    """Print the record that CADMIA reads; readers take the last one of an output.

    An optimization prints it before its frequencies: if they fail, the geometry is not lost.
    """
    from cadmia.io.pyscf import RESULT_TAG

    print("\n" + RESULT_TAG + json.dumps(record, allow_nan=False), flush=True)


def _summary(record: dict) -> str:
    lines = [f"\nDispersion energy  {record['dispersion_hartree']:20.10f} Eh",
             f"Total energy       {record['energy_hartree']:20.10f} Eh"]
    if record["spin_sq"] is not None:
        lines.append(f"<S^2>              {record['spin_sq']:20.6f}")
    if record["charges"]:
        lines.append("\n  atom       Hirshfeld     Mulliken")
        lines += [f"  {i:3d} {a:<3} {h:12.6f} {m:12.6f}" for i, (a, h, m) in enumerate(
            zip(record["atoms"], record["charges"]["hirshfeld"], record["charges"]["mulliken"]),
            start=1)]
    if "frequencies_cm1" in record:
        lines.append("\n  mode   cm^-1    km/mol")
        lines += [f"  {i:3d} {nu:9.2f} {ir:9.2f}" for i, (nu, ir) in enumerate(
            zip(record["frequencies_cm1"], record["ir_intensities_km_mol"]), start=1)]
        lines += [f"\n{record['point_group']}, symmetry number {record['rotational_symmetry_number']}, "
                  f"{record['temperature_kelvin']} K, 1 atm, quasi-RRHO entropy",
                  f"Zero-point energy  {record['zpe_correction_hartree']:20.10f} Eh",
                  f"H                  {record['enthalpy_hartree']:20.10f} Eh",
                  f"T*S                {record['entropy_term_hartree']:20.10f} Eh",
                  f"G                  {record['gibbs_free_energy_hartree']:20.10f} Eh"]
    return "\n".join(lines)


def main(argv: "List[str] | None" = None) -> int:
    """Entry point of ``python -m cadmia.calculators.pyscf_engine JOB.inp``."""
    from cadmia import __version__
    from cadmia.io.pyscf import BANNER, TERMINATED

    args = sys.argv[1:] if argv is None else argv
    print(f"{BANNER} (CADMIA {__version__})\n", flush=True)
    if len(args) != 1:
        print("usage: python -m cadmia.calculators.pyscf_engine JOB.inp")
        return 2
    try:
        record = run_input(args[0])
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print(_summary(record))
    _print_result(record)
    if not record["converged"]:
        print("ERROR: the SCF did not converge; raise --scf-maxiter or check the multiplicity.")
        return 1
    if record.get("geometry_converged") is False:
        print("ERROR: the geometry optimization did not converge; continue from this output or "
              "raise --geom-maxiter.")
        return 1
    print(TERMINATED)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
