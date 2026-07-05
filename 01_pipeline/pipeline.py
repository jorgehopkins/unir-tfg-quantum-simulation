"""
pipeline.py
-----------
Entry point for the VQE benchmark pipeline.

Reads molecules.yaml and experiment.yaml, builds the run matrix,
executes each (molecule, mode, ansatz, optimizer) combination, writes
results, and generates figures — all in one command.

Every run produces a timestamped set of output files so that repeated
runs never overwrite each other:

    results/
      20260402_143022_results.csv
      20260402_143022_history_h2_ideal_twolocal_ry_cz_cobyla.csv
      20260402_143022_energy_error_heatmap.png
      20260402_143022_convergence_h2.png
      ...

Usage
-----
# Full run (all combinations defined in experiment.yaml)
python pipeline.py

# Preview run matrix without executing anything
python pipeline.py --dry-run

# Restrict axes at the command line (overrides experiment.yaml lists)
python pipeline.py --molecules h2 lih
python pipeline.py --modes ideal noisy
python pipeline.py --ansatze twolocal_ry_cz efficient_su2
python pipeline.py --optimizers cobyla slsqp

# Combine restrictions
python pipeline.py --molecules h2 --ansatze twolocal_ry_cz --modes ideal

# Custom config files
python pipeline.py --molecules-file path/to/molecules.yaml --experiment-file path/to/experiment.yaml
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

# Qiskit reproducibility
from qiskit_algorithms.utils import algorithm_globals

from config import (
    ExperimentConfig,
    MoleculeConfig,
    RunConfig,
    build_run_matrix,
    load_experiment,
    load_molecules,
    print_run_matrix,
)
from hamiltonian import HamiltonianResult, build_qubit_hamiltonian, compute_fci_energy
from runner import RunResult, run_vqe


# ---------------------------------------------------------------------------
# Paths (relative to this file)
# ---------------------------------------------------------------------------

HERE = Path(__file__).parent
MOLECULES_FILE = HERE / "molecules.yaml"
EXPERIMENT_FILE = HERE / "experiment.yaml"
RESULTS_DIR = HERE / "results"


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

_CSV_COLUMNS = [
    "molecule_id", "molecule_label", "mode", "ansatz_id", "optimizer_id",
    "final_energy", "fci_energy", "energy_error",
    "zne_energy", "zne_energy_error",
    "n_iterations", "total_shots", "wall_time_s",
    "converged", "within_chemical_accuracy",
]


def _init_csv(path: Path) -> None:
    """Write CSV header if the file does not exist yet."""
    if not path.exists():
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
            writer.writeheader()


def _append_row(path: Path, result: RunResult) -> None:
    """Append one result row to the CSV (creates file with header if needed)."""
    _init_csv(path)
    row = result.as_flat_dict()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
        writer.writerow(row)


def _save_history(result: RunResult, results_dir: Path, prefix: str) -> None:
    """Save the per-iteration energy history for convergence plots."""
    name = (
        f"{prefix}_history_{result.molecule_id}_{result.mode}_"
        f"{result.ansatz_id}_{result.optimizer_id}.csv"
    )
    path = results_dir / name
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "energy"])
        for i, e in enumerate(result.energy_history, 1):
            writer.writerow([i, e])


# ---------------------------------------------------------------------------
# Hamiltonian cache (avoid rebuilding the same Hamiltonian for every mode/ansatz/optimizer)
# ---------------------------------------------------------------------------

def _build_hamiltonian_cache(
    molecules: dict[str, MoleculeConfig],
    run_matrix: list[RunConfig],
) -> tuple[dict[str, HamiltonianResult], dict[str, float]]:
    """
    Build and cache HamiltonianResult and FCI energy for each molecule
    that appears in the run matrix. Building Hamiltonians is expensive
    (PySCF SCF calculation); this ensures it runs exactly once per molecule.
    """
    needed_ids = {run.molecule_id for run in run_matrix}
    ham_cache: dict[str, HamiltonianResult] = {}
    fci_cache: dict[str, float] = {}

    for mol_id in sorted(needed_ids):
        mol_cfg = molecules[mol_id]
        print(f"  Building Hamiltonian for {mol_cfg.label} ...", flush=True)
        ham_result = build_qubit_hamiltonian(mol_cfg)
        fci_ref = compute_fci_energy(ham_result)
        ham_cache[mol_id] = ham_result
        fci_cache[mol_id] = fci_ref
        print(f"    {mol_cfg.label}: {ham_result.qubit_op.num_qubits} qubits, FCI = {fci_ref:.6f} Ha")

    return ham_cache, fci_cache


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VQE benchmark pipeline — runs (molecule × mode × ansatz × optimizer) combinations."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the run matrix and exit without running any VQE.",
    )
    parser.add_argument(
        "--molecules", nargs="+", metavar="ID",
        help="Override the molecules list from experiment.yaml.",
    )
    parser.add_argument(
        "--modes", nargs="+", metavar="MODE",
        choices=["ideal", "noisy", "mitigated"],
        help="Override the modes list from experiment.yaml.",
    )
    parser.add_argument(
        "--ansatze", nargs="+", metavar="ID",
        help="Override the ansatze list from experiment.yaml.",
    )
    parser.add_argument(
        "--optimizers", nargs="+", metavar="ID",
        help="Override the optimizers list from experiment.yaml.",
    )
    parser.add_argument(
        "--molecules-file", default=str(MOLECULES_FILE),
        help=f"Path to molecules.yaml (default: {MOLECULES_FILE}).",
    )
    parser.add_argument(
        "--experiment-file", default=str(EXPERIMENT_FILE),
        help=f"Path to experiment.yaml (default: {EXPERIMENT_FILE}).",
    )
    return parser.parse_args()


def _apply_cli_overrides(experiment: ExperimentConfig, args: argparse.Namespace) -> None:
    """Apply CLI axis overrides in-place to the ExperimentConfig."""
    if args.molecules:
        experiment.molecules = args.molecules
    if args.modes:
        experiment.modes = args.modes
    if args.ansatze:
        experiment.ansatze = args.ansatze
    if args.optimizers:
        experiment.optimizers = args.optimizers


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # --- Timestamp for this run — all output files share this prefix ---
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_csv = RESULTS_DIR / f"{run_id}_results.csv"

    # --- Load configs ---
    molecules = load_molecules(args.molecules_file)
    experiment = load_experiment(args.experiment_file)
    _apply_cli_overrides(experiment, args)

    # --- Build run matrix ---
    try:
        run_matrix = build_run_matrix(molecules, experiment)
    except ValueError as e:
        print(f"Error building run matrix: {e}", file=sys.stderr)
        sys.exit(1)

    print_run_matrix(run_matrix)

    if args.dry_run or not run_matrix:
        if not run_matrix:
            print("Run matrix is empty — check experiment.yaml exclusions.")
        sys.exit(0)

    # --- Set random seeds for reproducibility ---
    np.random.seed(experiment.seed)
    algorithm_globals.random_seed = experiment.seed

    # --- Prepare output directory ---
    RESULTS_DIR.mkdir(exist_ok=True)
    _init_csv(results_csv)

    print(f"\nRun ID: {run_id}")
    print(f"Output prefix: results/{run_id}_*\n")

    # --- Build Hamiltonians (once per molecule) ---
    print("Building Hamiltonians and FCI references ...")
    ham_cache, fci_cache = _build_hamiltonian_cache(molecules, run_matrix)

    # --- Execute runs ---
    n_total = len(run_matrix)
    n_done = 0
    n_failed = 0

    print(f"\nStarting {n_total} VQE runs ...\n")

    for i, run_cfg in enumerate(run_matrix, 1):
        mol_cfg = molecules[run_cfg.molecule_id]
        ham_result = ham_cache[run_cfg.molecule_id]
        fci_energy = fci_cache[run_cfg.molecule_id]

        label = (
            f"[{i}/{n_total}] "
            f"{mol_cfg.label} | {run_cfg.mode} | "
            f"{run_cfg.ansatz_id} | {run_cfg.optimizer_id}"
        )
        print(label, flush=True)

        try:
            result = run_vqe(
                run_cfg=run_cfg,
                mol_cfg=mol_cfg,
                ham_result=ham_result,
                fci_energy=fci_energy,
                experiment_cfg=experiment,
            )

            _append_row(results_csv, result)
            _save_history(result, RESULTS_DIR, run_id)
            n_done += 1
            # time.sleep(30)  # pause between runs to avoid CPU throttling

            status = "OK" if result.converged else "MAXITER"
            acc = "<chem.acc" if result.within_chemical_accuracy else ">chem.acc"
            print(
                f"  E = {result.final_energy:.6f} Ha  "
                f"err = {result.energy_error:.2e} Ha  "
                f"({acc})  iters = {result.n_iterations}  "
                f"shots = {result.total_shots:,}  "
                f"t = {result.wall_time_s:.1f}s  [{status}]"
            )

            if result.zne_energy is not None:
                print(
                    f"  ZNE E = {result.zne_energy:.6f} Ha  "
                    f"ZNE err = {result.zne_energy_error:.2e} Ha"
                )

        except Exception:
            n_failed += 1
            print(f"  FAILED:")
            traceback.print_exc()
            print()

        print()

    # --- Summary ---
    print("=" * 60)
    print(f"Done: {n_done} completed, {n_failed} failed out of {n_total} runs.")
    print(f"Results: {results_csv}")

    # --- Generate figures from this run's results ---
    if n_done > 0:
        from plot import generate_figures
        print("\nGenerating figures ...")
        generate_figures(results_csv=results_csv, out_dir=RESULTS_DIR, prefix=run_id)

    print(f"\nAll output files start with: results/{run_id}_")


if __name__ == "__main__":
    main()
