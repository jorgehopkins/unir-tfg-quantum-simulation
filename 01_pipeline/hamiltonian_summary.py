"""
hamiltonian_summary.py
----------------------
Prints a summary table of Hamiltonian properties for every molecule
defined in molecules.yaml: qubit count, number of Pauli terms, and exact
FCI (active-space) ground-state energy.

These numbers are cited directly in the thesis (Tabla de sistemas moleculares).
Running this script reproduces them exactly.

Usage
-----
    python hamiltonian_summary.py
    python hamiltonian_summary.py --molecules h2 n2
    python hamiltonian_summary.py --molecules-file path/to/molecules.yaml
    python hamiltonian_summary.py --no-fci   # skip exact diagonalisation (faster)

Output
------
Prints a table to stdout and saves a CSV to results/.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Hamiltonian properties (Pauli terms, FCI energy) per molecule."
    )
    parser.add_argument(
        "--molecules", nargs="+", metavar="ID",
        help="Molecule IDs to process (default: all in molecules.yaml).",
    )
    parser.add_argument(
        "--molecules-file", default=str(HERE / "molecules.yaml"), metavar="PATH",
        help="Path to molecules.yaml (default: next to this script).",
    )
    parser.add_argument(
        "--no-fci", action="store_true",
        help="Skip exact diagonalisation. Pauli term count is still computed.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    sys.path.insert(0, str(HERE))
    from config import load_molecules
    from hamiltonian import build_qubit_hamiltonian, compute_fci_energy

    all_molecules = load_molecules(args.molecules_file)

    if args.molecules:
        unknown = [m for m in args.molecules if m not in all_molecules]
        if unknown:
            sys.exit(f"Unknown molecule IDs: {unknown}. Available: {sorted(all_molecules)}")
        mol_ids = args.molecules
    else:
        mol_ids = list(all_molecules.keys())

    rows = []

    for mol_id in mol_ids:
        cfg = all_molecules[mol_id]
        print(f"Building {cfg.label} (CAS {cfg.active_electrons}e/{cfg.active_orbitals}orb) ...",
              flush=True)

        ham = build_qubit_hamiltonian(cfg)
        n_paulis = len(ham.qubit_op)
        fci_energy = compute_fci_energy(ham) if not args.no_fci else None

        rows.append({
            "molecule_id":      mol_id,
            "label":            cfg.label,
            "qubits":           cfg.num_qubits,
            "active_electrons": cfg.active_electrons,
            "active_orbitals":  cfg.active_orbitals,
            "n_pauli_terms":    n_paulis,
            "fci_energy_ha":    round(fci_energy, 6) if fci_energy is not None else "",
        })

    # --- Print table ---
    w = [8, 8, 10, 12, 14, 14]
    header = (
        f"{'mol':<{w[0]}}"
        f"{'qubits':>{w[1]}}"
        f"{'active e-':>{w[2]}}"
        f"{'active orb':>{w[3]}}"
        f"{'Pauli terms':>{w[4]}}"
        f"{'E_FCI (Ha)':>{w[5]}}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in rows:
        fci_str = f"{r['fci_energy_ha']:>14.6f}" if r["fci_energy_ha"] != "" else f"{'n/a':>14}"
        print(
            f"{r['molecule_id']:<{w[0]}}"
            f"{r['qubits']:>{w[1]}}"
            f"{r['active_electrons']:>{w[2]}}"
            f"{r['active_orbitals']:>{w[3]}}"
            f"{r['n_pauli_terms']:>{w[4]}}"
            f"{fci_str}"
        )
    print(sep)

    # --- Save CSV ---
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"{ts}_hamiltonian_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
