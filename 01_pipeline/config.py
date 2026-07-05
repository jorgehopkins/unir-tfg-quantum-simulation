"""
config.py
---------
Loads molecules.yaml and experiment.yaml, exposes them as typed dataclasses,
and builds the filtered run matrix (Cartesian product minus exclusions).

Public API
----------
load_molecules(path)   -> dict[str, MoleculeConfig]
load_experiment(path)  -> ExperimentConfig
build_run_matrix(molecules, experiment) -> list[RunConfig]
print_run_matrix(runs) -> None   (dry-run helper)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MoleculeConfig:
    """All information needed to build the qubit Hamiltonian for one molecule."""
    id: str                   # key from molecules.yaml, e.g. "h2"
    label: str                # human-readable name for plots, e.g. "H2"
    geometry: str             # PySCF atom string, e.g. "H 0 0 0; H 0 0 0.735"
    basis: str                # PySCF basis set name, e.g. "sto-3g"
    active_electrons: int     # electrons in the active space
    active_orbitals: int      # spatial orbitals in the active space
    ansatz_reps: int          # TwoLocal/EfficientSU2 repetition depth for this molecule

    @property
    def num_qubits(self) -> int:
        """Jordan-Wigner maps 2 spin-orbitals per spatial orbital."""
        return 2 * self.active_orbitals


@dataclass
class NoiseConfig:
    """Noise model parameters passed to noise_model.build_noise_model()."""
    p1q: float        # single-qubit gate depolarizing error
    p2q: float        # two-qubit gate depolarizing error
    p_readout: float  # per-qubit readout bitflip probability


@dataclass
class ZNEConfig:
    """Zero-Noise Extrapolation settings."""
    scale_factors: list[float]   # noise multipliers; must include 1.0
    extrapolation: str           # "linear" or "quadratic"


@dataclass
class VQEConfig:
    """VQE hyperparameters shared across all runs."""
    maxiter: int   # maximum optimizer iterations
    shots: int     # shots per expectation-value evaluation (noisy/mitigated)


@dataclass
class ExperimentConfig:
    """Everything loaded from experiment.yaml."""
    molecules: list[str]      # molecule IDs to include
    modes: list[str]          # simulation modes to include
    ansatze: list[str]        # ansatz IDs to include
    optimizers: list[str]     # optimizer IDs to include
    exclusions: list[dict]    # list of {field: value} dicts — matching runs are dropped
    vqe: VQEConfig
    noise: NoiseConfig
    zne: ZNEConfig
    seed: int


@dataclass
class RunConfig:
    """
    One row in the run matrix.
    Identifies a single (molecule, mode, ansatz, optimizer) combination.
    """
    molecule_id: str
    mode: str        # "ideal" | "noisy" | "mitigated"
    ansatz_id: str
    optimizer_id: str

    def as_dict(self) -> dict[str, str]:
        return {
            "molecule": self.molecule_id,
            "mode": self.mode,
            "ansatz": self.ansatz_id,
            "optimizer": self.optimizer_id,
        }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_molecules(path: str | Path = "molecules.yaml") -> dict[str, MoleculeConfig]:
    """
    Parse molecules.yaml into a dict of MoleculeConfig objects keyed by molecule ID.
    Raises ValueError for missing required fields.
    """
    path = Path(path)
    with path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    required = {"label", "geometry", "basis", "active_electrons", "active_orbitals", "ansatz_reps"}
    configs: dict[str, MoleculeConfig] = {}

    for mol_id, spec in raw["molecules"].items():
        missing = required - spec.keys()
        if missing:
            raise ValueError(f"Molecule '{mol_id}' is missing fields: {missing}")
        configs[mol_id] = MoleculeConfig(
            id=mol_id,
            label=spec["label"],
            geometry=spec["geometry"],
            basis=spec["basis"],
            active_electrons=spec["active_electrons"],
            active_orbitals=spec["active_orbitals"],
            ansatz_reps=spec["ansatz_reps"],
        )

    return configs


def load_experiment(path: str | Path = "experiment.yaml") -> ExperimentConfig:
    """Parse experiment.yaml into an ExperimentConfig."""
    path = Path(path)
    with path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    noise_raw = raw.get("noise", {})
    zne_raw = raw.get("zne", {})
    vqe_raw = raw.get("vqe", {})

    return ExperimentConfig(
        molecules=raw["molecules"],
        modes=raw["modes"],
        ansatze=raw["ansatze"],
        optimizers=raw["optimizers"],
        exclusions=raw.get("exclusions", []),
        vqe=VQEConfig(
            maxiter=vqe_raw.get("maxiter", 300),
            shots=vqe_raw.get("shots", 8192),
        ),
        noise=NoiseConfig(
            p1q=noise_raw.get("p1q", 0.001),
            p2q=noise_raw.get("p2q", 0.005),
            p_readout=noise_raw.get("p_readout", 0.01),
        ),
        zne=ZNEConfig(
            scale_factors=zne_raw.get("scale_factors", [1, 2, 3]),
            extrapolation=zne_raw.get("extrapolation", "linear"),
        ),
        seed=raw.get("seed", 42),
    )


# ---------------------------------------------------------------------------
# Run matrix builder
# ---------------------------------------------------------------------------

def _matches_exclusion(run: RunConfig, rule: dict[str, str]) -> bool:
    """Return True if ALL fields in the exclusion rule match the run."""
    mapping = {
        "molecule": run.molecule_id,
        "mode": run.mode,
        "ansatz": run.ansatz_id,
        "optimizer": run.optimizer_id,
    }
    return all(mapping.get(k) == v for k, v in rule.items())


def build_run_matrix(
    molecules: dict[str, MoleculeConfig],
    experiment: ExperimentConfig,
) -> list[RunConfig]:
    """
    Form the Cartesian product of (molecules × modes × ansatze × optimizers)
    restricted to molecules that appear in both molecules.yaml and experiment.yaml,
    then drop any combination that matches an exclusion rule.

    Returns a list of RunConfig objects — the ordered run queue.
    """
    # Only keep molecule IDs that exist in molecules.yaml
    valid_ids = set(molecules.keys())
    requested_ids = [m for m in experiment.molecules if m in valid_ids]
    unknown = [m for m in experiment.molecules if m not in valid_ids]
    if unknown:
        raise ValueError(
            f"Molecule IDs in experiment.yaml not found in molecules.yaml: {unknown}\n"
            f"Available IDs: {sorted(valid_ids)}"
        )

    all_runs = [
        RunConfig(molecule_id=mol, mode=mode, ansatz_id=ansatz, optimizer_id=opt)
        for mol, mode, ansatz, opt in itertools.product(
            requested_ids,
            experiment.modes,
            experiment.ansatze,
            experiment.optimizers,
        )
    ]

    filtered = [
        run for run in all_runs
        if not any(_matches_exclusion(run, rule) for rule in experiment.exclusions)
    ]

    return filtered


# ---------------------------------------------------------------------------
# Dry-run helper
# ---------------------------------------------------------------------------

def print_run_matrix(runs: list[RunConfig]) -> None:
    """Print the run matrix as a numbered table (no execution)."""
    col_w = [4, 12, 12, 18, 12]
    header = f"{'#':>{col_w[0]}}  {'molecule':<{col_w[1]}}{'mode':<{col_w[2]}}{'ansatz':<{col_w[3]}}{'optimizer':<{col_w[4]}}"
    sep = "-" * len(header)
    print(f"\nRun matrix ({len(runs)} runs)")
    print(sep)
    print(header)
    print(sep)
    for i, run in enumerate(runs, 1):
        print(
            f"{i:>{col_w[0]}}  "
            f"{run.molecule_id:<{col_w[1]}}"
            f"{run.mode:<{col_w[2]}}"
            f"{run.ansatz_id:<{col_w[3]}}"
            f"{run.optimizer_id:<{col_w[4]}}"
        )
    print(sep)
