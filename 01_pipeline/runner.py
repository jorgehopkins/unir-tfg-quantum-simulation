"""
runner.py
---------
Unified VQE runner. Accepts a RunConfig and all necessary dependencies,
selects the right Estimator for the requested mode, attaches a metric-
collection callback, executes VQE, and returns a RunResult.

Public API
----------
run_vqe(run_cfg, mol_cfg, ham_result, experiment_cfg) -> RunResult

Simulation modes
----------------
ideal     - exact statevector Estimator (qiskit_aer, no noise model)
noisy     - Aer Estimator with depolarizing noise model + readout noise
mitigated - Aer Estimator with REM enabled + ZNE applied to final energy
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from qiskit_algorithms import VQE
from qiskit_algorithms.gradients import ParamShiftEstimatorGradient
from qiskit_aer.primitives import Estimator as AerEstimator

from ansatz_factory import get_ansatz
from config import ExperimentConfig, MoleculeConfig, RunConfig
from hamiltonian import HamiltonianResult
from mitigation import run_zne
from noise_model import build_noise_model
from optimizer_factory import get_optimizer


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """
    All metrics collected from a single VQE run.
    Each field becomes one column in results.csv.
    """
    # Run identity
    molecule_id: str
    molecule_label: str
    mode: str
    ansatz_id: str
    optimizer_id: str

    # Energy results
    final_energy: float          # raw VQE output (Ha)
    fci_energy: float            # exact reference energy (Ha)
    energy_error: float          # abs(final_energy - fci_energy) (Ha)
    zne_energy: float | None     # ZNE-corrected energy (mitigated mode only)
    zne_energy_error: float | None  # abs(zne_energy - fci_energy)

    # Convergence
    n_iterations: int            # function evaluations (callback count, not optimizer steps)
    energy_history: list[float]  # energy per iteration (for convergence plots)

    # Cost
    total_shots: int             # total shots used (0 for ideal mode)
    wall_time_s: float           # wall-clock seconds for the VQE call

    # Metadata
    converged: bool              # True if optimizer exited before maxiter

    @property
    def within_chemical_accuracy(self) -> bool:
        """Chemical accuracy threshold: 1.6e-3 Ha = 1 kcal/mol."""
        return self.energy_error < 1.6e-3

    def as_flat_dict(self) -> dict:
        """Flat dict for CSV serialisation (energy_history excluded)."""
        return {
            "molecule_id": self.molecule_id,
            "molecule_label": self.molecule_label,
            "mode": self.mode,
            "ansatz_id": self.ansatz_id,
            "optimizer_id": self.optimizer_id,
            "final_energy": self.final_energy,
            "fci_energy": self.fci_energy,
            "energy_error": self.energy_error,
            "zne_energy": self.zne_energy,
            "zne_energy_error": self.zne_energy_error,
            "n_iterations": self.n_iterations,
            "total_shots": self.total_shots,
            "wall_time_s": self.wall_time_s,
            "converged": self.converged,
            "within_chemical_accuracy": self.within_chemical_accuracy,
        }


# ---------------------------------------------------------------------------
# Estimator builders
# ---------------------------------------------------------------------------

def _build_ideal_estimator() -> AerEstimator:
    """
    Exact statevector estimator: no noise model, no shots.

    qiskit_aer.primitives.Estimator defaults to approximation=False, which
    samples expectation values with a default shot budget even without a noise
    model. That injects statistical noise into "ideal" runs and lets a
    normalized state's estimated energy dip below the exact ground-state
    energy. approximation=True with shots=None computes the expectation value
    analytically from the statevector, matching qiskit.primitives.Estimator.
    """
    return AerEstimator(approximation=True, run_options={"shots": None})


def _build_noisy_estimator(noise_cfg, shots: int) -> AerEstimator:
    """Shot-based estimator with depolarizing noise (no mitigation)."""
    noise_model = build_noise_model(
        p1q=noise_cfg.p1q,
        p2q=noise_cfg.p2q,
        p_readout=noise_cfg.p_readout,
        scale=1.0,
    )
    return AerEstimator(
        backend_options={"noise_model": noise_model},
        run_options={"shots": shots},
    )


def _build_mitigated_estimator(noise_cfg, shots: int) -> AerEstimator:
    """
    Shot-based estimator with depolarizing noise for use in mitigated mode.
    ZNE is applied as a post-processing step after VQE convergence (see mitigation.py).

    Note: qiskit-aer 0.13.x removed meas_error_mitigation from AerSimulator's
    backend options, so REM is not applied here. Mitigation is ZNE-only.
    """
    noise_model = build_noise_model(
        p1q=noise_cfg.p1q,
        p2q=noise_cfg.p2q,
        p_readout=noise_cfg.p_readout,
        scale=1.0,
    )
    return AerEstimator(
        backend_options={"noise_model": noise_model},
        run_options={"shots": shots},
    )


# ---------------------------------------------------------------------------
# Shot cost estimation
# ---------------------------------------------------------------------------

def _shots_per_eval(optimizer_id: str, n_params: int, shots: int) -> int:
    """
    Estimate the number of shots consumed per optimizer iteration.
    This is an approximation used to track cumulative shot cost.

    COBYLA: 1 circuit evaluation per iteration.
    SLSQP:  2*n_params + 1 evaluations per gradient step (parameter-shift).
    SPSA:   2 evaluations per iteration regardless of n_params.
    """
    if optimizer_id == "cobyla":
        return shots
    if optimizer_id == "slsqp":
        return (2 * n_params + 1) * shots
    if optimizer_id == "spsa":
        return 2 * shots
    return shots


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_vqe(
    run_cfg: RunConfig,
    mol_cfg: MoleculeConfig,
    ham_result: HamiltonianResult,
    fci_energy: float,
    experiment_cfg: ExperimentConfig,
) -> RunResult:
    """
    Execute one VQE run for the given (molecule, mode, ansatz, optimizer) combination.

    Parameters
    ----------
    run_cfg : RunConfig
        Identifies the specific combination to run.
    mol_cfg : MoleculeConfig
        Molecule geometry and active space parameters.
    ham_result : HamiltonianResult
        Pre-built qubit Hamiltonian and problem metadata.
    fci_energy : float
        Exact reference energy computed by NumPy eigensolver.
    experiment_cfg : ExperimentConfig
        Global hyperparameters (maxiter, shots, noise, ZNE config).

    Returns
    -------
    RunResult
        All metrics from this run, ready to be serialised to CSV.
    """
    mode = run_cfg.mode
    ansatz_id = run_cfg.ansatz_id
    optimizer_id = run_cfg.optimizer_id
    vqe_cfg = experiment_cfg.vqe

    # --- Build ansatz ---
    ansatz = get_ansatz(
        ansatz_id=ansatz_id,
        reps=mol_cfg.ansatz_reps,
        ham_result=ham_result,
    )

    # --- Build optimizer ---
    optimizer = get_optimizer(
        optimizer_id=optimizer_id,
        maxiter=vqe_cfg.maxiter,
    )

    # --- Build estimator based on mode ---
    if mode == "ideal":
        estimator = _build_ideal_estimator()
    elif mode == "noisy":
        estimator = _build_noisy_estimator(experiment_cfg.noise, vqe_cfg.shots)
    else:  # mitigated
        estimator = _build_mitigated_estimator(experiment_cfg.noise, vqe_cfg.shots)

    # --- Metric collection via callback ---
    # VQE in qiskit-algorithms 0.2.x calls callback(nfev, x, fx, dx, accept)
    # once per optimizer function evaluation.
    energy_history: list[float] = []
    iteration_count = [0]

    def callback(nfev, x, fx, dx, accept=None):
        energy_history.append(float(fx))
        iteration_count[0] += 1

    # --- Run VQE ---
    # UCCSD must start at θ=0 so the circuit evaluates to |HF> at iteration 1.
    # VQE's default (initial_point=None) samples uniform random in [-2π, 2π],
    # which causes UCCSD to start from a non-physical point and fail to converge.
    #
    # UCCSD with SLSQP also requires explicit parameter-shift gradients.
    # Without them, scipy falls back to finite differences, which gives near-zero
    # gradient estimates for single-excitation parameters at θ=0 (Brillouin's
    # theorem: ⟨HF|H|Φ_i^a⟩=0), causing an ill-conditioned Hessian and a bad step.
    initial_point = np.zeros(ansatz.num_parameters) if ansatz_id == "uccsd" else None
    gradient = ParamShiftEstimatorGradient(estimator) if ansatz_id == "uccsd" else None
    vqe = VQE(
        estimator=estimator,
        ansatz=ansatz,
        optimizer=optimizer,
        callback=callback,
        initial_point=initial_point,
        gradient=gradient,
    )

    t_start = time.perf_counter()
    result = vqe.compute_minimum_eigenvalue(ham_result.qubit_op)
    wall_time = time.perf_counter() - t_start

    final_energy = float(result.eigenvalue.real)
    n_evals = iteration_count[0]

    # --- Shot cost ---
    # In ideal mode there are no shots (exact simulation).
    if mode == "ideal":
        total_shots = 0
    else:
        n_params = ansatz.num_parameters
        shots_per_iter = _shots_per_eval(optimizer_id, n_params, vqe_cfg.shots)
        total_shots = n_evals * shots_per_iter

    # --- ZNE post-processing (mitigated mode only) ---
    zne_energy: float | None = None
    zne_energy_error: float | None = None

    if mode == "mitigated":
        optimal_params = result.optimal_point
        zne_energy = run_zne(
            qubit_op=ham_result.qubit_op,
            ansatz=ansatz,
            optimal_params=optimal_params,
            noise_cfg=experiment_cfg.noise,
            zne_cfg=experiment_cfg.zne,
            shots=vqe_cfg.shots,
        )
        zne_energy_error = abs(zne_energy - fci_energy)
        # Account for ZNE evaluation shots
        total_shots += len(experiment_cfg.zne.scale_factors) * vqe_cfg.shots

    energy_error = abs(final_energy - fci_energy)

    # Use the optimizer's own iteration count (nit) when available.
    # COBYLA reports nit=None via scipy's fmin_cobyla; fall back to nfev which
    # equals iteration count for COBYLA (one evaluation per iteration).
    # SLSQP/SPSA: maxiter limits SQP steps / gradient steps, not function evals,
    # so comparing n_evals against maxiter would give wrong convergence flags.
    opt_r = result.optimizer_result
    if opt_r is not None and opt_r.nit is not None:
        converged = opt_r.nit < vqe_cfg.maxiter
    else:
        converged = n_evals < vqe_cfg.maxiter

    return RunResult(
        molecule_id=run_cfg.molecule_id,
        molecule_label=mol_cfg.label,
        mode=mode,
        ansatz_id=ansatz_id,
        optimizer_id=optimizer_id,
        final_energy=final_energy,
        fci_energy=fci_energy,
        energy_error=energy_error,
        zne_energy=zne_energy,
        zne_energy_error=zne_energy_error,
        n_iterations=n_evals,
        energy_history=energy_history,
        total_shots=total_shots,
        wall_time_s=wall_time,
        converged=converged,
    )
