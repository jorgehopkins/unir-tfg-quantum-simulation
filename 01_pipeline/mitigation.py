"""
mitigation.py
-------------
Zero-Noise Extrapolation (ZNE) applied as a post-processing step on the
optimal VQE parameters.

Strategy
--------
ZNE estimates the zero-noise energy without a noiseless device by:
1. Running the circuit at multiple amplified noise levels (scale_factors).
2. Fitting a polynomial to the (scale, energy) pairs.
3. Extrapolating the polynomial to scale=0.

Noise amplification is done by scaling the noise model error probabilities
rather than by gate folding. This avoids complications with parametrized
circuits and is equivalent for a uniform depolarizing noise model.

Readout Error Mitigation (REM) is handled separately inside runner.py
by passing meas_error_mitigation=True to the Aer Estimator backend options.

Public API
----------
run_zne(qubit_op, ansatz, optimal_params, noise_cfg, zne_cfg, shots) -> float
"""

from __future__ import annotations

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit_aer.primitives import Estimator as AerEstimator

from config import NoiseConfig, ZNEConfig
from noise_model import build_noise_model


def run_zne(
    qubit_op,
    ansatz: QuantumCircuit,
    optimal_params: np.ndarray,
    noise_cfg: NoiseConfig,
    zne_cfg: ZNEConfig,
    shots: int,
) -> float:
    """
    Evaluate the energy at the optimal parameters under multiple noise levels,
    then extrapolate to zero noise.

    This is applied once after the VQE optimisation converges. The optimizer
    sees the REM-only mitigated energies during the optimisation loop; ZNE
    refines the final energy estimate.

    Parameters
    ----------
    qubit_op : SparsePauliOp
        The qubit Hamiltonian (same as passed to VQE).
    ansatz : QuantumCircuit
        The ansatz circuit (same as passed to VQE).
    optimal_params : np.ndarray
        The optimal parameter vector found by VQE.
    noise_cfg : NoiseConfig
        Base noise probabilities (p1q, p2q, p_readout) from experiment.yaml.
    zne_cfg : ZNEConfig
        scale_factors and extrapolation method from experiment.yaml.
    shots : int
        Shots per energy evaluation at each scale factor.

    Returns
    -------
    float
        Zero-noise extrapolated energy in Hartree.
    """
    scale_factors = zne_cfg.scale_factors
    energies: list[float] = []

    for scale in scale_factors:
        noise_model = build_noise_model(
            p1q=noise_cfg.p1q,
            p2q=noise_cfg.p2q,
            p_readout=noise_cfg.p_readout,
            scale=scale,
        )

        estimator = AerEstimator(
            backend_options={"noise_model": noise_model},
            run_options={"shots": shots},
        )

        job = estimator.run(
            circuits=[ansatz],
            observables=[qubit_op],
            parameter_values=[optimal_params],
        )
        energy = job.result().values[0].real
        energies.append(energy)

    return _extrapolate(scale_factors, energies, zne_cfg.extrapolation)


def _extrapolate(
    scale_factors: list[float],
    energies: list[float],
    method: str,
) -> float:
    """
    Fit a polynomial to (scale, energy) points and evaluate at scale=0.

    Parameters
    ----------
    scale_factors : list[float]
        Noise scale factors used during evaluation (e.g. [1, 2, 3]).
    energies : list[float]
        Energy measured at each corresponding scale factor.
    method : str
        "linear" fits a degree-1 polynomial (2+ points needed).
        "quadratic" fits a degree-2 polynomial (3+ points needed).

    Returns
    -------
    float
        Extrapolated zero-noise energy.
    """
    x = np.array(scale_factors, dtype=float)
    y = np.array(energies, dtype=float)

    degree = 1 if method == "linear" else 2

    if len(x) < degree + 1:
        raise ValueError(
            f"ZNE '{method}' extrapolation requires at least {degree + 1} scale factors, "
            f"got {len(x)}: {scale_factors}"
        )

    # np.polyfit returns coefficients [a_n, ..., a_1, a_0] for a_n*x^n + ... + a_0
    coeffs = np.polyfit(x, y, deg=degree)
    # Evaluate the polynomial at x=0: only the constant term a_0 survives
    zero_noise_energy = float(np.polyval(coeffs, 0.0))
    return zero_noise_energy
