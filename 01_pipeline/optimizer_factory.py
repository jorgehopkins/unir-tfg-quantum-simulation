"""
optimizer_factory.py
--------------------
Factory function that returns a configured Qiskit optimizer given an ID.

Public API
----------
get_optimizer(optimizer_id, maxiter) -> Optimizer

Supported optimizer IDs
-----------------------
cobyla  - COBYLA: gradient-free, model-based simplex method
slsqp   - SLSQP: gradient-based quasi-Newton (uses parameter-shift rule)
spsa    - SPSA: stochastic gradient-free, designed for noisy objectives
"""

from __future__ import annotations

from qiskit_algorithms.optimizers import COBYLA, SLSQP, SPSA, Optimizer

OPTIMIZER_IDS = {"cobyla", "slsqp", "spsa"}


def get_optimizer(optimizer_id: str, maxiter: int) -> Optimizer:
    """
    Build and return the requested optimizer.

    Parameters
    ----------
    optimizer_id : str
        One of: "cobyla", "slsqp", "spsa".
    maxiter : int
        Maximum number of optimizer iterations / function evaluations.
        Comes from ExperimentConfig.vqe.maxiter.

    Returns
    -------
    Optimizer
        A configured Qiskit optimizer instance.

    Notes on each optimizer
    -----------------------
    COBYLA:
        Constrained Optimization BY Linear Approximations. Gradient-free:
        builds a local linear model of the energy landscape using function
        evaluations only. Robust for small-to-medium parameter counts and
        tends to work well even without gradient information. One circuit
        evaluation per iteration (approximately).

    SLSQP:
        Sequential Least Squares Programming. Gradient-based: computes
        exact gradients via the parameter-shift rule (two circuit evaluations
        per parameter per gradient step). Converges in fewer iterations than
        COBYLA but at higher shot cost per iteration. Best for ideal or
        low-noise settings where gradients are informative.

    SPSA:
        Simultaneous Perturbation Stochastic Approximation. Estimates the
        gradient from exactly 2 circuit evaluations per step, regardless of
        the number of parameters, by applying a random perturbation vector.
        Designed for noisy objective functions where exact gradients are
        dominated by shot noise. Only used in noisy and mitigated modes.
    """
    if optimizer_id not in OPTIMIZER_IDS:
        raise ValueError(
            f"Unknown optimizer '{optimizer_id}'. Valid options: {sorted(OPTIMIZER_IDS)}"
        )

    if optimizer_id == "cobyla":
        return COBYLA(maxiter=maxiter)

    if optimizer_id == "slsqp":
        return SLSQP(maxiter=maxiter)

    # optimizer_id == "spsa"
    return SPSA(maxiter=maxiter)
