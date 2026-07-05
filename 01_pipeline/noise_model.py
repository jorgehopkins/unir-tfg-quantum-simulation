"""
noise_model.py
--------------
Builds the parametric depolarizing noise model used in noisy and mitigated runs.

Public API
----------
build_noise_model(p1q, p2q, p_readout, scale=1.0) -> NoiseModel

The scale parameter is used by ZNE to run circuits at amplified noise levels
without modifying the circuit itself. Scale=1.0 is the baseline (unscaled) model.

Noise model details
-------------------
- Single-qubit gates (rx, ry, rz, u1, u2, u3): depolarizing channel with
  probability p1q * scale. Applied uniformly to all qubits.
- Two-qubit gates (cx, cz): depolarizing channel with probability p2q * scale.
  Applied uniformly to all qubit pairs.
- Measurement: asymmetric bitflip channel with probability p_readout * scale.
  Applied uniformly to all qubits.

This is a synthetic noise model, not tied to a real device. It provides
reproducible, hardware-realistic noise for benchmarking purposes.
"""

from __future__ import annotations

from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError


# Gates to which single-qubit depolarizing error is applied
_SINGLE_QUBIT_GATES = ["u1", "u2", "u3", "rx", "ry", "rz", "h", "x", "y", "z", "s", "sdg", "t"]

# Gates to which two-qubit depolarizing error is applied
_TWO_QUBIT_GATES = ["cx", "cz", "swap", "ecr"]


def build_noise_model(
    p1q: float,
    p2q: float,
    p_readout: float,
    scale: float = 1.0,
) -> NoiseModel:
    """
    Construct a parametric depolarizing noise model.

    Parameters
    ----------
    p1q : float
        Base single-qubit gate depolarizing error probability.
    p2q : float
        Base two-qubit gate depolarizing error probability.
    p_readout : float
        Base per-qubit readout bitflip probability.
    scale : float
        Noise amplification factor. All probabilities are multiplied by this
        value. Used by ZNE: scale=1 is the baseline, scale=2 and scale=3 are
        amplified noise levels used to extrapolate back to zero noise.
        Probabilities are clamped to [0, 0.99] to remain physically valid.

    Returns
    -------
    NoiseModel
        Configured Aer NoiseModel ready to be passed to an Estimator.
    """
    def clamp(p: float, max_val: float = 0.99) -> float:
        return min(p * scale, max_val)

    noise_model = NoiseModel()

    # Single-qubit depolarizing channel.
    # For a 1-qubit channel the depolarizing probability must be in [0, 3/4].
    p1 = clamp(p1q, max_val=0.75)
    error_1q = depolarizing_error(p1, num_qubits=1)
    noise_model.add_all_qubit_quantum_error(error_1q, _SINGLE_QUBIT_GATES)

    # Two-qubit depolarizing channel.
    # For a 2-qubit channel the depolarizing probability must be in [0, 15/16].
    p2 = clamp(p2q, max_val=0.9375)
    error_2q = depolarizing_error(p2, num_qubits=2)
    noise_model.add_all_qubit_quantum_error(error_2q, _TWO_QUBIT_GATES)

    # Readout (measurement) bitflip error.
    # ReadoutError([[P(0|0), P(1|0)], [P(0|1), P(1|1)]])
    # Symmetric bitflip: P(flip) = p_readout * scale.
    pr = clamp(p_readout, max_val=0.49)
    readout_error = ReadoutError([[1 - pr, pr], [pr, 1 - pr]])
    noise_model.add_all_qubit_readout_error(readout_error)

    return noise_model
