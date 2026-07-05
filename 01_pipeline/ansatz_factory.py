"""
ansatz_factory.py
-----------------
Factory function that returns a fully configured ansatz QuantumCircuit
given an ansatz ID, repetition depth, and (for UCCSD) the Hamiltonian metadata.

Public API
----------
get_ansatz(ansatz_id, reps, ham_result=None) -> QuantumCircuit

Supported ansatz IDs
--------------------
twolocal_ry_cz  - TwoLocal with RY rotations and CZ entanglement (full connectivity)
twolocal_ry_cx  - TwoLocal with RY rotations and CNOT entanglement (linear connectivity)
efficient_su2   - EfficientSU2 with Ry+Rz rotations and CNOT (linear connectivity)
uccsd           - UCCSD with HartreeFock initial state (requires ham_result)
"""

from __future__ import annotations

from qiskit.circuit.library import EfficientSU2, TwoLocal
from qiskit.circuit import QuantumCircuit
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD

from hamiltonian import HamiltonianResult

# Map of valid IDs for error messages
ANSATZ_IDS = {"twolocal_ry_cz", "twolocal_ry_cx", "efficient_su2", "uccsd"}


def get_ansatz(
    ansatz_id: str,
    reps: int,
    ham_result: HamiltonianResult | None = None,
) -> QuantumCircuit:
    """
    Build and return the requested ansatz circuit.

    For hardware-efficient ansatze (twolocal_*, efficient_su2), num_qubits is
    left unspecified — VQE automatically sizes the ansatz to match the
    Hamiltonian qubit count when compute_minimum_eigenvalue is called.

    For UCCSD, the circuit is molecule-specific and must be fully sized at
    construction time, which requires ham_result.

    Parameters
    ----------
    ansatz_id : str
        One of the supported ansatz IDs listed in the module docstring.
    reps : int
        Number of repetition layers (ignored for UCCSD, which is auto-sized).
        Comes from MoleculeConfig.ansatz_reps.
    ham_result : HamiltonianResult, optional
        Required when ansatz_id == "uccsd". Contains num_spatial_orbitals,
        num_particles, and mapper needed to build UCCSD and HartreeFock.

    Returns
    -------
    QuantumCircuit
        The configured ansatz (parametrized for hardware-efficient types,
        fully bound initial state + parametrized excitations for UCCSD).

    Raises
    ------
    ValueError
        If ansatz_id is unknown, or if UCCSD is requested without ham_result.
    """
    if ansatz_id not in ANSATZ_IDS:
        raise ValueError(f"Unknown ansatz '{ansatz_id}'. Valid options: {sorted(ANSATZ_IDS)}")

    if ansatz_id == "twolocal_ry_cz":
        # RY single-qubit rotations + CZ entanglement, full all-to-all connectivity.
        # Full entanglement creates more correlations but uses more 2Q gates.
        return TwoLocal(
            rotation_blocks="ry",
            entanglement_blocks="cz",
            entanglement="full",
            reps=reps,
        )

    if ansatz_id == "twolocal_ry_cx":
        # RY single-qubit rotations + CNOT entanglement, linear (chain) connectivity.
        # Linear entanglement is shallower and more hardware-friendly.
        return TwoLocal(
            rotation_blocks="ry",
            entanglement_blocks="cx",
            entanglement="linear",
            reps=reps,
        )

    if ansatz_id == "efficient_su2":
        # Ry + Rz rotation blocks (covers more of the SU(2) sphere per qubit)
        # with CNOT entanglement and linear connectivity.
        return EfficientSU2(
            reps=reps,
            entanglement="linear",
        )

    # ansatz_id == "uccsd"
    if ham_result is None:
        raise ValueError(
            "UCCSD ansatz requires ham_result (HamiltonianResult) to determine "
            "the number of spatial orbitals, particles, and qubit mapper. "
            "Pass the return value of build_qubit_hamiltonian() as ham_result."
        )

    # HartreeFock prepares the mean-field reference state |HF>.
    # UCCSD then applies parametrized single and double excitation operators on top.
    # This is physically motivated: the HF state is already close to the true
    # ground state for weakly-correlated molecules.
    hf_state = HartreeFock(
        num_spatial_orbitals=ham_result.num_spatial_orbitals,
        num_particles=ham_result.num_particles,
        qubit_mapper=ham_result.mapper,
    )

    return UCCSD(
        num_spatial_orbitals=ham_result.num_spatial_orbitals,
        num_particles=ham_result.num_particles,
        qubit_mapper=ham_result.mapper,
        initial_state=hf_state,
    )
