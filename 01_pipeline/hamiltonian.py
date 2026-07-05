"""
hamiltonian.py
--------------
Builds the qubit Hamiltonian for a given molecule and computes the
exact FCI (Full Configuration Interaction) reference energy within
the active space via exact diagonalisation.

Public API
----------
build_qubit_hamiltonian(mol_cfg) -> HamiltonianResult
compute_fci_energy(qubit_op)     -> float
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit_algorithms import NumPyMinimumEigensolver
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer

from config import MoleculeConfig


@dataclass
class HamiltonianResult:
    """
    Everything downstream modules need from a single Hamiltonian build.

    qubit_op              - the SparsePauliOp qubit Hamiltonian passed to VQE
    num_spatial_orbitals  - number of spatial orbitals in the active space
                            (used to size UCCSD and HartreeFock circuits)
    num_particles         - (n_alpha, n_beta) electron count per spin
                            (used to build the HartreeFock initial state)
    mapper                - the JordanWignerMapper instance used for this problem
                            (required by UCCSD and GroundStateEigensolver)
    """
    qubit_op: object               # SparsePauliOp
    num_spatial_orbitals: int
    num_particles: tuple[int, int]
    mapper: JordanWignerMapper


def build_qubit_hamiltonian(mol_cfg: MoleculeConfig) -> HamiltonianResult:
    """
    Run PySCF Hartree-Fock, restrict to the active space, and map the
    second-quantised Hamiltonian to qubits via Jordan-Wigner.

    Steps
    -----
    1. PySCFDriver performs the classical Hartree-Fock calculation and
       computes one- and two-electron integrals.
    2. ActiveSpaceTransformer restricts the problem to the specified
       electrons and spatial orbitals, reducing qubit count.
    3. JordanWignerMapper converts fermionic creation/annihilation operators
       to Pauli strings. Each spin-orbital becomes one qubit, so the total
       qubit count is 2 * active_orbitals.

    Parameters
    ----------
    mol_cfg : MoleculeConfig
        Molecule specification loaded from molecules.yaml.

    Returns
    -------
    HamiltonianResult
        Contains the qubit operator and problem metadata needed for UCCSD.
    """
    driver = PySCFDriver(
        atom=mol_cfg.geometry,
        basis=mol_cfg.basis,
        charge=0,
        spin=0,
    )
    problem = driver.run()

    transformer = ActiveSpaceTransformer(
        num_electrons=mol_cfg.active_electrons,
        num_spatial_orbitals=mol_cfg.active_orbitals,
    )
    problem = transformer.transform(problem)

    mapper = JordanWignerMapper()
    qubit_op = mapper.map(problem.hamiltonian.second_q_op())

    return HamiltonianResult(
        qubit_op=qubit_op,
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        mapper=mapper,
    )


def compute_fci_energy(ham_result: HamiltonianResult) -> float:
    """
    Compute the exact ground-state energy within the active space via
    NumPy exact diagonalisation (equivalent to FCI within the active space).

    This serves as the reference energy for computing VQE energy error.
    It is computed once per molecule at pipeline startup and stored alongside
    results so the reference is always consistent with the active-space choice.

    Parameters
    ----------
    ham_result : HamiltonianResult
        Output of build_qubit_hamiltonian.

    Returns
    -------
    float
        Ground-state energy in Hartree.
    """
    solver = NumPyMinimumEigensolver()
    result = solver.compute_minimum_eigenvalue(ham_result.qubit_op)
    return result.eigenvalue.real
