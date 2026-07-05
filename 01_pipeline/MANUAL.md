# VQE Benchmark Pipeline — User Manual

## Table of Contents

1. [Overview](#1-overview)
2. [Setup](#2-setup)
3. [Quick Start](#3-quick-start)
4. [Configuration Files](#4-configuration-files)
   - 4.1 [molecules.yaml](#41-moleculesyaml)
   - 4.2 [experiment.yaml](#42-experimentyaml)
5. [Running the Pipeline](#5-running-the-pipeline)
   - 5.1 [Preview the run matrix](#51-preview-the-run-matrix)
   - 5.2 [Full run](#52-full-run)
   - 5.3 [Partial runs via CLI flags](#53-partial-runs-via-cli-flags)
6. [Output Files](#6-output-files)
7. [Generating Figures](#7-generating-figures)
8. [Reference: Simulation Modes](#8-reference-simulation-modes)
9. [Reference: Ansätze](#9-reference-ansätze)
10. [Reference: Optimizers](#10-reference-optimizers)
11. [Common Recipes](#11-common-recipes)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Overview

The pipeline systematically benchmarks the **Variational Quantum Eigensolver (VQE)** algorithm across a configurable set of molecules, simulation modes, ansätze, and optimizers. For each combination it records the ground-state energy, energy error relative to an exact reference (FCI), convergence behaviour, and shot cost.

Everything that controls *what to run* lives in two YAML files. No Python code needs to be touched for routine use.

```
01_pipeline/
├── molecules.yaml       ← define molecules here
├── experiment.yaml      ← select what to run here
├── pipeline.py          ← entry point
├── plot.py              ← figure generator
└── results/             ← all output lands here
```

---

## 2. Setup

The pipeline requires the same Python 3.11 environment as the rest of the project. From the repository root:

```bash
source .venv/bin/activate
```

Two additional packages are needed for the pipeline (install once):

```bash
uv pip install matplotlib pandas pyyaml
```

All scripts must be run from inside `01_pipeline/` so that relative imports resolve correctly:

```bash
cd 01_pipeline/
```

---

## 3. Quick Start

```bash
cd 01_pipeline/

# 1. Preview what would run (no computation)
python pipeline.py --dry-run

# 2. Run a single molecule with one ansatz and one optimizer to verify everything works
#    Results and figures are generated together and saved with a timestamp prefix.
python pipeline.py --molecules h2 --ansatze twolocal_ry_cz --optimizers cobyla --modes ideal

# 3. (Optional) Regenerate figures for a past run without re-running VQE
python plot.py --results results/20260402_143022_results.csv
```

---

## 4. Configuration Files

### 4.1 `molecules.yaml`

This file is the **molecule library**. Each entry defines one molecule. The pipeline will only run molecules that exist here.

```yaml
molecules:

  h2:
    label: "H2"                         # name used in plots and tables
    geometry: "H 0 0 0; H 0 0 0.735"   # PySCF atom string (Angstrom)
    basis: "sto-3g"                     # basis set
    active_electrons: 2                 # electrons in the active space
    active_orbitals: 2                  # spatial orbitals in the active space
    ansatz_reps: 1                      # depth of TwoLocal / EfficientSU2
```

**Qubits**: Jordan-Wigner maps 2 qubits per spatial orbital, so `num_qubits = 2 × active_orbitals`.

| Molecule | active_electrons | active_orbitals | Qubits |
|----------|-----------------|----------------|--------|
| H₂       | 2               | 2              | 4      |
| LiH      | 2               | 3              | 6      |
| BeH₂     | 4               | 4              | 8      |

**Adding a new molecule**: append a block to `molecules.yaml` with the same fields, then add its key to the `molecules` list in `experiment.yaml`. No Python changes needed.

```yaml
# Example addition
h2o:
  label: "H2O"
  geometry: "O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586"
  basis: "sto-3g"
  active_electrons: 4
  active_orbitals: 4
  ansatz_reps: 2
```

---

### 4.2 `experiment.yaml`

This file controls **which combinations to run** and all numerical hyperparameters.

#### Axes

```yaml
molecules:
  - h2
  - lih
  - beh2

modes:
  - ideal
  - noisy
  - mitigated

ansatze:
  - twolocal_ry_cz
  - twolocal_ry_cx
  - efficient_su2
  - uccsd

optimizers:
  - cobyla
  - slsqp
  - spsa
```

The pipeline runs the **Cartesian product** of these four lists, then removes excluded combinations. To run only a subset, shorten any list.

#### Exclusion rules

```yaml
exclusions:
  - {ansatz: uccsd, mode: noisy}       # UCCSD too deep for noisy runs
  - {ansatz: uccsd, mode: mitigated}
  - {ansatz: uccsd, optimizer: cobyla}
  - {ansatz: uccsd, optimizer: spsa}
  - {optimizer: spsa, mode: ideal}     # SPSA not useful without noise
```

A run is excluded if **all** fields in a rule match. To add a rule, append a dict with any combination of `molecule`, `mode`, `ansatz`, `optimizer` keys.

#### VQE hyperparameters

```yaml
vqe:
  maxiter: 300    # maximum optimizer iterations per run
  shots: 8192     # shots per expectation-value evaluation (noisy/mitigated only)
```

#### Noise model

```yaml
noise:
  p1q: 0.001       # single-qubit gate depolarizing error probability
  p2q: 0.005       # two-qubit gate depolarizing error probability
  p_readout: 0.01  # per-qubit readout bitflip probability
```

#### Zero-Noise Extrapolation (ZNE)

```yaml
zne:
  scale_factors: [1, 2, 3]   # noise multipliers used in ZNE
  extrapolation: linear       # "linear" or "quadratic"
```

ZNE is only active in `mitigated` mode and only affects the final energy estimate (not the optimisation loop).

#### Reproducibility

```yaml
seed: 42   # NumPy and Qiskit random seed
```

---

## 5. Running the Pipeline

All commands assume you are inside `01_pipeline/`.

### 5.1 Preview the run matrix

Print all combinations that would be executed, without running any VQE:

```bash
python pipeline.py --dry-run
```

Example output:

```
Run matrix (42 runs)
------------------------------------------------------------
   #  molecule    mode        ansatz            optimizer
------------------------------------------------------------
   1  h2          ideal       twolocal_ry_cz    cobyla
   2  h2          ideal       twolocal_ry_cz    slsqp
   3  h2          ideal       twolocal_ry_cx    cobyla
  ...
------------------------------------------------------------
```

This is useful before committing to a long run.

---

### 5.2 Full run

```bash
python pipeline.py
```

The pipeline will:

1. Load `molecules.yaml` and `experiment.yaml`.
2. Print the run matrix.
3. Build the qubit Hamiltonian and compute the FCI reference energy **once per molecule** (PySCF calculation — the slow step).
4. Execute each VQE run in order, printing a one-line summary per run.
5. Append each result to `results/results.csv` immediately after completion. If the run is interrupted, completed results are not lost.

Example output during a run:

```
Building Hamiltonians and FCI references ...
  Building Hamiltonian for H2 ...
    H2: 4 qubits, FCI = -1.137270 Ha
  Building Hamiltonian for LiH ...
    LiH: 6 qubits, FCI = -7.882362 Ha

Starting 42 VQE runs ...

[1/42] H2 | ideal | twolocal_ry_cz | cobyla
  E = -1.137270 Ha  err = 3.45e-07 Ha  (<chem.acc)  iters = 87  shots = 0  t = 2.3s  [OK]

[2/42] H2 | ideal | twolocal_ry_cz | slsqp
  E = -1.137268 Ha  err = 2.11e-06 Ha  (<chem.acc)  iters = 34  shots = 0  t = 1.8s  [OK]
...
```

---

### 5.3 Partial runs via CLI flags

CLI flags override the corresponding lists in `experiment.yaml`. They accept one or more space-separated values.

#### Run a single molecule

```bash
python pipeline.py --molecules h2
```

#### Run multiple molecules

```bash
python pipeline.py --molecules h2 lih
```

#### Fix the ansatz, sweep everything else

```bash
python pipeline.py --ansatze twolocal_ry_cz
```

#### Run only ideal mode

```bash
python pipeline.py --modes ideal
```

#### Run ideal and noisy, skip mitigated

```bash
python pipeline.py --modes ideal noisy
```

#### Combine restrictions

```bash
python pipeline.py --molecules h2 --ansatze twolocal_ry_cz --modes ideal noisy
```

#### Use alternative config files

```bash
python pipeline.py --molecules-file my_molecules.yaml --experiment-file my_experiment.yaml
```

---

## 6. Output Files

All output lands in `results/`. Every file produced by a run is prefixed with the run's timestamp so repeated runs never overwrite each other.

```
results/
  20260402_143022_results.csv
  20260402_143022_history_h2_ideal_twolocal_ry_cz_cobyla.csv
  20260402_143022_history_h2_noisy_twolocal_ry_cz_cobyla.csv
  ...
  20260402_143022_energy_error_heatmap.png
  20260402_143022_convergence_h2.png
  20260402_143022_shot_cost_bar.png
  20260402_143022_mitigation_scatter.png
```

To list runs sorted by time, use: `ls results/*_results.csv | sort`

### `<prefix>_results.csv`

One row per completed run. Columns:

| Column | Description |
|--------|-------------|
| `molecule_id` | Key from `molecules.yaml` (e.g. `h2`) |
| `molecule_label` | Human-readable name (e.g. `H2`) |
| `mode` | `ideal`, `noisy`, or `mitigated` |
| `ansatz_id` | Ansatz identifier |
| `optimizer_id` | Optimizer identifier |
| `final_energy` | VQE ground-state energy estimate (Hartree) |
| `fci_energy` | Exact reference energy from NumPy eigensolver (Hartree) |
| `energy_error` | `abs(final_energy − fci_energy)` (Hartree) |
| `zne_energy` | ZNE-corrected energy (mitigated mode only, else empty) |
| `zne_energy_error` | `abs(zne_energy − fci_energy)` (mitigated only) |
| `n_iterations` | Optimizer iterations completed |
| `total_shots` | Total shots consumed (0 for ideal mode) |
| `wall_time_s` | Wall-clock seconds for the VQE call |
| `converged` | `True` if optimizer finished before `maxiter` |
| `within_chemical_accuracy` | `True` if `energy_error < 1.6×10⁻³ Ha` |

### `<prefix>_history_<mol>_<mode>_<ansatz>_<optimizer>.csv`

One file per completed run. Contains:

| Column | Description |
|--------|-------------|
| `iteration` | Optimizer iteration number |
| `energy` | Energy (Hartree) at that iteration |

Used by `plot.py` to draw convergence curves.

---

## 7. Generating Figures

Figures are generated **automatically at the end of every `pipeline.py` run** — no separate command needed. They are saved to `results/` with the same timestamp prefix as the results CSV.

To **regenerate figures** for a past run without re-running VQE:

```bash
python plot.py --results results/20260402_143022_results.csv
```

```bash
# Write figures to a different directory
python plot.py --results results/20260402_143022_results.csv --out-dir path/to/figures/

# Show figures interactively instead of saving
python plot.py --results results/20260402_143022_results.csv --show
```

The prefix is derived automatically from the results filename (`20260402_143022_results.csv` → prefix `20260402_143022`).

### Figures produced

All filenames are prefixed with the run timestamp.

| File | Description |
|------|-------------|
| `<prefix>_energy_error_heatmap.png` | log₁₀(energy error) per (ansatz, optimizer, molecule). One panel per mode. Green = accurate, red = far off. |
| `<prefix>_convergence_<mol>.png` | Energy vs iteration for all runs of each molecule. One figure per molecule. |
| `<prefix>_shot_cost_bar.png` | Total shots per molecule, grouped by mode (noisy vs mitigated). |
| `<prefix>_mitigation_scatter.png` | Noisy error (x) vs mitigated error (y). Points below the diagonal = mitigation helped. |

`plot.py` works on **partial results** — if only some runs have completed, it plots what is available.

---

## 8. Reference: Simulation Modes

### `ideal`

- **Backend**: `qiskit_aer.Estimator` without a noise model (exact statevector simulation).
- **Shots**: zero — expectation values are exact.
- **Purpose**: establishes the best energy achievable by the ansatz + optimizer combination, with no hardware noise. Any remaining error is due to limited ansatz expressibility or optimizer convergence issues.

### `noisy`

- **Backend**: `qiskit_aer.Estimator` with the depolarizing noise model from `experiment.yaml`.
- **Shots**: `vqe.shots` per expectation-value evaluation.
- **Mitigation**: none.
- **Purpose**: shows the raw impact of realistic gate and readout errors without any correction.

### `mitigated`

- **Backend**: `qiskit_aer.Estimator` with the same depolarizing noise model as `noisy`.
- **ZNE**: applied once to the final energy after the optimiser converges, using the scale factors and extrapolation method from `experiment.yaml`.
- **Shots**: `vqe.shots` per evaluation during optimisation, plus `len(scale_factors) × vqe.shots` for the ZNE final evaluation.
- **Purpose**: demonstrates how much of the noise-induced error can be recovered via ZNE, and at what extra shot cost.

> **Note on REM**: `meas_error_mitigation` was removed from `AerSimulator`'s backend options in qiskit-aer 0.13.x. Readout error mitigation (REM) is therefore not available and mitigation is ZNE-only in the current implementation.

---

## 9. Reference: Ansätze

### `twolocal_ry_cz`

`TwoLocal` with RY single-qubit rotations and CZ two-qubit entanglement, **full** (all-to-all) connectivity. Hardware-efficient: circuit depth scales as `O(reps × n²)` for the entanglement layer. Good default for small molecules.

### `twolocal_ry_cx`

`TwoLocal` with RY rotations and CNOT entanglement, **linear** (chain) connectivity. Shallower than `twolocal_ry_cz` and more suitable for hardware with limited connectivity. Slightly less expressive per rep.

### `efficient_su2`

`EfficientSU2` with Ry+Rz rotation blocks (covers more of the SU(2) sphere per qubit than single-axis RY) and CNOT with linear connectivity. Often a good balance between expressibility and circuit depth.

### `uccsd`

Unitary Coupled Cluster Singles and Doubles. Starts from the Hartree-Fock state (classical mean-field reference) and applies a physically motivated excitation operator. The circuit structure is determined by the molecule, not a hyperparameter. Deeper but physically justified. **Restricted to ideal mode only** (circuit depth makes noisy/mitigated runs impractical at these qubit counts).

The `ansatz_reps` field in `molecules.yaml` controls the depth of the three hardware-efficient ansätze. It is ignored for UCCSD.

---

## 10. Reference: Optimizers

### `cobyla`

Constrained Optimization BY Linear Approximations. Gradient-free: builds a local linear model of the energy using function evaluations only. Robust and a good default. Approximately 1 circuit evaluation per iteration. Works well for ideal and noisy modes.

### `slsqp`

Sequential Least Squares Programming. Gradient-based: computes gradients via the **parameter-shift rule** (2 extra circuit evaluations per parameter per gradient step). Fewer iterations than COBYLA, but higher circuit evaluation cost per iteration. Best for ideal or low-noise settings where gradients are informative.

### `spsa`

Simultaneous Perturbation Stochastic Approximation. Estimates the gradient from exactly **2 circuit evaluations** per step, regardless of the number of parameters, using a random perturbation vector. Designed for noisy objective functions where exact gradients are dominated by shot noise. Only used in `noisy` and `mitigated` modes (excluded from `ideal` by default).

---

## 11. Common Recipes

### Add a new molecule and run it

1. Add the entry to `molecules.yaml`:
   ```yaml
   h2o:
     label: "H2O"
     geometry: "O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586"
     basis: "sto-3g"
     active_electrons: 4
     active_orbitals: 4
     ansatz_reps: 2
   ```
2. Add `- h2o` to the `molecules` list in `experiment.yaml`.
3. Run: `python pipeline.py --molecules h2o`

---

### Compare only ansätze (fix everything else)

Edit `experiment.yaml`:
```yaml
molecules: [h2]
modes: [ideal]
optimizers: [cobyla]
```
Or use the CLI:
```bash
python pipeline.py --molecules h2 --modes ideal --optimizers cobyla
```

---

### Run mitigated mode only on H₂

```bash
python pipeline.py --molecules h2 --modes mitigated
```

---

### Increase accuracy for a specific molecule

Edit the molecule's entry in `molecules.yaml`:
```yaml
h2:
  ansatz_reps: 2   # was 1; more depth = more expressibility
```
And in `experiment.yaml`:
```yaml
vqe:
  maxiter: 500   # allow more iterations
  shots: 16384   # more shots per evaluation
```

---

### Change ZNE scale factors or extrapolation order

In `experiment.yaml`:
```yaml
zne:
  scale_factors: [1, 2, 3, 4, 5]   # five-point ZNE
  extrapolation: quadratic           # fit a parabola instead of a line
```

---

### Exclude a specific (molecule, optimizer) combination

Add a rule to `exclusions` in `experiment.yaml`:
```yaml
exclusions:
  - {molecule: beh2, optimizer: slsqp}   # skip SLSQP on BeH₂
```

---

### Resume an interrupted run

Results are written to the timestamped CSV after each completed run, so no work is lost. Re-running the pipeline starts a **new** timestamped run from scratch (it does not append to the previous file). To re-run only the missing combinations, use CLI flags to restrict the axes:

```bash
# If lih and beh2 failed, re-run only those
python pipeline.py --molecules lih beh2
```

This creates a new timestamped file containing only those runs. Both result files can be loaded into `plot.py` independently.

---

## 12. Troubleshooting

**`ModuleNotFoundError: No module named 'yaml'`**
```bash
uv pip install pyyaml
```

**`ModuleNotFoundError: No module named 'matplotlib'`**
```bash
uv pip install matplotlib
```

**`ValueError: Molecule IDs in experiment.yaml not found in molecules.yaml`**
A molecule ID listed under `molecules:` in `experiment.yaml` does not have a corresponding entry in `molecules.yaml`. Add the entry or correct the typo.

**`RuntimeError` or convergence failure on a specific run**
The run is logged as `FAILED` in the terminal but the pipeline continues with the next combination. Check the traceback printed to stdout. Common causes:
- Active space is too large for the available memory.
- UCCSD is requested for a mode other than `ideal` (should be caught by exclusions, but check `experiment.yaml`).

**Results CSV has duplicate rows**
Each `pipeline.py` run writes to its own timestamped file, so this should not occur. If it does, the file was written to manually or a bug caused two rows for the same combination. `plot.py` uses the first matching row for heatmap/scatter plots; convergence curves may show doubled lines. Delete the affected file and re-run.

**Mitigated mode is much slower than noisy**
Expected: mitigated mode runs the circuit at `len(scale_factors)` different noise levels for ZNE, and the `meas_error_mitigation` calibration adds extra circuit evaluations. Reduce `scale_factors` to `[1, 2]` in `experiment.yaml` for faster (but less accurate) ZNE.

**Energy history files are missing**
`plot.py` convergence plots require `history_*.csv` files written alongside `results.csv`. These are only generated by `pipeline.py`, not by direct calls to `runner.py`. Re-run through `pipeline.py`.
