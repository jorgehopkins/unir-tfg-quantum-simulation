# VQE Quantum Simulation

Bachelor's thesis (TFG) implementing the **Variational Quantum Eigensolver (VQE)** for
quantum chemistry with [Qiskit](https://www.qiskit.org/).

The project benchmarks VQE across a configurable set of molecules, simulation modes
(ideal, noisy, and error-mitigated), ansätze, and classical optimizers, recording
ground-state energies, error relative to an exact reference, convergence behaviour,
and shot cost.

## Structure

```
01_pipeline/          VQE benchmark pipeline
  molecules.yaml      molecule library (geometry, basis, active space)
  experiment.yaml     what to run (molecules x modes x ansätze x optimizers)
  pipeline.py         entry point
  plot.py             figure generator
  MANUAL.md           full user manual
  results/            output (CSV results, histories, figures)
figuras/              figures used in the thesis document
```

## Setup

Requires **Python 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install matplotlib pandas pyyaml
```

## Usage

```bash
cd 01_pipeline/

# Preview the run matrix without computing anything
python pipeline.py --dry-run

# Run a single configuration end to end
python pipeline.py --molecules h2 --ansatze twolocal_ry_cx --optimizers cobyla --modes ideal

# Full sweep as defined in experiment.yaml
python pipeline.py
```

See [`01_pipeline/MANUAL.md`](01_pipeline/MANUAL.md) for the complete guide to
configuration, simulation modes, ansätze, optimizers, and output files.

## License

Academic work.
