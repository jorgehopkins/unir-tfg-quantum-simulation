"""
plot.py
-------
Generates four publication-quality figures from a pipeline results file.

Figures are normally produced automatically at the end of pipeline.py.
This script can also be run standalone to regenerate figures from any
existing timestamped results file.

Usage
-----
# Regenerate figures for a specific run (prefix is the timestamp)
python plot.py --results results/20260402_143022_results.csv

# Write figures to a different directory
python plot.py --results results/20260402_143022_results.csv --out-dir path/to/figures/

# Display figures interactively instead of saving
python plot.py --results results/20260402_143022_results.csv --show

Figures produced (all share the same timestamp prefix as the results file)
--------------------------------------------------------------------------
1. <prefix>_energy_error_heatmap.png  - log10(energy error) per (ansatz, optimizer, molecule)
2. <prefix>_convergence_<mol>.png     - energy vs iteration for all runs of a molecule
3. <prefix>_shot_cost_bar.png         - total shots per molecule, grouped by mode
4. <prefix>_mitigation_scatter.png    - noisy vs mitigated energy error per run
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

matplotlib.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

HERE = Path(__file__).parent
OUT_DIR = HERE / "results"

# Chemical accuracy threshold (1 kcal/mol in Hartree)
CHEM_ACC = 1.6e-3

# Consistent colour mapping for modes
MODE_COLORS = {
    "ideal": "#2166ac",      # blue
    "noisy": "#d6604d",      # red
    "mitigated": "#4dac26",  # green
}

MODE_LABELS = {
    "ideal": "Ideal",
    "noisy": "Noisy",
    "mitigated": "Mitigated",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(path: Path) -> list[dict]:
    """Load results.csv into a list of row dicts. Numeric fields are cast."""
    numeric = {
        "final_energy", "fci_energy", "energy_error",
        "zne_energy", "zne_energy_error",
        "n_iterations", "total_shots", "wall_time_s",
    }
    bool_fields = {"converged", "within_chemical_accuracy"}

    rows = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col in numeric:
                val = row.get(col, "")
                row[col] = float(val) if val not in ("", "None") else None
            for col in bool_fields:
                row[col] = row.get(col, "False") == "True"
            rows.append(row)
    return rows


def _filter(rows: list[dict], **kwargs) -> list[dict]:
    return [r for r in rows if all(r.get(k) == v for k, v in kwargs.items())]


def _unique(rows: list[dict], key: str) -> list:
    seen: list = []
    for r in rows:
        if r[key] not in seen:
            seen.append(r[key])
    return seen


# ---------------------------------------------------------------------------
# Figure 1: Energy error heatmap
# ---------------------------------------------------------------------------

def plot_energy_error_heatmap(rows: list[dict], out_dir: Path, prefix: str, show: bool = False) -> None:
    """
    Grid of heatmaps: one panel per simulation mode.
    Rows = molecules, columns = (ansatz, optimizer) pairs sorted by mean
    energy error across molecules (best combinations on the left).
    Each cell shows log10(error) and the raw error in scientific notation.
    Cells within chemical accuracy get a gold star marker.
    """
    modes = _unique(rows, "mode")
    molecules = _unique(rows, "molecule_label")
    ansatze = _unique(rows, "ansatz_id")
    optimizers = _unique(rows, "optimizer_id")
    all_combos = [(a, o) for a in ansatze for o in optimizers]

    # Sort columns by mean log10(error) across all modes and molecules so the
    # best combinations appear on the left regardless of alphabetical order.
    def _mean_log_error(combo):
        vals = []
        for r in rows:
            if (r["ansatz_id"], r["optimizer_id"]) == combo:
                err = r.get("energy_error")
                if err is not None and err > 0:
                    vals.append(np.log10(err))
        return np.mean(vals) if vals else 0.0

    combos = sorted(all_combos, key=_mean_log_error)
    combo_labels = [f"{a}\n{o}" for a, o in combos]

    chem_acc_log = np.log10(CHEM_ACC)
    vmin, vmax = -6.0, 0.5
    n_modes = len(modes)

    cell_w = max(1.4, 8 / max(len(combos), 1))
    fig, axes = plt.subplots(
        1, n_modes,
        figsize=(cell_w * len(combos) * n_modes + 1, max(2.5, 0.9 * len(molecules)) + 1.5),
        squeeze=False,
    )

    for col, mode in enumerate(modes):
        ax = axes[0, col]
        matrix = np.full((len(molecules), len(combos)), np.nan)
        error_matrix = np.full((len(molecules), len(combos)), np.nan)

        for ri, mol_label in enumerate(molecules):
            for ci, (ansatz, optimizer) in enumerate(combos):
                matches = _filter(rows, mode=mode, molecule_label=mol_label,
                                  ansatz_id=ansatz, optimizer_id=optimizer)
                if matches:
                    err = matches[0]["energy_error"]
                    if err is not None and err > 0:
                        matrix[ri, ci] = np.log10(err)
                        error_matrix[ri, ci] = err

        im = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap="RdYlGn_r", aspect="auto")

        for ri in range(len(molecules)):
            for ci in range(len(combos)):
                if np.isnan(matrix[ri, ci]):
                    continue

                log_val = matrix[ri, ci]
                raw_err = error_matrix[ri, ci]
                within_acc = log_val <= chem_acc_log
                text_color = "white" if log_val < chem_acc_log else "black"

                # Line 1: log10 value
                ax.text(ci, ri - 0.12, f"{log_val:.1f}",
                        ha="center", va="center", fontsize=7,
                        fontweight="bold", color=text_color)
                # Line 2: raw error in scientific notation
                ax.text(ci, ri + 0.22, f"{raw_err:.1e}",
                        ha="center", va="center", fontsize=6, color=text_color)
                # Gold star for cells within chemical accuracy
                if within_acc:
                    ax.text(ci, ri - 0.38, "★",
                            ha="center", va="center", fontsize=9, color="#FFD700")

        ax.set_xticks(range(len(combos)))
        ax.set_xticklabels(combo_labels, fontsize=7, rotation=45, ha="right")
        ax.set_yticks(range(len(molecules)))
        ax.set_yticklabels(molecules if col == 0 else [], fontsize=9)
        ax.set_title(MODE_LABELS.get(mode, mode), fontsize=11, pad=8)

        plt.colorbar(im, ax=ax, label="log₁₀(|ΔE| / Ha)" if col == n_modes - 1 else "")

    fig.suptitle(
        "Energy error   |   ★ = within chemical accuracy (1.6×10⁻³ Ha)   |   columns sorted best → worst",
        fontsize=9, y=1.01,
    )
    fig.tight_layout()
    _save_or_show(fig, out_dir / f"{prefix}_energy_error_heatmap.png", show)


# ---------------------------------------------------------------------------
# Figure 2: Convergence curves
# ---------------------------------------------------------------------------

def plot_convergence(rows: list[dict], out_dir: Path, prefix: str, show: bool = False) -> None:
    """
    One figure per molecule. Each figure shows energy vs iteration for all
    (mode, ansatz, optimizer) combinations available in the results.

    The 3 configurations with the lowest final energy error are highlighted
    with distinct colours and drawn on top. All others are rendered as thin
    grey lines in the background so they provide context without clutter.
    """
    # Distinct colours for the top-3 highlighted configurations
    HIGHLIGHT_COLORS = ["#e6194b", "#3cb44b", "#4363d8"]  # red, green, blue

    molecules = _unique(rows, "molecule_id")

    for mol_id in molecules:
        mol_rows = _filter(rows, molecule_id=mol_id)
        mol_label = mol_rows[0]["molecule_label"] if mol_rows else mol_id
        fci_ref = mol_rows[0]["fci_energy"] if mol_rows else None

        # Rank rows by energy_error ascending; rows with None error go last
        def _sort_key(r):
            err = r.get("energy_error")
            return err if err is not None else float("inf")

        ranked = sorted(mol_rows, key=_sort_key)
        top3_keys = {
            (r["mode"], r["ansatz_id"], r["optimizer_id"])
            for r in ranked[:3]
        }

        fig, ax = plt.subplots(figsize=(10, 6))

        # --- Background pass: all non-top-3 runs in grey ---
        for row in mol_rows:
            key = (row["mode"], row["ansatz_id"], row["optimizer_id"])
            if key in top3_keys:
                continue
            history_path = out_dir / (
                f"{prefix}_history_{row['molecule_id']}_{row['mode']}_"
                f"{row['ansatz_id']}_{row['optimizer_id']}.csv"
            )
            if not history_path.exists():
                continue
            iterations, energies = _load_history(history_path)
            if not iterations:
                continue
            ax.plot(iterations, energies, color="#bbbbbb", linewidth=0.8, alpha=0.5, zorder=1)

        # --- Foreground pass: top-3 runs with distinct colours and labels ---
        for rank, row in enumerate(ranked[:3]):
            history_path = out_dir / (
                f"{prefix}_history_{row['molecule_id']}_{row['mode']}_"
                f"{row['ansatz_id']}_{row['optimizer_id']}.csv"
            )
            if not history_path.exists():
                continue
            iterations, energies = _load_history(history_path)
            if not iterations:
                continue

            color = HIGHLIGHT_COLORS[rank]
            err = row.get("energy_error")
            err_str = f"{err:.2e} Ha" if err is not None else "n/a"
            label = (
                f"#{rank + 1}  {row['mode']} | {row['ansatz_id']} | {row['optimizer_id']}"
                f"  (err={err_str})"
            )
            ax.plot(iterations, energies, color=color, linewidth=2.0,
                    alpha=0.95, zorder=3, label=label)

            # Mark the final point
            ax.scatter(iterations[-1], energies[-1], color=color, s=50, zorder=4)

        if fci_ref is not None:
            ax.axhline(fci_ref, color="black", linestyle=":", linewidth=1.5,
                       label=f"FCI = {fci_ref:.4f} Ha", zorder=2)

        ax.set_xlabel("Optimizer iteration")
        ax.set_ylabel("Energy (Ha)")
        ax.set_title(f"Convergence — {mol_label}  (top 3 highlighted, rest in grey)")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        _save_or_show(fig, out_dir / f"{prefix}_convergence_{mol_id}.png", show)


def _load_history(path: Path) -> tuple[list[int], list[float]]:
    iterations, energies = [], []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            iterations.append(int(row["iteration"]))
            energies.append(float(row["energy"]))
    return iterations, energies


# ---------------------------------------------------------------------------
# Figure 3: Shot cost bar chart
# ---------------------------------------------------------------------------

def plot_shot_cost(rows: list[dict], out_dir: Path, prefix: str, show: bool = False) -> None:
    """
    Grouped bar chart: total shots consumed per (ansatz, optimizer) configuration,
    with one group per molecule. Coloured by mode (noisy / mitigated).
    Ideal mode is omitted (zero shots by definition).

    This shows the actual per-configuration cost, making it possible to compare
    e.g. SLSQP vs SPSA directly — SLSQP consumes (2*n_params+1) shots per
    iteration while SPSA always uses 2, so the difference is significant.
    """
    shot_rows = [r for r in rows if r["mode"] != "ideal" and r["total_shots"] is not None]
    if not shot_rows:
        print("No shot data available for shot cost plot.")
        return

    molecules = _unique(shot_rows, "molecule_label")
    modes = [m for m in ["noisy", "mitigated"] if any(r["mode"] == m for r in shot_rows)]

    # All (ansatz, optimizer) combos present in shot data
    combos = _unique(
        shot_rows,
        key=lambda r: f"{r['ansatz_id']}|{r['optimizer_id']}",
    ) if False else []
    seen = set()
    for r in shot_rows:
        k = (r["ansatz_id"], r["optimizer_id"])
        if k not in seen:
            seen.add(k)
            combos.append(k)

    # Sort combos by mean total_shots across all molecules and modes, descending
    def _mean_shots(combo):
        vals = [r["total_shots"] for r in shot_rows
                if (r["ansatz_id"], r["optimizer_id"]) == combo
                and r["total_shots"] is not None]
        return np.mean(vals) if vals else 0.0

    combos = sorted(combos, key=_mean_shots, reverse=True)

    combo_labels = [f"{a}\n{o}" for a, o in combos]
    n_combos = len(combos)
    n_mols = len(molecules)
    n_modes = len(modes)

    # One group per molecule; within each group, one bar per (ansatz, optimizer),
    # coloured by mode. If both noisy and mitigated exist, bars are side-by-side.
    group_width = 0.8
    bar_width = group_width / (n_combos * n_modes)
    mol_spacing = n_combos * n_modes + 1  # ticks spaced apart so groups don't overlap

    fig, ax = plt.subplots(figsize=(max(10, n_combos * n_mols * 1.2), 5))

    for mol_idx, mol_label in enumerate(molecules):
        group_center = mol_idx * mol_spacing
        for combo_idx, (ansatz, optimizer) in enumerate(combos):
            for mode_idx, mode in enumerate(modes):
                matches = _filter(shot_rows, molecule_label=mol_label,
                                  ansatz_id=ansatz, optimizer_id=optimizer, mode=mode)
                if not matches:
                    continue
                val = matches[0]["total_shots"]
                if not val:
                    continue

                pos = (group_center
                       + (combo_idx * n_modes + mode_idx) * bar_width
                       - group_width / 2 + bar_width / 2)

                color = MODE_COLORS.get(mode, "grey")
                label = MODE_LABELS.get(mode, mode) if (mol_idx == 0 and combo_idx == 0) else "_"
                ax.bar(pos, val, bar_width * 0.85, color=color, alpha=0.85,
                       label=label)
                ax.text(pos, val * 1.01,
                        f"{val/1e6:.1f}M" if val >= 1e6 else f"{val/1e3:.0f}k",
                        ha="center", va="bottom", fontsize=6, rotation=90)

    # Molecule group labels centred under each group
    mol_ticks = [i * mol_spacing for i in range(n_mols)]
    ax.set_xticks(mol_ticks)
    ax.set_xticklabels(molecules, fontsize=10)

    # Secondary x-axis tick labels showing (ansatz, optimizer) within each group
    combo_ticks = []
    combo_tick_labels = []
    for mol_idx in range(n_mols):
        group_center = mol_idx * mol_spacing
        for combo_idx, label in enumerate(combo_labels):
            mid = (group_center
                   + combo_idx * n_modes * bar_width
                   - group_width / 2 + n_modes * bar_width / 2)
            combo_ticks.append(mid)
            combo_tick_labels.append(label)

    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(combo_ticks)
    ax2.set_xticklabels(combo_tick_labels, fontsize=6, rotation=45, ha="left")
    ax2.tick_params(axis="x", length=0, pad=1)

    ax.set_ylabel("Total shots")
    ax.set_title("Shot cost per configuration  (grouped by molecule)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda val, _: f"{val/1e6:.1f}M" if val >= 1e6 else f"{val/1e3:.0f}k"
    ))
    ax.legend(title="Mode", fontsize=9)
    fig.tight_layout()
    _save_or_show(fig, out_dir / f"{prefix}_shot_cost_bar.png", show)


# ---------------------------------------------------------------------------
# Figure 4: Mitigation effectiveness scatter
# ---------------------------------------------------------------------------

def plot_mitigation_scatter(rows: list[dict], out_dir: Path, prefix: str, show: bool = False) -> None:
    """
    Scatter plot: noisy energy error (x) vs mitigated energy error (y).
    Points below the diagonal = mitigation helped.
    Points above the diagonal = mitigation made things worse (can happen
    with insufficient shots or poor ZNE fit).
    Each point is one (molecule, ansatz, optimizer) combination.
    """
    noisy_rows = {
        (r["molecule_id"], r["ansatz_id"], r["optimizer_id"]): r
        for r in rows if r["mode"] == "noisy"
    }
    mitigated_rows = {
        (r["molecule_id"], r["ansatz_id"], r["optimizer_id"]): r
        for r in rows if r["mode"] == "mitigated"
    }

    common_keys = set(noisy_rows) & set(mitigated_rows)
    if not common_keys:
        print("No matching noisy/mitigated pairs for mitigation scatter plot.")
        return

    noisy_errors, mitigated_errors, labels, mol_labels = [], [], [], []
    molecules = _unique(rows, "molecule_label")
    mol_colors = plt.cm.tab10(np.linspace(0, 0.6, max(len(molecules), 1)))
    mol_color_map = {m: mol_colors[i] for i, m in enumerate(molecules)}

    for key in sorted(common_keys):
        nr = noisy_rows[key]
        mr = mitigated_rows[key]
        ne = nr["energy_error"]
        # Use ZNE-corrected error if available, else REM-only
        me = mr["zne_energy_error"] if mr.get("zne_energy_error") is not None else mr["energy_error"]
        if ne is None or me is None:
            continue
        noisy_errors.append(ne)
        mitigated_errors.append(me)
        mol_labels.append(nr["molecule_label"])

    if not noisy_errors:
        print("No valid noisy/mitigated pairs found.")
        return

    fig, ax = plt.subplots(figsize=(6, 6))

    for ne, me, mol_label in zip(noisy_errors, mitigated_errors, mol_labels):
        color = mol_color_map.get(mol_label, "grey")
        ax.scatter(ne, me, color=color, s=60, alpha=0.8, zorder=3)

    # Diagonal y = x
    all_vals = noisy_errors + mitigated_errors
    lim = (min(all_vals) * 0.5, max(all_vals) * 2)
    ax.plot(lim, lim, "k--", linewidth=1, label="y = x (no improvement)")

    # Chemical accuracy lines
    ax.axvline(CHEM_ACC, color="grey", linestyle=":", linewidth=1, alpha=0.7)
    ax.axhline(CHEM_ACC, color="grey", linestyle=":", linewidth=1, alpha=0.7,
               label=f"Chemical accuracy ({CHEM_ACC:.0e} Ha)")

    # Legend for molecules
    for mol_label in molecules:
        ax.scatter([], [], color=mol_color_map.get(mol_label, "grey"),
                   label=mol_label, s=60)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Noisy energy error (Ha)")
    ax.set_ylabel("Mitigated energy error (Ha)")
    ax.set_title("Mitigation effectiveness\n(below diagonal = mitigation helped)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_or_show(fig, out_dir / f"{prefix}_mitigation_scatter.png", show)


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _save_or_show(fig: plt.Figure, path: Path, show: bool) -> None:
    if show:
        plt.show()
    else:
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public entry point (called by pipeline.py and standalone CLI)
# ---------------------------------------------------------------------------

def generate_figures(
    results_csv: Path,
    out_dir: Path,
    prefix: str,
    show: bool = False,
) -> None:
    """
    Load results_csv and produce all four figures, saving each one as
    out_dir / f"{prefix}_<figure_name>.png".

    Called automatically by pipeline.py at the end of a run.
    Can also be called directly from other scripts.

    Parameters
    ----------
    results_csv : Path
        Path to the timestamped results CSV produced by pipeline.py.
    out_dir : Path
        Directory where figure files are written.
    prefix : str
        String prepended to every output filename (typically the run timestamp).
    show : bool
        If True, display figures interactively instead of saving them.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_results(results_csv)
    if not rows:
        print("Results file is empty — no figures generated.")
        return

    print(f"  Loaded {len(rows)} rows from {results_csv.name}")
    plot_energy_error_heatmap(rows, out_dir, prefix, show=show)
    plot_convergence(rows, out_dir, prefix, show=show)
    plot_shot_cost(rows, out_dir, prefix, show=show)
    plot_mitigation_scatter(rows, out_dir, prefix, show=show)


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate figures from a timestamped results file produced by pipeline.py.\n"
            "Example: python plot.py --results results/20260402_143022_results.csv"
        )
    )
    parser.add_argument(
        "--results", required=True,
        help="Path to a timestamped results CSV (e.g. results/20260402_143022_results.csv).",
    )
    parser.add_argument(
        "--out-dir", default=str(OUT_DIR),
        help=f"Directory to write figures (default: {OUT_DIR}).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display figures interactively instead of saving.",
    )
    return parser.parse_args()


def _prefix_from_path(results_path: Path) -> str:
    """
    Derive the run prefix from the results filename.
    'results/20260402_143022_results.csv'  ->  '20260402_143022'
    Falls back to the full stem if the expected suffix is not found.
    """
    stem = results_path.stem  # e.g. '20260402_143022_results'
    if stem.endswith("_results"):
        return stem[: -len("_results")]
    return stem


def main() -> None:
    args = _parse_args()
    results_path = Path(args.results)
    out_dir = Path(args.out_dir)

    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        print("Run pipeline.py first to generate a timestamped results file.")
        return

    prefix = _prefix_from_path(results_path)
    print(f"Run prefix: {prefix}")
    print("Generating figures ...")

    generate_figures(
        results_csv=results_path,
        out_dir=out_dir,
        prefix=prefix,
        show=args.show,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
