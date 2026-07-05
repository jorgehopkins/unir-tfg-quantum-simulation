"""
plot_convergence.py
-------------------
Genera curvas de convergencia para el modo ideal, una por molécula.
Muestra el mejor subconjunto de configuraciones para cada molécula,
con la energía FCI de referencia como línea discontinua.

Salida: ../../figuras/convergence_ideal.pdf
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURAS_DIR  = Path(__file__).parent.parent.parent / "figuras"
FIGURAS_DIR.mkdir(exist_ok=True)

# Run ideal coherente con estimador exacto (approximation=True): todas las
# combinaciones de modo ideal provienen de una única ejecución reproducible.
PREFIX_MAIN = "20260702_155830"
PREFIX_N2   = "20260702_155830"

HISTORY_OVERRIDE = {}

# ---------------------------------------------------------------------------
# Datos de referencia FCI
# ---------------------------------------------------------------------------

FCI = {
    "h2":  -1.85727503020238,
    "lih": -1.059864902826543,
    "h2o": -6.1631568092318325,
    "n2":  -11.40205430325736,
}

MOL_LABELS = {"h2": "H₂", "lih": "LiH", "h2o": "H₂O", "n2": "N₂"}

# ---------------------------------------------------------------------------
# Configuraciones a mostrar por molécula (modo ideal, selección editorial)
# ---------------------------------------------------------------------------

CONFIGS = {
    "h2": [
        ("twolocal_ry_cx", "cobyla", "TwoLocal+COBYLA",     "#1f77b4", "-",  2.0),
        ("efficient_su2",  "cobyla", "EfficientSU2+COBYLA", "#ff7f0e", "-",  1.5),
        ("twolocal_ry_cx", "slsqp", "TwoLocal+SLSQP",      "#d62728", "--", 1.2),
        ("uccsd",          "slsqp", "UCCSD+SLSQP",          "#9467bd", ":",  1.2),
    ],
    "lih": [
        ("twolocal_ry_cx", "cobyla", "TwoLocal+COBYLA",     "#1f77b4", "-",  2.0),
        ("efficient_su2",  "cobyla", "EfficientSU2+COBYLA", "#ff7f0e", "-",  1.5),
        ("efficient_su2",  "slsqp", "EfficientSU2+SLSQP",  "#d62728", "--", 1.2),
        ("uccsd",          "slsqp", "UCCSD+SLSQP",          "#9467bd", ":",  1.2),
        ("twolocal_ry_cx", "spsa",  "TwoLocal+SPSA", "#2ca02c", "-.", 1.2),
    ],
    "h2o": [
        ("twolocal_ry_cx", "cobyla", "TwoLocal+COBYLA",     "#1f77b4", "-",  2.0),
        ("efficient_su2",  "cobyla", "EfficientSU2+COBYLA", "#ff7f0e", "-",  1.5),
        ("twolocal_ry_cx", "slsqp", "TwoLocal+SLSQP",      "#d62728", "--", 1.2),
        ("twolocal_ry_cx", "spsa",  "TwoLocal+SPSA", "#2ca02c", "-.", 1.2),
    ],
    "n2": [
        ("twolocal_ry_cx", "cobyla", "TwoLocal+COBYLA",     "#1f77b4", "-",  2.0),
        ("efficient_su2",  "cobyla", "EfficientSU2+COBYLA", "#ff7f0e", "-",  1.5),
        ("twolocal_ry_cx", "slsqp", "TwoLocal+SLSQP",      "#d62728", "--", 1.2),
        ("efficient_su2",  "slsqp", "EfficientSU2+SLSQP",  "#2ca02c", "--", 1.2),
    ],
}


def load_history(mol_id, mode, ansatz, optimizer):
    """Carga el CSV de historia de convergencia para la combinación indicada."""
    key = (mol_id, mode, ansatz, optimizer)
    if key in HISTORY_OVERRIDE:
        prefix = HISTORY_OVERRIDE[key]
    elif mol_id == "n2":
        prefix = PREFIX_N2
    else:
        prefix = PREFIX_MAIN
    name = f"{prefix}_history_{mol_id}_{mode}_{ansatz}_{optimizer}.csv"
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return df["energy"].values


# ---------------------------------------------------------------------------
# Figura: 2x2 subplots (una por molécula)
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes_flat = axes.flatten()

mol_order = ["h2", "lih", "h2o", "n2"]

for idx, mol_id in enumerate(mol_order):
    ax = axes_flat[idx]
    fci = FCI[mol_id]

    # Referencia FCI
    ax.axhline(fci, color="black", linewidth=1.8, linestyle="-",
               label=f"FCI = {fci:.4f} Ha", zorder=5)

    for ansatz, optimizer, label, color, ls, lw in CONFIGS[mol_id]:
        hist = load_history(mol_id, "ideal", ansatz, optimizer)
        if hist is None:
            continue

        n = len(hist)
        # Para SLSQP con miles de evaluaciones, submuestrear para claridad visual
        if n > 500:
            step = max(1, n // 300)
            x = np.arange(0, n, step)
            y = hist[x]
        else:
            x = np.arange(n)
            y = hist

        ax.plot(x + 1, y, color=color, linestyle=ls, linewidth=lw,
                label=label, alpha=0.85, zorder=3)

    ax.set_title(MOL_LABELS[mol_id], fontsize=13, fontweight="bold")
    ax.set_xlabel("Evaluación de la función objetivo", fontsize=9)
    ax.set_ylabel("Energía (Ha)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.tick_params(labelsize=8)

    # Limites verticales: centrar en torno al FCI con margen
    energies_all = []
    for ansatz, optimizer, *_ in CONFIGS[mol_id]:
        h = load_history(mol_id, "ideal", ansatz, optimizer)
        if h is not None:
            # ignorar outliers extremos para el ylim
            p10, p90 = np.percentile(h, [5, 95])
            energies_all.extend([p10, p90])
    if energies_all:
        ymin = min(energies_all) - abs(fci) * 0.05
        ymax = max(energies_all) + abs(fci) * 0.05
        ax.set_ylim(min(ymin, fci - abs(fci) * 0.08),
                    max(ymax, fci + abs(fci) * 0.02))

    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x):,}" if x >= 1000 else f"{int(x)}"
    ))

fig.suptitle("Convergencia del VQE en modo ideal por molécula",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()

out = FIGURAS_DIR / "convergence_ideal.svg"
plt.savefig(out, bbox_inches="tight")
print(f"Guardado: {out}")
plt.close()
