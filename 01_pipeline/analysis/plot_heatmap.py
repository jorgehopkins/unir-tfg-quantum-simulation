"""
plot_heatmap.py
---------------
Genera el mapa de calor de error en energía para todas las combinaciones
molécula x (modo, ansatz, optimizador) del experimento VQE.

Salida: ../../figuras/energy_error_heatmap.pdf
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURAS_DIR = Path(__file__).parent.parent.parent / "figuras"
FIGURAS_DIR.mkdir(exist_ok=True)

CHEM_ACC = 1.6e-3  # umbral de precision quimica (Ha)

# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

df = pd.read_csv(RESULTS_DIR / "COMPLETE_RUN_202606.csv")

# ---------------------------------------------------------------------------
# Preparación de labels para ejes
# ---------------------------------------------------------------------------

MOLECULE_ORDER = ["h2", "lih", "h2o", "n2"]
MOLECULE_LABELS = {"h2": "H₂", "lih": "LiH", "h2o": "H₂O", "n2": "N₂"}

MODE_ORDER = ["ideal", "noisy", "mitigated"]
MODE_LABELS = {"ideal": "Ideal", "noisy": "Ruidoso", "mitigated": "Mitigado"}

ANSATZ_SHORT = {
    "twolocal_ry_cx": "TwoLocal",
    "efficient_su2": "EfficientSU2",
    "uccsd": "UCCSD",
}
OPT_SHORT = {"cobyla": "COBYLA", "slsqp": "SLSQP", "spsa": "SPSA"}


def config_label(row):
    a = ANSATZ_SHORT[row["ansatz_id"]]
    o = OPT_SHORT[row["optimizer_id"]]
    return f"{a}\n{o}"


df["config_label"] = df.apply(config_label, axis=1)

# Para ZNE, usar zne_energy_error cuando está disponible
def effective_error(row):
    if row["mode"] == "mitigated" and pd.notna(row["zne_energy_error"]):
        return float(row["zne_energy_error"])
    return float(row["energy_error"])


df["effective_error"] = df.apply(effective_error, axis=1)

# ---------------------------------------------------------------------------
# Construir orden de columnas: todas las combinaciones observadas por modo
# ---------------------------------------------------------------------------

# Columnas únicas dentro de cada modo, en orden fijo
MODE_CONFIG_ORDER = {
    "ideal":     [("twolocal_ry_cx","cobyla"), ("efficient_su2","cobyla"),
                  ("twolocal_ry_cx","slsqp"),  ("efficient_su2","slsqp"),
                  ("uccsd","slsqp"),            ("twolocal_ry_cx","spsa")],
    "noisy":     [("twolocal_ry_cx","slsqp"),  ("efficient_su2","slsqp"),
                  ("twolocal_ry_cx","spsa"),    ("efficient_su2","spsa")],
    "mitigated": [("twolocal_ry_cx","slsqp"),  ("efficient_su2","slsqp"),
                  ("twolocal_ry_cx","spsa"),    ("efficient_su2","spsa")],
}

# Construir lista plana de (mode, ansatz, optimizer)
col_tuples = []
for mode in MODE_ORDER:
    for a, o in MODE_CONFIG_ORDER[mode]:
        col_tuples.append((mode, a, o))

col_labels = []
for mode, a, o in col_tuples:
    col_labels.append(f"{ANSATZ_SHORT[a]}\n{OPT_SHORT[o]}")

# ---------------------------------------------------------------------------
# Rellenar la matriz
# ---------------------------------------------------------------------------

mol_ids = MOLECULE_ORDER
n_rows = len(mol_ids)
n_cols = len(col_tuples)
matrix = np.full((n_rows, n_cols), np.nan)

for r, mol in enumerate(mol_ids):
    for c, (mode, a, o) in enumerate(col_tuples):
        row = df[(df["molecule_id"] == mol) &
                 (df["mode"] == mode) &
                 (df["ansatz_id"] == a) &
                 (df["optimizer_id"] == o)]
        if len(row) == 1:
            matrix[r, c] = row.iloc[0]["effective_error"]

log_matrix = np.where(np.isnan(matrix), np.nan, np.log10(np.clip(matrix, 1e-5, None)))

# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------

fig_w = max(14, n_cols * 0.85 + 2)
fig, ax = plt.subplots(figsize=(fig_w, 5.5))

cmap = plt.cm.RdYlGn_r.copy()
cmap.set_bad(color="#cccccc")  # gris para combinaciones no ejecutadas

vmin = -3.0   # 1e-3 Ha (precision quimica)
vmax =  0.5   # ~3 Ha
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

im = ax.imshow(log_matrix, aspect="auto", cmap=cmap, norm=norm,
               interpolation="nearest")

# Anotaciones de valor
for r in range(n_rows):
    for c in range(n_cols):
        v = matrix[r, c]
        if np.isnan(v):
            ax.text(c, r, "N/A", ha="center", va="center",
                    fontsize=7, color="#888888")
        else:
            label = f"{v:.3f}" if v < 10 else f"{v:.1f}"
            # Color de texto según fondo
            brightness = (log_matrix[r, c] - vmin) / (vmax - vmin)
            tcolor = "white" if brightness < 0.3 or brightness > 0.75 else "black"
            ax.text(c, r, label, ha="center", va="center",
                    fontsize=7.5, color=tcolor, fontweight="bold")

# Ejes
ax.set_yticks(range(n_rows))
ax.set_yticklabels([MOLECULE_LABELS[m] for m in mol_ids], fontsize=12)
ax.set_xticks(range(n_cols))
ax.set_xticklabels(col_labels, fontsize=7.5, ha="center")

# Separadores verticales entre modos
mode_sizes = [len(MODE_CONFIG_ORDER[m]) for m in MODE_ORDER]
sep_positions = [sum(mode_sizes[:i]) - 0.5 for i in range(1, len(MODE_ORDER))]
for xp in sep_positions:
    ax.axvline(xp, color="black", linewidth=2.0)

# Cabeceras de modo encima
mode_starts = [sum(mode_sizes[:i]) for i in range(len(MODE_ORDER))]
ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
ax2.set_xticks([mode_starts[i] + mode_sizes[i] / 2 - 0.5 for i in range(len(MODE_ORDER))])
ax2.set_xticklabels([MODE_LABELS[m] for m in MODE_ORDER], fontsize=11, fontweight="bold")
ax2.tick_params(top=False)

ax.set_title("Error en energia VQE por configuracion (Ha, escala logaritmica)",
             fontsize=11, pad=30)

# Margenes fijos: reservan sitio a la colorbar a la derecha, fuera del
# heatmap. Se evita plt.tight_layout() porque, junto al eje twiny de las
# cabeceras de modo, reexpandia el heatmap por encima de la colorbar.
fig.subplots_adjust(left=0.05, right=0.88, bottom=0.13, top=0.84)

# Colorbar en ejes propios a la derecha (no se solapa con las celdas)
cax = fig.add_axes([0.905, 0.13, 0.013, 0.71])
cbar = fig.colorbar(im, cax=cax)
cbar.set_label("log₁₀(|Eₒᵤᴷ − Eᴼᴶᴵ|) [Ha]", fontsize=10)
cbar.set_ticks([-3, -2, -1, 0])
cbar.set_ticklabels(["10⁻³", "10⁻²", "10⁻¹", "10⁰"])

# Linea de precision quimica en la colorbar
cbar.ax.axhline(np.log10(CHEM_ACC), color="blue", linewidth=2.5,
                linestyle="--")
cbar.ax.text(2.6, np.log10(CHEM_ACC), "prec.\nquim.", va="center",
             fontsize=8, color="blue", transform=cbar.ax.transData,
             clip_on=False)

out = FIGURAS_DIR / "energy_error_heatmap.svg"
plt.savefig(out, bbox_inches="tight")
print(f"Guardado: {out}")
plt.close()
