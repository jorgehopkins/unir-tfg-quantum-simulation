"""
plot_noise_zne.py
-----------------
Comparativa de error en energía para los tres escenarios de simulación
(ideal, ruidoso, mitigado ZNE), limitado al mejor optimizador en cada caso
(COBYLA/SLSQP para ideal, SPSA para ruidoso y mitigado).

También genera un segundo subgráfico con las curvas de convergencia
del modo ruidoso y mitigado para cada molécula disponible.

Salida: ../../figuras/noise_zne_comparison.pdf
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURAS_DIR  = Path(__file__).parent.parent.parent / "figuras"
FIGURAS_DIR.mkdir(exist_ok=True)

CHEM_ACC = 1.6e-3

# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

df = pd.read_csv(RESULTS_DIR / "COMPLETE_RUN_202606.csv")

# Para mitigado, preferir zne_energy_error si disponible
def effective_error(row):
    if row["mode"] == "mitigated" and pd.notna(row["zne_energy_error"]):
        return float(row["zne_energy_error"])
    return float(row["energy_error"])


df["eff_err"] = df.apply(effective_error, axis=1)

# ---------------------------------------------------------------------------
# Selección del mejor resultado por (molécula, modo, ansatz, familia_opt)
# Familias:
#   - ideal_best:     mejor de TwoLocal+COBYLA, EfficientSU2+COBYLA
#   - noisy_spsa:     TwoLocal+SPSA y EfficientSU2+SPSA
#   - zne_spsa:       mitigado TwoLocal+SPSA y EfficientSU2+SPSA
# ---------------------------------------------------------------------------

MOLECULES = ["h2", "lih", "h2o"]
MOL_LABELS = {"h2": "H₂", "lih": "LiH", "h2o": "H₂O"}

results = {}
for mol in MOLECULES:
    sub = df[df["molecule_id"] == mol]

    # Ideal floor: best HEA result in ideal mode (any optimizer)
    ideal_hea = sub[(sub["mode"] == "ideal") &
                    (sub["ansatz_id"].isin(["twolocal_ry_cx", "efficient_su2"]))]
    ideal_best = ideal_hea["eff_err"].min() if len(ideal_hea) > 0 else np.nan

    # Noisy SPSA: both ansatze, pick best
    noisy_spsa = sub[(sub["mode"] == "noisy") & (sub["optimizer_id"] == "spsa")]
    noisy_tl   = noisy_spsa[noisy_spsa["ansatz_id"] == "twolocal_ry_cx"]
    noisy_eff  = noisy_spsa[noisy_spsa["ansatz_id"] == "efficient_su2"]

    # ZNE SPSA: best after extrapolation
    miti_spsa  = sub[(sub["mode"] == "mitigated") & (sub["optimizer_id"] == "spsa")]
    miti_tl    = miti_spsa[miti_spsa["ansatz_id"] == "twolocal_ry_cx"]
    miti_eff   = miti_spsa[miti_spsa["ansatz_id"] == "efficient_su2"]

    results[mol] = {
        "ideal_best":     ideal_best,
        "noisy_tl":       noisy_tl["eff_err"].values[0] if len(noisy_tl) > 0 else np.nan,
        "noisy_eff":      noisy_eff["eff_err"].values[0] if len(noisy_eff) > 0 else np.nan,
        "zne_tl":         miti_tl["eff_err"].values[0]  if len(miti_tl) > 0 else np.nan,
        "zne_eff":        miti_eff["eff_err"].values[0] if len(miti_eff) > 0 else np.nan,
    }

# ---------------------------------------------------------------------------
# Figura principal: gráfico de barras agrupadas
# ---------------------------------------------------------------------------

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5),
                                gridspec_kw={"width_ratios": [2, 1]})

# ---- Ax1: Barras agrupadas -----------------------------------------------

x = np.arange(len(MOLECULES))
width = 0.13

BARS = [
    ("ideal_best",   "Ideal (mejor HEA)",        "#2ca02c",  0.0),
    ("noisy_tl",     "Ruidoso TwoLocal+SPSA",    "#d62728",  1.0),
    ("noisy_eff",    "Ruidoso EfficientSU2+SPSA","#ff7f0e",  2.0),
    ("zne_tl",       "ZNE TwoLocal+SPSA",        "#1f77b4",  3.0),
    ("zne_eff",      "ZNE EfficientSU2+SPSA",    "#9467bd",  4.0),
]

offsets = np.array([b[3] for b in BARS]) * width
offsets -= offsets.mean()  # centrar el grupo

for key, label, color, _ in BARS:
    vals = np.array([results[m][key] for m in MOLECULES])
    off  = BARS[[b[0] for b in BARS].index(key)][3] * width - offsets.mean()
    # Usar nan_to_num para no plotear NaN como 0
    bars = ax1.bar(
        x + off, np.where(np.isnan(vals), 0, vals),
        width * 0.9, label=label, color=color, alpha=0.85,
        edgecolor="white", linewidth=0.5
    )
    # Anotar valor numérico encima de cada barra
    for xi, v in zip(x + off, vals):
        if np.isnan(v):
            continue
        if v < 0.001:
            txt = f"{v:.2e}"
        elif v < 0.01:
            txt = f"{v:.4f}"
        else:
            txt = f"{v:.3f}"
        ax1.text(xi, v * 1.08, txt, ha="center", va="bottom",
                 fontsize=6.5, rotation=55)

ax1.axhline(CHEM_ACC, color="black", linewidth=1.8, linestyle="--",
            label=f"Precisión química ({CHEM_ACC:.0e} Ha)")
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels([MOL_LABELS[m] for m in MOLECULES], fontsize=13)
ax1.set_ylabel("Error en energía |Eᵥ꜀ₑ − Eᶠᶜⁱ| (Ha)", fontsize=10)
ax1.set_title("Impacto del ruido y mitigación ZNE", fontsize=11)
ax1.legend(fontsize=8, loc="lower right", framealpha=0.9)
ax1.set_ylim(1e-7, 3)
ax1.tick_params(labelsize=9)

# Rejilla suave
ax1.yaxis.grid(True, which="both", alpha=0.3, linestyle=":")
ax1.set_axisbelow(True)

# ---- Ax2: Tabla de mejora relativa con ZNE --------------------------------

ax2.axis("off")
table_data = []
for mol in MOLECULES:
    r = results[mol]
    # Mejor noisy vs mejor ZNE
    noisy_best = min(v for v in [r["noisy_tl"], r["noisy_eff"]] if not np.isnan(v))
    zne_best   = min(v for v in [r["zne_tl"],   r["zne_eff"]]   if not np.isnan(v))
    ratio = noisy_best / zne_best if zne_best > 0 else np.nan
    table_data.append([
        MOL_LABELS[mol],
        f"{noisy_best:.4f}",
        f"{zne_best:.4f}",
        f"×{ratio:.1f}" if not np.isnan(ratio) else "N/A",
    ])

table = ax2.table(
    cellText=table_data,
    colLabels=["Mol.", "Mejor\nruidoso", "Mejor\nZNE", "Mejora\nZNE"],
    loc="center",
    cellLoc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(9.5)
table.scale(1.1, 2.2)

# Encabezados en negrita
for (r, c), cell in table.get_celld().items():
    if r == 0:
        cell.set_text_props(fontweight="bold")
        cell.set_facecolor("#dddddd")
    elif r % 2 == 0:
        cell.set_facecolor("#f5f5f5")

ax2.set_title("Mejora relativa de ZNE\n(error menor = mejor)", fontsize=10, pad=12)

plt.tight_layout()
out = FIGURAS_DIR / "noise_zne_comparison.svg"
plt.savefig(out, bbox_inches="tight")
print(f"Guardado: {out}")
plt.close()
