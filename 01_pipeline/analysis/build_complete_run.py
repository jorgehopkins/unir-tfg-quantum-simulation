"""
build_complete_run.py
---------------------
Consolida todos los *_results.csv válidos en un único
COMPLETE_RUN_202606.csv con deduplicación: para cada combinación
(molecule_id, mode, ansatz_id, optimizer_id) se conserva la fila
del archivo con timestamp más reciente.

Exclusiones:
  - 20260630_211404_results.csv  → run incompleto/vacío
  - H₂O + UCCSD                 → excluido del TFG por inviabilidad
"""

import re
from pathlib import Path
import pandas as pd

RESULTS_DIR = Path(__file__).parent.parent / "results"
OUT = RESULTS_DIR / "COMPLETE_RUN_202606.csv"

# Archivos a ignorar
SKIP = {"20260630_211404_results.csv"}

# Cargar todos los _results.csv ordenados por timestamp (nombre de archivo)
files = sorted(
    [f for f in RESULTS_DIR.glob("*_results.csv") if f.name not in SKIP],
    key=lambda f: re.match(r"(\d{8}_\d{6})", f.name).group(1),
)

frames = []
for f in files:
    df = pd.read_csv(f)
    if df.empty:
        continue
    df["_source_ts"] = re.match(r"(\d{8}_\d{6})", f.name).group(1)
    frames.append(df)
    print(f"  cargado: {f.name} ({len(df)} filas)")

all_results = pd.concat(frames, ignore_index=True)

# Excluir H₂O+UCCSD (intractable con regla de desplazamiento, excluido del TFG)
before = len(all_results)
all_results = all_results[
    ~((all_results["molecule_id"] == "h2o") & (all_results["ansatz_id"] == "uccsd"))
]
print(f"\nExcluidas {before - len(all_results)} filas H₂O+UCCSD")

# Deduplicar: conservar la fila con timestamp más reciente por combinación clave
KEY = ["molecule_id", "mode", "ansatz_id", "optimizer_id"]
all_results = (
    all_results
    .sort_values("_source_ts")
    .drop_duplicates(subset=KEY, keep="last")
    .drop(columns=["_source_ts"])
    .reset_index(drop=True)
)

print(f"\nFilas en COMPLETE_RUN_202606.csv: {len(all_results)}")
print(all_results[["molecule_id", "mode", "ansatz_id", "optimizer_id", "energy_error"]].to_string(index=False))

all_results.to_csv(OUT, index=False)
print(f"\nGuardado: {OUT}")
