"""Génère le tableau de bord statique docs/index.html (GitHub Pages).

Toutes les valeurs affichées sont lues dans results/tables/, écrit par le notebook.
Aucune valeur de secours : s'il manque un tableau, le script s'arrête avec une erreur.

Usage : python -m src.export_static_report
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from .geo import COASTLINE, STATIONS

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
DOCS = ROOT / "docs"
TEMPLATE = Path(__file__).with_name("report_template.html")

MODELS = ["IDW", "Krigeage", "RandomForest", "LightGBM", "MLP"]
VARIABLES = {
    "temperature": ("Température", "°C", "T_moy"),
    "humidity": ("Humidité relative", "%", "HR_moy"),
    "wind_speed": ("Vent", "m/s", "vent_moy"),
    "pressure": ("Pression", "hPa", "P_moy"),
}
FIGURES_USED = ["03_cartes_temperature.png", "03_A1c_loso_par_station.png"]


def build_data() -> dict:
    """Rassemble les résultats mesurés dans une structure prête pour la page."""
    multi = pd.read_csv(TABLES / "03_multi_variables.csv")
    stats = pd.read_csv(TABLES / "02_stats_stations.csv").set_index("station_id")
    scenarios = pd.read_csv(TABLES / "05_verdict_scenarios.csv")
    robustness = pd.read_csv(TABLES / "03_B1_robustesse.csv", index_col=0)

    metrics = {}
    for var in VARIABLES:
        table = multi[multi["variable"] == var].set_index("modele").loc[MODELS]
        metrics[var] = {
            m: {k: round(float(table.loc[m, k]), 4) for k in ("MAE", "RMSE", "R2")} for m in MODELS
        }

    stations = []
    for sid, name, lat, lon, _ in STATIONS:
        row = stats.loc[sid]
        stations.append({
            "nom": name, "lat": lat, "lon": lon, "altitude": round(float(row["altitude"])),
            "valeurs": {v: round(float(row[col]), 1) for v, (_, _, col) in VARIABLES.items()},
        })

    return {
        "modeles": MODELS,
        "variables": {v: {"nom": n, "unite": u} for v, (n, u, _) in VARIABLES.items()},
        "metriques": metrics,
        "stations": stations,
        "cote": [[float(lat), float(lon)] for lat, lon in COASTLINE],
        "scenarios": [
            {"nom": r.iloc[0], "modele": r.iloc[1], "mae": round(float(r.iloc[2]), 4),
             "idw": round(float(r.iloc[3]), 4), "gain": round(float(r.iloc[4]), 1)}
            for _, r in scenarios.iterrows()
        ],
        "robustesse": [
            {"nom": str(name), "mae": [round(float(row[m]), 3) for m in MODELS]}
            for name, row in robustness.iterrows()
        ],
    }


def build_report() -> Path:
    payload = json.dumps(build_data(), ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)
    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    for name in FIGURES_USED:
        shutil.copyfile(FIGURES / name, DOCS / "figures" / name)
    out = DOCS / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Rapport généré : {build_report()}")
