"""Configuration centrale du projet WeatherGrid AI.

Toutes les valeurs par défaut (zone d'étude, période, variables, hyperparamètres)
sont regroupées ici pour garantir la reproductibilité.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

for _d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------------------------------------------
# Variables météo : nom interne -> (nom Open-Meteo, unité, bornes physiques)
# --------------------------------------------------------------------------------------
VARIABLES = {
    "temperature": {"api": "temperature_2m", "unit": "°C", "bounds": (-30.0, 45.0),
                    "label": "Température à 2 m"},
    "humidity": {"api": "relative_humidity_2m", "unit": "%", "bounds": (0.0, 100.0),
                 "label": "Humidité relative"},
    "wind_speed": {"api": "wind_speed_10m", "unit": "m/s", "bounds": (0.0, 60.0),
                   "label": "Vitesse du vent à 10 m"},
    "pressure": {"api": "surface_pressure", "unit": "hPa", "bounds": (900.0, 1060.0),
                 "label": "Pression au niveau de la station"},
}
TARGET_VARIABLES = list(VARIABLES)

# Gradient maximal admissible entre deux mailles voisines (unité / km).
# Pression : contrôlée après réduction au niveau de la mer (cf. robustness.py).
MAX_SPATIAL_GRADIENT = {"temperature": 1.0, "humidity": 5.0, "wind_speed": 1.5, "pressure": 1.0}

# --------------------------------------------------------------------------------------
# Zone d'étude : Bretagne (+ marges). Domaine de la grille d'interpolation.
# --------------------------------------------------------------------------------------
GRID_BOUNDS = {"lat_min": 47.20, "lat_max": 48.95, "lon_min": -5.15, "lon_max": -1.00}


@dataclass
class PipelineConfig:
    """Paramètres d'exécution du pipeline (modifiables dans le notebook)."""

    start_date: str = "2024-01-01"
    end_date: str = "2024-12-31"
    data_source: str = "auto"          # "auto" (API puis fallback), "open-meteo", "synthetic"
    time_step_hours: int = 3           # sous-échantillonnage temporel pour la modélisation
    k_neighbors: int = 6               # nombre de stations voisines pour les variables de voisinage
    idw_power: float = 2.0
    n_spatial_folds: int = 5
    grid_resolution: float = 0.03      # degrés (~3 km)
    random_state: int = RANDOM_STATE
    rf_params: dict = field(default_factory=lambda: dict(
        n_estimators=100, max_depth=18, min_samples_leaf=15, max_features=0.6,
        max_samples=0.3, n_jobs=-1))
    lgbm_params: dict = field(default_factory=lambda: dict(
        n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        n_jobs=-1, verbose=-1))
    mlp_params: dict = field(default_factory=lambda: dict(
        hidden_layer_sizes=(128, 64, 32), activation="relu", alpha=1e-4,
        learning_rate_init=1e-3, batch_size=512, max_iter=200,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=12))
    kriging_variogram: str = "spherical"
