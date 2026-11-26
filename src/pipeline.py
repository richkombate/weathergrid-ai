"""Pipeline de bout en bout : données → nettoyage → features → entraînement → sauvegarde → cartes.

Utilisable depuis le notebook, l'application Streamlit, les tests d'intégration, ou en CLI :
    python -m src.pipeline --quick
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .cleaning import clean_observations, to_wide
from .config import MODELS_DIR, PROCESSED_DIR, VARIABLES, PipelineConfig
from .data_collection import fetch_open_meteo_elevation, load_raw_data
from .features import build_feature_table, grid_feature_table
from .geo import make_grid, synthetic_elevation
from .models import ML_MODELS, default_params, idw_predict, kriging_predict, make_model


# --------------------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------------------
def prepare_data(cfg: PipelineConfig, processed_dir: Path = PROCESSED_DIR, verbose: bool = True,
                 raw_obs: pd.DataFrame | None = None, stations: pd.DataFrame | None = None):
    """Acquisition + nettoyage + sauvegarde (data/processed). Retourne (obs, stations, source, rapport)."""
    if raw_obs is None:
        raw_obs, stations, source = load_raw_data(cfg.start_date, cfg.end_date, cfg.data_source,
                                                  verbose=verbose)
    else:
        source = "fourni"
    clean, report = clean_observations(raw_obs, stations, verbose=verbose)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(processed_dir / "observations.parquet", index=False)
    stations.to_csv(processed_dir / "stations.csv", index=False)
    return clean, stations, source, report


def make_wide(obs: pd.DataFrame, stations: pd.DataFrame, variable: str,
              time_step_hours: int = 1) -> pd.DataFrame:
    """Matrice (time × station) sous-échantillonnée tous les `time_step_hours`."""
    wide = to_wide(obs, variable, stations["station_id"])
    if time_step_hours > 1:
        wide = wide[wide.index.hour % time_step_hours == 0]
    return wide


def build_grid(cfg: PipelineConfig, use_api_elevation: bool = True, processed_dir: Path = PROCESSED_DIR,
               verbose: bool = True) -> pd.DataFrame:
    """Grille d'interpolation (points terre) avec altitude (API Open-Meteo ou MNT synthétique)."""
    elev_func, elev_src = synthetic_elevation, "MNT synthétique"
    if use_api_elevation:
        def elev_func(lat, lon):  # noqa: E306
            return fetch_open_meteo_elevation(lat, lon)
    try:
        grid = make_grid(cfg.grid_resolution, elevation_func=elev_func)
        if use_api_elevation:
            elev_src = "Open-Meteo Elevation (Copernicus DEM 90 m)"
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[grid] API altitude indisponible ({type(exc).__name__}) → MNT synthétique.")
        grid = make_grid(cfg.grid_resolution, elevation_func=synthetic_elevation)
    grid.attrs["elevation_source"] = elev_src
    out = grid.copy()
    out.attrs = {}
    out.to_parquet(Path(processed_dir) / "grid.parquet", index=False)
    if verbose:
        print(f"[grid] {len(grid):,} points terre, résolution {cfg.grid_resolution}°, altitude : {elev_src}")
    return grid


# --------------------------------------------------------------------------------------
# Entraînement final et persistance (Model Store local)
# --------------------------------------------------------------------------------------
def train_final_models(wide: pd.DataFrame, stations: pd.DataFrame, cfg: PipelineConfig,
                       models=tuple(ML_MODELS), params: dict | None = None, verbose: bool = True):
    """Entraîne les modèles ML sur toutes les stations (déploiement)."""
    ids = list(stations["station_id"])
    df = build_feature_table(wide, stations, ids, ids, cfg.k_neighbors, cfg.idw_power)
    fitted, timings = {}, {}
    for name in models:
        p = {**default_params(cfg, name), **(params or {}).get(name, {})}
        m = make_model(name, p, cfg.random_state)
        t0 = time.perf_counter()
        m.fit(df, df["y"])
        timings[name] = time.perf_counter() - t0
        fitted[name] = m
        if verbose:
            print(f"  {name:<12} entraîné sur {len(df):,} lignes en {timings[name]:.1f} s")
    return fitted, timings


def save_models(fitted: dict, variable: str, models_dir: Path = MODELS_DIR) -> dict:
    out_dir = Path(models_dir) / variable
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, m in fitted.items():
        path = out_dir / f"{name}.joblib"
        joblib.dump(m, path, compress=3)
        paths[name] = str(path.relative_to(Path(models_dir).parent))
    return paths


def load_models(variable: str, models_dir: Path = MODELS_DIR) -> dict:
    out = {}
    for path in sorted((Path(models_dir) / variable).glob("*.joblib")):
        out[path.stem] = joblib.load(path)
    return out


def save_metadata(meta: dict, models_dir: Path = MODELS_DIR):
    path = Path(models_dir) / "metadata.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    return path


def load_metadata(models_dir: Path = MODELS_DIR) -> dict:
    with open(Path(models_dir) / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# Prédiction cartographique
# --------------------------------------------------------------------------------------
def predict_map(model_name: str, grid: pd.DataFrame, stations: pd.DataFrame,
                station_values: pd.Series, when, cfg: PipelineConfig, fitted: dict | None = None,
                variogram: str | None = None, idw_power: float | None = None):
    """Carte d'un modèle à un instant. Retourne (prédictions, variance ou None)."""
    vals = station_values.dropna()
    src = stations.set_index("station_id").loc[vals.index]
    if model_name == "IDW":
        return idw_predict(src["lat"], src["lon"], vals.to_numpy(), grid["lat"], grid["lon"],
                           idw_power or cfg.idw_power), None
    if model_name == "Krigeage":
        return kriging_predict(src["lat"], src["lon"], vals.to_numpy(), grid["lat"].to_numpy(),
                               grid["lon"].to_numpy(), variogram or cfg.kriging_variogram)
    X = grid_feature_table(grid, stations, vals, when, cfg.k_neighbors, cfg.idw_power)
    return fitted[model_name].predict(X), None


# --------------------------------------------------------------------------------------
# CLI / test d'intégration
# --------------------------------------------------------------------------------------
def run_pipeline(cfg: PipelineConfig | None = None, variables=("temperature",),
                 processed_dir: Path = PROCESSED_DIR, models_dir: Path = MODELS_DIR,
                 use_api_elevation: bool = True, verbose: bool = True) -> dict:
    """Chaîne complète minimale : données → modèles sauvegardés → carte de contrôle."""
    cfg = cfg or PipelineConfig()
    obs, stations, source, _ = prepare_data(cfg, processed_dir, verbose)
    grid = build_grid(cfg, use_api_elevation, processed_dir, verbose)
    meta = {"source": source, "period": [cfg.start_date, cfg.end_date],
            "k_neighbors": cfg.k_neighbors, "idw_power": cfg.idw_power,
            "kriging_variogram": cfg.kriging_variogram, "variables": {}}
    for var in variables:
        wide = make_wide(obs, stations, var, cfg.time_step_hours)
        fitted, timings = train_final_models(wide, stations, cfg, verbose=verbose)
        paths = save_models(fitted, var, models_dir)
        when = wide.index[len(wide) // 2]
        maps = {m: predict_map(m, grid, stations, wide.loc[when], when, cfg, fitted)[0]
                for m in ["IDW", "Krigeage", *fitted]}
        meta["variables"][var] = {"models": paths, "train_time_s": timings,
                                  "unit": VARIABLES[var]["unit"],
                                  "check_map_finite": {m: bool(np.isfinite(v).all()) for m, v in maps.items()}}
    save_metadata(meta, models_dir)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="WeatherGrid AI — pipeline d'entraînement")
    ap.add_argument("--quick", action="store_true", help="Période courte (1 mois) pour un test rapide")
    ap.add_argument("--source", default="auto", choices=["auto", "open-meteo", "synthetic"])
    ap.add_argument("--variables", nargs="+", default=list(VARIABLES))
    args = ap.parse_args()
    c = PipelineConfig(data_source=args.source)
    if args.quick:
        c.start_date, c.end_date = "2024-01-01", "2024-01-31"
    print(json.dumps(run_pipeline(c, args.variables), indent=2, ensure_ascii=False, default=str))
