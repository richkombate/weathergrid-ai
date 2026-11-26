"""Tests d'intégration (end-to-end) et de non-régression du pipeline."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import evaluation as ev, pipeline as pl
from src.config import PipelineConfig
from src.data_collection import generate_synthetic
from src.geo import get_stations

REFERENCE = Path(__file__).parent / "reference_metrics.json"


def quick_cfg():
    return PipelineConfig(
        start_date="2024-01-01", end_date="2024-01-14", data_source="synthetic", time_step_hours=3,
        grid_resolution=0.08,
        rf_params=dict(n_estimators=20, max_depth=10, min_samples_leaf=5, n_jobs=1),
        lgbm_params=dict(n_estimators=80, learning_rate=0.1, num_leaves=15, n_jobs=1, verbose=-1),
        mlp_params=dict(hidden_layer_sizes=(32, 16), max_iter=80, early_stopping=True))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wg")
    cfg = quick_cfg()
    meta = pl.run_pipeline(cfg, variables=("temperature", "humidity"), processed_dir=tmp / "processed",
                           models_dir=tmp / "models", use_api_elevation=False, verbose=False)
    return tmp, cfg, meta


# ----------------------------------------------------------------------------- Intégration
def test_end_to_end_artifacts(run):
    tmp, _, meta = run
    for f in ["processed/observations.parquet", "processed/stations.csv", "processed/grid.parquet",
              "models/metadata.json"]:
        assert (tmp / f).exists(), f
    for var in ("temperature", "humidity"):
        for m in ("RandomForest", "LightGBM", "MLP"):
            assert (tmp / "models" / var / f"{m}.joblib").exists()
        assert all(meta["variables"][var]["check_map_finite"].values())


def test_output_formats(run):
    tmp, cfg, _ = run
    obs = pd.read_parquet(tmp / "processed/observations.parquet")
    assert {"time", "station_id", "temperature", "humidity", "wind_speed", "pressure"} <= set(obs.columns)
    assert pd.api.types.is_datetime64_any_dtype(obs["time"])
    grid = pd.read_parquet(tmp / "processed/grid.parquet")
    assert {"lat", "lon", "altitude", "dist_coast", "row", "col"} <= set(grid.columns)
    meta = json.loads((tmp / "models/metadata.json").read_text(encoding="utf-8"))
    assert meta["source"] == "synthetic"


def test_reload_models_and_predict_map(run):
    tmp, cfg, _ = run
    models = pl.load_models("temperature", tmp / "models")
    obs = pd.read_parquet(tmp / "processed/observations.parquet")
    stations = pd.read_csv(tmp / "processed/stations.csv")
    grid = pd.read_parquet(tmp / "processed/grid.parquet")
    wide = pl.make_wide(obs, stations, "temperature", cfg.time_step_hours)
    t = wide.index[5]
    for m in ["IDW", "Krigeage", *models]:
        z, _ = pl.predict_map(m, grid, stations, wide.loc[t], t, cfg, models)
        assert z.shape == (len(grid),) and np.isfinite(z).all()
        assert -30 < np.min(z) and np.max(z) < 45


# ----------------------------------------------------------------------------- Non-régression
def _reference_scores():
    cfg = quick_cfg()
    st = get_stations()
    obs = generate_synthetic(st, cfg.start_date, cfg.end_date, seed=42, inject_defects=False)
    wide = pl.make_wide(obs, st, "temperature", cfg.time_step_hours)
    tr, te = ev.spatial_folds(st, 5, "random", 42)[0]
    preds, _ = ev.evaluate_fold(wide, st, tr, te, cfg, ["IDW", "LightGBM"])
    return {m: ev.compute_metrics(preds["y_true"], preds[m]) for m in ["IDW", "LightGBM"]}, te


def test_non_regression():
    scores, te = _reference_scores()
    if not REFERENCE.exists():  # première exécution : création de la référence
        REFERENCE.write_text(json.dumps({"test_stations": te, "scores": scores}, indent=2))
        pytest.skip("Référence créée")
    ref = json.loads(REFERENCE.read_text())
    assert ref["test_stations"] == te, "Le découpage spatial a changé"
    # IDW : calcul déterministe (numpy pur) -> tolérance stricte
    for k in ("MAE", "RMSE", "R2"):
        assert scores["IDW"][k] == pytest.approx(ref["scores"]["IDW"][k], rel=1e-6)
    # Modèle appris : tolérance large (versions de bibliothèques), mais doit rester meilleur que l'IDW
    assert scores["LightGBM"]["MAE"] == pytest.approx(ref["scores"]["LightGBM"]["MAE"], rel=0.15)
    assert scores["LightGBM"]["MAE"] < scores["IDW"]["MAE"]
