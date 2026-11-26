"""Modèles d'interpolation : IDW, Krigeage ordinaire, Random Forest, LightGBM, MLP."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS
from .geo import distance_matrix, project_km

MODEL_NAMES = ["IDW", "Krigeage", "RandomForest", "LightGBM", "MLP"]
ML_MODELS = ["RandomForest", "LightGBM", "MLP"]


# ======================================================================================
# 1. IDW — Inverse Distance Weighting
# ======================================================================================
def idw_predict(src_lat, src_lon, values, dst_lat, dst_lon, power: float = 2.0,
                k: int | None = None, radius_km: float | None = None) -> np.ndarray:
    """IDW vectorisé sur plusieurs instants.

    values : array (T, m) ou (m,) — NaN ignorés.
    Retourne un array (T, P) (ou (P,) si values est 1D).
    Si un point cible coïncide avec une station (d < 1 m), la valeur exacte est renvoyée.
    """
    values = np.asarray(values, float)
    squeeze = values.ndim == 1
    V = np.atleast_2d(values)                                  # (T, m)
    D = distance_matrix(dst_lat, dst_lon, src_lat, src_lon)    # (P, m)
    W = 1.0 / np.maximum(D, 1e-9) ** power
    if radius_km is not None:
        W = np.where(D <= radius_km, W, 0.0)
    if k is not None and k < D.shape[1]:
        kth = np.partition(D, k - 1, axis=1)[:, k - 1:k]
        W = np.where(D <= kth, W, 0.0)
    valid = ~np.isnan(V)                                       # (T, m)
    num = np.nan_to_num(V) @ W.T                               # (T, P)
    den = valid.astype(float) @ W.T
    out = num / np.where(den > 0, den, np.nan)
    # Exactitude aux stations
    exact = D < 1e-3
    if exact.any():
        p_idx, s_idx = np.nonzero(exact)
        out[:, p_idx] = np.where(valid[:, s_idx], V[:, s_idx], out[:, p_idx])
    return out[0] if squeeze else out


class IDWInterpolator:
    """Interface objet de l'IDW (un instant)."""

    def __init__(self, power: float = 2.0, k: int | None = None, radius_km: float | None = None):
        self.power, self.k, self.radius_km = power, k, radius_km

    def fit(self, lat, lon, values):
        self.lat_, self.lon_ = np.asarray(lat, float), np.asarray(lon, float)
        self.values_ = np.asarray(values, float)
        return self

    def predict(self, lat, lon):
        return idw_predict(self.lat_, self.lon_, self.values_, lat, lon,
                           self.power, self.k, self.radius_km)


# ======================================================================================
# 2. Krigeage ordinaire (PyKrige) — estimation + variance
# ======================================================================================
def kriging_predict(src_lat, src_lon, values, dst_lat, dst_lon,
                    variogram_model: str = "spherical", nlags: int = 8,
                    fallback_power: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Krigeage ordinaire d'un champ à un instant (coordonnées projetées en km).

    Retourne (prédiction, variance de krigeage). En cas d'échec numérique
    (variogramme dégénéré, trop peu de points), repli sur l'IDW avec variance NaN.
    """
    from pykrige.ok import OrdinaryKriging

    v = np.asarray(values, float)
    ok = ~np.isnan(v)
    src_lat, src_lon, v = np.asarray(src_lat)[ok], np.asarray(src_lon)[ok], v[ok]
    dst_lat, dst_lon = np.asarray(dst_lat, float), np.asarray(dst_lon, float)
    if len(v) < 5 or np.nanstd(v) < 1e-6:
        return idw_predict(src_lat, src_lon, v, dst_lat, dst_lon, fallback_power), np.full(len(dst_lat), np.nan)
    xs, ys = project_km(src_lat, src_lon)
    xd, yd = project_km(dst_lat, dst_lon)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            okm = OrdinaryKriging(xs, ys, v, variogram_model=variogram_model, nlags=nlags,
                                  enable_plotting=False, verbose=False, exact_values=True)
            z, ss = okm.execute("points", xd, yd)
        z, ss = np.asarray(z, float), np.asarray(ss, float)
        if not np.all(np.isfinite(z)):
            raise ValueError("prédiction non finie")
        return z, np.clip(ss, 0, None)
    except Exception:  # noqa: BLE001
        return idw_predict(src_lat, src_lon, v, dst_lat, dst_lon, fallback_power), np.full(len(dst_lat), np.nan)


def kriging_predict_series(src_lat, src_lon, V, dst_lat, dst_lon,
                           variogram_model: str = "spherical") -> tuple[np.ndarray, np.ndarray]:
    """Krigeage instant par instant. V : (T, m). Retourne (T, P) prédictions et variances."""
    V = np.atleast_2d(V)
    preds = np.empty((V.shape[0], len(dst_lat)))
    varis = np.empty_like(preds)
    for t in range(V.shape[0]):
        preds[t], varis[t] = kriging_predict(src_lat, src_lon, V[t], dst_lat, dst_lon, variogram_model)
    return preds, varis


# ======================================================================================
# 3-5. Modèles d'apprentissage (tabulaires)
# ======================================================================================
class ResidualRegressor(BaseEstimator, RegressorMixin):
    """Apprentissage du résidu par rapport à une estimation de base (nb_idw).

    y_hat = nb_idw + f(X). Le modèle apprend la correction physique (relief, côte,
    heure, saison) que l'interpolation géométrique ne capture pas.
    """

    def __init__(self, estimator=None, baseline_col: str = "nb_idw",
                 feature_columns: tuple = tuple(FEATURE_COLUMNS), residual: bool = True):
        self.estimator = estimator
        self.baseline_col = baseline_col
        self.feature_columns = feature_columns
        self.residual = residual

    def _X(self, X):
        return X[list(self.feature_columns)].to_numpy(np.float32)

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, float)
        target = y - X[self.baseline_col].to_numpy(float) if self.residual else y
        self.estimator_ = clone(self.estimator).fit(self._X(X), target)
        return self

    def predict(self, X: pd.DataFrame):
        p = self.estimator_.predict(self._X(X))
        return p + X[self.baseline_col].to_numpy(float) if self.residual else p


def make_estimator(name: str, params: dict | None = None, random_state: int = 42):
    """Fabrique l'estimateur scikit-learn « brut » correspondant au nom donné."""
    params = dict(params or {})
    if name == "RandomForest":
        return RandomForestRegressor(random_state=random_state, **params)
    if name == "LightGBM":
        try:
            from lightgbm import LGBMRegressor
            return LGBMRegressor(random_state=random_state, **params)
        except ImportError:  # repli sans dépendance externe
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(max_iter=params.get("n_estimators", 500),
                                                 learning_rate=params.get("learning_rate", 0.05),
                                                 random_state=random_state)
    if name == "MLP":
        mlp = MLPRegressor(random_state=random_state, **params)
        return TransformedTargetRegressor(
            regressor=Pipeline([("scaler", StandardScaler()), ("mlp", mlp)]),
            transformer=StandardScaler())
    raise ValueError(f"Modèle inconnu : {name}")


def make_model(name: str, params: dict | None = None, random_state: int = 42,
               residual: bool = True) -> ResidualRegressor:
    """Modèle prêt à l'emploi (features → prédiction) avec apprentissage résiduel."""
    return ResidualRegressor(make_estimator(name, params, random_state), residual=residual)


def default_params(cfg, name: str) -> dict:
    return {"RandomForest": cfg.rf_params, "LightGBM": cfg.lgbm_params, "MLP": cfg.mlp_params}[name]


def feature_importance(model: ResidualRegressor) -> pd.Series | None:
    """Importance des variables (RF / LightGBM) si disponible."""
    est = model.estimator_
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, float)
        return pd.Series(imp / imp.sum(), index=list(model.feature_columns)).sort_values(ascending=False)
    return None
