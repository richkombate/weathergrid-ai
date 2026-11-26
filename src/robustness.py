"""Tests de robustesse : bruit, capteurs défaillants, cohérence physique, passage à l'échelle."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import MAX_SPATIAL_GRADIENT, VARIABLES
from .features import build_feature_table
from .geo import distance_matrix, grid_to_2d
from .models import idw_predict, kriging_predict_series


def corrupt_inputs(wide: pd.DataFrame, station_ids, kind: str = "gaussian", sigma: float = 1.0,
                   offset: float = 15.0, prob: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Perturbe les mesures de certaines stations (entrées des modèles).

    kind = "gaussian" : bruit N(0, sigma²) ajouté
           "offset"   : capteur défaillant (biais constant `offset`)
           "spikes"   : panne intermittente (± `offset` sur une fraction `prob` des instants)
    """
    out = wide.copy()
    rng = np.random.default_rng(seed)
    cols = list(station_ids)
    if kind == "gaussian":
        out[cols] = out[cols] + rng.normal(0, sigma, size=out[cols].shape)
    elif kind == "offset":
        out[cols] = out[cols] + offset
    elif kind == "spikes":
        hit = rng.random(out[cols].shape) < prob
        sign = rng.choice([-1.0, 1.0], size=hit.shape)
        out[cols] = out[cols] + np.where(hit, sign * offset, 0.0)
    else:
        raise ValueError(kind)
    return out


def evaluate_with_corrupted_inputs(wide_clean, wide_corrupt, stations, train_ids, test_ids,
                                   fitted_models: dict, cfg, kriging_times=None,
                                   variogram: str = "spherical") -> pd.DataFrame:
    """Évalue des modèles déjà entraînés quand les stations d'entrée sont perturbées.

    La vérité terrain (stations masquées) reste la donnée propre.
    """
    st = stations.set_index("station_id")
    tr, te = list(train_ids), list(test_ids)
    # Features construites sur les entrées corrompues, cible = valeurs propres
    w_mix = wide_corrupt.copy()
    w_mix[te] = wide_clean[te]
    test_df = build_feature_table(w_mix, stations, te, tr, cfg.k_neighbors, cfg.idw_power)
    preds = test_df[["time", "station_id", "y"]].rename(columns={"y": "y_true"})
    V = wide_corrupt[tr].to_numpy(float)
    src, dst = st.loc[tr], st.loc[te]
    P = idw_predict(src["lat"], src["lon"], V, dst["lat"], dst["lon"], cfg.idw_power)
    idw_long = pd.DataFrame({"time": np.repeat(wide_corrupt.index.to_numpy(), len(te)),
                             "station_id": np.tile(te, len(wide_corrupt)), "IDW": P.ravel()})
    preds = preds.merge(idw_long, on=["time", "station_id"])
    if kriging_times is not None:
        kt = wide_corrupt.index.intersection(kriging_times)
        K, _ = kriging_predict_series(src["lat"], src["lon"], wide_corrupt.loc[kt, tr].to_numpy(float),
                                      dst["lat"], dst["lon"], variogram)
        kl = pd.DataFrame({"time": np.repeat(kt.to_numpy(), len(te)),
                           "station_id": np.tile(te, len(kt)), "Krigeage": K.ravel()})
        preds = preds.merge(kl, on=["time", "station_id"], how="left")
    for name, model in fitted_models.items():
        preds[name] = model.predict(test_df)
    return preds


def physical_coherence_report(grid: pd.DataFrame, predictions: dict, variable: str,
                              resolution_deg: float) -> pd.DataFrame:
    """Contrôle automatique de cohérence physique d'une carte interpolée.

    predictions : {modele: vecteur de prédictions sur les points terre de la grille}
    Vérifie : NaN/Inf, bornes physiques, gradient maximal entre mailles voisines
    (pour la pression : gradient de la pression réduite au niveau de la mer).
    Le critère de gradient porte sur le 99e centile (robuste à une maille isolée).
    """
    lo, hi = VARIABLES[variable]["bounds"]
    gmax = MAX_SPATIAL_GRADIENT[variable]
    rows = []
    for name, p in predictions.items():
        p = np.asarray(p, float)
        # La pression station suit le relief (≈ -0,12 hPa/m) : le gradient est contrôlé
        # sur la pression ramenée au niveau de la mer (loi hypsométrique simplifiée).
        field = p * np.exp(grid["altitude"].to_numpy(float) / 8434.0) if variable == "pressure" else p
        Z = grid_to_2d(grid, field)
        res_y = resolution_deg * 111.2
        res_x = resolution_deg * 111.2 * np.cos(np.radians(grid["lat"].mean()))
        gy = np.abs(np.diff(Z, axis=0)) / res_y
        gx = np.abs(np.diff(Z, axis=1)) / res_x
        g = np.concatenate([gx.ravel(), gy.ravel()])
        g = g[np.isfinite(g)]
        g_max = float(g.max()) if g.size else 0.0
        g_p99 = float(np.percentile(g, 99)) if g.size else 0.0
        n_nonfinite = int((~np.isfinite(p)).sum())
        n_oob = int(((p < lo) | (p > hi)).sum())
        rows.append({"modele": name, "min": np.nanmin(p), "max": np.nanmax(p),
                     "nan_inf": n_nonfinite, "hors_bornes": n_oob,
                     "gradient_p99_par_km": g_p99, "gradient_max_par_km": g_max,
                     "OK_finitude": n_nonfinite == 0, "OK_bornes": n_oob == 0,
                     "OK_gradient": bool(g_p99 <= gmax)})
    return pd.DataFrame(rows).set_index("modele")


def apply_physical_bounds(values, variable: str) -> np.ndarray:
    """Post-traitement : projection dans les bornes physiques (ex. HR ∈ [0, 100])."""
    lo, hi = VARIABLES[variable]["bounds"]
    return np.clip(np.asarray(values, float), lo, hi)


def nearest_station(stations: pd.DataFrame, of_id: str, among) -> str:
    """Station de `among` la plus proche de `of_id` (pour simuler un capteur voisin défaillant)."""
    st = stations.set_index("station_id")
    among = list(among)
    d = distance_matrix([st.loc[of_id, "lat"]], [st.loc[of_id, "lon"]],
                        st.loc[among, "lat"], st.loc[among, "lon"])[0]
    return among[int(np.argmin(d))]


def time_it(func, *args, repeat: int = 1, **kwargs):
    """Chronomètre une fonction (meilleur temps sur `repeat` exécutions)."""
    best, out = np.inf, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = func(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return best, out
