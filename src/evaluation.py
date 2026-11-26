"""Métriques, schémas de validation (spatiale, temporelle) et exécution des benchmarks."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .features import build_train_test
from .models import (ML_MODELS, default_params, idw_predict, kriging_predict_series,
                     make_model)


# --------------------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------------------
def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def compute_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p),
            "Biais": float(np.mean(p - y)), "N": int(m.sum())}


def metrics_table(preds: pd.DataFrame, models, by: str | list | None = None,
                  common: bool = False) -> pd.DataFrame:
    """Tableau de métriques par modèle (et éventuellement par groupe).

    common=True : restreint l'évaluation aux lignes où tous les modèles ont une
    prédiction (comparaison strictement à périmètre égal).
    """
    models = [m for m in models if m in preds]
    if common:
        preds = preds[np.isfinite(preds[models]).all(axis=1)]
    rows = []
    groups = [((), preds)] if by is None else preds.groupby(by)
    for key, g in groups:
        for m in models:
            if m in g:
                r = compute_metrics(g["y_true"], g[m])
                r["modele"] = m
                if by is not None:
                    keys = key if isinstance(key, tuple) else (key,)
                    for b, kv in zip([by] if isinstance(by, str) else by, keys):
                        r[b] = kv
                rows.append(r)
    out = pd.DataFrame(rows)
    idx = ["modele"] if by is None else ([by] if isinstance(by, str) else list(by)) + ["modele"]
    return out.set_index(idx)


# --------------------------------------------------------------------------------------
# Schémas de validation
# --------------------------------------------------------------------------------------
def spatial_folds(stations: pd.DataFrame, n_folds: int = 5, method: str = "random",
                  seed: int = 42) -> list[tuple[list, list]]:
    """Partition des stations en plis.

    method = "random"  : K-Fold aléatoire par station (≈ 1/n_folds des stations masquées)
             "cluster" : blocs géographiques (K-Means sur lat/lon) — plus exigeant
             "loso"    : Leave-One-Station-Out
    """
    ids = stations["station_id"].to_numpy()
    if method == "loso":
        return [([s for s in ids if s != t], [t]) for t in ids]
    if method == "cluster":
        labels = KMeans(n_clusters=n_folds, n_init=10, random_state=seed).fit_predict(
            stations[["lat", "lon"]].to_numpy())
    else:
        rng = np.random.default_rng(seed)
        labels = np.empty(len(ids), int)
        labels[rng.permutation(len(ids))] = np.arange(len(ids)) % n_folds
    return [(list(ids[labels != f]), list(ids[labels == f])) for f in range(n_folds)]


def random_station_mask(stations: pd.DataFrame, rate: float, seed: int = 0):
    """Masque aléatoirement une fraction `rate` des stations (test)."""
    ids = stations["station_id"].to_numpy()
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(rate * len(ids))))
    test = list(rng.choice(ids, n_test, replace=False))
    return [s for s in ids if s not in test], test


def blocked_time_blocks(times: pd.DatetimeIndex, n_blocks: int = 4, gap_hours: int = 48):
    """Découpe temporelle en blocs contigus avec zone tampon (anti-fuite temporelle).

    Retourne une liste de (masque_train, masque_test) booléens sur `times`.
    """
    times = pd.DatetimeIndex(times)
    edges = np.linspace(0, len(times), n_blocks + 1).astype(int)
    out = []
    for b in range(n_blocks):
        t0, t1 = times[edges[b]], times[edges[b + 1] - 1]
        test = (times >= t0) & (times <= t1)
        gap = pd.Timedelta(hours=gap_hours)
        train = (times < t0 - gap) | (times > t1 + gap)
        out.append((train, test))
    return out


# --------------------------------------------------------------------------------------
# Évaluation d'un pli
# --------------------------------------------------------------------------------------
def evaluate_fold(wide: pd.DataFrame, stations: pd.DataFrame, train_ids, test_ids, cfg,
                  models=("IDW", "Krigeage", "RandomForest", "LightGBM", "MLP"),
                  train_times=None, test_times=None, kriging_times=None,
                  model_params: dict | None = None, residual: bool = True,
                  return_models: bool = False):
    """Entraîne/évalue tous les modèles sur un pli spatial (et temporel optionnel).

    - wide : DataFrame (time × station) de la variable cible
    - train_times / test_times : sous-ensembles d'instants (validation temporelle)
    - kriging_times : sous-ensemble d'instants de test pour le krigeage (coûteux)

    Retourne (prédictions longues, timings[, modèles entraînés]).
    """
    model_params = model_params or {}
    st = stations.set_index("station_id")
    w_train = wide if train_times is None else wide.loc[train_times]
    w_test = wide if test_times is None else wide.loc[test_times]
    tr_ids, te_ids = list(train_ids), list(test_ids)

    # Les features de test n'utilisent que les stations d'entraînement (anti-fuite)
    train_df, _ = build_train_test(w_train, stations, tr_ids, te_ids, cfg.k_neighbors, cfg.idw_power)
    _, test_df = build_train_test(w_test, stations, tr_ids, te_ids, cfg.k_neighbors, cfg.idw_power)
    preds = test_df[["time", "station_id", "y"]].rename(columns={"y": "y_true"}).copy()
    timings, fitted = {}, {}

    src = st.loc[tr_ids]
    dst = st.loc[te_ids]
    V_test = w_test[tr_ids].to_numpy(float)

    if "IDW" in models:
        t0 = time.perf_counter()
        P = idw_predict(src["lat"], src["lon"], V_test, dst["lat"], dst["lon"],
                        power=model_params.get("IDW", {}).get("power", cfg.idw_power))
        timings["IDW"] = {"fit_s": 0.0, "predict_s": time.perf_counter() - t0}
        preds = preds.merge(_wide_to_long(P, w_test.index, te_ids, "IDW"), on=["time", "station_id"])

    if "Krigeage" in models:
        kt = w_test.index if kriging_times is None else w_test.index.intersection(kriging_times)
        t0 = time.perf_counter()
        P, S = kriging_predict_series(src["lat"], src["lon"], w_test.loc[kt, tr_ids].to_numpy(float),
                                      dst["lat"], dst["lon"],
                                      model_params.get("Krigeage", {}).get("variogram_model",
                                                                           cfg.kriging_variogram))
        timings["Krigeage"] = {"fit_s": 0.0, "predict_s": time.perf_counter() - t0}
        kp = _wide_to_long(P, kt, te_ids, "Krigeage").merge(
            _wide_to_long(S, kt, te_ids, "Krigeage_var"), on=["time", "station_id"])
        preds = preds.merge(kp, on=["time", "station_id"], how="left")

    for name in [m for m in models if m in ML_MODELS]:
        params = {**default_params(cfg, name), **model_params.get(name, {})}
        model = make_model(name, params, cfg.random_state, residual=residual)
        t0 = time.perf_counter()
        model.fit(train_df, train_df["y"])
        t1 = time.perf_counter()
        preds[name] = model.predict(test_df)
        timings[name] = {"fit_s": t1 - t0, "predict_s": time.perf_counter() - t1}
        if return_models:
            fitted[name] = model

    preds = preds.merge(stations[["station_id", "lat", "lon", "altitude", "dist_coast"]],
                        on="station_id", how="left")
    return (preds, timings, fitted) if return_models else (preds, timings)


def _wide_to_long(P: np.ndarray, times, ids, name: str) -> pd.DataFrame:
    return pd.DataFrame({"time": np.repeat(pd.DatetimeIndex(times).to_numpy(), len(ids)),
                         "station_id": np.tile(np.asarray(ids), len(times)),
                         name: np.asarray(P).ravel()})


def run_spatial_cv(wide, stations, cfg, folds, models=("IDW", "Krigeage", "RandomForest",
                                                         "LightGBM", "MLP"),
                   kriging_times=None, verbose: bool = True, **kw):
    """Validation croisée spatiale complète. Retourne (prédictions, timings par pli)."""
    all_preds, all_t = [], []
    for i, (tr, te) in enumerate(folds):
        t0 = time.perf_counter()
        p, t = evaluate_fold(wide, stations, tr, te, cfg, models, kriging_times=kriging_times, **kw)
        p["fold"] = i
        all_preds.append(p)
        for m, d in t.items():
            all_t.append({"fold": i, "modele": m, **d})
        if verbose:
            print(f"  pli {i + 1}/{len(folds)} — {len(te)} station(s) masquée(s) — "
                  f"{time.perf_counter() - t0:.1f} s")
    return pd.concat(all_preds, ignore_index=True), pd.DataFrame(all_t)
