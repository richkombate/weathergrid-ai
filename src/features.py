"""Ingénierie des variables spatio-temporelles (sans fuite de données).

Principe anti-fuite : les variables de voisinage d'un point cible sont toujours
calculées à partir d'un ensemble de stations « candidates » explicitement fourni.
- Lignes d'entraînement : candidates = stations d'entraînement, station cible exclue.
- Lignes de test        : candidates = stations d'entraînement uniquement.
Les stations masquées ne contribuent donc jamais aux entrées du modèle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .geo import distance_matrix

STATIC_FEATURES = ["lat", "lon", "altitude", "dist_coast"]
TIME_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
NEIGHBOR_FEATURES = ["nb_idw", "nb_mean", "nb_std", "nb_nearest", "nb_d1", "nb_dmean",
                     "nb_alt_diff", "nb_dc_diff", "nb_count"]
FEATURE_COLUMNS = STATIC_FEATURES + TIME_FEATURES + NEIGHBOR_FEATURES


def time_features(times) -> pd.DataFrame:
    """Encodage cyclique sin/cos de l'heure et du jour de l'année."""
    t = pd.DatetimeIndex(times)
    h = t.hour.to_numpy() + t.minute.to_numpy() / 60.0
    d = t.dayofyear.to_numpy()
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "doy_sin": np.sin(2 * np.pi * d / 365.25), "doy_cos": np.cos(2 * np.pi * d / 365.25),
    }, index=t)


def neighbor_features(target: pd.DataFrame, candidates: pd.DataFrame, values: np.ndarray,
                      k: int = 6, power: float = 2.0, exclude_same_id: bool = True) -> dict:
    """Variables de voisinage vectorisées.

    Parameters
    ----------
    target : DataFrame (P lignes) avec lat, lon, altitude, dist_coast [, station_id]
    candidates : DataFrame (m stations) avec lat, lon, altitude, dist_coast, station_id
    values : array (T, m) des mesures des candidates (NaN autorisés)
    k : nombre de voisines valides retenues à chaque instant

    Returns
    -------
    dict {nom_feature: array (T, P)}
    """
    values = np.atleast_2d(np.asarray(values, float))
    D = distance_matrix(target["lat"], target["lon"], candidates["lat"], candidates["lon"])
    if exclude_same_id and "station_id" in target and "station_id" in candidates:
        same = target["station_id"].to_numpy()[:, None] == candidates["station_id"].to_numpy()[None, :]
        D = np.where(same, np.inf, D)
    order = np.argsort(D, axis=1)                                   # (P, m)
    d_ord = np.take_along_axis(D, order, axis=1)                    # (P, m)
    v_ord = values[:, order]                                        # (T, P, m)
    valid = ~np.isnan(v_ord) & np.isfinite(d_ord)[None, :, :]
    rank = np.cumsum(valid, axis=2)
    sel = valid & (rank <= k)
    cnt = sel.sum(axis=2).astype(float)

    d_safe = np.maximum(d_ord, 1e-3)[None, :, :]
    w = np.where(sel, 1.0 / d_safe ** power, 0.0)
    wsum = w.sum(axis=2)
    wsum_safe = np.where(wsum > 0, wsum, np.nan)
    v0 = np.where(sel, v_ord, 0.0)

    alt_c = candidates["altitude"].to_numpy(float)[order][None, :, :]
    dc_c = candidates["dist_coast"].to_numpy(float)[order][None, :, :]
    cnt_safe = np.where(cnt > 0, cnt, np.nan)
    mean = v0.sum(axis=2) / cnt_safe
    var = np.where(sel, (v_ord - mean[..., None]) ** 2, 0.0).sum(axis=2) / cnt_safe
    first = np.argmax(sel, axis=2)
    nearest = np.take_along_axis(v_ord, first[..., None], axis=2)[..., 0]
    nearest = np.where(cnt > 0, nearest, np.nan)
    d1 = np.take_along_axis(np.broadcast_to(d_ord, v_ord.shape), first[..., None], axis=2)[..., 0]
    dmean = np.where(sel, np.broadcast_to(d_ord, v_ord.shape), 0.0).sum(axis=2) / cnt_safe

    return {
        "nb_idw": (w * v0).sum(axis=2) / wsum_safe,
        "nb_mean": mean,
        "nb_std": np.sqrt(var),
        "nb_nearest": nearest,
        "nb_d1": np.where(cnt > 0, d1, np.nan),
        "nb_dmean": dmean,
        "nb_alt_diff": target["altitude"].to_numpy(float)[None, :] - (w * alt_c).sum(axis=2) / wsum_safe,
        "nb_dc_diff": target["dist_coast"].to_numpy(float)[None, :] - (w * dc_c).sum(axis=2) / wsum_safe,
        "nb_count": cnt,
    }


def _assemble(times, target: pd.DataFrame, feats: dict, y: np.ndarray | None) -> pd.DataFrame:
    T, P = len(times), len(target)
    out = pd.DataFrame({
        "time": np.repeat(pd.DatetimeIndex(times).to_numpy(), P),
        "station_id": np.tile(target["station_id"].to_numpy(), T) if "station_id" in target
        else np.tile(np.arange(P), T),
    })
    for c in STATIC_FEATURES:
        out[c] = np.tile(target[c].to_numpy(float), T)
    tf = time_features(times)
    for c in TIME_FEATURES:
        out[c] = np.repeat(tf[c].to_numpy(), P)
    for c in NEIGHBOR_FEATURES:
        out[c] = feats[c].ravel()
    if y is not None:
        out["y"] = y.ravel()
    return out


def build_feature_table(wide: pd.DataFrame, stations: pd.DataFrame, target_ids, candidate_ids,
                        k: int = 6, power: float = 2.0, drop_na: bool = True) -> pd.DataFrame:
    """Table (time × station cible) de features + cible y.

    wide : DataFrame (time × station_id) de la variable cible (données nettoyées).
    """
    st = stations.set_index("station_id")
    target = st.loc[list(target_ids)].reset_index()
    cands = st.loc[list(candidate_ids)].reset_index()
    parts = []
    for s in range(0, len(wide), 1500):          # par blocs temporels (mémoire maîtrisée)
        w = wide.iloc[s:s + 1500]
        feats = neighbor_features(target, cands, w[cands["station_id"]].to_numpy(float),
                                  k=k, power=power)
        parts.append(_assemble(w.index, target, feats, w[target["station_id"]].to_numpy(float)))
    df = pd.concat(parts, ignore_index=True)
    if drop_na:
        df = df.dropna(subset=["y", "nb_idw"]).reset_index(drop=True)
    return df


def build_train_test(wide: pd.DataFrame, stations: pd.DataFrame, train_ids, test_ids,
                     k: int = 6, power: float = 2.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jeux d'entraînement / test sans fuite spatiale (cf. docstring du module)."""
    train_ids, test_ids = list(train_ids), list(test_ids)
    assert not set(train_ids) & set(test_ids), "Fuite : une station est à la fois en train et en test"
    train = build_feature_table(wide, stations, train_ids, train_ids, k, power)
    test = build_feature_table(wide, stations, test_ids, train_ids, k, power)
    return train, test


def grid_feature_table(grid: pd.DataFrame, stations: pd.DataFrame, station_values: pd.Series,
                       time, k: int = 6, power: float = 2.0) -> pd.DataFrame:
    """Features pour tous les points de grille à un instant donné.

    station_values : Series indexée par station_id (valeurs observées à cet instant).
    """
    vals = station_values.dropna()
    cands = stations.set_index("station_id").loc[vals.index].reset_index()
    target = grid[STATIC_FEATURES].copy()
    feats = neighbor_features(target, cands, vals.to_numpy(float)[None, :], k=k, power=power,
                              exclude_same_id=False)
    return _assemble(pd.DatetimeIndex([pd.Timestamp(time)]), target, feats, None)
