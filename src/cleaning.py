"""Nettoyage et contrôle qualité des observations (wrangling & cleaning)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import VARIABLES
from .geo import distance_matrix

# Seuils de saut temporel maximal entre deux heures consécutives
MAX_STEP = {"temperature": 8.0, "humidity": 40.0, "wind_speed": 15.0, "pressure": 6.0}


def to_wide(obs: pd.DataFrame, var: str, station_ids=None) -> pd.DataFrame:
    """Format large : index = time, colonnes = stations."""
    wide = obs.pivot_table(index="time", columns="station_id", values=var, aggfunc="mean")
    if station_ids is not None:
        wide = wide.reindex(columns=list(station_ids))
    return wide


def spatial_consistency_flags(wide: pd.DataFrame, stations: pd.DataFrame, k: int = 6,
                              z_thresh: float = 6.0) -> pd.DataFrame:
    """Contrôle de cohérence spatiale (type « buddy check »).

    Chaque valeur est comparée à l'estimation IDW de ses k voisines ; on signale les
    écarts dont le z-score robuste (médiane/MAD par station) dépasse le seuil.
    """
    st = stations.set_index("station_id").loc[wide.columns]
    D = distance_matrix(st["lat"], st["lon"])
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    V = wide.to_numpy(float)
    W = 1.0 / D[np.arange(len(D))[:, None], nn] ** 2
    neigh = V[:, nn]                                         # (T, N, k)
    w = np.where(np.isnan(neigh), 0.0, W[None, :, :])
    est = np.nansum(np.nan_to_num(neigh) * w, axis=2) / np.where(w.sum(2) > 0, w.sum(2), np.nan)
    resid = V - est
    med = np.nanmedian(resid, axis=0)
    mad = np.nanmedian(np.abs(resid - med), axis=0) * 1.4826 + 1e-6
    z = (resid - med) / mad
    return pd.DataFrame(np.abs(z) > z_thresh, index=wide.index, columns=wide.columns)


def clean_observations(obs: pd.DataFrame, stations: pd.DataFrame, freq: str = "h",
                       interp_limit: int = 3, spatial_check: bool = True,
                       verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipeline de nettoyage complet.

    1. Typage + suppression des doublons (station, heure)
    2. Ré-indexation sur une grille horaire complète
    3. Filtre des bornes physiques
    4. Filtre des sauts temporels aberrants
    5. Contrôle de cohérence spatiale (buddy check)
    6. Comblement des petits trous (interpolation linéaire ≤ interp_limit h)

    Retourne (observations propres au format long, rapport de nettoyage).
    """
    df = obs.copy()
    df["time"] = pd.to_datetime(df["time"], utc=False).dt.tz_localize(None).dt.floor(freq)
    df["station_id"] = df["station_id"].astype(str)
    variables = [v for v in VARIABLES if v in df.columns]
    for v in variables:
        df[v] = pd.to_numeric(df[v], errors="coerce")

    report = {"lignes_brutes": len(df)}
    n_before = len(df)
    df = df.drop_duplicates(subset=["station_id", "time"], keep="first")
    report["doublons_supprimes"] = n_before - len(df)

    full_time = pd.date_range(df["time"].min(), df["time"].max(), freq=freq)
    sids = stations["station_id"].tolist()
    idx = pd.MultiIndex.from_product([full_time, sids], names=["time", "station_id"])
    df = df.set_index(["time", "station_id"]).reindex(idx)
    report["lignes_grille_complete"] = len(df)

    rows = []
    for v in variables:
        r = {"variable": v, "manquants_initiaux": int(df[v].isna().sum())}
        lo, hi = VARIABLES[v]["bounds"]
        bad = (df[v] < lo) | (df[v] > hi)
        r["hors_bornes_physiques"] = int(bad.sum())
        df.loc[bad, v] = np.nan

        wide = df[v].unstack("station_id")[sids]
        step = wide.diff().abs()
        spikes = (step > MAX_STEP[v]) & (wide.diff(-1).abs() > MAX_STEP[v])
        r["pics_temporels"] = int(spikes.to_numpy().sum())
        wide = wide.mask(spikes)

        if spatial_check:
            flags = spatial_consistency_flags(wide, stations)
            r["incoherences_spatiales"] = int(flags.to_numpy().sum())
            wide = wide.mask(flags)
        else:
            r["incoherences_spatiales"] = 0

        n_nan = int(wide.isna().to_numpy().sum())
        wide = wide.interpolate(method="linear", limit=interp_limit, limit_area="inside")
        r["valeurs_comblees"] = n_nan - int(wide.isna().to_numpy().sum())
        r["manquants_finaux"] = int(wide.isna().to_numpy().sum())
        r["taux_manquants_final_%"] = round(100 * r["manquants_finaux"] / wide.size, 3)
        df[v] = wide.stack(future_stack=True).reindex(df.index)
        rows.append(r)

    clean = df.reset_index()
    if "humidity" in clean:
        clean["humidity"] = clean["humidity"].clip(0, 100)
    report_df = pd.DataFrame(rows).set_index("variable")
    if verbose:
        print(f"[clean] {report['lignes_brutes']:,} lignes brutes, "
              f"{report['doublons_supprimes']} doublons supprimés, "
              f"grille complète {report['lignes_grille_complete']:,} lignes.")
    report_df.attrs.update(report)
    return clean, report_df
