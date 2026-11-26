"""Acquisition des données météorologiques horaires.

Source principale : Open-Meteo Historical Weather API (gratuite, sans clé)
    https://open-meteo.com/en/docs/historical-weather-api
Fallback : générateur synthétique physiquement réaliste (si l'API est inaccessible).

Remarque scientifique : Open-Meteo fournit des séries issues de réanalyses
(ERA5 / ERA5-Land, résolution 9–25 km) extraites aux coordonnées des stations,
avec correction d'altitude. Ce sont donc des « pseudo-stations » réalistes ; pour des
observations in situ, voir Meteostat ou le portail Météo-France (cf. README).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR, VARIABLES
from .geo import distance_to_coast, get_stations

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_ELEVATION = "https://api.open-meteo.com/v1/elevation"


# --------------------------------------------------------------------------------------
# Open-Meteo
# --------------------------------------------------------------------------------------
def fetch_open_meteo(stations: pd.DataFrame, start_date: str, end_date: str,
                     batch_size: int = 10, timeout: int = 60, retries: int = 3,
                     pause: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Télécharge les séries horaires pour toutes les stations (requêtes groupées).

    Retourne (observations au format long, stations avec altitude API).
    """
    import requests

    hourly = ",".join(v["api"] for v in VARIABLES.values())
    frames, elevations = [], {}
    for start in range(0, len(stations), batch_size):
        batch = stations.iloc[start:start + batch_size]
        params = {
            "latitude": ",".join(f"{x:.4f}" for x in batch["lat"]),
            "longitude": ",".join(f"{x:.4f}" for x in batch["lon"]),
            "start_date": start_date, "end_date": end_date, "hourly": hourly,
            "wind_speed_unit": "ms", "timezone": "UTC",
        }
        for attempt in range(retries):
            try:
                r = requests.get(OPEN_METEO_ARCHIVE, params=params, timeout=timeout)
                r.raise_for_status()
                payload = r.json()
                break
            except Exception:  # noqa: BLE001 - on retente puis on remonte l'erreur
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt * 2)
        payload = payload if isinstance(payload, list) else [payload]
        for sid, item in zip(batch["station_id"], payload):
            h = item["hourly"]
            df = pd.DataFrame({"time": pd.to_datetime(h["time"])})
            for name, meta in VARIABLES.items():
                df[name] = h.get(meta["api"])
            df["station_id"] = sid
            frames.append(df)
            elevations[sid] = item.get("elevation")
        time.sleep(pause)
    obs = pd.concat(frames, ignore_index=True)
    st = stations.copy()
    st["altitude"] = st["station_id"].map(elevations).fillna(st["altitude"]).astype(float)
    return obs, st


def fetch_open_meteo_elevation(lat, lon, batch_size: int = 100, timeout: int = 30) -> np.ndarray:
    """Altitude (MNT Copernicus 90 m) via l'API Elevation d'Open-Meteo."""
    import requests

    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    out = []
    for s in range(0, len(lat), batch_size):
        params = {"latitude": ",".join(f"{x:.4f}" for x in lat[s:s + batch_size]),
                  "longitude": ",".join(f"{x:.4f}" for x in lon[s:s + batch_size])}
        r = requests.get(OPEN_METEO_ELEVATION, params=params, timeout=timeout)
        r.raise_for_status()
        out.extend(r.json()["elevation"])
        time.sleep(0.2)
    return np.clip(np.asarray(out, float), 0, None)


# --------------------------------------------------------------------------------------
# Générateur synthétique (fallback hors-ligne)
# --------------------------------------------------------------------------------------
def generate_synthetic(stations: pd.DataFrame, start_date: str, end_date: str,
                       seed: int = 42, freq: str = "h",
                       inject_defects: bool = True) -> pd.DataFrame:
    """Simule des séries horaires spatialement cohérentes pour la Bretagne.

    Composantes : cycle saisonnier + cycle diurne (amorti en zone côtière),
    gradient adiabatique (-6.5 °C/km), effet maritime (hiver doux / été frais),
    perturbations synoptiques se déplaçant d'ouest en est, bruit local.
    Des défauts réalistes (trous, doublons, valeurs aberrantes) sont injectés
    pour exercer l'étape de nettoyage.
    """
    rng = np.random.default_rng(seed)
    times = pd.date_range(start_date, pd.Timestamp(end_date) + pd.Timedelta(hours=23), freq=freq)
    T, N = len(times), len(stations)
    lat = stations["lat"].to_numpy()
    lon = stations["lon"].to_numpy()
    alt = stations["altitude"].to_numpy(float)
    dc = stations["dist_coast"].to_numpy() if "dist_coast" in stations else distance_to_coast(lat, lon)
    cont = 1 - np.exp(-dc / 20.0)                      # indice de continentalité [0, 1]

    doy = times.dayofyear.to_numpy()[:, None]
    hour = times.hour.to_numpy()[:, None]
    season = np.cos(2 * np.pi * (doy - 200) / 365.25)  # +1 fin juillet, -1 fin janvier
    t_hours = np.arange(T)[:, None]

    # Perturbations synoptiques : superposition d'ondes se déplaçant vers l'est (~40 km/h)
    x_km = (lon + 3.0) * 74.0
    y_km = (lat - 48.0) * 111.0
    synoptic = np.zeros((T, N))
    pres_wave = np.zeros((T, N))
    for _ in range(6):
        wl = rng.uniform(600, 1500)                     # longueur d'onde (km)
        speed = rng.uniform(25, 55)                     # km/h
        angle = rng.uniform(-0.5, 0.5)                  # direction (rad, ~ ouest→est)
        phase = rng.uniform(0, 2 * np.pi)
        amp_mod = 1 + 0.5 * np.sin(2 * np.pi * t_hours / rng.uniform(300, 900) + rng.uniform(0, 6))
        proj = x_km * np.cos(angle) + y_km * np.sin(angle)
        arg = 2 * np.pi * (proj[None, :] - speed * t_hours) / wl + phase
        synoptic += amp_mod * np.sin(arg)
        pres_wave += amp_mod * np.cos(arg)
    synoptic /= np.sqrt(6)
    pres_wave /= np.sqrt(6)

    # Anomalie régionale lente (AR(1) journalier interpolé à l'heure)
    n_days = T // 24 + 2
    ar = np.zeros(n_days)
    for i in range(1, n_days):
        ar[i] = 0.85 * ar[i - 1] + rng.normal(0, 1.0)
    regional = np.interp(np.arange(T) / 24.0, np.arange(n_days), ar)[:, None]

    # Couverture nuageuse (0..1) : corrélée aux perturbations, réduit l'amplitude diurne
    cloud = 1 / (1 + np.exp(-(1.2 * synoptic + 0.3 * regional)))

    # --- Température ---
    t_mean = 11.8 + 5.0 * season * (0.6 + 0.6 * cont)            # amplitude annuelle ↑ à l'intérieur
    t_mean += 0.8 * (1 - cont) * (season < 0)                     # hiver doux sur la côte
    diurnal_amp = (2.0 + 4.5 * cont) * (1 + 0.35 * season) * (1.25 - 0.8 * cloud)
    diurnal = diurnal_amp * np.cos(2 * np.pi * (hour - 15) / 24)
    lapse = -0.0065 * alt
    temp = t_mean + diurnal + lapse + 2.2 * synoptic + 1.4 * regional
    temp += rng.normal(0, 0.35, size=(T, N))
    temp += rng.normal(0, 0.4, size=N)                             # biais micro-local

    # --- Humidité relative ---
    rh = 82 - 2.2 * (temp - t_mean) - 6 * cont + 12 * (cloud - 0.5) + 4 * season * cont
    rh += rng.normal(0, 3.0, size=(T, N))
    rh = np.clip(rh, 25, 100)

    # --- Vent ---
    wind_base = 4.5 + 3.5 * (1 - cont) + 0.004 * alt
    wind = wind_base * (0.55 + 0.9 * cloud) * (1 + 0.15 * np.cos(2 * np.pi * (hour - 14) / 24))
    wind *= 1 + 0.25 * np.abs(synoptic)
    wind = np.clip(wind + rng.gamma(2.0, 0.45, size=(T, N)) - 0.9, 0, None)

    # --- Pression (niveau station) ---
    p_msl = 1015 + 9.0 * pres_wave + 4 * regional - 1.5 * season
    pressure = p_msl * np.exp(-alt / 8434.0) + rng.normal(0, 0.25, size=(T, N))

    data = {"temperature": temp, "humidity": rh, "wind_speed": wind, "pressure": pressure}
    obs = pd.DataFrame({
        "time": np.repeat(times.to_numpy(), N),
        "station_id": np.tile(stations["station_id"].to_numpy(), T),
        **{k: v.ravel() for k, v in data.items()},
    })

    if inject_defects:
        obs = _inject_defects(obs, rng)
    return obs


def _inject_defects(obs: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Ajoute trous, pannes longues, valeurs aberrantes et doublons."""
    obs = obs.copy()
    n = len(obs)
    for var in ("temperature", "humidity", "wind_speed", "pressure"):
        obs.loc[rng.choice(n, int(0.01 * n), replace=False), var] = np.nan    # 1 % de trous
        idx = rng.choice(n, 15, replace=False)                                 # aberrations
        obs.loc[idx, var] = obs.loc[idx, var] + rng.choice([-1, 1], 15) * {
            "temperature": 40, "humidity": 150, "wind_speed": 80, "pressure": 300}[var]
    # Panne longue (une semaine) sur deux stations
    for sid in rng.choice(obs["station_id"].unique(), 2, replace=False):
        times = obs["time"].unique()
        t0 = rng.integers(0, len(times) - 24 * 7)
        mask = (obs["station_id"] == sid) & obs["time"].between(times[t0], times[t0 + 24 * 7])
        obs.loc[mask, ["temperature", "humidity", "wind_speed", "pressure"]] = np.nan
    dup = obs.sample(200, random_state=1)
    return pd.concat([obs, dup], ignore_index=True)


# --------------------------------------------------------------------------------------
# Point d'entrée
# --------------------------------------------------------------------------------------
def load_raw_data(start_date: str, end_date: str, source: str = "auto",
                  cache_dir: Path = RAW_DIR, use_cache: bool = True,
                  verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Charge les données brutes (cache → API → fallback synthétique).

    Retourne (observations, stations, source_effective).
    """
    stations = get_stations()
    tag = f"{start_date}_{end_date}"
    cache_obs = Path(cache_dir) / f"observations_raw_{tag}.parquet"
    cache_st = Path(cache_dir) / f"stations_{tag}.csv"

    if use_cache and source in ("auto", "open-meteo") and cache_obs.exists() and cache_st.exists():
        if verbose:
            print(f"[data] Cache trouvé : {cache_obs.name}")
        return pd.read_parquet(cache_obs), pd.read_csv(cache_st), "open-meteo (cache)"

    if source in ("auto", "open-meteo"):
        try:
            if verbose:
                print(f"[data] Téléchargement Open-Meteo ({len(stations)} stations, {start_date} → {end_date})…")
            obs, stations_api = fetch_open_meteo(stations, start_date, end_date)
            obs.to_parquet(cache_obs, index=False)
            stations_api.to_csv(cache_st, index=False)
            if verbose:
                print(f"[data] OK : {len(obs):,} lignes sauvegardées dans data/raw/")
            return obs, stations_api, "open-meteo"
        except Exception as exc:  # noqa: BLE001
            if source == "open-meteo":
                raise
            if verbose:
                print(f"[data] API indisponible ({type(exc).__name__}: {str(exc)[:120]}) "
                      "→ fallback synthétique réaliste.")

    obs = generate_synthetic(stations, start_date, end_date)
    return obs, stations, "synthetic"
