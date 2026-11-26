"""Outils géographiques : réseau de stations, distances, trait de côte, relief, grille.

Le trait de côte breton est approximé par une polyligne (≈ 50 points) afin de rester
100 % autonome (aucun téléchargement de shapefile requis). Pour une précision
supérieure, on peut remplacer COASTLINE par le trait de côte Natural Earth 1:10m.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from .config import GRID_BOUNDS

EARTH_RADIUS_KM = 6371.0088

# --------------------------------------------------------------------------------------
# Réseau de stations (sites d'observation réels de Bretagne / Ouest, coordonnées et
# altitudes approximatives). L'altitude est remplacée par celle renvoyée par l'API
# Open-Meteo lorsque les données réelles sont téléchargées.
# --------------------------------------------------------------------------------------
STATIONS = [
    # id, nom, lat, lon, altitude (m)
    ("BRE", "Brest-Guipavas", 48.444, -4.412, 94),
    ("REN", "Rennes-Saint-Jacques", 48.069, -1.734, 36),
    ("LOR", "Lorient-Lann-Bihoué", 47.760, -3.440, 42),
    ("QUI", "Quimper-Pluguffan", 47.975, -4.168, 92),
    ("DIN", "Dinard-Pleurtuit", 48.585, -2.077, 58),
    ("STB", "Saint-Brieuc-Trémuson", 48.536, -2.854, 136),
    ("VAN", "Vannes-Séné", 47.604, -2.714, 3),
    ("PLM", "Ploumanac'h", 48.826, -3.473, 55),
    ("BEL", "Belle-Île-Le Talut", 47.294, -3.218, 34),
    ("OUE", "Ouessant-Stiff", 48.474, -5.058, 64),
    ("RAZ", "Pointe du Raz", 48.040, -4.735, 63),
    ("LDV", "Landivisiau", 48.530, -4.152, 108),
    ("MOR", "Morlaix-Ploujean", 48.603, -3.820, 85),
    ("LAN", "Lannion-Servel", 48.758, -3.475, 87),
    ("PON", "Pontivy", 48.065, -2.925, 130),
    ("LOU", "Loudéac", 48.180, -2.750, 150),
    ("ROS", "Rostrenen", 48.235, -3.315, 250),
    ("CAR", "Carhaix", 48.276, -3.574, 140),
    ("FOU", "Fougères", 48.353, -1.200, 130),
    ("VIT", "Vitré", 48.124, -1.209, 90),
    ("RED", "Redon", 47.651, -2.085, 20),
    ("PLO", "Ploërmel", 47.932, -2.398, 95),
    ("CHL", "Châteaulin", 48.196, -4.090, 30),
    ("SML", "Saint-Malo", 48.638, -2.005, 25),
    ("CES", "Cesson-Sévigné", 48.121, -1.603, 40),
    ("GUI", "Guingamp", 48.562, -3.150, 80),
    ("DNN", "Dinan", 48.455, -2.047, 80),
    ("QPL", "Quimperlé", 47.872, -3.549, 40),
    ("CON", "Concarneau", 47.875, -3.918, 10),
    ("BRH", "Île de Bréhat", 48.855, -3.003, 25),
    ("CRO", "Crozon-Lanvéoc", 48.283, -4.442, 85),
    ("JOS", "Josselin", 47.954, -2.547, 60),
    ("AUR", "Auray", 47.667, -2.983, 30),
    ("SPL", "Saint-Pol-de-Léon", 48.684, -3.986, 30),
    ("ARR", "Monts d'Arrée (Brennilis)", 48.357, -3.851, 250),
    ("MUR", "Mûr-de-Bretagne", 48.200, -3.000, 210),
    ("BAI", "Bain-de-Bretagne", 47.844, -1.682, 70),
    ("SNZ", "Saint-Nazaire-Montoir", 47.312, -2.149, 3),
    ("GOU", "Gourin (Montagnes Noires)", 48.140, -3.605, 160),
]


def get_stations() -> pd.DataFrame:
    """Retourne le référentiel des stations avec la distance à la côte."""
    df = pd.DataFrame(STATIONS, columns=["station_id", "name", "lat", "lon", "altitude"])
    df["dist_coast"] = distance_to_coast(df["lat"].to_numpy(), df["lon"].to_numpy())
    return df


# --------------------------------------------------------------------------------------
# Distances
# --------------------------------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    """Distance orthodromique (km) entre deux points ou tableaux de points (broadcast)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(a, dtype=float)) for a in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def distance_matrix(lat_a, lon_a, lat_b=None, lon_b=None) -> np.ndarray:
    """Matrice des distances Haversine (km) entre deux ensembles de points."""
    lat_a, lon_a = np.asarray(lat_a, float), np.asarray(lon_a, float)
    if lat_b is None:
        lat_b, lon_b = lat_a, lon_a
    lat_b, lon_b = np.asarray(lat_b, float), np.asarray(lon_b, float)
    return haversine(lat_a[:, None], lon_a[:, None], lat_b[None, :], lon_b[None, :])


def project_km(lat, lon, lat0: float = 48.0, lon0: float = -3.0):
    """Projection équirectangulaire locale (km) — suffisante à l'échelle régionale."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = np.radians(lon - lon0) * EARTH_RADIUS_KM * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * EARTH_RADIUS_KM
    return x, y


# --------------------------------------------------------------------------------------
# Trait de côte simplifié (lat, lon), du Mont-Saint-Michel à l'estuaire de la Loire
# --------------------------------------------------------------------------------------
COASTLINE = np.array([
    (48.64, -1.51), (48.68, -1.85), (48.65, -2.02), (48.64, -2.10), (48.69, -2.32),
    (48.60, -2.55), (48.53, -2.70), (48.65, -2.83), (48.78, -3.05), (48.84, -3.13),
    (48.83, -3.48), (48.73, -3.56), (48.68, -3.70), (48.65, -3.85), (48.72, -3.98),
    (48.67, -4.33), (48.60, -4.57), (48.53, -4.77), (48.33, -4.77), (48.36, -4.62),
    (48.38, -4.49), (48.30, -4.40), (48.30, -4.55), (48.28, -4.62), (48.22, -4.55),
    (48.20, -4.45), (48.10, -4.33), (48.08, -4.50), (48.04, -4.74), (48.02, -4.54),
    (47.95, -4.42), (47.80, -4.37), (47.83, -4.17), (47.87, -4.11), (47.87, -3.92),
    (47.80, -3.75), (47.77, -3.55), (47.73, -3.37), (47.66, -3.20), (47.58, -3.13),
    (47.48, -3.12), (47.58, -3.02), (47.55, -2.92), (47.62, -2.78), (47.52, -2.58),
    (47.43, -2.48), (47.29, -2.51), (47.28, -2.39), (47.27, -2.21),
])

# Îles principales (pour la distance à la mer des stations insulaires)
ISLANDS = np.array([
    (48.46, -5.10), (48.48, -5.04), (48.04, -4.85), (47.35, -3.20), (47.28, -3.10),
    (47.31, -3.25), (47.64, -3.47), (48.85, -3.00), (48.87, -3.01),
])

# Fermeture terrestre du polygone (frontière est du domaine)
_LAND_CLOSURE = np.array([(47.15, -2.15), (47.15, -1.00), (48.64, -1.00)])


def _densify(points: np.ndarray, step_deg: float = 0.01) -> np.ndarray:
    out = []
    for p, q in zip(points[:-1], points[1:]):
        n = max(int(np.hypot(*(q - p)) / step_deg), 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(p + t * (q - p))
    out.append(points[-1:])
    return np.vstack(out)


_COAST_DENSE = np.vstack([_densify(COASTLINE), ISLANDS])
_LAND_POLYGON = MplPath(np.vstack([COASTLINE, _LAND_CLOSURE, COASTLINE[:1]])[:, ::-1])  # (lon, lat)


def distance_to_coast(lat, lon) -> np.ndarray:
    """Distance (km) au point de côte le plus proche (trait simplifié + îles)."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    out = np.empty(lat.shape[0])
    for start in range(0, lat.shape[0], 2000):  # par blocs pour limiter la mémoire
        sl = slice(start, start + 2000)
        d = distance_matrix(lat[sl], lon[sl], _COAST_DENSE[:, 0], _COAST_DENSE[:, 1])
        out[sl] = d.min(axis=1)
    return out


def is_land(lat, lon) -> np.ndarray:
    """Masque terre/mer (Bretagne continentale) par test point-dans-polygone."""
    pts = np.column_stack([np.asarray(lon, float).ravel(), np.asarray(lat, float).ravel()])
    return _LAND_POLYGON.contains_points(pts)


def coastline_for_plot():
    """Coordonnées (lon, lat) du trait de côte pour les cartes."""
    return COASTLINE[:, 1], COASTLINE[:, 0]


# --------------------------------------------------------------------------------------
# Relief : MNT synthétique (fallback hors-ligne) reproduisant les grands traits bretons
# --------------------------------------------------------------------------------------
_RELIEF_FEATURES = [  # (lat, lon, amplitude m, sigma degrés)
    (48.40, -3.90, 230, 0.16),   # Monts d'Arrée
    (48.17, -3.62, 170, 0.15),   # Montagnes Noires
    (48.27, -2.55, 160, 0.20),   # Landes du Méné
    (48.22, -3.15, 140, 0.25),   # Plateau de Rostrenen / Centre-Bretagne
    (47.82, -2.75, 70, 0.20),    # Landes de Lanvaux
    (48.38, -1.20, 90, 0.25),    # Pays de Fougères
    (48.10, -1.70, -40, 0.20),   # Bassin de Rennes
]


def synthetic_elevation(lat, lon) -> np.ndarray:
    """Altitude approximative (m) : rampe côte→intérieur + reliefs gaussiens."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    dc = distance_to_coast(lat.ravel(), lon.ravel()).reshape(lat.shape)
    z = 15 + 90 * (1 - np.exp(-dc / 25.0))
    for la, lo, amp, sig in _RELIEF_FEATURES:
        z += amp * np.exp(-(((lat - la) / sig) ** 2 + ((lon - lo) / (sig * 1.5)) ** 2))
    return np.clip(z, 0, None)


# --------------------------------------------------------------------------------------
# Grille d'interpolation
# --------------------------------------------------------------------------------------
def make_grid(resolution: float = 0.03, bounds: dict | None = None, land_only: bool = True,
              elevation_func=None) -> pd.DataFrame:
    """Construit la grille régulière (lat, lon, altitude, dist_coast, is_land)."""
    b = bounds or GRID_BOUNDS
    lats = np.arange(b["lat_min"], b["lat_max"] + 1e-9, resolution)
    lons = np.arange(b["lon_min"], b["lon_max"] + 1e-9, resolution)
    LON, LAT = np.meshgrid(lons, lats)
    grid = pd.DataFrame({"lat": LAT.ravel(), "lon": LON.ravel()})
    grid["row"] = np.repeat(np.arange(len(lats)), len(lons))
    grid["col"] = np.tile(np.arange(len(lons)), len(lats))
    grid["is_land"] = is_land(grid["lat"], grid["lon"])
    if land_only:
        grid = grid[grid["is_land"]].reset_index(drop=True)
    elev = elevation_func or synthetic_elevation
    grid["altitude"] = elev(grid["lat"].to_numpy(), grid["lon"].to_numpy())
    grid["dist_coast"] = distance_to_coast(grid["lat"].to_numpy(), grid["lon"].to_numpy())
    grid.attrs["shape"] = (len(lats), len(lons))
    grid.attrs["lats"] = lats
    grid.attrs["lons"] = lons
    return grid


def grid_to_2d(grid: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Replace un vecteur de valeurs (points terre) sur une matrice 2D (NaN en mer)."""
    shape = grid.attrs.get("shape") or (int(grid["row"].max()) + 1, int(grid["col"].max()) + 1)
    out = np.full(shape, np.nan)
    out[grid["row"].to_numpy(), grid["col"].to_numpy()] = values
    return out
