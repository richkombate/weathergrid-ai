"""Fonctions de visualisation (matplotlib) — cartes, diagnostics, comparaisons."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .geo import coastline_for_plot, grid_to_2d

MODEL_COLORS = {"IDW": "#7f7f7f", "Krigeage": "#8c564b", "RandomForest": "#2ca02c",
                "LightGBM": "#1f77b4", "MLP": "#d62728"}


def grid_extent(grid: pd.DataFrame):
    """Emprise [lon_min, lon_max, lat_min, lat_max] cohérente avec grid_to_2d."""
    res = float(np.median(np.diff(np.unique(np.round(grid["lat"], 6)))))
    shape = (int(grid["row"].max()) + 1, int(grid["col"].max()) + 1)
    lat0 = float((grid["lat"] - grid["row"] * res).iloc[0])
    lon0 = float((grid["lon"] - grid["col"] * res).iloc[0])
    return [lon0 - res / 2, lon0 + (shape[1] - 0.5) * res, lat0 - res / 2, lat0 + (shape[0] - 0.5) * res]


def add_coast(ax, **kw):
    x, y = coastline_for_plot()
    ax.plot(x, y, color=kw.pop("color", "k"), lw=kw.pop("lw", 0.8), **kw)
    ax.set_aspect(1 / np.cos(np.radians(48)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def plot_stations(stations: pd.DataFrame, color_col: str, ax=None, title: str = "",
                  cmap: str = "viridis", label: str | None = None, annotate: bool = False):
    ax = ax or plt.gca()
    sc = ax.scatter(stations["lon"], stations["lat"], c=stations[color_col], cmap=cmap,
                    s=70, edgecolor="k", lw=0.6, zorder=3)
    plt.colorbar(sc, ax=ax, shrink=0.8, label=label or color_col)
    if annotate:
        for _, r in stations.iterrows():
            ax.annotate(r["station_id"], (r["lon"], r["lat"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    add_coast(ax)
    ax.set_title(title)
    return ax


def plot_field(grid: pd.DataFrame, values, ax=None, title: str = "", cmap: str = "RdYlBu_r",
               vmin=None, vmax=None, stations: pd.DataFrame | None = None, label: str = "",
               station_values=None, colorbar: bool = True):
    """Carte interpolée sur la grille (+ stations éventuelles)."""
    ax = ax or plt.gca()
    Z = grid_to_2d(grid, np.asarray(values, float))
    im = ax.imshow(Z, origin="lower", extent=grid_extent(grid), cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    if stations is not None:
        kw = dict(s=28, edgecolor="k", lw=0.6, zorder=3)
        if station_values is not None:
            ax.scatter(stations["lon"], stations["lat"], c=station_values, cmap=cmap,
                       vmin=vmin, vmax=vmax, **kw)
        else:
            ax.scatter(stations["lon"], stations["lat"], c="white", **kw)
    if colorbar:
        plt.colorbar(im, ax=ax, shrink=0.75, label=label)
    add_coast(ax)
    ax.set_title(title, fontsize=10)
    return im


def plot_real_vs_pred(preds: pd.DataFrame, models, unit: str = "", max_points: int = 20000,
                      seed: int = 0):
    models = [m for m in models if m in preds]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        d = preds[["y_true", m]].dropna()
        if len(d) > max_points:
            d = d.sample(max_points, random_state=seed)
        ax.hexbin(d["y_true"], d[m], gridsize=60, cmap="Blues", mincnt=1, bins="log")
        lo, hi = np.percentile(d.to_numpy(), [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        err = d[m] - d["y_true"]
        ax.set_title(f"{m}\nMAE={err.abs().mean():.2f}  RMSE={np.sqrt((err ** 2).mean()):.2f}", fontsize=10)
        ax.set_xlabel(f"Observé ({unit})")
    axes[0].set_ylabel(f"Prédit ({unit})")
    fig.tight_layout()
    return fig


def plot_metric_bars(table: pd.DataFrame, metrics=("MAE", "RMSE", "R2"), title: str = ""):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 3.6))
    for ax, met in zip(np.atleast_1d(axes), metrics):
        t = table[met]
        ax.bar(t.index, t.values, color=[MODEL_COLORS.get(m, "C0") for m in t.index])
        ax.set_title(met)
        ax.tick_params(axis="x", rotation=30)
        for i, v in enumerate(t.values):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        if met == "R2":
            ax.set_ylim(min(0.0, t.min() - 0.05), 1.0)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_station_errors(per_station: pd.DataFrame, stations: pd.DataFrame, models, metric="MAE",
                        unit: str = ""):
    """Carte des erreurs par station (une vignette par modèle)."""
    models = [m for m in models if m in per_station.index.get_level_values("modele")]
    vmax = per_station[metric].quantile(0.95)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8))
    for ax, m in zip(np.atleast_1d(axes), models):
        d = per_station.xs(m, level="modele").join(stations.set_index("station_id")[["lat", "lon"]])
        sc = ax.scatter(d["lon"], d["lat"], c=d[metric], s=30 + 120 * d[metric] / vmax,
                        cmap="magma_r", vmin=0, vmax=vmax, edgecolor="k", lw=0.5)
        add_coast(ax)
        ax.set_title(f"{m} — {metric} moyen {d[metric].mean():.2f}", fontsize=10)
    plt.colorbar(sc, ax=axes, shrink=0.8, label=f"{metric} ({unit})")
    return fig
