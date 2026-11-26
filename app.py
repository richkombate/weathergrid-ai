"""WeatherGrid AI — démonstrateur interactif (Streamlit).

Lancement :  streamlit run app.py
Pré-requis : avoir exécuté le notebook (ou `python -m src.pipeline`) pour générer
             models/ et data/processed/.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import evaluation as ev
from src.config import MODELS_DIR, PROCESSED_DIR, TABLES_DIR, VARIABLES, PipelineConfig
from src.geo import coastline_for_plot, grid_to_2d
from src.pipeline import load_metadata, load_models, make_wide, predict_map
from src.robustness import apply_physical_bounds

st.set_page_config(page_title="WeatherGrid AI", page_icon="🌦️", layout="wide")
COLORSCALES = {"temperature": "RdYlBu_r", "humidity": "YlGnBu", "wind_speed": "Viridis", "pressure": "Cividis"}


# --------------------------------------------------------------------------------------
# Chargement (mis en cache)
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement des modèles…")
def get_models(variable: str):
    return load_models(variable)


@st.cache_data(show_spinner="Chargement des données…")
def get_data():
    obs = pd.read_parquet(PROCESSED_DIR / "observations.parquet")
    stations = pd.read_csv(PROCESSED_DIR / "stations.csv")
    grid = pd.read_parquet(PROCESSED_DIR / "grid.parquet")
    grid = grid[grid["is_land"]].reset_index(drop=True) if "is_land" in grid else grid
    return obs, stations, grid


@st.cache_data
def get_wide(variable: str):
    obs, stations, _ = get_data()
    return make_wide(obs, stations, variable, 1)


def artifacts_ready() -> bool:
    need = [MODELS_DIR / "metadata.json", PROCESSED_DIR / "observations.parquet",
            PROCESSED_DIR / "stations.csv", PROCESSED_DIR / "grid.parquet"]
    return all(p.exists() for p in need)


if not artifacts_ready():
    st.title("🌦️ WeatherGrid AI")
    st.error("Modèles ou données introuvables. Exécutez d'abord le notebook "
             "`notebooks/weathergrid_ai.ipynb` ou la commande `python -m src.pipeline`.")
    st.stop()

meta = load_metadata()
cfg = PipelineConfig(k_neighbors=meta.get("k_neighbors", 6), idw_power=meta.get("idw_power", 2.0),
                     kriging_variogram=meta.get("kriging_variogram", "spherical"))
obs, stations, grid = get_data()

# --------------------------------------------------------------------------------------
# Barre latérale
# --------------------------------------------------------------------------------------
st.sidebar.title("🌦️ WeatherGrid AI")
st.sidebar.caption(f"Source : **{meta.get('source_donnees', meta.get('source', '?'))}** — "
                   f"{len(stations)} stations — période {meta.get('periode', meta.get('period'))}")
variables = [v for v in VARIABLES if v in meta["variables"]]
variable = st.sidebar.selectbox("Variable météo", variables, format_func=lambda v: VARIABLES[v]["label"])
fitted = get_models(variable)
model_names = ["IDW", "Krigeage", *[m for m in ["RandomForest", "LightGBM", "MLP"] if m in fitted]]
best = meta.get("meilleur_modele_par_variable", {}).get(variable)
model = st.sidebar.selectbox("Modèle", model_names,
                             index=model_names.index(best) if best in model_names else len(model_names) - 1)
wide = get_wide(variable)
dates = wide.index.normalize().unique()
day = st.sidebar.date_input("Date", value=dates[len(dates) // 2].date(),
                            min_value=dates.min().date(), max_value=dates.max().date())
hour = st.sidebar.slider("Heure (UTC)", 0, 23, 15)
mask_rate = st.sidebar.slider("Taux de masquage des stations (%)", 0, 50, 20, step=5,
                              help="Stations retirées des entrées ; elles servent de points de contrôle.")
seed = st.sidebar.number_input("Graine du tirage", 0, 999, 0)
clip = st.sidebar.checkbox("Appliquer les bornes physiques", value=True)

when = pd.Timestamp(day) + pd.Timedelta(hours=hour)
if when not in wide.index:
    when = wide.index[np.argmin(np.abs(wide.index - when))]
values = wide.loc[when]
unit = VARIABLES[variable]["unit"]

if mask_rate > 0:
    train_ids, test_ids = ev.random_station_mask(stations, mask_rate / 100, int(seed))
else:
    train_ids, test_ids = list(stations["station_id"]), []
inputs = values.copy()
inputs[test_ids] = np.nan


def run_model(name: str):
    t0 = time.perf_counter()
    z, var = predict_map(name, grid, stations, inputs, when, cfg, fitted)
    if clip:
        z = apply_physical_bounds(z, variable)
    # Prédictions aux stations masquées (mêmes entrées)
    pts = stations.set_index("station_id").loc[test_ids].reset_index() if test_ids else None
    zp = predict_map(name, pts, stations, inputs, when, cfg, fitted)[0] if pts is not None else np.array([])
    return z, var, zp, time.perf_counter() - t0


# --------------------------------------------------------------------------------------
# Affichage
# --------------------------------------------------------------------------------------
st.title("WeatherGrid AI — Interpolation spatiale météorologique par IA")
st.markdown(f"**{VARIABLES[variable]['label']}** · modèle **{model}** · "
            f"{when:%d/%m/%Y %H:%M} UTC · {len(train_ids)} stations utilisées, {len(test_ids)} masquées")

tab_map, tab_cmp, tab_cv, tab_st = st.tabs(["🗺️ Carte", "⚖️ Comparaison des modèles",
                                            "📊 Scores de validation", "📍 Stations"])


def field_figure(z, title, colorscale, zmin=None, zmax=None, show_masked=True, height=560):
    Z = grid_to_2d(grid, z)
    res = float(np.median(np.diff(np.unique(np.round(grid["lat"], 6)))))
    lat0 = float((grid["lat"] - grid["row"] * res).iloc[0])
    lon0 = float((grid["lon"] - grid["col"] * res).iloc[0])
    lons = lon0 + res * np.arange(Z.shape[1])
    lats = lat0 + res * np.arange(Z.shape[0])
    fig = go.Figure(go.Heatmap(z=Z, x=lons, y=lats, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=unit), hovertemplate="lon %{x:.2f}<br>lat %{y:.2f}<br>%{z:.2f}<extra></extra>"))
    cx, cy = coastline_for_plot()
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color="black", width=1), hoverinfo="skip", showlegend=False))
    used = stations[stations["station_id"].isin(train_ids)]
    fig.add_trace(go.Scatter(x=used["lon"], y=used["lat"], mode="markers", name="stations utilisées",
                             marker=dict(color="white", size=8, line=dict(color="black", width=1)),
                             text=[f"{n}<br>{values[s]:.2f} {unit}" for n, s in zip(used["name"], used["station_id"])],
                             hoverinfo="text"))
    if show_masked and test_ids:
        msk = stations[stations["station_id"].isin(test_ids)]
        fig.add_trace(go.Scatter(x=msk["lon"], y=msk["lat"], mode="markers", name="stations masquées",
                                 marker=dict(color="black", size=10, symbol="x"),
                                 text=[f"{n} (masquée)<br>observé {values[s]:.2f} {unit}" for n, s in zip(msk["name"], msk["station_id"])],
                                 hoverinfo="text"))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10),
                      yaxis=dict(scaleanchor="x", scaleratio=1 / np.cos(np.radians(48))),
                      legend=dict(orientation="h", y=-0.08))
    return fig


with tab_map:
    z, var, zp, dt = run_model(model)
    c1, c2 = st.columns([3, 1])
    with c1:
        st.plotly_chart(field_figure(z, f"{model} — {VARIABLES[variable]['label']} ({unit})",
                                     COLORSCALES[variable]))
    with c2:
        st.metric("Points de grille", f"{len(grid):,}")
        st.metric("Temps de calcul", f"{dt:.2f} s")
        st.metric("Min / max carte", f"{np.nanmin(z):.1f} / {np.nanmax(z):.1f} {unit}")
        if test_ids:
            y = values[test_ids].to_numpy(float)
            m = ev.compute_metrics(y, zp)
            st.metric("MAE stations masquées", f"{m['MAE']:.2f} {unit}")
            st.metric("RMSE stations masquées", f"{m['RMSE']:.2f} {unit}")
            err = pd.DataFrame({"station": stations.set_index("station_id").loc[test_ids, "name"].to_numpy(),
                                "observé": y, "prédit": zp, "erreur": zp - y}).round(2)
            st.dataframe(err, hide_index=True)
    if var is not None and np.isfinite(var).any():
        st.plotly_chart(field_figure(np.sqrt(var), "Krigeage — écart-type d'incertitude", "Purples",
                                     show_masked=True, height=420))

with tab_cmp:
    st.markdown("Toutes les méthodes avec **les mêmes stations d'entrée** ; scores calculés sur les stations masquées.")
    results, rows = {}, []
    for m in model_names:
        zm, _, zpm, dtm = run_model(m)
        results[m] = zm
        r = {"modèle": m, "temps (s)": dtm}
        if test_ids:
            r.update({k: v for k, v in ev.compute_metrics(values[test_ids].to_numpy(float), zpm).items() if k != "N"})
        rows.append(r)
    table = pd.DataFrame(rows).set_index("modèle")
    st.dataframe(table.style.format("{:.3f}").highlight_min(subset=[c for c in ["MAE", "RMSE"] if c in table],
                                                            color="#c7e9c0"))
    lo, hi = np.nanpercentile(np.concatenate(list(results.values())), [1, 99])
    cols = st.columns(3)
    for i, m in enumerate(model_names):
        with cols[i % 3]:
            st.plotly_chart(field_figure(results[m], m, COLORSCALES[variable], lo, hi, height=380))

with tab_cv:
    st.markdown("Scores issus de la **validation croisée spatiale** du notebook (stations entièrement masquées).")
    cv = pd.DataFrame(meta["variables"][variable].get("cv_metrics", {})).T
    if cv.empty:
        st.info("Scores non disponibles — exécutez le notebook complet.")
    else:
        st.dataframe(cv.style.format("{:.3f}").highlight_min(subset=["MAE", "RMSE"], color="#c7e9c0")
                     .highlight_max(subset=["R2"], color="#c7e9c0"))
        fig = go.Figure([go.Bar(x=cv.index, y=cv[k], name=k) for k in ["MAE", "RMSE"]])
        fig.update_layout(barmode="group", height=380, yaxis_title=unit, title="Erreurs par modèle")
        st.plotly_chart(fig)
    verdict = TABLES_DIR / "05_verdict_scenarios.csv"
    if verdict.exists():
        st.subheader("Verdict par scénario de test")
        st.dataframe(pd.read_csv(verdict, index_col=0).round(3))

with tab_st:
    s = stations.copy()
    s["valeur"] = s["station_id"].map(values)
    s["statut"] = np.where(s["station_id"].isin(test_ids), "masquée", "utilisée")
    st.dataframe(s[["station_id", "name", "lat", "lon", "altitude", "dist_coast", "valeur", "statut"]].round(3),
                 hide_index=True)
    st.line_chart(wide.loc[when - pd.Timedelta(days=3): when + pd.Timedelta(days=3),
                           stations["station_id"].head(6).tolist()])
