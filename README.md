<div align="center">

# 🌦️ WeatherGrid AI

### Interpolation spatiale et estimation météorologique par Intelligence Artificielle

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-02569B)
![PyKrige](https://img.shields.io/badge/PyKrige-Géostatistique-4B8BBE)
![Streamlit](https://img.shields.io/badge/Streamlit-Démonstrateur-FF4B4B?logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![TDSP](https://img.shields.io/badge/Méthodologie-TDSP-5C2D91)
![License](https://img.shields.io/badge/licence-MIT-green)

*Reconstituer la météo là où il n'y a pas de capteur — et prouver rigoureusement quand l'IA fait mieux que la géostatistique.*

[**▶ Voir le tableau de bord en ligne**](https://richkombate.github.io/weathergrid-ai/)

</div>

---

## 📋 Sommaire
1. [Contexte et problématique](#-contexte-et-problématique)
2. [Ce que fait le projet](#-ce-que-fait-le-projet)
3. [Architecture du dépôt](#-architecture-du-dépôt)
4. [Méthodologie TDSP](#-méthodologie-tdsp)
5. [Modèles comparés](#-modèles-comparés)
6. [Protocole de tests](#-protocole-de-tests)
7. [Installation](#-installation)
8. [Utilisation](#-utilisation)
9. [Résultats](#-résultats)
10. [Sources de données](#-sources-de-données)
11. [Limites et perspectives](#-limites-et-perspectives)

---

## 🎯 Contexte et problématique

Les réseaux d'observation météorologique sont **irréguliers** : denses sur le littoral et autour des villes, clairsemés sur les reliefs. Or la planification de missions aéronautiques ou opérationnelles exige une estimation fiable **en tout point**, y compris quand une station tombe en panne.

**Question scientifique** : les modèles d'apprentissage (Machine Learning, Deep Learning), capables d'intégrer le relief, la distance à la mer et le contexte temporel, surpassent-ils les méthodes d'interpolation classiques (IDW, krigeage), qui ne reposent que sur la géométrie ?

**Zone d'étude** : la Bretagne (39 sites d'observation), un terrain à fort contraste côte/intérieur.

## ✨ Ce que fait le projet

- 📥 **Ingestion automatisée** de séries horaires (température, humidité, vent, pression) via l'API Open-Meteo, avec cache local et **repli synthétique réaliste** si l'API est hors ligne.
- 🧹 **Contrôle qualité** : doublons, bornes physiques, pics temporels, **contrôle de cohérence spatiale** (*buddy check*), comblement des petits trous.
- 🔎 **EDA approfondie** : cartes, cycles diurne/annuel côte vs intérieur, gradient thermique vertical, corrélations, semi-variogramme empirique.
- 🧠 **5 modèles** : IDW, krigeage ordinaire, Random Forest, LightGBM, MLP.
- 🧪 **4 familles de tests** : validation spatiale (K-Fold, blocs géographiques, Leave-One-Station-Out), validation temporelle par blocs, stress tests de masquage, robustesse au bruit et aux capteurs défaillants, cohérence physique, benchmark de temps, tests logiciels `pytest`.
- 🗺️ **Cartes haute résolution** (~3 km) et **démonstrateur Streamlit** interactif.

## 🏗️ Architecture du dépôt

```
weathergrid-ai/
├── app.py                        # Démonstrateur Streamlit (charge les modèles sauvegardés)
├── requirements.txt
├── pytest.ini
├── README.md
├── GITHUB_GUIDE.md               # Publication pas à pas sur GitHub
├── notebooks/
│   └── weathergrid_ai.ipynb      # Notebook principal — 5 phases TDSP
├── src/
│   ├── config.py                 # Chemins, variables, bornes physiques, hyperparamètres
│   ├── geo.py                    # Stations, Haversine, trait de côte, MNT, grille
│   ├── data_collection.py        # Open-Meteo (archive + altitude) + générateur synthétique
│   ├── cleaning.py               # Contrôle qualité et nettoyage
│   ├── features.py               # Features spatio-temporelles sans fuite
│   ├── models.py                 # IDW, krigeage, RF, LightGBM, MLP (apprentissage résiduel)
│   ├── evaluation.py             # Métriques, plis spatiaux/temporels, benchmarks
│   ├── robustness.py             # Bruit, capteurs défaillants, cohérence physique, chrono
│   ├── visualization.py          # Cartes et graphiques
│   └── pipeline.py               # Chaîne complète + CLI (python -m src.pipeline)
├── tests/
│   ├── test_weathergrid.py       # Tests unitaires (Haversine, IDW, métriques, anti-fuite…)
│   ├── test_pipeline.py          # Intégration end-to-end + non-régression
│   ├── test_app.py               # Tests fonctionnels Streamlit (AppTest)
│   └── reference_metrics.json    # Référence de non-régression
├── data/
│   ├── raw/                      # Cache des téléchargements (non versionné)
│   └── processed/                # Observations nettoyées, stations, grille (non versionné)
├── models/                       # Model Store local : <variable>/<modèle>.joblib + metadata.json
└── results/
    ├── figures/                  # Toutes les figures du notebook (PNG)
    └── tables/                   # Tous les tableaux de résultats (CSV)
```

## 🔄 Méthodologie TDSP

| Phase | Contenu dans le notebook |
|---|---|
| **1. Business Understanding** | Besoin opérationnel, variables cibles, **critères de succès chiffrés** définis *a priori* |
| **2. Data Acquisition & Understanding** | Ingestion, qualité brute, nettoyage, EDA (stats par station, cartes, séries, cycles, corrélations, gradient vertical, structure spatiale) |
| **3. Modeling** | Feature engineering anti-fuite, 5 modèles, tests A (validation) et B (robustesse), cartes, multi-variables |
| **4. Deployment** | Model Store `models/`, `metadata.json`, exports CSV/PNG, tests `pytest`, démonstrateur Streamlit |
| **5. Customer Acceptance** | Verdict automatique par scénario, contrôle des critères de succès, limites, pistes industrielles |

### Feature engineering (sans fuite de données)

| Groupe | Variables |
|---|---|
| Géographiques | latitude, longitude, altitude, distance à la côte |
| Temporelles | encodage cyclique sin/cos de l'heure et du jour de l'année |
| Voisinage à l'instant *t* | IDW, moyenne et écart-type des *k* voisines, valeur et distance de la plus proche, différences d'altitude et de distance à la côte avec les voisines |

> 🔒 **Anti-fuite** : les variables de voisinage d'une station masquée sont calculées **uniquement** à partir des stations d'entraînement ; celles d'une station d'entraînement excluent la station elle-même. Un test unitaire vérifie que modifier les mesures des stations masquées ne change **aucune** feature.

> 🧩 **Apprentissage résiduel** : les modèles ML/DL apprennent la correction `z − IDW(voisines)`. La géométrie est donnée par l'IDW, l'IA apprend la physique manquante (relief, côte, heure, saison) — l'équivalent IA du *regression kriging*.

## 🤖 Modèles comparés

| Modèle | Famille | Points forts | Limites |
|---|---|---|---|
| **IDW** | Déterministe | Simple, rapide, exact aux stations | Aveugle au relief, effet « œil de bœuf » |
| **Krigeage ordinaire** | Géostatistique | Optimal sous hypothèses, **variance d'incertitude** | Stationnarité, coût O(n³), variogramme à ajuster |
| **Random Forest** | ML (bagging) | Robuste, peu de réglages | Prédictions en paliers, pas d'extrapolation |
| **LightGBM** | ML (boosting) | Précis et rapide sur gros volumes | Sensible aux hyperparamètres |
| **MLP** | Deep Learning | Surfaces continues et lisses | Normalisation requise, entraînement plus long |

## 🧪 Protocole de tests

| Famille | Tests |
|---|---|
| **A. Validation statistique** | Spatial K-Fold (20 % des stations masquées) · Blocs géographiques · Leave-One-Station-Out · Blocs temporels avec tampon 48 h · Épisodes calmes vs perturbés · Stress test 10/20/40 % · Masquage ciblé (extrapolation Finistère) · Hyperparamètres (p et k de l'IDW, variogrammes, grilles RF/LightGBM/MLP, cible directe vs résiduelle) |
| **B. Robustesse & physique** | Bruit gaussien σ ∈ {0,5 ; 1 ; 2} · Capteurs voisins défaillants (± avant/après *buddy check*) · Cohérence physique des cartes (NaN/Inf, bornes, gradient max) · Temps d'entraînement/inférence et passage à l'échelle |
| **C. Tests logiciels** | `pytest` : Haversine, IDW (exactitude aux stations…), krigeage, métriques vs scikit-learn, nettoyage, **absence de fuite**, pipeline end-to-end, non-régression |
| **D. Démonstrateur** | `streamlit.testing.AppTest` : chargement, changement de modèle/variable, masquage |

Métriques : **MAE**, **RMSE**, **R²** et biais, toujours calculées sur des stations **jamais vues** à l'entraînement.

## ⚙️ Installation

**Prérequis** : Python 3.10 à 3.13, Git, ~2 Go de RAM libre.

```bash
git clone https://github.com/richkombate/weathergrid-ai.git
cd weathergrid-ai

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## 🚀 Utilisation

**1. Notebook complet (recommandé)** : télécharge les données, entraîne, évalue, sauvegarde.
```bash
jupyter notebook notebooks/weathergrid_ai.ipynb
# puis : Kernel → Restart & Run All
```
Durée : environ 15 à 30 min selon la machine. Pour un essai rapide, mettre `QUICK_MODE = True` dans la cellule de configuration.

**2. Entraînement en ligne de commande** (sans évaluation complète) :
```bash
python -m src.pipeline            # année 2024, 4 variables
python -m src.pipeline --quick    # janvier 2024 seulement
```

**3. Démonstrateur** (après l'étape 1 ou 2) :
```bash
streamlit run app.py
```

**4. Tests** :
```bash
pytest
```

## 📈 Résultats

Erreur absolue moyenne (MAE) en validation spatiale, sur des stations jamais vues à l'entraînement (`results/tables/03_multi_variables.csv`). En gras, le meilleur modèle :

| Variable | IDW | Krigeage | Random Forest | LightGBM | MLP |
|---|---|---|---|---|---|
| Température (°C) | 0,64 | 0,51 | **0,50** | 0,51 | 0,58 |
| Humidité (%) | 2,88 | **2,46** | 2,46 | 2,50 | 2,72 |
| Vent (m/s) | 0,69 | **0,58** | 0,62 | 0,61 | 0,69 |
| Pression (hPa) | 4,81 | 5,55 | 1,39 | 1,47 | **1,14** |

![Cartes de température par modèle](results/figures/03_cartes_temperature.png)

- **Température** : le Random Forest réduit l'erreur de l'IDW de 22 %, avec un R² de 0,976. Le krigeage le suit de très près.
- **Humidité et vent** : le krigeage reste le meilleur. L'IA ne gagne pas partout.
- **Pression** : elle dépend surtout de l'altitude, que les modèles appris exploitent. L'erreur est divisée par quatre avec le MLP.
- **Zone sans capteur** (Finistère masqué) : le Random Forest garde une MAE de 0,80 °C contre 1,15 °C pour l'IDW, mais le MLP monte à 1,62 °C.
- **Capteurs défaillants** : le contrôle de cohérence spatiale ramène l'erreur presque au niveau des données propres.

Le [tableau de bord en ligne](https://richkombate.github.io/weathergrid-ai/) est généré depuis ces tableaux par `python -m src.export_static_report`. Tous sont dans `results/tables/`, dont le verdict par scénario (`05_verdict_scenarios.csv`).

## 🌐 Sources de données

| Source | Usage | Lien |
|---|---|---|
| Open-Meteo Historical Weather API | **Source principale** (séries horaires, sans clé) | https://open-meteo.com/en/docs/historical-weather-api |
| Open-Meteo Elevation API | Altitude de la grille (Copernicus DEM 90 m) | https://open-meteo.com/en/docs/elevation-api |
| Meteostat | Observations de stations officielles (extension) | https://meteostat.net/ · https://dev.meteostat.net/python/ |
| Météo-France Open Data | Stations SYNOP et climatologiques | https://meteo.data.gouv.fr/ |
| NOAA ISD | Stations aéroportuaires mondiales | https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database |
| Copernicus CDS — ERA5 | Réanalyse sur grille | https://cds.climate.copernicus.eu/ |
| NASA SRTM · Natural Earth | Relief · traits de côte (extensions) | https://www.earthdata.nasa.gov/sensors/srtm · https://www.naturalearthdata.com/ |

> ℹ️ Les séries Open-Meteo proviennent de **réanalyses** (ERA5/ERA5-Land) extraites aux coordonnées des stations : ce sont des « pseudo-stations » réalistes mais plus lisses que des observations in situ. Le passage à Meteostat ou Météo-France est la première extension prévue.

## 🧭 Limites et perspectives

**Limites** : données de réanalyse plutôt qu'observations brutes, reliefs bretons modestes (< 400 m), une seule année, incertitude native uniquement pour le krigeage, épisodes extrêmes peu représentés.

**Perspectives** :
- fusion observations in situ + prévisions NWP haute résolution (AROME) → *downscaling* statistique ;
- covariables enrichies (MNT 30 m, occupation du sol, exposition des pentes) ;
- Graph Neural Networks et modèles spatio-temporels (ConvLSTM, Transformers) ;
- quantification d'incertitude (régression quantile, *conformal prediction*) ;
- industrialisation : API FastAPI, Docker, monitoring de dérive des capteurs, ré-entraînement planifié.
