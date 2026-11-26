"""Tests unitaires des fonctions critiques de WeatherGrid AI (pytest)."""
import numpy as np
import pandas as pd
import pytest

from src import cleaning, evaluation as ev, features, geo, models as mdl
from src.config import PipelineConfig
from src.data_collection import generate_synthetic


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def stations():
    return geo.get_stations()


@pytest.fixture(scope="module")
def small_data(stations):
    obs = generate_synthetic(stations, "2024-01-01", "2024-01-07", seed=0, inject_defects=False)
    return obs, cleaning.to_wide(obs, "temperature", stations["station_id"])


# ----------------------------------------------------------------------------- Haversine
class TestHaversine:
    def test_zero_distance(self):
        assert geo.haversine(48.1, -1.68, 48.1, -1.68) == pytest.approx(0.0, abs=1e-9)

    def test_known_distance_paris_london(self):
        # Paris (48.8566, 2.3522) – Londres (51.5074, -0.1278) ≈ 343,5 km
        assert geo.haversine(48.8566, 2.3522, 51.5074, -0.1278) == pytest.approx(343.5, abs=1.0)

    def test_one_degree_latitude(self):
        assert geo.haversine(48.0, -3.0, 49.0, -3.0) == pytest.approx(111.19, abs=0.1)

    def test_symmetry_and_vectorization(self):
        lat = np.array([47.5, 48.0, 48.7])
        lon = np.array([-4.0, -2.0, -1.5])
        D = geo.distance_matrix(lat, lon)
        assert D.shape == (3, 3)
        np.testing.assert_allclose(D, D.T)
        np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-9)

    def test_rennes_brest(self):
        # Rennes – Brest ≈ 210 km à vol d'oiseau
        assert 200 < geo.haversine(48.117, -1.678, 48.390, -4.486) < 220


# ----------------------------------------------------------------------------- IDW
class TestIDW:
    lat = np.array([48.0, 48.5, 47.8, 48.2])
    lon = np.array([-3.0, -2.5, -2.0, -4.0])
    vals = np.array([10.0, 12.0, 14.0, 8.0])

    def test_exact_at_station(self):
        idw = mdl.IDWInterpolator(power=2).fit(self.lat, self.lon, self.vals)
        np.testing.assert_allclose(idw.predict(self.lat, self.lon), self.vals)

    def test_constant_field(self):
        p = mdl.idw_predict(self.lat, self.lon, np.full(4, 7.5), [48.1, 47.9], [-3.3, -2.2])
        np.testing.assert_allclose(p, 7.5)

    def test_convex_combination(self):
        p = mdl.idw_predict(self.lat, self.lon, self.vals, np.linspace(47.8, 48.5, 20), np.linspace(-4, -2, 20))
        assert np.all(p >= self.vals.min() - 1e-9) and np.all(p <= self.vals.max() + 1e-9)

    def test_weights_inverse_distance(self):
        # Point équidistant de deux stations -> moyenne simple
        p = mdl.idw_predict([48.0, 48.0], [-3.0, -2.0], [10.0, 20.0], [48.0], [-2.5])
        assert p[0] == pytest.approx(15.0, abs=1e-6)

    def test_nan_ignored(self):
        p = mdl.idw_predict(self.lat, self.lon, np.array([10.0, np.nan, 10.0, 10.0]), [48.3], [-2.6])
        assert p[0] == pytest.approx(10.0)

    def test_higher_power_closer_to_nearest(self):
        target = ([48.45], [-2.55])  # proche de la station 2 (valeur 12)
        p1 = mdl.idw_predict(self.lat, self.lon, self.vals, *target, power=1)[0]
        p3 = mdl.idw_predict(self.lat, self.lon, self.vals, *target, power=3)[0]
        assert abs(p3 - 12.0) < abs(p1 - 12.0)

    def test_matrix_shape(self):
        V = np.tile(self.vals, (5, 1))
        assert mdl.idw_predict(self.lat, self.lon, V, [48.1, 48.2, 48.3], [-3, -3, -3]).shape == (5, 3)


# ----------------------------------------------------------------------------- Krigeage
def test_kriging_exact_and_variance():
    rng = np.random.default_rng(0)
    lat = rng.uniform(47.5, 48.7, 25)
    lon = rng.uniform(-4.5, -1.5, 25)
    vals = 10 + 2 * (lat - 48) - 0.5 * (lon + 3) + rng.normal(0, 0.1, 25)
    z, ss = mdl.kriging_predict(lat, lon, vals, lat[:3], lon[:3])
    np.testing.assert_allclose(z, vals[:3], atol=1e-3)
    z2, ss2 = mdl.kriging_predict(lat, lon, vals, [48.0], [-3.0])
    assert np.isfinite(z2).all() and (ss2 >= 0).all()


# ----------------------------------------------------------------------------- Métriques
class TestMetrics:
    def test_perfect(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = ev.compute_metrics(y, y)
        assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == pytest.approx(1.0)

    def test_known_values(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        p = np.array([2.0, 2.0, 2.0, 2.0])
        assert ev.mae(y, p) == pytest.approx(1.0)
        assert ev.rmse(y, p) == pytest.approx(np.sqrt(1.5))
        assert ev.r2(y, p) == pytest.approx(1 - 6 / 5)

    def test_mean_predictor_r2_zero(self):
        y = np.array([3.0, 5.0, 7.0])
        assert ev.r2(y, np.full(3, 5.0)) == pytest.approx(0.0)

    def test_against_sklearn(self):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        rng = np.random.default_rng(1)
        y, p = rng.normal(size=200), rng.normal(size=200)
        assert ev.mae(y, p) == pytest.approx(mean_absolute_error(y, p))
        assert ev.rmse(y, p) == pytest.approx(np.sqrt(mean_squared_error(y, p)))
        assert ev.r2(y, p) == pytest.approx(r2_score(y, p))

    def test_nan_dropped(self):
        m = ev.compute_metrics([1.0, np.nan, 3.0], [1.0, 2.0, np.nan])
        assert m["N"] == 1 and m["MAE"] == 0


# ----------------------------------------------------------------------------- Nettoyage
def test_cleaning_dates_nan_duplicates(stations):
    obs = generate_synthetic(stations, "2024-01-01", "2024-01-03", seed=3, inject_defects=False)
    obs["time"] = obs["time"].astype(str)                    # timestamps texte
    obs.loc[0, "temperature"] = 99.0                         # hors bornes
    obs = pd.concat([obs, obs.iloc[:10]])                    # doublons
    clean, report = cleaning.clean_observations(obs, stations, verbose=False)
    assert pd.api.types.is_datetime64_any_dtype(clean["time"])
    assert not clean.duplicated(["station_id", "time"]).any()
    assert clean["temperature"].max() < 45
    assert report.attrs["doublons_supprimes"] == 10
    assert clean["humidity"].between(0, 100).all() or clean["humidity"].isna().any()


def test_short_gap_interpolated(stations):
    obs = generate_synthetic(stations, "2024-01-01", "2024-01-02", seed=4, inject_defects=False)
    mask = (obs["station_id"] == "REN") & (obs["time"] == pd.Timestamp("2024-01-01 10:00"))
    obs.loc[mask, "temperature"] = np.nan
    clean, _ = cleaning.clean_observations(obs, stations, verbose=False, spatial_check=False)
    v = clean.loc[(clean["station_id"] == "REN") & (clean["time"] == pd.Timestamp("2024-01-01 10:00")), "temperature"]
    assert v.notna().all()


def test_time_features_cyclic():
    tf = features.time_features(pd.to_datetime(["2024-01-01 00:00", "2024-01-01 06:00", "2024-07-01 12:00"]))
    np.testing.assert_allclose(tf["hour_sin"].iloc[1], 1.0, atol=1e-9)
    np.testing.assert_allclose(tf[["hour_sin", "hour_cos"]].pow(2).sum(axis=1), 1.0)


# ----------------------------------------------------------------------------- Anti-fuite
class TestNoLeakage:
    def test_disjoint_sets(self, small_data, stations):
        _, wide = small_data
        tr, te = ev.spatial_folds(stations, 5, "random", 0)[0]
        train, test = features.build_train_test(wide, stations, tr, te)
        assert set(train["station_id"]).isdisjoint(te)
        assert set(test["station_id"]) <= set(te)

    def test_overlap_raises(self, small_data, stations):
        _, wide = small_data
        ids = list(stations["station_id"])
        with pytest.raises(AssertionError):
            features.build_train_test(wide, stations, ids[:30], ids[29:])

    def test_masked_values_never_used(self, small_data, stations):
        """Modifier les valeurs des stations masquées ne doit changer AUCUNE feature."""
        _, wide = small_data
        tr, te = ev.spatial_folds(stations, 5, "random", 1)[0]
        tr_a, te_a = features.build_train_test(wide, stations, tr, te)
        w2 = wide.copy()
        w2[te] = 1e6
        tr_b, te_b = features.build_train_test(w2, stations, tr, te)
        cols = features.FEATURE_COLUMNS
        pd.testing.assert_frame_equal(tr_a[cols], tr_b[cols])
        pd.testing.assert_frame_equal(te_a[cols], te_b[cols])

    def test_self_excluded_from_training_neighbors(self, small_data, stations):
        """La valeur d'une station d'entraînement n'entre pas dans ses propres features."""
        _, wide = small_data
        ids = list(stations["station_id"])
        df = features.build_feature_table(wide, stations, ids, ids)
        assert (df["nb_d1"] > 0.5).all()          # la plus proche voisine n'est jamais elle-même

    def test_spatial_folds_partition(self, stations):
        for method in ["random", "cluster"]:
            folds = ev.spatial_folds(stations, 5, method)
            tested = [s for _, te in folds for s in te]
            assert sorted(tested) == sorted(stations["station_id"])

    def test_blocked_time_gap(self):
        times = pd.date_range("2024-01-01", periods=24 * 40, freq="h")
        for tr, te in ev.blocked_time_blocks(times, 4, gap_hours=48):
            assert not (tr & te).any()
            gap = np.abs(times[tr].to_numpy()[:, None] - times[te].to_numpy()[None, :]).min()
            assert gap > pd.Timedelta(hours=48)


# ----------------------------------------------------------------------------- Modèles ML
def test_ml_models_fit_predict(small_data, stations):
    _, wide = small_data
    cfg = PipelineConfig()
    tr, te = ev.spatial_folds(stations, 5, "random", 0)[0]
    train, test = features.build_train_test(wide, stations, tr, te)
    for name, params in [("RandomForest", dict(n_estimators=10)), ("LightGBM", dict(n_estimators=30, verbose=-1)),
                         ("MLP", dict(hidden_layer_sizes=(16,), max_iter=50))]:
        m = mdl.make_model(name, params, cfg.random_state).fit(train, train["y"])
        p = m.predict(test)
        assert p.shape == (len(test),) and np.isfinite(p).all()


def test_geo_helpers():
    assert geo.is_land([48.1], [-1.7])[0]           # Rennes : terre
    assert not geo.is_land([47.8], [-4.8])[0]       # Atlantique : mer
    assert geo.distance_to_coast([48.65], [-2.02])[0] < 3
    assert geo.distance_to_coast([48.11], [-1.68])[0] > 40
