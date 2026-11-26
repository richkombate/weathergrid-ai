"""Tests fonctionnels du démonstrateur Streamlit (streamlit.testing.AppTest)."""
from pathlib import Path

import pytest

from src.config import MODELS_DIR, PROCESSED_DIR

ROOT = Path(__file__).resolve().parents[1]
READY = all(p.exists() for p in [MODELS_DIR / "metadata.json", PROCESSED_DIR / "observations.parquet",
                                 PROCESSED_DIR / "grid.parquet", PROCESSED_DIR / "stations.csv"])
pytestmark = pytest.mark.skipif(not READY, reason="Modèles non entraînés : exécuter le notebook d'abord")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    return at


def test_app_loads_without_error(app):
    assert not app.exception, app.exception
    assert "WeatherGrid AI" in app.title[0].value
    assert len(app.selectbox) >= 2


def test_model_and_variable_switch(app):
    model_box = app.selectbox[1]
    for m in model_box.options:
        model_box.select(m).run()
        assert not app.exception, f"Erreur avec le modèle {m}"
    var_box = app.selectbox[0]
    var_box.select(var_box.options[-1]).run()
    assert not app.exception


def test_masking_rate_updates_metrics(app):
    app.slider[1].set_value(40).run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "MAE stations masquées" in labels
