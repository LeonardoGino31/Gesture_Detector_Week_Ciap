import numpy as np
import pytest

from src.ml.prediction import DEFAULT_MODEL, GesturePredictor

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL.exists(), reason="Falta models/gesture_model.joblib"
)


def _hand():
    rng = np.random.default_rng(0)
    return rng.random((21, 3)).astype(np.float32)


def test_predict_usa_el_mismo_resultado_que_predict_proba():
    predictor = GesturePredictor(threshold=0.0, reject_scale=None)
    hand = _hand()
    probs = predictor.predict_proba(hand)
    label, confidence = predictor.predict(hand)
    assert label == max(probs, key=probs.get)
    assert confidence == pytest.approx(max(probs.values()))


def test_sin_rechazo_no_calcula_distancia():
    predictor = GesturePredictor(threshold=0.0, reject_scale=None)
    predictor.predict(_hand())
    assert predictor.last_distance is None
