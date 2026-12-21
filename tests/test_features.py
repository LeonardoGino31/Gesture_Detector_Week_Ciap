import numpy as np

from src.ml.features import NUM_SHAPE_FEATURES, hand_shape_features
from src.ml.preprocessing import mirror_features, normalize_landmarks


def _hand(seed=0):
    return normalize_landmarks(np.random.default_rng(seed).random((21, 3)))


def test_shape_for_one_and_many():
    assert hand_shape_features(_hand()).shape == (1, NUM_SHAPE_FEATURES)
    batch = np.vstack([_hand(0), _hand(1), _hand(2)])
    assert hand_shape_features(batch).shape == (3, NUM_SHAPE_FEATURES)


def test_angles_and_distances_ignore_the_mirror():
    hand = _hand()
    a, b = hand_shape_features(hand), hand_shape_features(mirror_features(hand))
    # ángulos, extensiones y distancias (las primeras 28) no cambian al espejar
    np.testing.assert_allclose(a[:, :28], b[:, :28], atol=1e-5)


def test_values_are_finite():
    assert np.isfinite(hand_shape_features(_hand())).all()
