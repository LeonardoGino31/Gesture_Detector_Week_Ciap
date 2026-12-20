import numpy as np
import pytest

from src.ml.preprocessing import (
    FEATURE_DIM,
    RAW_COLUMNS,
    mirror_features,
    normalize_landmarks,
)


def _fake_hand(seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((21, 3)).astype(np.float32)


def test_output_shape():
    assert normalize_landmarks(_fake_hand()).shape == (FEATURE_DIM,)


def test_accepts_flat_input():
    hand = _fake_hand()
    np.testing.assert_allclose(
        normalize_landmarks(hand), normalize_landmarks(hand.reshape(-1))
    )


def test_wrist_is_origin_and_scale_is_one():
    features = normalize_landmarks(_fake_hand()).reshape(21, 3)
    np.testing.assert_allclose(features[0], 0.0, atol=1e-6)
    assert np.linalg.norm(features[9]) == pytest.approx(1.0, abs=1e-5)


def test_invariant_to_position_and_size():
    hand = _fake_hand()
    moved = hand * 0.5 + 0.2
    np.testing.assert_allclose(
        normalize_landmarks(hand), normalize_landmarks(moved), atol=1e-5
    )


def test_mirror_flips_only_x_and_is_reversible():
    features = normalize_landmarks(_fake_hand())
    mirrored = mirror_features(features)
    np.testing.assert_allclose(mirrored[0::3], -features[0::3])
    np.testing.assert_allclose(mirrored[1::3], features[1::3])
    np.testing.assert_allclose(mirror_features(mirrored), features)


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        normalize_landmarks(np.zeros((20, 3)))


def test_raw_columns_order():
    assert RAW_COLUMNS[:4] == ["x0", "y0", "z0", "x1"]
    assert len(RAW_COLUMNS) == FEATURE_DIM
