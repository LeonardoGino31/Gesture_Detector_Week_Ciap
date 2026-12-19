import numpy as np
import pandas as pd
import pytest

from src.ml.prediction import GesturePredictor
from src.ml.preprocessing import FEATURE_DIM, GESTURES, RAW_COLUMNS
from src.ml.training import run, split_dataset


def _fake_dataset(path, people=("ana", "beto"), per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    bases = {gesture: rng.random((21, 3)) for gesture in GESTURES}
    rows = []
    for person in people:
        for gesture, base in bases.items():
            for _ in range(per_class):
                points = base + rng.normal(0, 0.01, (21, 3))
                rows.append([gesture, person, "Right", *points.reshape(-1)])
            for _ in range(5):
                points = base.copy()
                points[:, 0] = 1 - points[:, 0]  # mano izquierda simulada
                points += rng.normal(0, 0.01, (21, 3))
                rows.append([gesture, person, "Left", *points.reshape(-1)])
    df = pd.DataFrame(rows, columns=["label", "person", "handedness", *RAW_COLUMNS])
    df.to_csv(path, index=False)
    return df


def test_split_keeps_left_hand_out_of_train(tmp_path):
    df = _fake_dataset(tmp_path / "gestos.csv")
    splits = split_dataset(df)
    for name in ("train", "val", "test"):
        assert (splits[name]["handedness"] == "Right").all()
    assert (splits["left"]["handedness"] == "Left").all()
    assert set(splits["train"]["label"]) == set(GESTURES)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    _fake_dataset(tmp / "gestos.csv")
    model_path = tmp / "gesture_model.joblib"
    info = run(tmp / "gestos.csv", model_path, tmp / "reports")
    return tmp, model_path, info


def test_run_exports_model_and_reports(trained):
    tmp, model_path, info = trained
    assert model_path.exists()
    assert (tmp / "reports" / "model_comparison.csv").exists()
    assert info["feature_dim"] == FEATURE_DIM
    assert sorted(info["labels"]) == sorted(GESTURES)


def test_predictor_recognizes_gesture(trained):
    _, model_path, _ = trained
    df = pd.read_csv(model_path.parent / "gestos.csv")
    sample = df[df["handedness"] == "Right"].iloc[0]
    landmarks = sample[RAW_COLUMNS].to_numpy(dtype=np.float32).reshape(21, 3)

    label, confidence = GesturePredictor(model_path, threshold=0.0).predict(landmarks)
    assert label == sample["label"]
    assert 0.0 <= confidence <= 1.0
