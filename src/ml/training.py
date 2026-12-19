"""Entrenamiento y comparación de modelos (ML-06 a ML-12).

Uso (desde la raíz del repo):
    python -m src.ml.training
    python -m src.ml.training --data data/raw/gestos.csv --seed 42

Qué hace:
1. ML-06: carga el CSV, quita duplicados y separa train/val/test estratificado con
   la mano derecha. Las muestras de la mano izquierda quedan solo para test.
2. Normaliza con normalize_landmarks y espeja SOLO el train (mano izquierda
   simulada), después del split, para no tener leakage.
3. ML-07/08/09: entrena KNN, SVM (calibrado) y Random Forest, cada uno en un
   Pipeline con StandardScaler, usando las mismas particiones.
4. ML-10: compara accuracy y F1 macro en val, test, mano izquierda y, si hay
   varias personas, dejando a una persona fuera.
5. ML-11: elige el modelo con mejor F1 macro en validación.
6. ML-12: lo reentrena con train + val y lo exporta con joblib.
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.ml.preprocessing import (
    GESTURES,
    RAW_COLUMNS,
    mirror_features,
    normalize_landmarks,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "raw" / "gestos.csv"
DEFAULT_MODEL = ROOT / "models" / "gesture_model.joblib"
DEFAULT_REPORTS = ROOT / "reports"


# ---------------------------------------------------------------- datos (ML-06)


def load_dataset(path):
    """Lee el CSV crudo, valida las columnas y quita duplicados exactos."""
    df = pd.read_csv(path)
    missing = {"label", "person", "handedness", *RAW_COLUMNS} - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {sorted(missing)}")

    unknown = set(df["label"]) - set(GESTURES)
    if unknown:
        raise ValueError(f"Etiquetas desconocidas: {sorted(unknown)}")

    df = df.dropna(subset=RAW_COLUMNS)
    df = df.drop_duplicates(subset=RAW_COLUMNS).reset_index(drop=True)
    return df


def build_features(df):
    """Aplica normalize_landmarks a cada fila. Devuelve X (n, 63) e y (n,)."""
    raw = df[RAW_COLUMNS].to_numpy(dtype=np.float32)
    X = np.vstack([normalize_landmarks(row) for row in raw])
    y = df["label"].to_numpy()
    return X, y


def split_dataset(df, seed=42, val_size=0.15, test_size=0.15):
    """Separa la mano derecha en train/val/test y deja la izquierda para test.

    Returns:
        dict con los DataFrames "train", "val", "test" y "left".
    """
    right = df[df["handedness"] != "Left"]
    left = df[df["handedness"] == "Left"]

    train_val, test = train_test_split(
        right, test_size=test_size, stratify=right["label"], random_state=seed
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val["label"],
        random_state=seed,
    )
    return {"train": train, "val": val, "test": test, "left": left}


def augment_with_mirror(X, y):
    """Agrega una copia espejada de cada muestra (solo para train)."""
    return np.vstack([X, mirror_features(X)]), np.concatenate([y, y])


# ------------------------------------------------------- modelos (ML-07 a 09)


def get_models(seed=42):
    """Los tres candidatos, cada uno con su StandardScaler dentro del Pipeline."""
    return {
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
            ]
        ),
        "svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    # SVC(probability=True) está deprecado desde sklearn 1.9
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=10, random_state=seed), ensemble=False
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(n_estimators=300, random_state=seed),
                ),
            ]
        ),
    }


# ------------------------------------------------------- evaluación (ML-10)


def score(model, X, y):
    if len(y) == 0:
        return {"accuracy": None, "f1_macro": None}
    pred = model.predict(X)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro")), 4),
    }


def leave_one_person_out(df, model, seed=42):
    """F1 macro promedio entrenando sin una persona y probando con ella."""
    right = df[df["handedness"] != "Left"]
    people = sorted(right["person"].unique())
    if len(people) < 2:
        return None

    scores = []
    for person in people:
        train_df = right[right["person"] != person]
        test_df = right[right["person"] == person]
        X_train, y_train = augment_with_mirror(*build_features(train_df))
        X_test, y_test = build_features(test_df)
        fitted = clone(model).fit(X_train, y_train)
        scores.append(f1_score(y_test, fitted.predict(X_test), average="macro"))
    return round(float(np.mean(scores)), 4)


def save_confusion_matrix(model, X, y, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X, y, labels=GESTURES, cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(title)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------ flujo completo


def run(data_path, model_path, reports_dir, seed=42):
    df = load_dataset(data_path)
    splits = split_dataset(df, seed=seed)
    print("Muestras:", {name: len(part) for name, part in splits.items()})

    X_train, y_train = augment_with_mirror(*build_features(splits["train"]))
    X_val, y_val = build_features(splits["val"])
    X_test, y_test = build_features(splits["test"])
    if len(splits["left"]):
        X_left, y_left = build_features(splits["left"])
    else:
        X_left, y_left = np.empty((0, X_train.shape[1])), np.array([])

    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    fitted = {}
    for name, model in get_models(seed).items():
        model.fit(X_train, y_train)
        fitted[name] = model
        val, test, left = (
            score(model, X_val, y_val),
            score(model, X_test, y_test),
            score(model, X_left, y_left),
        )
        rows.append(
            {
                "model": name,
                "val_accuracy": val["accuracy"],
                "val_f1_macro": val["f1_macro"],
                "test_accuracy": test["accuracy"],
                "test_f1_macro": test["f1_macro"],
                "left_hand_f1_macro": left["f1_macro"],
                "leave_one_person_out_f1": leave_one_person_out(df, model, seed),
            }
        )
        save_confusion_matrix(
            model,
            X_test,
            y_test,
            f"{name} - test",
            figures_dir / f"confusion_{name}.png",
        )

    comparison = pd.DataFrame(rows).sort_values("val_f1_macro", ascending=False)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    # ML-11: el mejor F1 macro en validación
    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name]
    print(f"\nModelo elegido: {best_name}")
    print(classification_report(y_test, best.predict(X_test), digits=3))

    # ML-12: reentrenar con train + val y exportar
    X_full, y_full = augment_with_mirror(
        *build_features(pd.concat([splits["train"], splits["val"]]))
    )
    final_model = clone(get_models(seed)[best_name]).fit(X_full, y_full)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    info = {
        "model": best_name,
        "labels": list(final_model.classes_),
        "feature_dim": int(X_full.shape[1]),
        "samples": {name: len(part) for name, part in splits.items()},
        "metrics": comparison.to_dict(orient="records"),
    }
    with (reports_dir / "model_info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"Modelo guardado en {model_path}")
    return info


def main():
    parser = argparse.ArgumentParser(description="Entrenar el modelo de gestos")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.model, args.reports, seed=args.seed)


if __name__ == "__main__":
    main()
