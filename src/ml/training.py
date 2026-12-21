"""Entrenamiento y comparación de modelos (ML-06 a ML-12).

Uso (desde la raíz del repo):
    python -m src.ml.training                      # todos los CSV de data/raw/
    python -m src.ml.training --data data/raw/gestos.csv data/raw/gestos_gino.csv

Qué hace:
1. ML-06: carga los CSV, quita duplicados y separa train/val/test estratificado
   con la mano derecha. Las muestras de la mano izquierda quedan solo para test.
2. Normaliza con normalize_landmarks y espeja SOLO el train (mano izquierda
   simulada), después del split, para no tener leakage.
3. ML-07/08/09: entrena KNN, SVM (calibrado) y Random Forest. Cada Pipeline
   convierte los 63 valores en características de forma (src/ml/features.py),
   las escala con StandardScaler y clasifica.
4. ML-10: compara accuracy y F1 macro en val, test, mano izquierda y dejando a
   una persona fuera (si hay 2 o más personas).
5. ML-11: elige el modelo con mejor F1 dejando una persona fuera, que es lo que
   mide cómo funciona con alguien nuevo. Con una sola persona, usa val.
6. ML-12: lo reentrena con train + val, lo exporta con joblib y guarda el
   rechazo por distancia (gesture_rejector.joblib) para el "no reconocido".
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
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
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.ml.features import hand_shape_features
from src.ml.preprocessing import (
    GESTURES,
    RAW_COLUMNS,
    mirror_features,
    normalize_landmarks,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "raw"
DEFAULT_MODEL = ROOT / "models" / "gesture_model.joblib"
DEFAULT_REPORTS = ROOT / "reports"
REJECTOR_NAME = "gesture_rejector.joblib"

REJECT_NEIGHBORS = 5
REJECT_PERCENTILE = 99


# ---------------------------------------------------------------- datos (ML-06)


def _csv_files(paths):
    files = []
    for path in paths:
        path = Path(path)
        files.extend(sorted(path.glob("*.csv")) if path.is_dir() else [path])
    if not files:
        raise FileNotFoundError(f"No hay CSV en: {[str(p) for p in paths]}")
    return files


def load_dataset(paths):
    """Lee uno o varios CSV (o carpetas), valida columnas y quita duplicados."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    df = pd.concat([pd.read_csv(f) for f in _csv_files(paths)], ignore_index=True)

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

    La estratificación es por gesto y persona, para que cada persona aparezca
    en las tres particiones.

    Returns:
        dict con los DataFrames "train", "val", "test" y "left".
    """
    right = df[df["handedness"] != "Left"]
    left = df[df["handedness"] == "Left"]

    strata = right["label"] + "|" + right["person"]
    train_val, test = train_test_split(
        right, test_size=test_size, stratify=strata, random_state=seed
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val["label"] + "|" + train_val["person"],
        random_state=seed,
    )
    return {"train": train, "val": val, "test": test, "left": left}


def augment_with_mirror(X, y):
    """Agrega una copia espejada de cada muestra (solo para train)."""
    return np.vstack([X, mirror_features(X)]), np.concatenate([y, y])


# ------------------------------------------------------- modelos (ML-07 a 09)


def _pipeline(classifier):
    return Pipeline(
        [
            ("shape", FunctionTransformer(hand_shape_features)),
            ("scaler", StandardScaler()),
            ("clf", classifier),
        ]
    )


def get_models(seed=42):
    """Los tres candidatos, con el mismo preprocesamiento dentro del Pipeline."""
    return {
        # Votación simple: la confianza es la fracción de vecinos que coinciden
        "knn": _pipeline(KNeighborsClassifier(n_neighbors=7)),
        # SVC(probability=True) está deprecado desde sklearn 1.9
        "svm": _pipeline(
            CalibratedClassifierCV(
                SVC(kernel="rbf", C=10, random_state=seed), ensemble=False
            )
        ),
        "random_forest": _pipeline(
            RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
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


def leave_one_person_out(df, model):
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
    # Figure sin pyplot: no usa Tkinter, así no hay TclError en Windows
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_estimator(
        model, X, y, labels=GESTURES, cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


# --------------------------------------------- rechazo por distancia (ML-12)


def neighbor_distance(model, X_reference, X_query, k=REJECT_NEIGHBORS):
    """Distancia media a los k vecinos de entrenamiento más cercanos."""
    transform = model[:-1]
    nn = NearestNeighbors(n_neighbors=k).fit(transform.transform(X_reference))
    return nn.kneighbors(transform.transform(X_query))[0].mean(axis=1)


def build_rejector(model, X_fit, threshold, k=REJECT_NEIGHBORS):
    """Vecinos del modelo final + el umbral de distancia calibrado."""
    nn = NearestNeighbors(n_neighbors=k).fit(model[:-1].transform(X_fit))
    return {"nn": nn, "k": k, "threshold": float(threshold)}


# ------------------------------------------------------------ flujo completo


def run(data_paths, model_path, reports_dir, seed=42):
    df = load_dataset(data_paths)
    splits = split_dataset(df, seed=seed)
    print("Personas:", sorted(df["person"].unique()))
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
                "leave_one_person_out_f1": leave_one_person_out(df, model),
            }
        )
        save_confusion_matrix(
            model,
            X_test,
            y_test,
            f"{name} - test",
            figures_dir / f"confusion_{name}.png",
        )
        if len(y_left):
            save_confusion_matrix(
                model,
                X_left,
                y_left,
                f"{name} - mano izquierda",
                figures_dir / f"confusion_{name}_left.png",
            )

    comparison = pd.DataFrame(rows)
    has_lopo = comparison["leave_one_person_out_f1"].notna().all()
    criterion = "leave_one_person_out_f1" if has_lopo else "val_f1_macro"
    comparison = comparison.sort_values(
        [criterion, "val_f1_macro"], ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    # ML-11: el mejor con una persona nueva (o en val si solo hay una persona)
    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name]
    print(f"\nModelo elegido: {best_name} (criterio: {criterion})")
    print(classification_report(y_test, best.predict(X_test), digits=3))

    # Umbral de distancia: percentil 99 de val contra train
    threshold = np.percentile(
        neighbor_distance(best, X_train, X_val), REJECT_PERCENTILE
    )

    # ML-12: reentrenar con train + val y exportar modelo y rechazo
    X_full, y_full = augment_with_mirror(
        *build_features(pd.concat([splits["train"], splits["val"]]))
    )
    final_model = clone(get_models(seed)[best_name]).fit(X_full, y_full)
    rejector = build_rejector(final_model, X_full, threshold)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    joblib.dump(rejector, model_path.with_name(REJECTOR_NAME))

    accepted = {
        "test": float((neighbor_distance(best, X_train, X_test) <= threshold).mean()),
    }
    if len(y_left):
        dist_left = neighbor_distance(best, X_train, X_left)
        accepted["left"] = float((dist_left <= threshold).mean())

    info = {
        "model": best_name,
        "selection_criterion": criterion,
        "labels": list(final_model.classes_),
        "input_dim": int(X_full.shape[1]),
        "people": sorted(df["person"].unique()),
        "samples": {name: len(part) for name, part in splits.items()},
        "rejection": {
            "neighbors": REJECT_NEIGHBORS,
            "percentile": REJECT_PERCENTILE,
            "threshold": round(float(threshold), 4),
            "accepted_share": {k: round(v, 4) for k, v in accepted.items()},
        },
        "metrics": comparison.to_dict(orient="records"),
    }
    with (reports_dir / "model_info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"Modelo guardado en {model_path}")
    return info


def main():
    parser = argparse.ArgumentParser(description="Entrenar el modelo de gestos")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[DEFAULT_DATA],
        help="CSV o carpetas con CSV (por defecto, todo data/raw/)",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.model, args.reports, seed=args.seed)


if __name__ == "__main__":
    main()
