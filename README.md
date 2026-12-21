# SignaVision

Prototipo del club de IA de ESPOL (Semana CIAP) que reconoce **5 gestos estáticos de una mano** en tiempo real con la webcam. No es un traductor de lengua de señas: el alcance son solo estos 5 gestos.

| Etiqueta | Gesto |
|---|---|
| `fist` | Puño |
| `palm` | Palma abierta |
| `thumbs_up` | Pulgar arriba |
| `peace` | Paz / V |
| `ok` | OK |

Cómo se hace cada uno: [`docs/gestos.md`](docs/gestos.md).

## Cómo funciona

```
Webcam ─► Camera (OpenCV, espejo) ─► HandDetector (MediaPipe HandLandmarker)
       ─► extract_landmarks: 21 puntos (x, y, z) ─► normalize_landmarks: vector (63,)
       ─► modelo: características de forma + StandardScaler + KNN ─► gesto o "no reconocido"
```

- **Visión (`src/vision/`):** captura, detección de la mano, extracción y dibujo de los 21 landmarks.
- **ML (`src/ml/`):** normalización compartida, características de forma, entrenamiento, comparación de modelos y predicción.
- **Contrato ML ↔ CV:** los dos lados usan la misma función `normalize_landmarks` (entrada `(21, 3)` float32, salida `(63,)` float32, centrada en la muñeca y escalada por la distancia muñeca → punto 9). La app solo usa `GesturePredictor`.

## Instalación (Windows, PowerShell)

```powershell
git clone https://github.com/LeonardoGino31/Gesture_Detector_Week_Ciap.git
cd Gesture_Detector_Week_Ciap
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell bloquea la activación: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`. El modelo de MediaPipe (`models/hand_landmarker.task`) y el modelo de gestos (`models/gesture_model.joblib` + `models/gesture_rejector.joblib`) ya vienen en el repo.

## Uso

### La aplicación

```powershell
python app.py
python app.py --threshold 0.8 --camera 1
python app.py --profile
```

`ESPACIO` inicia o pausa la detección, `Q` sale. En pantalla se ve el gesto, la confianza y los FPS. Con `--profile` la consola muestra cuánto tarda cada etapa; con `--width 640 --height 480` se fija la resolución de la cámara.

### Grabar más datos

```powershell
python -m src.ml.collect_data --person persona3 --output data/raw/gestos_persona3.csv
```

Teclas `1`–`5` eligen el gesto, `r` graba o pausa, `q` sale. Formato del CSV: [`docs/dataset.md`](docs/dataset.md).

### Entrenar

```powershell
python -m src.ml.training
```

Lee todos los CSV de `data/raw/`, compara KNN, SVM y Random Forest, elige el mejor y lo exporta a `models/`. Las métricas y las matrices de confusión quedan en `reports/`.

### Pruebas y estilo

```powershell
python -m pip install pytest
python -m pytest
python -m ruff check .
python -m ruff format .
```

## Resultados

Dataset: 3.433 muestras de 2 personas (1.955 y 1.478), con los 5 gestos balanceados. Detalle en `notebooks/eda.ipynb`.

| Modelo | F1 test | F1 mano izquierda | F1 con una persona nueva |
|---|---|---|---|
| **KNN (elegido)** | 0,987 | 0,965 | **0,953** |
| Random Forest | 0,992 | 0,965 | 0,933 |
| SVM | 0,995 | 0,958 | 0,931 |

- **F1 con una persona nueva:** se entrena con una persona y se prueba con la otra. Es la métrica que más se parece a la demo, y por eso se usa para elegir el modelo (ML-11). Todos los modelos son casi perfectos en test, porque ahí hay fotogramas muy parecidos a los de train.
- **Mano izquierda:** se graba con la derecha y el entrenamiento espeja las muestras. La izquierda real se usa solo para probar.
- **Características de forma:** con los 63 valores crudos, el F1 con una persona nueva era de 0,69. Con ángulos, extensión de los dedos, distancias entre puntas y dirección del pulgar (`src/ml/features.py`) sube a 0,95.

### "Gesto no reconocido"

La confianza del modelo casi nunca baja ante una pose que no es ninguno de los 5 gestos: con umbral 0,8 solo rechazaba el 11 % de esas poses. Por eso `GesturePredictor` también mide la **distancia de la mano a los ejemplos de entrenamiento** (5 vecinos más cercanos) y rechaza si es mayor que el umbral calibrado en validación (percentil 99) por `reject_scale`.

| `reject_scale` | Acepta gestos (derecha) | Acepta gestos (izquierda) | Rechaza poses raras |
|---|---|---|---|
| 1,0 | 97 % | 84 % | 99,8 % |
| **1,25 (por defecto)** | **97 %** | **94 %** | **97 %** |
| 1,5 | 99 % | 98 % | 89 % |

Las poses raras se simularon combinando dedos de `fist` y `palm` (solo índice, índice y meñique, pulgar y meñique, tres dedos, etc.). El umbral de confianza por defecto es 0,8.

## Rendimiento

| Etapa | Tiempo por fotograma |
|---|---|
| Cámara (webcam a 30 FPS) | Espera hasta el siguiente fotograma: uno cada 33 ms |
| MediaPipe | ~11 ms |
| Modelo de gestos con rechazo | ~1,9 ms (antes 2,8 ms) |
| Espejo y dibujo | < 1 ms |

La app va al ritmo de la webcam: el procesamiento completo tarda unos 16 ms, menos que los 33 ms entre fotogramas. En una prueba de 18.000 fotogramas (10 minutos a 30 FPS) el tiempo y la memoria se mantuvieron estables. Detalle y cómo repetir la medición: [`docs/rendimiento.md`](docs/rendimiento.md).

## Estructura

```
.github/workflows/quality.yml   CI: Ruff en cada push y PR a main
app.py                          aplicación en tiempo real
data/raw/                       un CSV por persona (ids anónimos)
docs/                           gestos, formato del dataset e informe de rendimiento
models/                         hand_landmarker.task, gesture_model.joblib, gesture_rejector.joblib
notebooks/eda.ipynb             análisis exploratorio
reports/                        métricas y matrices de confusión
scripts/benchmark.py            medición de rendimiento sin webcam
src/vision/                     camera, hand_detection, feature_extraction, drawing
src/ml/                         preprocessing, features, collect_data, training, prediction
tests/                          pruebas con pytest
```

## Limitaciones

- Solo 2 personas en el dataset: con alguien nuevo se espera un F1 alrededor de 0,95, y algo menor si hace los gestos muy distinto.
- `ok` depende del círculo entre pulgar e índice. Si la mano está de lado y el círculo se tapa, MediaPipe ubica peor esos puntos.
- Los gestos que más se confunden son `fist` con `thumbs_up` (según cuánto sobresalga el pulgar) y `ok` con `fist` o `palm`.
- El rechazo por distancia puede descartar gestos válidos de personas muy distintas a las del dataset. Si pasa, sube `reject_scale` o graba a esa persona.

## Autores

Proyecto de la Semana CIAP, ESPOL: [@Frannk777](https://github.com/Frannk777) y [@LeonardoGino31](https://github.com/LeonardoGino31).
