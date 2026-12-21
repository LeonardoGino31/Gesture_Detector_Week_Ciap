# Estructura del dataset (ML-02)

## Archivos

Hay un CSV por persona en `data/raw/`, en UTF-8, con una fila por muestra. Los genera `src/ml/collect_data.py`, y cada sesión nueva se agrega al final del archivo de esa persona.

| Archivo | Persona | Muestras | Mano derecha | Mano izquierda |
|---|---|---|---|---|
| `data/raw/gestos_persona1.csv` | `persona1` | 1.955 | 1.308 | 647 |
| `data/raw/gestos_persona2.csv` | `persona2` | 1.478 | 1.278 | 200 |
| **Total** | | **3.433** | **2.586** | **847** |

`training.py` y `notebooks/eda.ipynb` leen todos los CSV de `data/raw/`. Para sumar a una persona nueva, basta con grabarla en su propio archivo:

```powershell
python -m src.ml.collect_data --person persona3 --output data/raw/gestos_persona3.csv
```

## Columnas (66)

| Columna | Tipo | Descripción |
|---|---|---|
| `label` | texto | Una de `fist`, `palm`, `thumbs_up`, `peace`, `ok` |
| `person` | texto | Id anónimo de quien grabó (`persona1`, `persona2`). Sirve para dividir por participante |
| `handedness` | texto | `Right` o `Left`: la mano real, ya corregida por `HandDetector` |
| `x0, y0, z0, …, x20, y20, z20` | float | Los 21 landmarks **crudos** de MediaPipe, en su orden oficial |

Se guardan las coordenadas **crudas, sin normalizar**. Así se puede cambiar la normalización sin volver a grabar. La normalización vive en una sola función, `src/ml/preprocessing.normalize_landmarks`, que se usa igual en el entrenamiento y en tiempo real.

## Del CSV al modelo

1. Leer todos los CSV de `data/raw/` y quitar duplicados exactos.
2. Dividir la mano derecha en train / val / test (70 / 15 / 15), estratificado por gesto y persona, **antes** de cualquier transformación que aprenda de los datos.
3. Aplicar `normalize_landmarks` a cada fila: queda un vector `(63,)` centrado en la muñeca y escalado con la distancia de la muñeca al punto 9.
4. Solo en train, agregar una copia espejada de cada muestra con `mirror_features`, para cubrir la mano izquierda.
5. Las muestras con `handedness == "Left"` se usan solo como test.
6. Dentro del Pipeline del modelo, los 63 valores se convierten en 35 características de forma de la mano (`src/ml/features.py`): ángulos de articulación, extensión de cada dedo, distancias entre puntas y dirección del pulgar. Esto hace que el modelo dependa menos de la cámara y de la persona.

## Limpieza aplicada

- Durante la grabación de la persona 1, 172 muestras de `thumbs_up` quedaron con la etiqueta `palm`. Se reetiquetaron por geometría: cociente muñeca→medio / muñeca→nudillo < 1,3 y la punta del pulgar por encima de su base (`y4 < y2`), sin filas dudosas.
- 0 valores faltantes y 0 duplicados exactos en los dos archivos.
