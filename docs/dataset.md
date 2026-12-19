# Estructura del dataset (ML-02)

## Archivo

`data/raw/gestos.csv`: un CSV en UTF-8 con una fila por muestra. Lo genera `src/ml/collect_data.py` y cada nueva sesión de grabación se agrega al final.

## Columnas (66)

| Columna | Tipo | Descripción |
|---|---|---|
| `label` | texto | Una de `fist`, `palm`, `thumbs_up`, `peace`, `ok` |
| `person` | texto | Id de quien grabó (p. ej. `frank`, `gino`). Sirve para dividir por participante |
| `handedness` | texto | `Right` o `Left`: la mano real, ya corregida por `HandDetector` |
| `x0, y0, z0, …, x20, y20, z20` | float | Los 21 landmarks **crudos** de MediaPipe, en su orden oficial |

Se guardan las coordenadas **crudas, sin normalizar**. Así se puede cambiar la normalización sin volver a grabar. La normalización vive en una sola función, `src/ml/preprocessing.normalize_landmarks`, que se usa igual en entrenamiento y en tiempo real.

## Del CSV al modelo

1. Leer el CSV con pandas.
2. Dividir en train/val/test **antes** de cualquier transformación que aprenda de los datos (escalado).
3. Aplicar `normalize_landmarks` a cada fila: queda un vector `(63,)` centrado en la muñeca y escalado con la distancia de la muñeca al punto 9.
4. Solo en train, agregar una copia espejada de cada muestra con `mirror_features` para cubrir la mano izquierda.
5. Las muestras con `handedness == "Left"` se usan solo como test.

## Metas

- Unas 250 muestras por gesto y por persona con la mano derecha.
- Unas 40 muestras por gesto con la mano izquierda, solo para test.
- Si es posible, al menos 2 personas.
