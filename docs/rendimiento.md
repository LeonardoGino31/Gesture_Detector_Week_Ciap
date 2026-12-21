# Informe de rendimiento (CV-11)

El modelo de gestos tarda unos **2 ms por fotograma**, así que no es el cuello de botella: lo que pese de verdad va a ser MediaPipe y la cámara. Esas dos etapas solo se pueden medir con la webcam real, en la PC de la demo.

## Cómo medir

```powershell
python app.py --profile
```

Presiona `ESPACIO` para empezar a detectar y deja la app corriendo al menos 2 minutos con la mano en cámara. Cada 150 fotogramas, y al salir con `Q`, imprime el tiempo medio de cada etapa:

```
[150 frames] camara: 30.1 ms | mediapipe: 18.4 ms | modelo: 2.1 ms | dibujo: 1.2 ms | total: 51.8 ms
    FPS maximo por procesamiento: 19
```

| Etapa | Qué incluye |
|---|---|
| `camara` | `camera.read()`: esperar el fotograma de la webcam y el espejo |
| `mediapipe` | `detect_hand()` y `extract_landmarks()` |
| `modelo` | `GesturePredictor.predict()`: normalización, características, KNN y rechazo |
| `dibujo` | Landmarks, panel, `imshow` y `waitKey` |

`camara` suele dominar porque espera a la webcam (unos 33 ms a 30 FPS). No es tiempo de cálculo.

## Medición inicial

| Etapa | PC de Gino (ms) | PC de Frank (ms) |
|---|---|---|
| `camara` | | |
| `mediapipe` | | |
| `modelo` | ~2 (medido sin webcam) | ~2 (medido sin webcam) |
| `dibujo` | | |
| **Total** | | |
| FPS en pantalla | | |

## Optimizaciones posibles (si hace falta)

| Si lo lento es… | Qué probar |
|---|---|
| `mediapipe` | Bajar la resolución de la cámara a 640×480, o detectar en un fotograma más pequeño con `cv2.resize` |
| `modelo` | Pasar `--reject-scale 0` (apaga el rechazo por distancia, ahorra ~1 ms) o predecir cada 2 fotogramas |
| `dibujo` | Quitar los números de los landmarks (`show_ids=False`) |

## Estabilidad

- [ ] 10 minutos seguidos sin cierres ni bajada de FPS.
- [ ] Tapar y destapar la cámara, sacar y meter la mano: la app sigue respondiendo.

## Conclusión

Completar después de medir: FPS final, etapa más lenta y qué se optimizó.
