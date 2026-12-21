# Informe de rendimiento (CV-11)

## Resumen

La aplicación va al ritmo de la webcam. Procesar un fotograma completo tarda unos **16 ms**, menos que los **33 ms** que pasan entre fotogramas de una webcam a 30 FPS. La etapa más pesada es MediaPipe (~11 ms). El modelo de gestos se optimizó de 2,8 ms a 1,9 ms sin cambiar ninguna predicción. En una prueba de 10 minutos, el tiempo y la memoria se mantuvieron estables.

## Cómo se midió

Hay dos herramientas:

| Herramienta | Qué mide | Necesita webcam |
|---|---|---|
| `python -m scripts.benchmark` | Modelo de gestos con manos reales del dataset, y espejo + MediaPipe en fotogramas sintéticos de 640×480, 1280×720 y 1920×1080 | No |
| `python app.py --profile` | Tiempo medio de cada etapa del bucle real: cámara, MediaPipe, modelo y dibujo | Sí |

Con `--profile`, presiona `ESPACIO` para empezar a detectar. Cada 150 fotogramas, y al salir con `Q`, la consola muestra algo así:

```
Resolucion de la camara: 640x480
[150 frames] camara: 18.6 ms | mediapipe: 11.8 ms | modelo: 1.9 ms | dibujo: 1.1 ms | total: 33.4 ms
    FPS maximo por procesamiento: 30
```

`camara` incluye la espera hasta que llega el siguiente fotograma, así que con una webcam a 30 FPS el total ronda los 33 ms aunque el cálculo sea menor.

Las mediciones de este informe se hicieron con `scripts/benchmark.py` en un CPU de 2 núcleos sin GPU, con Python 3.13, MediaPipe 1.2.3 y scikit-learn 1.9.1. Una laptop normal debería dar tiempos parecidos o mejores.

## Medición inicial y cuellos de botella

| Etapa | Tiempo por fotograma | Comentario |
|---|---|---|
| Cámara | Lo que falte hasta 33 ms | Es espera, no cálculo: la webcam entrega un fotograma cada 33 ms a 30 FPS |
| Espejo (`cv2.flip`) | 0,1 ms a 640×480 | Despreciable |
| MediaPipe (`detect_hand`) | ~11 ms | La etapa de cálculo más pesada |
| Modelo de gestos (`predict`) | 2,8 ms | Calculaba las características de la mano dos veces |
| Dibujo y `imshow` | < 1 ms | Despreciable |

El único cuello de botella que se podía arreglar en el código era el modelo: `predict()` pasaba la mano por el Pipeline para el clasificador y otra vez para el rechazo por distancia. Además, con `--reject-scale 0` seguía calculando la distancia aunque no se usara.

## Optimizaciones

| Cambio | Antes | Después |
|---|---|---|
| `GesturePredictor.predict` calcula las características una sola vez y las usa para el clasificador y para el rechazo | 2,8 ms | **1,9 ms** |
| Con el rechazo apagado (`--reject-scale 0`) ya no calcula la distancia | 2,5 ms | **1,1 ms** |

Se comprobó con 3.500 manos, 500 de ellas con ruido para forzar rechazos, que la etiqueta y la confianza son **idénticas** antes y después.

## Resolución de la cámara

| Resolución | Espejo | MediaPipe |
|---|---|---|
| 640×480 | 0,13 ms | 10,6 ms |
| 1280×720 | 0,41 ms | 11,0 ms |
| 1920×1080 | 0,91 ms | 12,0 ms |

MediaPipe reduce la imagen internamente antes de buscar la mano, así que una resolución más alta casi no lo vuelve más lento. Por eso **no se cambió la resolución por defecto**: además, el dataset se grabó con la resolución por defecto de cada cámara, y cambiar la proporción (4:3 a 16:9) deforma los landmarks normalizados. Si una webcam entrega muy pocos FPS en alta resolución, se puede fijar con `python app.py --width 640 --height 480`.

## Estabilidad

Se simuló el bucle de la app (espejo, MediaPipe, modelo, suavizado y dibujo) durante 18.000 fotogramas, que equivalen a 10 minutos a 30 FPS:

| Fotogramas | Tiempo por fotograma | Memoria |
|---|---|---|
| 3.000 | 16,9 ms | 305 MB |
| 6.000 | 15,9 ms | 340 MB |
| 9.000 | 15,7 ms | 340 MB |
| 12.000 | 16,1 ms | 340 MB |
| 15.000 | 15,8 ms | 340 MB |
| 18.000 | 15,6 ms | 340 MB |

La memoria sube al principio mientras MediaPipe se inicializa y después se queda fija. El tiempo no aumenta, así que no hay fugas ni acumulación.

## Limitaciones

- Con poca luz, muchas webcams bajan solas a 15 FPS para exponer más tiempo. En ese caso el total sube a ~66 ms y la app se ve más lenta aunque el cálculo sea el mismo. La solución es iluminar mejor, no cambiar el código.
- Con una mano en cámara, MediaPipe sigue la mano en lugar de buscarla en toda la imagen, así que su tiempo real puede ser algo distinto a los ~11 ms medidos sin mano. `python app.py --profile` da el valor exacto en cada PC.
- El modelo de gestos usa un CPU. Con 1,9 ms por mano no hace falta más.
