# Gestos de SignaVision (ML-01)

SignaVision reconoce **5 gestos estáticos de una mano**. Las etiquetas son exactas: en minúsculas, en inglés y sin espacios. Se usan igual en el dataset, en el modelo y en la app.

| # | Etiqueta | Nombre | Cómo se hace | En qué se diferencia |
|---|---|---|---|---|
| 1 | `fist` | Puño | Todos los dedos cerrados, el pulgar por encima de los dedos. | Ninguna punta queda lejos de la palma. |
| 2 | `palm` | Palma abierta | Los cinco dedos estirados y algo separados, la palma hacia la cámara. | Todas las puntas quedan lejos de la muñeca. |
| 3 | `thumbs_up` | Pulgar arriba | Puño cerrado con el pulgar estirado hacia arriba. | Como `fist`, pero con la punta del pulgar (4) lejos y por encima del resto. |
| 4 | `peace` | Paz / V | Índice y medio estirados y separados en V. Anular, meñique y pulgar recogidos. | Solo están lejos de la palma las puntas 8 y 12. |
| 5 | `ok` | OK | Las puntas del pulgar (4) y del índice (8) se tocan formando un círculo. Medio, anular y meñique estirados. | Las puntas 4 y 8 están juntas. Se distingue de `palm` por el círculo. |

## Criterios para grabar

- Mano completa dentro del encuadre, a entre 40 y 100 cm de la cámara.
- Variar la distancia, la inclinación (±30°) y la posición en la imagen.
- El dataset se graba con **la mano derecha**. La izquierda se cubre en el entrenamiento espejando las muestras de train (x → -x), y se graban unas pocas muestras de la izquierda **solo para test**.
- Usar siempre `Camera` y `HandDetector` del repo, sin flips extra (`Camera` ya espeja el frame).

## Fuera de alcance

SignaVision no es un traductor de lengua de señas. Solo reconoce estos 5 gestos estáticos.
