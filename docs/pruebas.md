# Pruebas de integración y demo (CV-12)

## Integración

Todo el flujo corre en `app.py`. Las pruebas automáticas cubren la normalización, las características de forma, el entrenamiento y la predicción (`python -m pytest`). Lo que falta es probar la app completa con la webcam y con personas distintas.

| Criterio | Cómo se comprueba | Estado |
|---|---|---|
| La webcam captura video | `python app.py` abre la ventana con imagen | [ ] |
| Se detectan las manos y sus landmarks | Se dibuja el esqueleto de la mano | [ ] |
| Se reconocen los 5 gestos | Tabla de pruebas con usuarios | [ ] |
| Se controla la ausencia de manos | Sin mano aparece "Muestra tu mano" | [ ] |
| Una pose que no es ningún gesto se rechaza | Aparece "Gesto no reconocido" | [ ] |
| Pausa y salida | `ESPACIO` pausa y reanuda; `Q` y la X de la ventana cierran | [ ] |
| Errores controlados | Sin cámara, o con la cámara ocupada, aparece un mensaje y la app no se cae | [ ] |
| Rendimiento | `python app.py --profile`: ver `docs/rendimiento.md` | [ ] |

## Pruebas con usuarios

Cada persona hace cada gesto **10 veces** con la mano derecha y 5 con la izquierda. Entre intento e intento baja la mano y vuelve a ponerla. Un intento cuenta como acierto si el gesto correcto aparece en pantalla en menos de 2 segundos.

Conviene que al menos una persona no haya grabado datos para el dataset: es la prueba más parecida a la demo.

| Persona | Grabó datos | `fist` | `palm` | `thumbs_up` | `peace` | `ok` | Izquierda (25) | Total |
|---|---|---|---|---|---|---|---|---|
| Usuario 1 | Sí | /10 | /10 | /10 | /10 | /10 | /25 | /75 |
| Usuario 2 | Sí | /10 | /10 | /10 | /10 | /10 | /25 | /75 |
| Usuario 3 | No | /10 | /10 | /10 | /10 | /10 | /25 | /75 |

Además, cada persona prueba 3 poses que no son ninguno de los 5 gestos (por ejemplo, solo el índice, índice y meñique, o la mano de lado). Lo esperado es "Gesto no reconocido".

| Persona | Poses raras rechazadas |
|---|---|
| Usuario 1 | /3 |
| Usuario 2 | /3 |
| Usuario 3 | /3 |

## Errores y limitaciones encontradas

Anotar aquí lo que falle durante las pruebas: gesto, condición (luz, distancia, fondo, mano) y qué apareció en pantalla.

| Gesto | Condición | Resultado |
|---|---|---|
| | | |

## Guion de la demo (3 minutos)

1. Abrir con `python app.py` y explicar el flujo: cámara, MediaPipe, 21 puntos, modelo, gesto.
2. Presionar `ESPACIO` y mostrar los 5 gestos con la mano derecha.
3. Repetir 2 o 3 gestos con la mano izquierda.
4. Hacer una pose que no es ningún gesto: aparece "Gesto no reconocido".
5. Sacar la mano: aparece "Muestra tu mano".
6. Invitar a alguien del público a probar.
7. Cerrar con la tabla de resultados del README: F1 de 0,95 con una persona nueva.

Antes de la demo: buena luz de frente, fondo sin otras manos ni caras cerca, y la mano a unos 40–60 cm de la cámara.
