# ALANA 0.1 · Protocolo inicial

Fijado antes del primer cálculo de aciertos. Estudio exploratorio local, sin registro externo.

**Hipótesis mecánica.** En una red de celdas binarias que aprende por presencia, se puede calcular la salida de todos los reentrenamientos que omiten un grupo mediante una sola propagación de cambios etiquetados. El número de operaciones por ventana debe quedar acotado por el circuito, aun cuando crece el número de fuentes. Una discrepancia con la referencia invalida la hipótesis para el programa.

**Hipótesis de utilidad.** Filtrar las salidas sensibles a un único grupo reducirá la tasa de errores entre las respuestas emitidas frente al mismo circuito sin filtro. Exigimos cobertura de al menos 25 % en ambos exámenes. La mejora frente a un perceptrón con igual cobertura se medirá por separado. Si el perceptrón obtiene menor riesgo, no se recomendará ALANA por precisión. No se usará el examen para ajustar reglas.

## Datos y tarea

Universal Dependencies r2.15. Entrenamiento exclusivo con Spanish GSD train. El prefijo de sent_id antes de -s agrupa oraciones en 29 bloques. Los bloques no son autores ni fuentes estadísticamente independientes. Pruebas en GSD test y AnCora test. Excluir oraciones idénticas de entrenamiento y duplicados internos, normalizando mayúsculas y espacios. Usar palabras CoNLL-U con ID entero, sin filas de contracciones ni nodos vacíos. Seleccionar posiciones DET cuya forma sea el, la, los o las. La etiqueta DET solo selecciona huecos. Ocultar el artículo y entregar al modelo la palabra anterior y las dos siguientes. Informar por separado los casos de primera palabra posterior ausente en esa posición en entrenamiento. Es restauración con contexto derecho, sin generación causal.

## Modelos

- ALANA tiene dos salidas binarias aprendidas por presencia. La palabra siguiente completa tiene prioridad si hay unanimidad. Si falla, votar entre ramas de sufijos, contexto izquierdo y contexto derecho, cada una con retroceso de lo más específico a lo más general. Un empate devuelve desconocido. El decodificador requiere ambos bits.
- Comparar la salida original, la que exige invariancia a cada omisión, una regla conservadora que exige estabilidad de cada rama y un control de frecuencia global.
- Comparar contra perceptrón multiclase promediado de cinco pasadas con los mismos rasgos. Ordenar por margen para igualar el número de respuestas, sin mirar etiquetas del examen. Desempatar por orden de entrada.
- Verificar cada ejemplo contra un recálculo independiente sin compresión. Repetir 29 veces retirando un bloque entero. Contar cualquier diferencia, incluido el paso de o hacia desconocido. Incluir un control con dos omisiones simultáneas y otro con etiquetas permutadas.

## Criterios

Publicar aciertos, errores, silencios, cobertura, riesgo selectivo y diferencia de riesgo, con sensibilidad por grupos. Los resultados en grupos pequeños serán descriptivos. Contrastar tiempo de cómputo y estados lógicos con varias escalas y separar coste de entrenamiento de consulta. Medir en CPU. No inferir julios a partir del tiempo. La estabilidad de la salida se refiere a la predicción base. No implica verdad, protección frente a dos fuentes, sustitución de datos o borrado físico.
