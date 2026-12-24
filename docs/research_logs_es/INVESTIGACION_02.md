# ALANA 0.2 · Aprender cuándo desconfiar de la propia memoria sin pesos ni coste cuadrático

**Pregunta de investigación.** ¿Puede una red sin pesos entrenables ni atención cuadrática aprender por sí misma cuándo desconfiar de sus propias asociaciones de memoria y superar a un perceptrón promediado a igual cobertura sobre tokens reales?

**Respuesta experimental.** Sí, en la tarea acotada de restauración de artículos en español sobre cuatro corpus de Universal Dependencies r2.15 (15.658 huecos en total). Entrenando exclusivamente en Spanish GSD train y bloqueando por huella SHA-256 código, controlador y perceptrón antes de evaluar los exámenes, **ALANA 0.2 superó al perceptrón promediado en los cuatro corpus y en los 28 puntos de la curva de cobertura (50 %, 70 %, 80 %, objetivo ~86,26 %, 90 %, 95 % y 100 %)**:

- **Regresión (GSD test + AnCora test, 6.189 respuestas):** **106 errores (1,71 %)** frente a **136 errores (2,20 %)** del perceptrón (-22,1 % de errores; **+0,48 pp**, IC 95 % por oraciones **[+0,28, +0,76] pp**, 2.000/2.000 réplicas a favor).
- **Confirmación reservada (Spanish PUD test + AnCora dev, nunca vistos en 0.1 ni en desarrollo, 7.318 respuestas):** **95 errores (1,30 %)** frente a **152 errores (2,08 %)** del perceptrón (-37,5 % de errores; **+0,78 pp**, IC 95 % por oraciones **[+0,54, +1,01] pp**, 2.000/2.000 réplicas a favor).
- **Verificación matemática e independiente:** **16 teoremas verificados en Lean 4.36.0** sin `sorryAx` ni Mathlib ([Alana02.lean](Alana02.lean)), **2 controles negativos rechazados** ([negativo02.log](resultados/v02/negativo02.log)) y **0 discrepancias** en el oráculo independiente de exclusión por bloque (215.250 consultas de examen = 2.583.000 ranuras + 38.347 consultas LOBO de entrenamiento, [oraculo02.json](resultados/v02/oraculo02.json)).

[Demostración interactiva](ALANA_02.html) · [Plan previo bloqueado](PROTOCOLO_02.md) · [Prueba formal en Lean 4](Alana02.lean) · [Huellas bloqueadas](resultados/v02/LOCK.json) · [Métricas completas](resultados/v02/metricas02.json)

---

## 1. Arquitectura de ALANA 0.2: memoria por bloques y circuitos discretos de confianza

ALANA 0.1 mostró que una sinapsis discreta puede propagar exactamente el efecto de retirar una fuente, pero perdía frente al perceptrón promediado (150 frente a 136 errores en 6.189 respuestas) porque descartaba toda información de frecuencia/conflicto y fijaba a mano la prioridad entre ramas.

ALANA 0.2 sustituye esas reglas manuales por dos mecanismos puramente discretos y sin pesos ([alana02.py](alana02.py)):

1. **Memoria categórica local con exclusión exacta de bloque (`Memory`):**
   - Indexa exactamente las mismas **12 ranuras fijas** de 0.1 (`1` palabra posterior, `5` sufijos, `3` contexto izquierdo + sufijo, `3` par de sufijos derechos).
   - Para cada clave guarda únicamente **8 enteros no negativos**: los 4 recuentos de apariciones por artículo (`el`, `la`, `los`, `las`) y los 4 recuentos de **bloques distintos** de entrenamiento que respaldaron cada artículo.
   - Durante el entrenamiento mantiene recuentos auxiliares por `(clave, bloque)` para que `read(x, omit=bloque)` devuelva exactamente el estado que tendría la memoria si todo el bloque de origen del ejemplo nunca hubiera existido (LOBO, *leave-one-block-out*). Al congelar el modelo (`alana02.json.gz`), los bloques se eliminan y ninguna etiqueta ni identificador de documento entra en la inferencia.

2. **Circuitos discretos de confianza entrenados por auto-omisión (LOBO):**
   - Para cada candidato $i \in \{0,1,2,3\}$, `evidence(records)` extrae un vector de **97 enteros** en $[0, 255]$: el índice de artículo y 8 estadísticas enteras por cada una de las 12 ranuras (`frecuencia`, `apoyos`, `bloques`, `fracción`, `género`, `número`, `ventaja` y `unánime`).
   - En entrenamiento, cada uno de los 38.347 ejemplos de GSD train se evalúa tras retirar **su bloque completo** (`omit=source`). Así el circuito aprende cuándo una asociación léxica o de sufijo falla fuera de su bloque de origen (por ejemplo, cuando `palabra.bloques <= 1`, cuando el sustantivo es invariable en número o cuando `derecha` contradice a `palabra`).
   - El controlador consta de **96 circuitos discretos de comparación** (árboles de decisión de profundidad máxima 12, hoja mínima 20, 20 atributos candidatos por nodo, criterio de entropía en entrenamiento offline). Cada nodo interno evalúa una compuerta de umbral entero (`row[feature] <= cut`) y cada hoja guarda únicamente dos enteros `(aciertos, total)`, devolviendo la fiabilidad entera suavizada `((aciertos + 1) * 1_000_000) // (total + 2)`.
   - Los 96 circuitos votan con **promedio entero no ponderado** (cero pesos entrenables, cero multiplicaciones matriciales, cero números en coma flotante en inferencia). La confianza final de la ventana es el **margen discreto entero** `mejor - segundo` en $[0, 10^6)$, directamente comparable al margen del perceptrón y nulo en caso de empate.

---

## 2. Verificación formal en Lean 4 y oráculo independiente

[Alana02.lean](Alana02.lean) verifica **16 teoremas** en Lean 4.36.0 sin Mathlib ni `sorryAx` ([lean02.log](resultados/v02/lean02.log)):

| Bloque | Teoremas verificados | Invariante garantizada |
|---|---|---|
| Memoria LOBO | `exactLoboTotal`, `exactLoboBlocks`, `blocks_le_total`, `singleBlockVulnerability`, `multiBlockResilience` | La resta incremental `readOmit` coincide exactamente con reentrenar sin el bloque `drop` tanto en recuentos como en bloques distintos; una asociación de 1 bloque desaparece al omitirlo y una de $\ge 2$ bloques sobrevive a cualquier omisión individual. |
| Circuitos discretos | `boundedWork`, `trustLtUnit`, `featureLocality`, `forestRange`, `marginLtUnit`, `marginZeroOnTie` | Trabajo local estrictamente acotado por la profundidad del árbol ($O(1)$ por ventana, independiente del tamaño del corpus o de la secuencia), salidas acotadas en $[0, 10^6)$, margen cero en empate e invarianza ante atributos ajenos a las compuertas del circuito (no pueden filtrar etiquetas ni IDs de documento). |
| Selección `keep` | `keepLength`, `keepExactQuota`, `keepOptimalThreshold`, `keepStableTieBreak`, `keepUnique` | Exactamente $k$ elementos seleccionados, todo elemento elegido tiene puntuación $\ge$ todo descartado, empates rotos estrictamente por orden de llegada y unicidad matemática de la máscara óptima. |

El verificador [verificar_lean02.py](verificar_lean02.py) comprueba además **2 controles negativos** que Lean rechaza explícitamente ([negativo02.log](resultados/v02/negativo02.log)): atribuir supervivencia de bloque a una memoria de un solo bloque tras omitirlo, e invertir el orden de selección en `keepMask`.

En paralelo, el oráculo independiente [oraculo02.py](oraculo02.py) reconstruyó tablas de frecuencias y conjuntos explícitos de fuentes desde cero para las 30 configuraciones (`None` + 29 bloques): **215.250 comprobaciones de examen (2.583.000 ranuras)** y **38.347 comprobaciones LOBO de entrenamiento**, con **0 discrepancias**.

---

## 3. Resultados bloqueados en cuatro corpus (regresión y confirmación reservada)

El entrenamiento exclusivo en GSD train y el bloqueo previo se registraron en [LOCK.json](resultados/v02/LOCK.json) (8 huellas SHA-256 de código + 4 huellas de artefactos entrenados) antes de ejecutar [evaluar02.py](evaluar02.py). Se verificó coincidencia bit a bit del perceptrón promediado frente a los CSV de ALANA 0.1 en los 7.175 casos de GSD test y AnCora test.

### 3.1 Comparación principal a igual cobertura

| Corpus | Respuestas / Total | ALANA 0.1 err. | Perceptrón err. | **ALANA 0.2 err.** | Reducción vs. Perc. | Ventaja (pp) | IC 95 % oraciones | IC 95 % documentos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSD test** (regresión) | 1.079 / 1.215 | 30 (2,78 %) | 23 (2,13 %) | **17 (1,58 %)** | -26,1 % | **+0,56 pp** | [-0,28, +1,24] | 3 bloques (LOGO: +0,29 a +0,82) |
| **AnCora test** (regresión) | 5.110 / 5.960 | 120 (2,35 %) | 113 (2,21 %) | **89 (1,74 %)** | -21,2 % | **+0,47 pp** | **[+0,21, +0,78]** | **[+0,21, +0,79]** (168 docs) |
| **Suma regresión** | **6.189 / 7.175** | **150 (2,42 %)** | **136 (2,20 %)** | **106 (1,71 %)** | **-22,1 %** | **+0,48 pp** | **[+0,28, +0,76]** | — |
| **PUD test** (reservado) | 2.181 / 2.528 | 37* (1,67 %) | 31 (1,42 %) | **17 (0,78 %)** | **-45,2 %** | **+0,64 pp** | **[+0,23, +1,00]** | **[+0,19, +1,06]** (382 docs) |
| **AnCora dev** (reservado) | 5.137 / 5.955 | 109* (2,15 %) | 121 (2,36 %) | **78 (1,52 %)** | **-35,5 %** | **+0,84 pp** | **[+0,49, +1,10]** | **[+0,39, +1,16]** (155 docs) |
| **Suma reservados** | **7.318 / 8.483** | — | **152 (2,08 %)** | **95 (1,30 %)** | **-37,5 %** | **+0,78 pp** | **[+0,54, +1,01]** | — |
| **Total 4 corpus** | **13.507 / 15.658** | — | **288 (2,13 %)** | **201 (1,49 %)** | **-30,2 %** | **+0,64 pp** | **[+0,48, +0,83]** | — |

*\*ALANA 0.1 opera a su cobertura natural (2.217/2.528 en PUD; 5.062/5.955 en AnCora dev). En los remuestreos emparejados (B = 2.000, recalculando los cortes de cobertura en cada réplica), ALANA 0.2 superó al perceptrón en el 100 % de las réplicas en AnCora test, AnCora dev, suma regresión y suma reservados, en el 99,9 % en PUD y en el 88,4 % en GSD test.*

### 3.2 Curva completa cobertura–riesgo (errores absolutos)

ALANA 0.2 obtuvo menos errores que el perceptrón en **28 de 28 combinaciones de corpus y cobertura**:

| Cobertura | GSD (A02 / Perc) | AnCora (A02 / Perc) | PUD reserv. (A02 / Perc) | AnCora dev reserv. (A02 / Perc) |
|---|---:|---:|---:|---:|
| **50 %** | **2** / 4 | **5** / 28 | **2** / 4 | **1** / 22 |
| **70 %** | **4** / 7 | **22** / 59 | **4** / 10 | **14** / 58 |
| **80 %** | **5** / 11 | **60** / 88 | **14** / 18 | **48** / 90 |
| **Objetivo (~86,3 %)** | **17** / 23 | **89** / 113 | **17** / 31 | **78** / 121 |
| **90 %** | **22** / 24 | **128** / 160 | **22** / 41 | **117** / 162 |
| **95 %** | **37** / 44 | **213** / 252 | **45** / 61 | **211** / 261 |
| **100 % (sin abst.)** | **60** / 75 | **374** / 388 | **97** / 110 | **353** / 391 |

### 3.3 Ablaciones causales: aprendizaje, selección y papel crítico de LOBO

Errores a cobertura objetivo emparejada:

| Variante | GSD (1.079) | AnCora (5.110) | PUD (2.181) | AnCora dev (5.137) | Qué aísla |
|---|---:|---:|---:|---:|---|
| **ALANA 0.2 (margen, 96 circuitos LOBO)** | **17** | **89** | **17** | **78** | Modelo completo |
| ALANA 0.2 (puntuación `best` sin margen) | 19 | 90 | 18 | **76** | Sin resta del segundo candidato |
| ALANA 0.2 con **un solo árbol** LOBO | 23 | 102 | 19 | 101 | Sin ensamble (ya supera/empata al perceptrón) |
| **Ablación sin LOBO** (`omit=None`) | 26 | 200 | 55 | 193 | **Sin ocultar el bloque propio la confianza colapsa** |
| Solo memoria léxica/sufijo (`lookup`) | 42 | 200 | 44 | 213 | Sin circuito aprendido |
| Predicción ALANA 0.2 + ranking `lookup` | 34 | 170 | 38 | 174 | Efecto aislado de la corrección de predicciones |
| Predicción `lookup` + ranking ALANA 0.2 | 21 | 108 | 17 | 108 | Efecto aislado de aprender cuándo abstenerse |
| Perceptrón sobre las **preguntas elegidas por ALANA 0.2** | 21 | 99 | 18 | 106 | ALANA 0.2 también gana sobre exactamente las mismas preguntas |
| Perceptrón con su propia selección | 23 | 113 | 31 | 121 | Referencia principal con pesos |
| Control negativo (etiquetas barajadas) | 598 | 2.855 | 1.262 | 2.796 | Nivel de azar (~55 % de error, cero fugas) |

**Hallazgo central de las ablaciones:** retirar el entrenamiento LOBO dispara los errores de **201 a 474** en los 4 corpus (+136 %). Sin LOBO, los circuitos observan palabras que estuvieron presentes en su propio bloque y aprenden a sobreconfiar en `palabra`. Con LOBO, ALANA 0.2 contradijo su memoria inicial en **541 ocasiones** a lo largo de los 4 corpus: **corrigió 391 errores de `lookup`** frente a 95 aciertos perdidos (saldo neto de **+296 errores evitados**, por ejemplo `de _ principales marcas` → `las`, `de _ 50 nombres` → `los`, `de _ 15,4 %` → `el`).

### 3.4 Palabra posterior desconocida (`unseen_next`) y límites honestos

| Subconjunto `unseen_next` | GSD (n=189, k=163) | AnCora (n=1.078, k=930) | PUD (n=325, k=280) | AnCora dev (n=1.001, k=863) |
|---|---:|---:|---:|---:|
| Emparejado (~86,3 %): ALANA 0.2 / Perc. | 21 / **18** | **67** / 70 | **17** / 21 | **91** / 92 |
| Completo (100 %): ALANA 0.2 / Perc. | **29** / 33 | 125 / **115** | 33 / 33 | 153 / **140** |

**Lectura honesta de límites:**
1. En **palabras posteriores nunca vistas** a cobertura del 100 % (sin abstención), el perceptrón lineal aún supera a ALANA 0.2 en AnCora test (115 frente a 125) y AnCora dev (140 frente a 153), mientras que ALANA 0.2 lo supera en 3 de 4 corpus cuando puede abstenerse a cobertura emparejada (suma total en los 4 corpus: **196 frente a 201 errores**).
2. En el ejemplo clásico de 0.1 `que _ virus necesitan`, tanto ALANA 0.1, ALANA 0.2 como el perceptrón predicen `el` (oro `los`). `virus` aparece en 3 bloques de GSD train siempre en singular y el par combinado `("rus", "tan")` de la rama derecha nunca ocurrió en entrenamiento. Esto confirma que las 4 familias de claves manuales aún no representan por separado la morfología verbal de la palabra siguiente (`nxt[-3:] = "tan"`), objetivo natural para **ALANA 0.3**.
3. **Coste computacional separado:**

| Fase | ALANA 0.2 | Perceptrón promediado |
|---|---:|---:|
| Entrenamiento (CPU, 8 núcleos para bosque) | 86,72 s (memoria 1,19 s + LOBO 4,71 s + 96 circuitos 80,81 s) | 2,21 s (1 núcleo) |
| Inferencia local pura Python stdlib | **685 – 829 µs/consulta** ($O(1)$ por ventana; escalado 1k→38k: 650, 756, 1.384, 861 µs/q) | 10 – 16 µs/consulta |
| Selección por lote `keep` (10 sistemas) | 4,4 – 29,8 ms por corpus | incluido |
| Análisis bootstrap (B = 2.000 orac. + docs) | 0,51 – 4,26 s por corpus | incluido |
| Modelo comprimido en disco | **838.089 bytes (818 KiB)** (68.010 direcciones, 113.130 nodos, 0 pesos/floats) | 259.668 bytes (254 KiB) |

El coste de inferencia en Python puro de los 96 circuitos es ~50× mayor que el de un perceptrón lineal de 13 sumas, aunque permanece estrictamente acotado por ventana sin atención cuadrática y su estructura de comparadores enteros es directamente compilable a SIMD o hardware discreto. Incluso **un solo árbol** (1/96 del coste de inferencia) ya supera o empata al perceptrón en los 4 corpus.

---

## 4. Próximo paso hacia ALANA 0.3

ALANA 0.2 cierra el criterio fijado en 0.1 (cero discrepancias LOBO y menor error que el perceptrón a igual cobertura en dos corpus nuevos reservados). Para **ALANA 0.3**, el foco pasa a descubrir nuevas claves/conexiones de manera autónoma a partir de errores con alta confianza —como el sufijo independiente del verbo siguiente en `que _ virus necesitan`— y evaluar tareas secuenciales causales sin contexto futuro.
