# ALANA 0.3 · Neurogénesis discreta y poda autónoma sin pesos ni coste cuadrático

**Pregunta de investigación.** ¿Puede una red sin pesos entrenables ni atención cuadrática **descubrir y podar de forma autónoma sus propias conexiones discretas** a partir de errores obstinados bajo exclusión de bloque (LOBO), y superar tanto a las claves diseñadas a mano de ALANA 0.2 como a un perceptrón promediado equipado con **exactamente las mismas claves descubiertas** —incluyendo dos corpus ciegos nuevos (uno de ellos de español hablado rural)?

**Respuesta experimental.** Sí. Partiendo de un universo simétrico de 76 esquemas discretos sobre la misma ventana de 3 palabras `(prev, word, nxt)` y bloqueando por huella SHA-256 código, topología y modelos antes de evaluar ([LOCK.json](resultados/v03/LOCK.json)), **ALANA 0.3 superó a ALANA 0.2, al perceptrón con topología igualada, al perceptrón con los 76 esquemas completos y a la ablación aleatoria en todos los bloques combinados (22.296 respuestas emparejadas sobre 25.847 tokens reales en 6 corpus)**:

- **Regresión 0.1 (`GSD test + AnCora test`, 6.189 respuestas):** **85 errores (1,37 %)** frente a 106 de ALANA 0.2 (IC 95 % **[+0,15, +0,49] pp**), **140** del perceptrón con topología igualada (-39,3 % de errores, IC **[+0,59, +1,14] pp**) y **132** del perceptrón de 76 esquemas.
- **Regresión 0.2 (`PUD test + AnCora dev`, 7.318 respuestas):** **81 errores (1,11 %)** frente a 95 de ALANA 0.2 (IC **[+0,09, +0,36] pp**), **145** del perceptrón igualado (-44,1 % de errores, IC **[+0,67, +1,14] pp**) y **142** del perceptrón de 76 esquemas.
- **Confirmación ciega nueva (`COSER` hablado rural + 250 documentos inéditos de `AnCora train`, 8.789 respuestas nunca usadas en 0.1, 0.2 ni desarrollo):** **148 errores (1,68 %)** frente a 167 de ALANA 0.2 (IC **[+0,10, +0,35] pp**), **241** del perceptrón con topología igualada (**-38,6 % de errores**, IC **[+0,81, +1,31] pp**) y **203** del perceptrón con los 76 esquemas (-27,1 % de errores).
- **Modo desde cero (*Tabula Rasa*, 0 ranuras humanas → 12 crecidas → 2 podadas → 10 ranuras finales, 643 KiB):** **336 errores** en los 6 corpus (1,51 %) frente a **368** de las 12 ranuras manuales de ALANA 0.2 (818 KiB) y **526 / 477** de los perceptrones.
- **Verificación matemática e independiente:** **13 teoremas verificados en Lean 4.36.0** sin `sorryAx` ni Mathlib ([Alana03.lean](Alana03.lean)), **3 controles negativos rechazados** ([negativo03.log](resultados/v03/negativo03.log)) y **0 discrepancias** en el oráculo LOBO independiente (215.250 consultas de examen = **3.444.000 ranuras** + 38.347 consultas LOBO de entrenamiento, [oraculo03.json](resultados/v03/oraculo03.json)).

[Explorador interactivo](ALANA_03.html) · [Plan previo bloqueado](PROTOCOLO_03.md) · [Prueba formal Lean 4](Alana03.lean) · [Topología descubierta](resultados/v03/topology.json) · [Huellas bloqueadas](resultados/v03/LOCK.json) · [Métricas completas](resultados/v03/metricas03.json)

---

## 1. Mecanismo autónomo de ALANA 0.3: neurogénesis y poda sin pesos

En ALANA 0.1 y 0.2 las 12 ranuras (`branches(x)`) estaban escritas a mano. ALANA 0.3 ([alana03.py](alana03.py), [descubrir03.py](descubrir03.py)) introduce un lenguaje finito de **76 esquemas discretos simétricos** sobre la misma ventana de 3 palabras `(0: izq, 1: pal, 2: der)`:
- **30 proyecciones atómicas:** palabra completa (`W`), sufijos de longitud 1–5 (`S`), prefijos de longitud 1–3 (`P`) y clase discreta de carácter (`K`: `BOS/EOS/NUM/ALPHA/PUNCT`) para las 3 posiciones.
- **46 composiciones binarias (`B`):** pares entre posiciones (`0×1`, `1×2`, `0×2`) y circunfijos prefijo+sufijo dentro de la misma palabra.

El motor estructural opera **exclusivamente** sobre `GSD train` (bajo LOBO exacto `omit=source` con predicciones *out-of-bag*) y valida con `GSD dev`:
1. **Cosecha de errores obstinados:** en cada ronda identifica los errores OOB de `GSD train` y multiplica ×4 el peso discreto de los errores con margen alto (errores confiados).
2. **Propuesta por resolución neta de errores:** puntúa cada esquema no utilizado premiando victorias multi-bloque (`bloques ≥ 2`, `ventaja > 110`) sobre errores todavía no resueltos y penalizando predicciones erróneas (evitando esquemas triviales que repitan la frecuencia global del masculino singular) junto con una penalización logarítmica por número de direcciones de memoria.
3. **Validación y poda sináptica hacia atrás:** tras crecer hasta converger (siempre respetando `|topología| ≤ MAX_SLOTS = 20`), prueba retirar cada ranura individualmente y poda cualquier conexión cuya retirada mantenga o mejore el objetivo de validación.

### Qué descubrió ALANA 0.3 en `GSD dev`

- **Desde cero (*Tabula Rasa*, 0 ranuras iniciales):** creció hasta 12 ranuras y **podó 2 redundantes** (`-izq.suf2`, `-der.suf2`), quedando en **10 ranuras** (`pal.pref1+pal.suf3`, `pal.suf1+der.suf1`, `der.suf4`, `pal.pal`, `der.suf1`, `pal.clase+der.suf3`, `izq.clase`, `der.pref1+der.suf2`, `pal.suf2+der.suf2`, `izq.pal+der.suf1`) con solo **33.820 direcciones** (45 % menos que las 62.105 de 0.2), bajando en `GSD dev` de 30/186 (ALANA 0.2) a **27/172** errores.
- **Expandiendo desde 0.2 (`seeded_v02`, seleccionada automáticamente en `GSD dev`):** conservó las 12 ranuras base y **descubrió 4 conexiones nuevas** (`+8.552` direcciones en total, 16 ranuras finales, todas portantes tras intentar podar):
  1. **`der.suf4`** (sufijo independiente de 4 letras de la palabra derecha — concordancia verbal y adjetival)
  2. **`der.pref1+der.suf1`** (circunfijo de la palabra derecha)
  3. **`der.suf3`** (sufijo independiente de 3 letras de la palabra derecha, p. ej. `-tan`, `-ias`, `-nes`)
  4. **`izq.suf2+der.suf2`** (conexión *cross-skip* directa entre palabra izquierda y palabra derecha, puenteando sustantivos ambiguos o desconocidos)

Curiosamente, al disponer de conexiones más discriminativas, los 96 circuitos discretos necesitaron **menos nodos** (105.088 frente a 113.130 en 0.2), de modo que **`alana03.json.gz` comprimido (825.777 bytes = 806 KiB) ocupa menos disco que ALANA 0.2 (818 KiB)** y un 43 % menos que el perceptrón de 76 esquemas (1.405 KiB).

---

## 2. Verificación formal en Lean 4 y oráculo independiente

[Alana03.lean](Alana03.lean) verifica **13 teoremas** en Lean 4.36.0 sin Mathlib ni `sorryAx` ([lean03.log](resultados/v03/lean03.log)):

| Bloque | Teoremas verificados | Garantía formal |
|---|---|---|
| Memoria LOBO dinámica | `exactCellLobo`, `dynSlotLoboExact`, `dynTopologyLoboExact`, `schemaLocality` | La lectura LOBO incremental sobre cualquier topología dinámica `T` coincide exactamente con reentrenar sin el bloque `drop`; los esquemas podados o inactivos (`s ∉ T`) tienen efecto nulo sobre la inferencia. |
| Neurogénesis y poda | `tabulaRasaValid`, `growStep_valid`, `growLoop_valid`, `pruneStep_valid`, `pruneLoop_valid`, `neurogenesisEndToEndBound` | Partiendo de `[]` o de cualquier topología válida, crecer y podar termina en pasos acotados, preserva ausencia de duplicados (`Nodup`), reduce o mantiene tamaño al podar y jamás supera `MAX_SLOTS = 20`. |
| Coste $O(1)$ y rango | `treeBoundedWork`, `boundedQueryWork03`, `trustLtUnit` | El trabajo total por ventana queda estrictamente acotado por `MAX_SLOTS + 4 * |ts| * D`, independiente de la longitud del documento $L$ y del tamaño del corpus $N$ (cero atención cuadrática). |

[verificar_lean03.py](verificar_lean03.py) confirma que Lean rechaza **3 controles negativos** ([negativo03.log](resultados/v03/negativo03.log)): superar `MAX_SLOTS`, duplicar una ranura existente y conservar soporte tras omitir un bloque único. El oráculo [oraculo03.py](oraculo03.py) verificó **0 discrepancias** sobre las 16 ranuras descubiertas (`215.250` consultas de examen = `3.444.000` ranuras + `38.347` consultas LOBO de entrenamiento).

---

## 3. Resultados bloqueados en 6 corpus (regresión + confirmación ciega)

### 3.1 Comparación principal a igual cobertura (~86,26 %)

| Corpus | Resp. / Total | **ALANA 0.3 (16 aut.)** | Tabula Rasa (10 aut.) | ALANA 0.2 (12 fijas) | Perc. igualado (16) | Perc. 76 esq. | Topol. azar (16) | IC 95 % vs Perc. ig. (orac.) | IC 95 % vs Perc. ig. (docs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSD test** (reg.) | 1.079 / 1.215 | **14 (1,30 %)** | 15 (1,39 %) | 17 (1,58 %) | 20 (1,85 %) | 22 (2,04 %) | 41 (3,80 %) | [-0,27, +1,37] | 3 bloques |
| **AnCora test** (reg.) | 5.110 / 5.960 | **71 (1,39 %)** | 72 (1,41 %) | 89 (1,74 %) | 120 (2,35 %) | 110 (2,15 %) | 171 (3,35 %) | **[+0,63, +1,26]** | **[+0,65, +1,22]** (168) |
| **PUD test** (reg.) | 2.181 / 2.528 | **17 (0,78 %)** | 18 (0,83 %) | **17 (0,78 %)** | 31 (1,42 %) | 27 (1,24 %) | 62 (2,84 %) | **[+0,27, +0,97]** | **[+0,27, +1,00]** (382) |
| **AnCora dev** (reg.) | 5.137 / 5.955 | 64 (1,25 %) | **58 (1,13 %)** | 78 (1,52 %) | 114 (2,22 %) | 115 (2,24 %) | 201 (3,91 %) | **[+0,70, +1,27]** | **[+0,65, +1,30]** (155) |
| **COSER hablado** (ciego) | 365 / 423 | 8 (2,19 %) | 19 (5,21 %) | **7 (1,92 %)** | 16 (4,38 %) | 13 (3,56 %) | 40 (10,96 %) | **[+0,82, +3,79]** | **[+0,89, +3,78]** (38) |
| **AnCora 250 docs** (ciego) | 8.424 / 9.766 | **140 (1,66 %)** | 154 (1,83 %) | 160 (1,90 %) | 225 (2,67 %) | 190 (2,26 %) | 326 (3,87 %) | **[+0,76, +1,27]** | **[+0,75, +1,28]** (250) |
| **Suma ciegos nuevos** | **8.789 / 10.189** | **148 (1,68 %)** | 173 (1,97 %) | 167 (1,90 %) | 241 (2,74 %) | 203 (2,31 %) | 366 (4,16 %) | **[+0,81, +1,31]** | — |
| **Total 6 corpus** | **22.296 / 25.847** | **314 (1,41 %)** | **336 (1,51 %)** | **368 (1,65 %)** | **526 (2,36 %)** | **477 (2,14 %)** | **841 (3,77 %)** | **[+0,81, +1,10]** | — |

*Nota de reproducibilidad sobre el control `perc_legacy02`: en `alana03.py` los sufijos exigen longitud mínima (`len(w) >= k`), eliminando el recorte duplicado de `nxt[-3:]` cuando `len(nxt) < 3` en `alana.py`; esto cambia levemente el perceptrón de 12 claves (24 vs. 23 errores en GSD, 23 vs. 31 en PUD, 137 vs. 136 en GSD+AnCora).*

### 3.2 Cobertura 100 % (sin abstención) y ablaciones de causalidad

Incluso al **100 % de cobertura sin abstención**, ALANA 0.3 superó a ALANA 0.2 y a todos los perceptrones en **6 de 6 corpus** (suma total sobre 25.847 tokens: **1.424 errores = 5,51 %** frente a **1.564** de ALANA 0.2, **1.596** del perceptrón igualado y **1.531** del perceptrón con 76 esquemas):

| Corpus (100 % cobertura) | **ALANA 0.3** | ALANA 0.2 | Perc. igualado (16) | Perc. 76 esq. | Topol. azar |
|---|---:|---:|---:|---:|---:|
| GSD test (1.215) | **52** | 60 | 70 | 61 | 85 |
| AnCora test (5.960) | **342** | 374 | 383 | 366 | 527 |
| PUD test (2.528) | **92** | 97 | 104 | 98 | 178 |
| AnCora dev (5.955) | **319** | 353 | 355 | 337 | 543 |
| COSER hablado (423) | **37** | 41 | 41 | 46 | 69 |
| AnCora 250 docs (9.766) | **582** | 639 | 643 | 623 | 942 |
| **Total 6 corpus (25.847)** | **1.424** | **1.564** | **1.596** | **1.531** | **2.344** |

**Aislamiento de mecanismos en los 6 corpus (22.296 respuestas a cobertura objetivo):**
1. **Neurogénesis guiada por errores vs. azar:** `314` errores frente a `841` con 16 esquemas aleatorios (**-62,7 % errores**, IC **[+2,09, +2,57] pp**).
2. **Poda sináptica (*Tabula Rasa*):** podar de 12 ranuras crecidas a 10 redujo errores totales de **340 a 336** mejorando en 5 de 6 corpus mientras recortó memoria.
3. **Necesidad de LOBO:** sin ocultar el bloque propio (`alana03_nolobo`), los errores se disparan de **314 a 794** (+153 %).
4. **Un solo árbol LOBO (`alana03_single_tree`):** obtiene **388 errores** en los 6 corpus (ya supera con holgura a los tres perceptrones: 526, 477 y 504).
5. **Perceptrón igualado sobre las preguntas elegidas por ALANA 0.3 (`perc_matched_same_questions`):** comete **404 errores** frente a **314** de ALANA 0.3 sobre exactamente las mismas 22.296 preguntas.
6. **Control negativo (etiquetas barajadas):** ~54–64 % de error (nivel de azar, cero fugas).

---

## 4. Análisis honesto de límites (palabras desconocidas, `virus` y latencia)

1. **Palabras posteriores desconocidas (`unseen_next`):** ALANA 0.3 redujo los errores de ALANA 0.2 al 100 % en **los 6 corpus** (suma: 573 vs. 601) y superó a todos los rivales a cobertura emparejada (suma: **302** vs. 319 de 0.2 y 309 de ambos perceptrones). Sin embargo, al 100 % sin abstención el perceptrón igualado aún conserva ventaja en `AnCora dev` (131 vs. 145) y `AnCora train` (221 vs. 232), mientras ALANA 0.3 gana en `GSD` (26 vs. 30), `AnCora test` (118 vs. 122), `PUD` (31 vs. 32) y `COSER hablado` (21 vs. 23).
2. **Caso `que _ virus necesitan`:** las nuevas conexiones (`der.suf3="-tan"`, `der.suf4="-itan"`) **más que duplicaron** la confianza en el plural `los` (de `0,035` en 0.2 a **`0,077`** en 0.3) y redujeron el exceso de confianza (margen de `0,922` a **`0,860`**), pero la red sigue prediciendo `el` (al igual que los tres perceptrones). Cuando un sustantivo aparece 100 % en singular en 3 bloques de `GSD train`, una ventana local sin estado sintáctico más amplio sigue priorizando la memoria léxica unánime.
3. **Modo *Tabula Rasa* en habla rural (`COSER`):** aunque *Tabula Rasa* (10 ranuras, 643 KiB) batió a ALANA 0.2 en 4 de 6 corpus y en la suma global (336 vs. 368), en el habla dialectal de `COSER` cometió 19 errores frente a 8 de ALANA 0.3 (16 ranuras) y 7 de ALANA 0.2 por carecer de `pal.suf4/5` e `izq.pal+pal.suf`.
4. **Coste computacional:** el descubrimiento offline en `GSD train`/`GSD dev` tomó 37 min (evaluando 76 esquemas en modo *Tabula Rasa* + *seeded*), el entrenamiento final de ALANA 0.3 tomó **33,4 s** (0,70 s memoria + 3,09 s LOBO + 29,59 s bosque en 8 núcleos) frente a 2,27 s del perceptrón igualado. En inferencia pura Python stdlib, ALANA 0.3 promedia **478–899 µs/consulta** ($O(1)$ constante entre 1.000 y 38.347 ejemplos: 510, 541, 572, 771 µs/q) frente a 12–33 µs del perceptrón lineal.

---

## 5. Camino hacia ALANA 0.4
ALANA 0.3 demostró que una red sin pesos puede inventar y podar conexiones propias superando a un perceptrón promediado incluso cuando al perceptrón se le entregan esas mismas conexiones (o el universo completo de 76). El siguiente salto (**ALANA 0.4**) consiste en introducir **memoria recurrente multiescala con coste acotado** para resolver dependencias fuera de la ventana de 3 palabras y preparar el primer ensayo causal de predicción del siguiente token (**ALANA 0.5**).
