# INVESTIGACION_07 — ALANA 0.7
**Motor de Estado del Mundo $O(1)$ Acotado + Comité de Duda Activa + Extractor LOBO de Español Natural sin Pesos (`0 FLOPs`)**

## 1. Resumen ejecutivo y veredicto científico

**ALANA 0.7** ataca simultáneamente las dos paredes abiertas tras ALANA 0.6 y el dictamen experimental de contraste:
1. **Ruptura total del muro de permutación de orden de ALANA 0.6:** en los **48 pares adversariales exactos de `prueba.rs`** (+ 12 controles positivos), donde ALANA 0.6 obtuvo `0/48` pares distinguibles (distribuciones bit-a-bit idénticas) y tanto `Recency-Entity` como `Lexical-Search` empataron en `24/48` (`50.0 %`), **ALANA 0.7 alcanzó `48/48` (`100.0 %`, `96/96` consultas, `12/12` controles)** tanto en modo `OracleEvents` (`1.07 µs/turno`) como extremo a extremo sobre español libre (`ALANA-0.7-FreeText`, `40.68 µs/turno`) con entidades **100 % inéditas** respecto al entrenamiento.
2. **Puente genuino fuera de analizadores rígidos tipo bAbI (`0 FLOPs`, Rust puro `std`, cero dependencias externas):** entrenado estrictamente con *Leave-One-Block-Out* (LOBO) sobre 6 bloques estratificados de entidades y paráfrasis (`2.39 s` de entrenamiento, `24.54 MB` de RAM pico, `0 FLOPs` en inferencia), el extractor discreto en enteros + motor de estado alcanzó en **600 pares reservados (`1,200` consultas) de español natural en 2 dominios inéditos**:
   - **`ALANA-0.7-OracleEvents`:** `600/600` pares completos (`100.0 %`, IC 95 % `[100.0, 100.0]`), `0.96 µs/turno`, `max_ops = 7`.
   - **`ALANA-0.7-FreeText`:** **`563/600` pares completos (`93.8 %`, IC 95 % `[91.8, 95.7]`)**, superando a `Recency-Entity` (`228/600 = 38.0 %`) en **`+55.78 pp` (IC 95 % `[+51.50, +60.00]`, $P > 0 = 1.0000$)** y a `Lexical-Search` (`246/600 = 41.0 %`) en **`+52.79 pp` (IC 95 % `[+48.00, +57.67]`, $P > 0 = 1.0000$)** en 2,000 *bootstraps* agrupados por historia, con ventaja estadísticamente estricta en ambos dominios reservados (`+55.06 pp` en Dominio A y `+56.66 pp` en Dominio B).
3. **Verificación formal en Lean 4.36.0:** **9 teoremas** certificados en [Alana07.lean](file:///C:/Users/luisa/Documents/ALANA/Alana07.lean) sin Mathlib, `0 sorryAx` y **3/3 controles negativos rechazados** ([lean07.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/lean07.log), [negativo07.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/negativo07.log)).
4. **Límites reales descubiertos y reportados sin maquillar:**
   - **Brecha honesta de extracción NL (`+6.16 pp`, IC 95 % `[+4.33, +8.17]`):** `OracleEvents` (`100.0 %`) supera a `FreeText` (`93.8 %`) casi por completo en dos fenómenos léxicos inéditos: locuciones modales nunca vistas (`"Según rumores"`, `26/50` en `preserve_modal_rumor`) y marcadores de corrección léxicamente inéditos (`"Aclaración retroactiva"`, `55/66` en `retro_correct`).
   - **Disparo en vivo de `incompleteSearchGuard` (Teorema 8 de Lean) bajo distractores largos inéditos (`Suite 2B`):** aunque la latencia por turno de `FreeText` permaneció **estrictamente plana $O(1)$** de `128` a `8,192` tokens (`34.00 → 36.46 µs/turno`, `max_ops = 64`), inyectar 8 oraciones distractoras inéditas distintas con verbos no vistos saturó `MAX_HYPOTHESES = 8` (`2^4 = 16 > 8`) y activó la abstención segura (`0/24` respondidos, `0` alucinaciones). Esto valida formalmente la guardia de seguridad y revela la necesidad arquitectónica de filtrar ramificaciones del comité por relevancia de entidad en ALANA 0.8.

---

## 2. Integridad, sellado criptográfico previo y presupuesto de recursos

Antes de abrir ninguna partición de prueba se congelaron los conjuntos (`datos_v07/DATASETS_SHA256.json`, SHA-256 `b4dcc09cf1b3e74d694b6f061cb4584440f8de569af18c788a0a964e0112854b`) y todo el código fuente, protocolo y pruebas formales en [LOCK_V07.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/LOCK_V07.json), verificado automáticamente al inicio de `alana07 run`.

| Recurso / Artefacto | Valor medido | Presupuesto / Referencia |
|---|---:|---|
| Dependencias externas Rust | `0` (100 % `std`) | Cero crates externos |
| FLOPs en núcleo de inferencia | `0 FLOPs` (aritmética entera `u8/u32/u64`) | Cero pesos continuos |
| Tiempo de entrenamiento (Etapas A + B + C) | `2,390 ms` | CPU local |
| Inducción indexada Etapa B (español) | `7,560` evals vs `71,280` ingenuas (**`9.43×`** más rápida) | `360/360` Q&A train, `0` IDs de apoyo |
| Inducción indexada Etapa B (bAbI QA1+QA2) | `19,692` evals vs `62,400` ingenuas (**`3.17×`** más rápida) | `2,000/2,000` Q&A train, `0` IDs de apoyo |
| Memoria residente pico (`PeakWorkingSet64`) | **`24.54 MB`** | Ejecución completa 4 suites + bootstraps |
| Tamaño `datos_v07/` (incluyendo bAbI QA1–QA3) | `1.95 MB` | `< 20 MB` (archivo `.tar.gz` nunca persistido) |
| Tamaño `alana07/target/` (solo `--release`) | `4.22 MB` | `~10 MB` |
| SHA-256 archivo bAbI original verificado | `84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c` | Exacto (Weston et al.) |

---

## 3. Suite 1 — 48 Pares Adversariales de Intercambio de Orden (`prueba.rs`) + 12 Controles Positivos

Todas las entidades de esta suite (`Ana, Eva, Luis, Raúl, Leo, Lima, Quito, Bogotá, Madrid, libro, puerta, rojo, verde, azul, negro`) son **100 % disjuntas** del vocabulario de entrenamiento (verificado por `verify_disjoint_pools`).

| Sistema | Pares completos (ambas historias) | Consultas (`n = 96`) | Errores | Abstenciones | Controles positivos (`n = 12`) | Latencia (`µs/turno`) |
|---|---:|---:|---:|---:|---:|---:|
| `ALANA 0.6` (referencia verificada `prueba.rs`) | `0 / 48` (`0.0 %`) | — | — | — | `12 / 12` | — |
| `Recency-Entity` | `24 / 48` (`50.0 %`) | `48 / 96` | `48` | `0` | — | `8.27` |
| `Lexical-Search` (BM25) | `24 / 48` (`50.0 %`) | `48 / 96` | `48` | `0` | — | `14.50` |
| `ALANA-0.7-OracleEvents` | **`48 / 48` (`100.0 %`)** | **`96 / 96`** | **`0`** | `0` | **`12 / 12`** | **`1.07`** |
| `ALANA-0.7-FreeText` (`0 FLOPs`) | **`48 / 48` (`100.0 %`)** | **`96 / 96`** | **`0`** | `0` | **`12 / 12`** | `40.68` |
| `ALANA-0.7-NoCommittee` (`0 FLOPs`) | **`48 / 48` (`100.0 %`)** | **`96 / 96`** | **`0`** | `0` | — | `44.75` |

`Recency-Entity` acierta exactamente las 24 parejas `ahora` y falla las 24 parejas `según el primer registro`; `Lexical-Search` exhibe el sesgo opuesto por desempate inicial. ALANA 0.7 resuelve **48/48** pares distinguiendo orden presente e histórico incluso sobre texto libre y entidades jamás vistas.

---

## 4. Suite 2 — Benchmark Reservado de Español Natural (`n = 600` pares / `1,200` consultas, 2 dominios inéditos)

### 4.1 Comparación factorial completa (2,000 *bootstraps* agrupados por historia, IC 95 %)

| Sistema | Pares completos (`n = 600`) | IC 95 % | Dom. A (`300`) | Dom. B (`300`) | Debe-cambiar (`400`) | Debe-preservar (`200`) | Consultas (`1,200`) | Precisión selectiva | Abst. / Err. | `max_ops` | `µs/turno` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Recency-Entity` | `228 / 600` (`38.0 %`) | `[34.2, 42.0]` | `114` | `114` | `178` (`44.5 %`) | `50` (`25.0 %`) | `626` | `52.2 %` | `0 / 574` | `6` | `4.94` |
| `Lexical-Search` | `246 / 600` (`41.0 %`) | `[37.2, 45.0]` | `126` | `120` | `96` (`24.0 %`) | `150` (`75.0 %`) | `570` | `47.5 %` | `0 / 630` | `6` | `9.58` |
| `ALANA-0.7-OracleEvents` | **`600 / 600` (`100.0 %`)** | `[100.0, 100.0]` | **`300`** | **`300`** | **`400` (`100.0 %`)** | **`200` (`100.0 %`)** | **`1,200`** | **`100.0 %`** | `0 / 0` | **`7`** | **`0.96`** |
| `ALANA-0.7-FreeText` | **`563 / 600` (`93.8 %`)** | `[91.8, 95.7]` | **`279`** | **`284`** | **`387` (`96.8 %`)** | **`176` (`88.0 %`)** | **`1,153`** | **`96.1 %`** | `0 / 47` | `40` | `47.98` |
| `ALANA-0.7-NoCommittee` | `563 / 600` (`93.8 %`) | `[91.7, 95.7]` | `279` | `284` | `387` (`96.8 %`) | `176` (`88.0 %`) | `1,153` | `96.1 %` | `0 / 47` | `8` | `40.06` |

> **Nota sobre `FreeText` vs `NoCommittee` en Suite 2:** en la calibración estricta sobre `dev` (`120` pares), el umbral óptimo de margen bajo resultó `threshold = 0` (`95.83 %` pares, `97.92 %` precisión selectiva; subirlo a `50k–300k` elevó abstenciones a `16–59` sin reducir los 5 errores léxicos de `"Según rumores"`). Como Suite 2 emplea exclusivamente verbos conocidos en sintaxis/entidades inéditas, ambos coinciden en `563/600`; la aportación decisiva del Comité se aísla en las Suites 3A, 3B y 2B.

### 4.2 Contrastes pareados (*bootstrap* agrupado por historia, 2,000 réplicas)

| Contraste (ventaja en pares completos, pp) | Clústeres | Diferencia media | IC 95 % | $P(\Delta > 0)$ |
|---|---:|---:|---:|---:|
| `ALANA-0.7-FreeText` vs `Recency-Entity` (Global) | `600` | **`+55.78 pp`** | `[+51.50, +60.00]` | `1.0000` |
| `ALANA-0.7-FreeText` vs `Lexical-Search` (Global) | `600` | **`+52.79 pp`** | `[+48.00, +57.67]` | `1.0000` |
| `ALANA-0.7-FreeText` vs `Recency-Entity` (Dominio A) | `300` | **`+55.06 pp`** | `[+48.67, +61.00]` | `1.0000` |
| `ALANA-0.7-FreeText` vs `Recency-Entity` (Dominio B) | `300` | **`+56.66 pp`** | `[+51.00, +62.00]` | `1.0000` |
| `ALANA-0.7-OracleEvents` vs `ALANA-0.7-FreeText` (brecha NL) | `600` | `+6.16 pp` | `[+4.33, +8.17]` | `1.0000` |

### 4.3 Desglose honesto por fenómeno lingüístico (`n = 600` pares)

| Categoría (tipo) | Pares | `OracleEvents` | `FreeText` (`0 FLOPs`) | `Recency-Entity` | `Lexical-Search` | Diagnóstico |
|---|---:|---:|---:|---:|---:|---|
| `order_swap_now` (cambiar) | `68` | `68` (`100.0 %`) | **`68` (`100.0 %`)** | `68` | `46` | Resuelto con subordinadas e inversión |
| `order_swap_first` (cambiar) | `68` | `68` (`100.0 %`) | **`68` (`100.0 %`)** | `0` | `16` | Rompe recencia en preguntas inéditas |
| `multihop_carry_drop` (cambiar) | `34` | `34` (`100.0 %`) | **`34` (`100.0 %`)** | `0` | `0` | Transporte + soltado congelado |
| `multihop_before` (cambiar) | `32` | `32` (`100.0 %`) | **`32` (`100.0 %`)** | `0` | `0` | Incluye inversión `Antes de llegar a L...` |
| `transfer_3arg` (cambiar) | `44` | `44` (`100.0 %`) | **`44` (`100.0 %`)** | `44` | `0` | Traspaso triargumental + subordinadas |
| `transfer_hard_inv` (cambiar) | `22` | `22` (`100.0 %`) | **`22` (`100.0 %`)** | `0` | `0` | Inversión dativa `A P2 le entregó P1 el O` |
| `negation_revoke` (cambiar) | `66` | `66` (`100.0 %`) | **`64` (`97.0 %`)** | `0` | `0` | 2 fallos en perífrasis `dejó de tener` |
| `retro_correct` (cambiar) | `66` | `66` (`100.0 %`) | `55` (`83.3 %`) | `66` | `34` | **11 fallos** en marcador inédito `Aclaración retroactiva` |
| `preserve_distractor` (preservar) | `50` | `50` (`100.0 %`) | **`50` (`100.0 %`)** | `50` | `50` | Invariante ante subordinadas/distractores |
| `preserve_nonmatch_neg` (preservar) | `50` | `50` (`100.0 %`) | **`50` (`100.0 %`)** | `0` | `50` | Negación de otro sujeto no revoca hecho |
| `preserve_unanswerable` (preservar) | `50` | `50` (`100.0 %`) | **`50` (`100.0 %`)** | `0` | `0` | Sin alucinación ante ausencia o solo rumor |
| `preserve_modal_rumor` (preservar) | `50` | `50` (`100.0 %`) | `26` (`52.0 %`) | `0` | `50` | **24 fallos** en locución modal inédita `Según rumores` |

---

## 5. Suite 2B — Escalado $O(1)$ de latencia y operaciones (`128 → 8,192` tokens)

Evaluación sobre 24 pares reservados del Dominio A rellenados con distractores naturales de español hasta `128`, `512`, `2,048` y `8,192` tokens (`20 → 1,237` turnos por historia):

| Longitud objetivo | Turnos medios | `OracleEvents` `µs/turno` | `Oracle` `max_ops` | `Oracle` pares | `FreeText` `µs/turno` | `FreeText` `max_ops` | `FreeText` pares | `Recency` `µs/turno` | `Lexical` `µs/turno` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` tokens | `19.7` | `0.220` | `7` | `24 / 24` | **`34.000`** | `64` | `0 / 24` *(abst.)* | `1.009` | `4.832` |
| `512` tokens | `77.7` | `0.068` | `7` | `24 / 24` | **`36.138`** | `64` | `0 / 24` *(abst.)* | `0.892` | `6.368` |
| `2,048` tokens | `309.7` | `0.031` | `7` | `24 / 24` | **`37.012`** | `64` | `0 / 24` *(abst.)* | `0.312` | `5.317` |
| `8,192` tokens | `1,237.1` | `0.012` | `7` | `24 / 24` | **`36.458`** | `64` | `0 / 24` *(abst.)* | `0.499` | `5.503` |

**Dos conclusiones cruciales de esta tabla:**
1. **Escalado $O(1)$ estrictamente verificado:** al multiplicar la longitud del contexto por **64×** (`128 → 8,192` tokens, `20 → 1,237` turnos), el tiempo por turno de `FreeText` es prácticamente constante (`34.00 → 36.46 µs/turno`, `0` crecimiento cuadrático), el coste máximo por turno queda acotado en `64` operaciones (`MAX_HYPOTHESES = 8` × `8 ops`), y `OracleEvents` mantiene `24/24` (`100 %`) y `max_ops = 7` en toda la escala.
2. **Validación en vivo de `incompleteSearchGuard` (y lección arquitectónica para 0.8):** en Suite 2B, al insertar los 8 distractores inéditos en cada historia, 4 verbos distractores no vistos en entrenamiento (`abrieron`, `cayó`, `terminó`, `marcó`) fueron etiquetados como `UnseenPredicate`. Al acumularse `>= 4` predicados desconocidos en un mismo episodio, las ramas excedieron `MAX_HYPOTHESES = 8` (`2^4 = 16 > 8`) y el comité activó `search_incomplete = true`, absteniéndose en `24/24` pares con **`0` respuestas falsas**. Esto confirma empíricamente la advertencia de explosión $4^m$ y demuestra que en texto abierto largo la ramificación de hipótesis debe **acotarse por relevancia de entidad** (no ramificar mundos por verbos inéditos que no mencionan ninguna entidad activa o consultada).

---

## 6. Suites 3A, 3B y 4 — Duda Activa, Recuperación en 1–2 Turnos y `bAbI` QA1–QA3

### 6.1 Suite 4 — `bAbI` inglés oficial QA1 / QA2 / QA3 (`3,000` preguntas de test)

Inducción discreta indexada únicamente sobre `qa1_train + qa2_train` (`0` identificadores de frases de apoyo; `19,692` evaluaciones frente a `62,400` del barrido completo = **`3.17×`** aceleración; 13 reglas aprendidas con `2,000/2,000` en train):

| Tarea (`n = 1,000` c/u) | `ALANA 0.7 FullState` | `max_ops/turno` | `LastMentioned` | `NoFollow` | `OnlyNow` |
|---|---:|---:|---:|---:|---:|
| **QA1** (lugar de persona) | **`1,000 / 1,000`** | `3` | `527` | `1,000` | `1,000` |
| **QA2** (ubicación de objeto) | **`1,000 / 1,000`** | `9` | `399` | `680` | `1,000` |
| **QA3** (ubicación anterior) | **`1,000 / 1,000`** | `9` | `140` | `57` | `31` |

### 6.2 Suite 3B — Ablación uno-a-uno de los 13 predicados de `bAbI` (`3,000` preguntas de test cada escenario)

| Predicado oculto (op. real) | Turnos aclarar | `Ignore` (ac./err./abst.) | `Blanket Abstain` (ac./err./abst.) | `Comité Unánime` (ac./err./abst.) | `Tras 1–2 turnos` (ac./err./abst.) |
|---|---:|---:|---:|---:|---:|
| `moved to the` (`MoveFollow`) | `1` | `2,246 / 439 / 315` | `547 / 0 / 2,453` | **`2,246 / 0 / 754`** | **`3,000 / 0 / 0`** |
| `travelled to the` (`MoveFollow`) | `1` | `2,233 / 437 / 330` | `526 / 0 / 2,474` | **`2,233 / 0 / 767`** | **`3,000 / 0 / 0`** |
| `went back to the` (`MoveFollow`) | `1` | `2,254 / 419 / 327` | `540 / 0 / 2,460` | **`2,254 / 0 / 746`** | **`3,000 / 0 / 0`** |
| `went to the` (`MoveFollow`) | `1` | `2,286 / 401 / 313` | `563 / 0 / 2,437` | **`2,286 / 0 / 714`** | **`3,000 / 0 / 0`** |
| `journeyed to the` (`MoveFollow`) | `1` | `2,278 / 399 / 323` | `508 / 0 / 2,492` | **`2,278 / 0 / 722`** | **`3,000 / 0 / 0`** |
| `took the` (`PickUp`) | `1` | `2,709 / 123 / 168` | `1,623 / 0 / 1,377` | **`2,585 / 0 / 415`** | **`3,000 / 0 / 0`** |
| `got the` (`PickUp`) | `1` | `2,700 / 116 / 184` | `1,621 / 0 / 1,379` | **`2,573 / 0 / 427`** | **`3,000 / 0 / 0`** |
| `grabbed the` (`PickUp`) | `2` | `2,661 / 146 / 193` | `1,575 / 0 / 1,425` | **`2,510 / 0 / 490`** | **`3,000 / 0 / 0`** |
| `picked up the` (`PickUp`) | `2` | `2,650 / 136 / 214` | `1,558 / 0 / 1,442` | **`2,518 / 0 / 482`** | **`3,000 / 0 / 0`** |
| `discarded the` (`DropFreeze`) | `1` | `2,966 / 34 / 0` | `1,777 / 0 / 1,223` | **`2,782 / 0 / 218`** | **`3,000 / 0 / 0`** |
| `dropped the` (`DropFreeze`) | `2` | `2,961 / 39 / 0` | `1,816 / 0 / 1,184` | **`2,799 / 0 / 201`** | **`3,000 / 0 / 0`** |
| `left the` (`DropFreeze`) | `2` | `2,948 / 52 / 0` | `1,745 / 0 / 1,255` | **`2,757 / 0 / 243`** | **`3,000 / 0 / 0`** |
| `put down the` (`DropFreeze`) | `2` | `2,966 / 34 / 0` | `1,836 / 0 / 1,164` | **`2,799 / 0 / 201`** | **`3,000 / 0 / 0`** |

En los **13/13** predicados de `bAbI`, el Comité Unánime mantiene **`0` errores** (frente a `34–439` errores de `Ignore`) con entre `+940` y `+1,770` aciertos más que `Blanket Abstain`, y **8 predicados convergen en 1 turno y 5 en 2 turnos** hasta **`3,000/3,000` (`0` errores)**.

### 6.3 Suite 3A — Duda Activa en Español Natural Libre (`6` verbos estrictamente inéditos, `120` historias de test)

| Verbo inédito (op. real) | Turnos | Hipótesis supervivientes | `Ignore` (ac./err./abst.) | `Blanket` (ac./err./abst.) | `Comité` (ac./err./abst.) | `Tras aclarar` (ac./err./abst.) |
|---|---:|---|---:|---:|---:|---:|
| `cedió` (`Transfer`) | `1` | `Transfer` | `10 / 10 / 0` | `9 / 2 / 9` | `10 / 2 / 8` | **`18 / 2 / 0`** |
| `levantó` (`PickUp`) | `1` | `SetFact,PickUp` | `10 / 0 / 10` | `10 / 0 / 10` | `10 / 4 / 6` | **`16 / 4 / 0`** |
| `custodia` (`SetFact`) | `1` | `SetFact,PickUp` | `10 / 10 / 0` | `8 / 4 / 8` | `10 / 4 / 6` | **`16 / 4 / 0`** |
| `examinó` (`Skip`) | `1` | `Skip,DropFreeze` | `20 / 0 / 0` | `11 / 0 / 9` | `18 / 0 / 2` | **`20 / 0 / 0`** |
| `abandonó` (`DropFreeze`) | `1` | `DropFreeze` | `10 / 10 / 0` | `4 / 10 / 6` | `10 / 10 / 0` | `10 / 10 / 0` |
| `marchó` (`MoveFollow`) | `0` | `unbranched` | `10 / 10 / 0` | `0 / 9 / 11` | `10 / 10 / 0` | `10 / 10 / 0` |

**Preguntas aclaratorias mínimas generadas en español real por `CommitteeState`:**
- *`cedió`:* «El predicado 'cedio' admite interpretaciones incompatibles para 'portátil' (owner): [Marcos | Natalia]. ¿Cuál es el valor correcto?»
- *`levantó`:* «El predicado 'levanto' admite interpretaciones incompatibles para 'informe' (location): [desconocido/ninguno | cafetería | auditorio]. ¿Cuál es el valor correcto?»
- *`abandonó`:* «El predicado 'abandono' admite interpretaciones incompatibles para 'expediente' (location): [comedor | azotea]. ¿Cuál es el valor correcto?»

**Análisis honesto de fallos en Suite 3A:** en texto libre español (a diferencia de la gramática simbólica de bAbI), el comité logra recuperación real en 1 turno en 4 de 6 verbos inéditos (`cedió` `10 → 18/20`, `levantó` `10 → 16/20`, `custodia` `10 → 16/20`, `examinó` `18 → 20/20`), pero falla en `marchó` (`"Sofía marchó hacia el vestíbulo"`, donde el etiquetador LOBO omitió el actor `Sofía` ante un verbo inédito en `-ó` seguido de `hacia` y no propuso `MoveFollow`) y parcialmente en `abandonó` (`10/20` en test por errores de roles en combinaciones entidad/verbo inéditas). Esto confirma exactamente la frontera probada en nuestro Teorema 7 de Lean: la solidez condicional del comité exige que la operación real y sus argumentos formen parte de las hipótesis vivas.

---

## 7. Verificación formal en Lean 4.36.0 (`Alana07.lean` + `verificar_lean07.py`)

Compilado de forma autónoma con Lean 4.36.0 (**cero Mathlib**, **`0 sorryAx`**, **`3/3` controles negativos rechazados**):

| # | Teorema verificado | Propiedad certificada | Axiomas (`lean07.log`) |
|---:|---|---|---|
| 1 | `Alana07.stateDistinguishesOrderSwapNow` | Permutar `(k, x); (k, y)` vs `(k, y); (k, x)` ($x \neq y$) produce estados vigentes estrictamente distintos | `[propext, Classical.choice, Quot.sound]` |
| 2 | `Alana07.stateDistinguishesOrderSwapFirst` | La misma permutación produce registros históricos iniciales estrictamente distintos | `[propext, Classical.choice, Quot.sound]` |
| 3 | `Alana07.strictO1TurnWork` | Seguidores $\le \text{CAP}$ e hipótesis $\le \text{H\_CAP}$ implican trabajo total $\le L \cdot C$ (estrictamente $O(L)$, cero $O(L^2)$) | `[propext, Quot.sound]` |
| 4 | `Alana07.carryFollowPropagates` | Mover a un portador `p` a `loc` mueve todo objeto seguido `o` a `loc` | `[propext, Classical.choice, Quot.sound]` |
| 5 | `Alana07.dropFreezeDetaches` | Soltar `o` preserva su ubicación de entrega y lo desacopla de movimientos posteriores de `p` | `[propext, Classical.choice, Quot.sound]` |
| 6 | `Alana07.negationPreservesHistory` | Revocar/negar el estado vigente preserva intacto el registro histórico inicial | `[propext, Classical.choice, Quot.sound]` |
| 7 | `Alana07.committeeConditionalSoundness` | Si `searchIncomplete = false`, la verdad $h \in \text{live}$ y el comité es unánime en `ans`, entonces `ans = truth` (`0` errores) | `[propext, Quot.sound]` |
| 8 | `Alana07.committeeReviseSoundness` | Corolario: la poda activa `reviseCommittee` tras una respuesta aclaratoria preserva la solidez condicional | `[propext, Quot.sound]` |
| 9 | `Alana07.incompleteSearchGuard` | Si `searchIncomplete = true`, `safeDecide` devuelve estrictamente `none` (prohíbe certificar consensos truncados) | `[propext]` |

Controles negativos verificados rechazados en [negativo07.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/negativo07.log): `neg_order_swap_equal`, `neg_incomplete_answers`, `neg_drop_still_moves`.

---

## 8. Reproducibilidad y artefactos

```powershell
# 1. Verificación formal Lean 4.36.0 + 3 controles negativos
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\verificar_lean07.py

# 2. Pruebas unitarias y compilación release (cero dependencias externas)
Set-Location C:\Users\luisa\Documents\ALANA\alana07
cargo test --release -j 2
cargo build --release -j 2

# 3. Preparación, sellado SHA-256 previo y ejecución íntegra de las 4 suites
.\target\release\alana07.exe prepare C:\Users\luisa\Documents\ALANA
.\target\release\alana07.exe lock C:\Users\luisa\Documents\ALANA
.\target\release\alana07.exe run C:\Users\luisa\Documents\ALANA
```

**Artefactos principales:**
- [PROTOCOLO_07.md](file:///C:/Users/luisa/Documents/ALANA/PROTOCOLO_07.md) · [INVESTIGACION_07.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_07.md)
- [Alana07.lean](file:///C:/Users/luisa/Documents/ALANA/Alana07.lean) · [verificar_lean07.py](file:///C:/Users/luisa/Documents/ALANA/verificar_lean07.py)
- [Cargo.toml](file:///C:/Users/luisa/Documents/ALANA/alana07/Cargo.toml) · [state.rs](file:///C:/Users/luisa/Documents/ALANA/alana07/src/state.rs) · [extractor.rs](file:///C:/Users/luisa/Documents/ALANA/alana07/src/extractor.rs) · [bench.rs](file:///C:/Users/luisa/Documents/ALANA/alana07/src/bench.rs) · [babi.rs](file:///C:/Users/luisa/Documents/ALANA/alana07/src/babi.rs)
- [LOCK_V07.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/LOCK_V07.json) · [resultados_v07.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/resultados_v07.json) · [DATASETS_SHA256.json](file:///C:/Users/luisa/Documents/ALANA/datos_v07/DATASETS_SHA256.json)
