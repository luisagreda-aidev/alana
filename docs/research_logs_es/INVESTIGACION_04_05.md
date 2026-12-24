# ALANA 0.4 + 0.5: Motor Nativo en Rust, Contexto Multiescala O(L) y Primer Modelo de Lenguaje Generativo Sin Pesos (`0 FLOPs`)

> **Sellado previo a examen (`resultados/v04/LOCK.json`):** `SHA-256 = a5541a4f739a43c8c37a48ba5ae4f36e6be0daf27d77f54dba4bf601322a01c2`  
> **Verificación formal (`Alana04.lean`):** 11 teoremas certificados en Lean 4.36.0 puro (sin Mathlib, `0 sorryAx`, `0` advertencias) + 3 controles negativos rechazados.  
> **Oráculo independiente (`resultados/v04/oraculo04.json`):** `5,166,000` comprobaciones de ranura (`30` omisiones × `24` esquemas × `7,175` casos) en `1.83 s` con **`0` discrepancias**.

---

## 1. Motivación: los tres límites honestos de ALANA 0.3

Al cierre de ALANA 0.3 documentamos tres límites explícitos:
1. **Velocidad en Python puro:** ejecutar 96 circuitos en Python estándar tomaba `~700 µs/consulta` (`O(1)` constante, pero ~50× más lento que un perceptrón lineal en Python).
2. **Dependencias largas y excepciones raras:** una ventana estrictamente local de 3 palabras no capturaba concordancia a distancia ni referencias previas dentro del mismo documento.
3. **Ausencia de modelado generativo de lenguaje:** ALANA 0.1–0.3 clasificaba únicamente 4 artículos (`el/la/los/las`); no modelaba distribuciones causales sobre texto libre ni generaba español fluido.

**ALANA 0.4 + 0.5** unifica la solución a los tres frentes en un **único motor nativo en Rust (`rust/`, 100 % `std`, cero crates externos)** compilado a `alana.exe`, preservando sin excepción el principio fundacional de ALANA: **cero pesos continuos, cero gradientes y `0 FLOPs` en inferencia**.

---

## 2. Protocolo experimental y disciplina anti-fuga

Siguiendo estrictamente [PROTOCOLO_04_05.md](PROTOCOLO_04_05.md):
- **Entrenamiento exclusivo:** los 29 bloques de `UD Spanish GSD train` (`38,347` muestras de restauración; `2,013,546` bytes UTF-8 limpios procedentes de `# text = `).
- **Afinado exclusivo en `GSD dev`:** todas las decisiones de arquitectura (recíproco entero único por ranura, hojas precalculadas en `u32`, ventana episódica acotada a 16 oraciones, 8 esquemas multiescala depurados, `ord5` + `int_logit` puro en enteros, y selección de `Classic 128×d11` para 0.4 y `Classic 48×d12` para 0.5) se tomaron mirando **únicamente `GSD dev`**.
- **Sellado SHA-256 previo:** `alana.exe lock-and-eval` escribió [resultados/v04/LOCK.json](resultados/v04/LOCK.json) con el SHA-256 de todos los fuentes Rust, `Cargo.toml`, `PROTOCOLO_04_05.md` y `Alana04.lean` **antes** de abrir ningún corpus de examen, y ejecutó una sola evaluación bloqueada sin reajuste posterior.
- **Sin fuga de etiquetas morfosintácticas:** los registros clausales $O(L)$ y la memoria episódica operan exclusivamente sobre cadenas superficiales (`words[]`) y nunca consultan etiquetas UPOS de palabras vecinas; el caché episódico lee únicamente oraciones/bytes estrictamente anteriores (`< t`) del mismo documento.

---

## 3. Resultados bloqueados — ALANA 0.4 (Velocidad nativa + Multiescala $O(L)$ en 6 corpus)

### 3.1. Errores selectivos en la cuota bloqueada (`k = 22,296 / 25,847`) y latencia real

| Corpus (`k / n`) | **ALANA 0.4** (24+ep) | **0.4-noep** (intraoracional) | **0.4-Oblivious** (sin ramas) | **ALANA 0.3-Rust** (16) | **Perceptrón-0.4** (24+ep) | IC 95% doc-bootstrap 0.4 vs Perc (pp) | Latencia `0.4-ob` (`µs/q`) |
|---|---:|---:|---:|---:|---:|---|---:|
| `GSD test` (`1,079 / 1,215`) | 13 (`1.20%`) | **12 (`1.11%`)** | 22 (`2.04%`) | 14 (`1.30%`) | 27 (`2.50%`) | `+1.19` `[+0.45, +1.57]` (`p=1.000`) | `10.18` |
| `AnCora test` (`5,110 / 5,960`) | 70 (`1.37%`) | **67 (`1.31%`)** | 84 (`1.64%`) | 71 (`1.39%`) | 125 (`2.45%`) | `+1.10` `[+0.74, +1.47]` (`p=1.000`) | `12.00` |
| `PUD test` (`2,181 / 2,528`) | 17 (`0.78%`) | **16 (`0.73%`)** | 19 (`0.87%`) | 17 (`0.78%`) | 25 (`1.15%`) | `+0.40` `[+0.09, +0.74]` (`p=0.996`) | `7.28` |
| `AnCora dev` (`5,137 / 5,955`) | **63 (`1.23%`)** | 66 (`1.28%`) | 88 (`1.71%`) | 71 (`1.38%`) | 127 (`2.47%`) | `+1.19` `[+0.85, +1.54]` (`p=1.000`) | `5.11` |
| `COSER` hablado (`365 / 423`) | **7 (`1.92%`)** | **7 (`1.92%`)** | **7 (`1.92%`)** | **7 (`1.92%`)** | 15 (`4.11%`) | `+2.19` `[+0.74, +4.01]` (`p=0.999`) | **`4.31`** |
| `AnCora train` (`8,424 / 9,766`) | 140 (`1.66%`) | **139 (`1.65%`)** | 163 (`1.93%`) | 144 (`1.71%`) | 221 (`2.62%`) | `+0.95` `[+0.65, +1.26]` (`p=1.000`) | **`4.51`** |
| **TOTAL 6 CORPUS (`22,296 / 25,847`)** | **310 (`1.39%`)** | **307 (`1.38%`)** | **383 (`1.72%`)** | **324 (`1.45%`)** | **540 (`2.42%`)** | **−42.6 % errores vs Perc-0.4** | **`7.23` media** |

Al **100 % de cobertura** (`25,847` casos sin abstención): `ALANA 0.4-noep = 1,431 (5.54%)`, `ALANA 0.4 = 1,440 (5.57%)`, `ALANA 0.3-Rust = 1,450 (5.61%)`, `ALANA 0.4-ob = 1,557 (6.02%)`, `Perceptrón-0.4 = 1,663 (6.43%)`.

### 3.2. Aceleración real conseguida en Rust

- **ALANA 0.4 Oblivious (`96 × d10`, sin ramas, `0 FLOPs`):** **`7.23 µs/consulta` de media** (bajando a **`4.31–4.51 µs/consulta`** en `COSER` y `AnCora train`, es decir, **~97× a ~162× más rápido** que Python 0.3 `~700 µs/consulta`, operando a **>220,000 consultas/s en un solo núcleo**).
- **ALANA 0.3-Rust (`96 × d10`, árboles clásicos):** **`18.23 µs/consulta`** (~38× más rápido que Python 0.3).
- **ALANA 0.4 Classic (`128 × d11`, 24 ranuras + episódico):** **`39.06 µs/consulta`** (~18× más rápido que Python 0.3, `19.6–20.8 µs/q` en régimen cálido en `COSER`/`AnCora train`).
- **Compromiso honesto:** el Perceptrón nativo en Rust sigue siendo más rápido (`0.60 µs/consulta`), pero comete **+74 % más errores selectivos** (`540` vs `310` / `307`). `ALANA 0.4 Oblivious` reduce la brecha de latencia a un factor ~12× frente al perceptrón manteniendo **−29.1 % menos errores** (`383` vs `540`).

### 3.3. Rescates reales y límites honestos en 0.4

- **Rescates multiescala y episódicos verificados en [metricas04.json](resultados/v04/metricas04.json):**
  - `que finalmente _ 1.035 viviendas incluidas` (`gsd`): el registro hacia la derecha `claus.der_conc.suf3` lee `viviendas` tras el numeral → **0.4 acierta `las`** (0.3 fallaba `los`).
  - `salud de _ 31 personas retenidas` y `pasaron de _ 12,3 millones de` (`ancora_train`): el registro clausal lee `personas` / `millones` → **0.4 acierta `las` / `los`** (0.3 fallaba `el`).
  - `, porque _ , las bestias` (`coser` hablado): salta la pausa oral hasta `bestias` → **0.4 acierta `las`** (0.3 y Perceptrón fallaban `el`).
  - `paralelo de _ nyse " .` (`ancora_dev`, 7 ocurrencias episódicas `[7,0,0,0]`) y `acciones de _ komercni banka y` (`ancora_train`, `[1,0,0,0]` / `[2,0,0,0]`): la memoria episódica del documento resuelve siglas y entidades extranjeras nunca vistas → **0.4 acierta `el`** (0.3 fallaba `la`).
- **Hallazgo honesto sobre el caché episódico en 0.4:** en el agregado de los 6 corpus, la ablación puramente intraoracional (`0.4-noep`, `307` errores) fue 3 errores mejor que `0.4-full` (`310`), porque los bloques de `GSD train` son fragmentos web heterogéneos donde la coherencia entre oraciones es menor que en artículos reales como `AnCora dev` (donde el episódico sí bajó los errores de `66` a `63`).
- **Hallazgo honesto sobre `evidente que _ virus necesitan células`:** aunque en `AnCora test` el caché episódico ya registró `ep_counts = [0, 0, 2, 0]` (`los virus` dos veces antes en el mismo artículo) y `claus_right = "necesitan"`, ALANA 0.4 todavía respondió `el` (`margen = 870,027`) porque la regla superior de los árboles tomó la vía rápida de palabra unánime (`pal.suf3.ventaja=200 > 172 & pal.pal.frecuencia=5 > 1`) antes de consultar los canales episódico y clausal (el Perceptrón-0.4 lineal sí logró revertirlo a `los`). Resolver sustantivos invariantes con fuerte sesgo de entrenamiento sigue exigiendo que el canal de concordancia verbal pueda vetar explícitamente un consenso léxico unánime.

---

## 4. Resultados bloqueados — ALANA 0.5 (Primer LM generativo causal sin pesos, `0 FLOPs`)

ALANA 0.5 descompone cada byte UTF-8 en 8 decisiones binarias causales jerárquicas (`prefix_state ∈ 1..255`), lee 12 canales causales en $O(1)$ por bit (10 globales: `ord0..ord6`, `skip1`, `word_cur`, `word_prev_cur` — con `ord0`/`ord1` indexados directamente en arrays sin hashing — más 2 cachés episódicos acotados por documento `ep_ord3`, `ep_ord5` de ≤ 4,096 entradas) y extrae un **log-odds entero puro (`int_logit`, `0 FLOPs`)** para dar resolución logarítmica en las colas `p → 0` y `p → 1`. Ocho bosques especializados por posición de bit (`48 × d12` en la versión principal; `48 × d9` en la versión *oblivious* sin ramas) emiten probabilidades enteras en `[1, UNIT−1]`.

### 4.1. Bits por Byte (BPB, ↓ mejor) en los 4 corpus inéditos (`506,326` bytes, `620` documentos)

| Corpus inédito (`bytes / docs`) | **ALANA 0.5** (`0 FLOPs`) | **ALANA 0.5 @80%** (`hc80` bit acc) | **0.5 Oblivious** (sin ramas `0 FLOPs`) | **0.5 Sin Episódico** | **0.5 Sin LOBO** (ablación) | **Kneser-Ney-6** (MKN clásico) | **Mezclador f64** (SGD, mismos 12 ch) | IC 95% vs KN-6 | IC 95% vs Mixer `f64` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `GSD test` (`63,050 B / 3`) | **`1.8668`** | `1.2563` (`98.67%`) | **`1.9294`** (`82.6 KB/s`) | `1.8688` | `5.0829` | `2.0153` | `1.9424` | `+0.1477` `[+0.138, +0.152]` | `+0.0746` `[+0.069, +0.078]` |
| `AnCora test` (`283,857 B / 168`) | **`1.8664`** | `1.2547` (`98.67%`) | **`1.9336`** (`67.4 KB/s`) | `1.8720` | `5.1464` | `2.0205` | `1.9341` | `+0.1541` `[+0.151, +0.157]` | `+0.0678` `[+0.065, +0.071]` |
| `PUD test` (`125,708 B / 397`) | **`1.8011`** | `1.1940` (`98.83%`) | **`1.8659`** (`57.6 KB/s`) | `1.8047` | `4.9276` | `1.9603` | `1.8749` | `+0.1593` `[+0.155, +0.164]` | `+0.0738` `[+0.070, +0.077]` |
| `COSER` hablado (`33,711 B / 52`) | **`2.4276`** | `1.9250` (`97.18%`) | **`2.4797`** (`72.7 KB/s`) | `2.4386` | `6.6772` | `2.5730` | `2.5483` | `+0.1454` `[+0.134, +0.157]` | `+0.1206` `[+0.110, +0.132]` |

### 4.2. Cuatro hallazgos científicos clave de ALANA 0.5

1. **Circuitos discretos sin pesos (`0 FLOPs`) vencen a ambos controles en los 4 corpus (`p = 1.0000` en los 8 bootstraps):**
   - Frente a **Kneser-Ney Modificado orden 6 (Chen & Goodman 1999)**: ventaja masiva de **`−0.145` a `−0.159 BPB`**.
   - Frente al **Mezclador Logístico Ponderado (`f64` SGD, estilo PAQ) sobre exactamente los mismos 12 canales**: ventaja de **`−0.068` a `−0.121 BPB`** (y la brecha se duplica en el cambio brusco de dominio al español rural hablado `COSER`: `2.4276` vs `2.5483 BPB`!).
   - **Incluso la versión `0.5 Oblivious` sin ramas** (`58–83 KB/s`) venció tanto a Kneser-Ney-6 como al mezclador logístico `f64` en los **4 corpus**.
2. **Demostración drástica del papel estructural de LOBO en generación:** al desactivar `omit=block` (`0.5 Sin LOBO`), los circuitos memorizan los canales de orden alto (`ord6`, `word_prev_cur`) del propio bloque de entrenamiento y colapsan de **`1.87` a `5.15 BPB`** (y `6.68 BPB` en `COSER`). El aprendizaje LOBO exacto es lo que permite generalizar sin pesos ni regularización continua.
3. **La memoria episódica acotada por documento gana en los 4 corpus (`p = 1.0000` en bootstrap):** aporta `−0.0023 BPB` en `GSD`, `−0.0056` en `AnCora`, `−0.0036` en `PUD` y **`−0.0109 BPB` en `COSER`** (donde los hablantes repiten expresiones y términos locales a lo largo de la entrevista).
4. **Generación libre en español con telemetría de incertidumbre ([generaciones05.json](resultados/v04/generaciones05.json)):**
   - **6/6 muestras (`100 %`) son UTF-8 estrictamente válido** con tildes y puntuación real (`compañía`, `constitución`, `ámbito`, `población`, `música`, `energía`, `San Bartolomé`), generadas en `48–112 ms` por pasaje de hasta 140 bytes.
   - En el 80 % de bytes con mayor margen entero, la entropía cae a **`1.19–1.26 BPB`** con **`98.67–98.83 %`** de exactitud de bit, permitiendo marcar en vivo los bytes dudosos durante la generación.

### 4.3. Límites honestos de ALANA 0.5

- **Coherencia semántica de largo alcance:** entrenado únicamente sobre `2.01 MB` de `GSD train` y con memoria causal de superficie/episódica, ALANA 0.5 genera morfología y frases locales muy naturales en español, pero **divaga semánticamente al pasar de ~10–15 palabras** (como se observa abiertamente en las 6 muestras completas guardadas en [generaciones05.json](resultados/v04/generaciones05.json)). No es todavía un LLM conversacional ni reemplaza representaciones semánticas profundas entrenadas a escala de gigabytes.
- **Uso de RAM en `BitMemory05`:** almacenar `16,828,374` entradas sin podar en tablas hash por canal ocupa varios cientos de megabytes en RAM; escalar ALANA 0.5 a corpus de 100 MB–10 GB requerirá tablas compactas cuantizadas/poda por frecuencia o filtros de conteo en disco/mmap.
- **Velocidad frente a Kneser-Ney-6:** `ALANA 0.5` corre a `22–24 KB/s` (`58–83 KB/s` en versión *oblivious*), frente a `1.4–2.0 MB/s` de Kneser-Ney-6 (que solo hace 6 búsquedas por byte en vez de 8 bits × 12 canales × 48 árboles).

---

## 5. Verificación formal en Lean 4.36 (`Alana04.lean`)

[Alana04.lean](Alana04.lean) verifica formalmente **11 teoremas** sin Mathlib y con `0 sorryAx` (comprobado por [verificar_lean04.py](verificar_lean04.py), que además confirma el rechazo de 3 pruebas rotas en `resultados/v04/negativo04.log`):

1. `bitCellLoboExact`: exactitud matemática del contador binario LOBO (conteos `c0, c1` y bloques distintos `b0, b1`) bajo omisión de cualquier bloque.
2. `episodicBoundedCap`: la memoria episódica FIFO nunca excede `cap` entradas para streams de longitud arbitraria.
3. `causalPrefixNonLeakage`: el estado episódico en `t` es estrictamente invariante ante cualquier modificación en posiciones `≥ t`.
4. `clampProbBounds`, `obliviousStrictBounds`, `forestAvgStrictBounds`: positividad estricta y acotación `1 ≤ p < UNIT` en cada hoja, circuito *oblivious* y promedio entero de bosque no vacío.
5. `obliviousExactSteps`: todo circuito *oblivious* ejecuta exactamente `depth` comparaciones enteras (cero divergencia de ramas).
6. `linearDocumentWork`: el coste de procesar un documento de longitud $L$ está estrictamente acotado por $L \cdot C$ (estrictamente $O(L)$, cero atención $O(L^2)$).
7. `byteWeightPos`, `byteDistSumExact`, **`alana05ByteNorm`**: para cualquier circuito entero `p1`, los **256 bytes UTF-8** tienen peso entero estrictamente positivo (`> 0`) y su suma total es **exactamente `UNIT^8`**, garantizando que la entropía cruzada en BPB esté siempre bien definida y normalizada.
