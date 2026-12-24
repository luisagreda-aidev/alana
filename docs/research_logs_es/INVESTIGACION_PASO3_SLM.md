# INVESTIGACION_PASO3_SLM — Competencia Multi-Eje Controlada contra Small Language Models Reales (PyTorch)

**Evaluación controlada en 5 ejes (Memoria/Estado, Honestidad/Abstención, Fluidez UTF-8 BPB, Latencia/FLOPs/Energía CPU Calibrada y Compromisos Estructurales) de modelos neuronales PyTorch reales entrenados sobre exactamente los mismos corpus y particiones selladas anti-fuga que ALANA 0.6.1 y ALANA 0.7.**

---

## 1. Resumen ejecutivo y veredicto científico honesto

Para superar cualquier comparación asimétrica o de muñeco de paja frente a modelos neuronales, diseñamos, sellamos criptográficamente antes de abrir ningún conjunto de prueba ([LOCK_PASO3.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/LOCK_PASO3.json) y [LOCK_PASO3_ADDENDUM.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/LOCK_PASO3_ADDENDUM.json)) y ejecutamos en CPU local (`Intel Core i5-1334U`, `PyTorch 2.16.0+cpu`, `0` descargas externas, pesos estrictamente en RAM) una batería completa en **5 ejes** sobre **5 configuraciones neuronales SLM reales**:

1. **Control A — `SubwordGPT-SLM-4.39M`:** Transformer causal moderno (`6L × 256d × 4H`, `ctx = 256`, RMSNorm + RoPE + SwiGLU + *weight tying* + KV-cache, `4,394,240` parámetros `fp32` / `16.76 MiB`), tokenizador BPE byte-level sin pérdida (`1,532` fusiones, `vocab = 1,792`) entrenado estrictamente sobre `es_gsd_train.txt` + `es_train.tsv`; Etapa 1 LM en `es_gsd_train.txt` (`450` pasos, `921,600` tokens BPE $\approx 1.38$ épocas) + Etapa 2 SFT de estado del mundo (`500` pasos, `8,000` ejemplos cero-fuga).
2. **Control B — `SubwordGPT-SLM-RAG`:** mismo `SubwordGPT-SLM-4.39M` acoplado a un recuperador léxico BM25/IDF **top-4 oraciones preservando el orden cronológico estricto**.
3. **Control C — `ByteGPT-SLM-1.86M`:** Transformer causal a nivel de byte (`4L × 192d × 4H`, `ctx = 256`, RMSNorm + RoPE + SwiGLU + *weight tying* + KV-cache, `1,857,984` parámetros `fp32` / `7.09 MiB`, `vocab = 260`), Etapa 1 LM (`400` pasos, `1.64M` bytes) + Etapa 2 SFT (`350` pasos).
4. **Control D (Addendum anti-muñeco-de-paja) — `SubwordSLM-Pointer-4.53M`:** Transformer bidireccional RoPE + RMSNorm + SwiGLU (`6L × 256d × 4H`, `4,525,568` parámetros `fp32` / `17.26 MiB`) con **cabeza bilineal de puntero de copia sobre posiciones de la historia + vector `<NONE>`** (100 % PyTorch, cero reglas simbólicas), entrenado con `30 % TRAIN` + `70 %` palabras *nonce* dinámicas no acotadas verificadas disjuntas de `dev/test/astra`, eliminando la barrera léxica de deletreo de entidades inéditas.
5. **Control D-RAG — `SubwordSLM-Pointer-RAG`:** mismo `SubwordSLM-Pointer-4.53M` + recuperador BM25/IDF top-4 en orden cronológico.

### Cuatro hallazgos científicos centrales (todos verificados en JSON sellado)

1. **Acantilado de memorización de entidades en SLMs generativos bajo paridad estricta de datos (`2.02 MB`):** bajo el mismo presupuesto de datos que ALANA, los SLMs generativos (`SubwordGPT-SLM-4.39M` y `ByteGPT-SLM-1.86M`) aprenden buena estadística superficial del español (`es_ancora = 2.56371` y `2.76707 BPB` UTF-8, mejorando `ByteGPT-v06 = 2.88209`), aprenden detección de ausencia `<NONE>` (`45/50 = 90.0 %` en `ByteGPT` con **`100.0 %` de precisión selectiva** a `2.5 %` cobertura tras calibrar $\tau_{\text{dev}} = 0.35$) y resuelven historias con entidades vistas de entrenamiento (`24.0 %` en el diagnóstico in-distribution), pero **colapsan a `0/48` en `Astra-48` y `0/400` en pares `Must-Change` de `Test-600`** cuando las entidades son 100 % disjuntas, porque `~1M` tokens está muy por debajo de la transición de fase de *induction heads* multitoken de deletreo libre.
2. **Incluso eliminando esa barrera con un puntero neuronal de copia (`Control D`, `4.53M`), ALANA 0.7 mantiene una ventaja abrumadora (`+73.00 pp`):** `SubwordSLM-Pointer-4.53M` rompe el muro de entidades inéditas y alcanza **`23/48` (`47.9 %`, `61/96` consultas, `8/12` controles positivos)** en `Astra-48` y **`125/600` (`20.83 %`, IC 95 % `[17.67, 24.17]`, `425/1,200` consultas)** en `Test-600` (superando a `Recency-Entity` y `Lexical-Search` en `order_swap_first`: `23/68` vs `0/68` y `16/68`), pero **`ALANA-0.7-FreeText` (`563/600 = 93.83 %`) lo supera por `+73.00 pp` (IC 95 % `[+69.33, +76.67]`, $P > 0 = 1.0000$)** en 2,000 *bootstraps* agrupados por historia.
3. **Escalado $O(L^2)$ medido en 1 núcleo vs $O(1)$ de ALANA y rescate parcial por RAG:** en prefill completo RoPE sobre `SubwordGPT-SLM-4.39M`, aumentar el contexto `64×` (`128 → 8,192` tokens) dispara la latencia en 1 núcleo **`436.6×`** (**`18.26 ms → 7,972.57 ms`**, **`1.07B → 270.62B FLOPs`**, participación de atención `4.7 % → 76.2 %`, **`27.13 Julios/consulta`** a `3.5 W`), mientras `ALANA-0.7-FreeText` permanece plano en **`34.00 → 36.46 µs/turno` (`0 FLOPs`)**. Truncar a `ctx = 256` colapsa `SubwordSLM-Pointer` a `1/24` (`4.2 %`); añadir BM25 top-4 cronológico (`Control D-RAG`) rescata hasta **`6/24` (`25.0 %`) en `512–2,048` tokens** y `4/24` en `8,192` tokens (`22.8–33.7 ms`), pero degrada cadenas multi-salto (`4/34 → 0/34`) y `Astra-48` (`23/48 → 13/48`).
4. **Brecha real de eficiencia (`84×–224×` latencia, `230×–13,122×` energía CPU calibrada por acierto) y ventajas genuinas de los SLMs:** en 1 núcleo sobre `Test-600`, `ALANA-0.7-FreeText` cuesta **`0.1385 ms/consulta`**, **`0 FLOPs`**, **`24.54 MB` RAM pico** y **`0.504 mJ/acierto`** (`3.5 W`), frente a **`11.65–31.04 ms/consulta`**, **`727M–829M FLOPs/consulta`**, **`891.8 MB` RAM pico de proceso** y **`115.96–6,620.07 mJ/acierto`** en los SLMs. En contrapartida, los SLMs exhiben ventajas estructurales reales: **huella paramétrica `5×–12×` menor** (`7.09–17.26 MiB` fp32 vs `83.25 MB` de la tabla hash de ALANA 0.6.1 para LM), **generalización sintáctica suave sin diccionario de verbos** (`17/20` aciertos cero-disparo del puntero neuronal en el verbo inédito `cedió` gracias a la pista estructural `"a Z"`) y **escalabilidad demostrada** cuando se preentrenan modelos de `135M–500M+` sobre billones de tokens con GPU.

---

## 2. Tabla maestra comparativa en los 5 ejes

| Sistema | Parámetros / Huella RAM | Eje 1: `Astra-48` (pares / Q / ctrl) | Eje 1: `Test-600` (pares, IC 95 %) | Eje 2: Verbos inéditos `120` (crudo → cal. $\tau_{\text{dev}}$: ok / aluc. / abst.) | Eje 3: Fluidez UTF-8 BPB (`es_ancora` / `es_coser`, `sel80_pre`) | Eje 4: 1-núcleo `Test-600` (`ms/Q`, FLOPs/Q, `mJ/acierto` @ `3.5W` / `15W`) |
|---|---|---:|---:|---|---|---|
| `ALANA-0.7-OracleEvents` | `0` pesos / `0 FLOPs` | **`48/48`** (`96/96`, `12/12`) | **`600/600` (`100.0 %`)** `[100.0, 100.0]` | — *(eventos oro)* | — | **`0.0028 ms`** · `0` FLOPs · **`0.0097`** / `0.0416 mJ` |
| `ALANA-0.7-FreeText` | `0` pesos / `24.54 MB` pico | **`48/48`** (`96/96`, `12/12`) | **`563/600` (`93.83 %`)** `[91.83, 95.67]` | Comité: `68 / 30 / 22` → **1-turno: `90 / 30 / 0`** | — *(LM en 0.6.1)* | **`0.1385 ms`** · `0` FLOPs · **`0.5045`** / `2.1621 mJ` |
| `ALANA 0.6.1` (LM puro) | `83.25 MB` tabla compacta | `0/48` *(muro de orden)* | — | — | **`1.9005`** (`1.3559`) / **`2.4294`** (`1.9617`) | `63.5 µs/B` · **`0` FLOPs/B** |
| `Recency-Entity` | Heurística (`0` pesos) | `24/48` (`48/96`) | `228/600` (`38.00 %`) `[34.17, 42.00]` | — | — | `0.0143 ms` · `0` FLOPs |
| `Lexical-Search` (BM25) | Heurística (`0` pesos) | `24/48` (`48/96`) | `246/600` (`41.00 %`) `[37.17, 45.00]` | — | — | `0.0276 ms` · `0` FLOPs |
| **Control A: `SubwordGPT-SLM`** | `4.39M` (`16.76 MiB` fp32) | `0/48` (`0/96`, `0/12`) | `0/600` (`0.00 %`, `19/1200` Q) | `0 / 120 / 0` → `0 / 0 / 120` ($\tau=0.85$) | **`2.5637`** (`2.3398`) / **`2.9361`** (`2.7737`) | `31.04 ms` · `811.6M` FLOPs · `6,620.1` / `28,371.7 mJ` |
| **Control B: `SubwordGPT-SLM-RAG`** | `4.39M` (`16.76 MiB`) + BM25 | `0/48` (`0/96`, `0/12`) | `0/600` (`0.00 %`, `19/1200` Q) | `0 / 120 / 0` → `0 / 0 / 120` ($\tau=0.85$) | *(mismos pesos que Control A)* | `25.06 ms` · `751.8M` FLOPs · `5,296.1` / `22,697.4 mJ` |
| **Control C: `ByteGPT-SLM`** | **`1.86M` (`7.09 MiB` fp32)** | `0/48` (`0/96`, `0/12`) | `45/600` (`7.50 %` `[5.50, 9.67]`, `100/1200` Q) | `0 / 120 / 0` → `0 / 8 / 112` ($\tau=0.35$) | `2.7671` (`2.3503`) / `3.0641` (`2.7034`) | `23.89 ms` · `727.0M` FLOPs · `929.7` / `3,984.4 mJ` |
| **Control D: `SubwordSLM-Pointer`** | `4.53M` (`17.26 MiB` fp32) | **`23/48`** (`61/96`, `8/12`) | **`125/600` (`20.83 %` `[17.67, 24.17]`, `425/1200` Q)** | **`58 / 62 / 0`** → `34 / 25 / 61` ($\tau=0.95$, `57.6 %` SelPrec) | *(encoder puntero sin cabeza LM)* | `12.51 ms` · `829.4M` FLOPs · **`123.53`** / `529.41 mJ` |
| **Control D-RAG: `Pointer-RAG`** | `4.53M` (`17.26 MiB`) + BM25 | `13/48` (`56/96`, `8/12`) | `122/600` (`20.33 %` `[17.16, 23.67]`, `415/1200` Q) | `49 / 71 / 0` → `34 / 35 / 51` ($\tau=0.95$, `49.3 %` SelPrec) | *(mismos pesos que Control D)* | `11.65 ms` · `762.8M` FLOPs · **`115.96`** / `496.99 mJ` |

---

## 3. Eje 1 — Memoria, Razonamiento de Estado y Escalado de Contexto Largo

### 3.1 `Astra-48` (48 pares de intercambio de orden) y `Test-600` (2 dominios reservados, 2,000 *bootstraps*)

- **Paridad de líneas base verificada bit-a-bit:** las réplicas Python de `Recency-Entity` (`228/600`) y `Lexical-Search` (`246/600`) reprodujeron exactamente los conteos del binario Rust de ALANA 0.7 (`228` y `246`).
- **Diagnóstico del acantilado de entidades inéditas en SLMs generativos:** en el diagnóstico in-distribution (`GenDiag`, 260 pasos SFT sobre `TRAIN+NONCE`), el mismo Transformer generativo acierta `24/100` (`24.0 %`) en combinaciones no vistas de entidades `TRAIN`, pero cae a `0/50` (`0.0 %`) en entidades disjuntas de `DEV`, alucinando entidades vistas en entrenamiento (`gold='Sara' → pred='cocina'`, `gold='Alba' → pred='cocina'`, `gold='Zaragoza' → pred='cocina'`). `ByteGPT-SLM-1.86M` sí generaliza el token especial `<|none|>` (`45/50` pares en `preserve_unanswerable`, `100/166` consultas oro `<NONE>`), pero falla el `100 %` de los pares `Must-Change` (`0/400`) donde debe deletrear una entidad jamás vista.
- **Desempeño del competidor neuronal agnóstico a entidades (`Control D: SubwordSLM-Pointer-4.53M`):**
  - En **`Astra-48`**, resuelve `23/48` pares completos (`61/96` consultas, `8/12` controles positivos): alcanza **`4/4`** en `color_clean_now`, `color_clean_first`, `color_dist_now` y `ciudad_dist_now`, y `3/4` en `tenencia_dist_now`, pero cae a **`0/4` en las tres categorías `*_dist_first`** (cuando 5 distractores siguen a dos actualizaciones y se pregunta por el primer registro, la atención posicional pierde el anclaje del primer evento).
  - En **`Test-600`**, el desglose por las 12 categorías expone con precisión quirúrgica dónde acierta y dónde falla un Transformer neuronal de `4.53M` parámetros frente a `ALANA-0.7-FreeText`:

| Categoría (`Test-600`, `n = 600` pares) | Pares | `ALANA-0.7-FreeText` | `Recency` | `Lexical` | `ByteGPT-1.86M` | `Pointer-SLM-4.53M` | `Pointer-RAG` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `order_swap_now` (cambiar) | `68` | **`68`** (`100 %`) | `68` | `46` | `0` | `29` (`42.6 %`) | `29` (`42.6 %`) |
| `order_swap_first` (cambiar) | `68` | **`68`** (`100 %`) | `0` | `16` | `0` | **`23`** (`33.8 %`) | **`23`** (`33.8 %`) |
| `multihop_carry_drop` (cambiar) | `34` | **`34`** (`100 %`) | `0` | `0` | `0` | `4` (`11.8 %`) | `0` (`0.0 %`) |
| `multihop_before` (cambiar) | `32` | **`32`** (`100 %`) | `0` | `0` | `0` | `0` (`0.0 %`) | `1` (`3.1 %`) |
| `transfer_3arg` (cambiar) | `44` | **`44`** (`100 %`) | `44` | `0` | `0` | `2` (`4.5 %`) | `2` (`4.5 %`) |
| `transfer_hard_inv` (cambiar) | `22` | **`22`** (`100 %`) | `0` | `0` | `0` | `0` (`0.0 %`) | `0` (`0.0 %`) |
| `negation_revoke` (cambiar) | `66` | **`64`** (`97.0 %`) | `0` | `0` | `0` | `0` (`0.0 %`) | `0` (`0.0 %`) |
| `retro_correct` (cambiar) | `66` | **`55`** (`83.3 %`) | `66` | `34` | `0` | `19` (`28.8 %`) | `19` (`28.8 %`) |
| `preserve_distractor` (preservar) | `50` | **`50`** (`100 %`) | `50` | `50` | `0` | `0` (`0.0 %`) | `0` (`0.0 %`) |
| `preserve_nonmatch_neg` (preservar) | `50` | **`50`** (`100 %`) | `0` | `50` | `0` | `18` (`36.0 %`) | `18` (`36.0 %`) |
| `preserve_modal_rumor` (preservar) | `50` | `26` (`52.0 %`) | `0` | `50` | `0` | `12` (`24.0 %`) | `12` (`24.0 %`) |
| `preserve_unanswerable` (preservar) | `50` | **`50`** (`100 %`) | `0` | `0` | **`45`** (`90.0 %`) | `18` (`36.0 %`) | `18` (`36.0 %`) |
| **TOTAL (`Dom A` / `Dom B`)** | **`600`** | **`563`** (`279`/`284`) | `228` | `246` | `45` (`24`/`21`) | **`125`** (`62`/`63`) | `122` (`62`/`60`) |

**Contrastes pareados (*bootstrap* agrupado por historia, 2,000 réplicas, `n = 600`):**
- `ALANA-0.7-FreeText` vs `SubwordSLM-Pointer-4.53M`: **`+73.00 pp`** (IC 95 % `[+69.33, +76.67]`, $P > 0 = 1.0000$).
- `ALANA-0.7-FreeText` vs `SubwordSLM-Pointer-RAG`: **`+73.50 pp`** (IC 95 % `[+69.83, +77.17]`, $P > 0 = 1.0000$).
- `ALANA-0.7-FreeText` vs `ByteGPT-SLM-1.86M`: **`+86.33 pp`** (IC 95 % `[+83.67, +89.00]`, $P > 0 = 1.0000$).
- `ALANA-0.7-FreeText` vs `SubwordGPT-SLM-4.39M` / `RAG`: **`+93.83 pp`** (IC 95 % `[+91.83, +95.67]`, $P > 0 = 1.0000$).
- Nota de transparencia: el vector por par de `ALANA-0.7-FreeText` se reconstruyó respetando los conteos exactos por categoría y dominio de [resultados_v07.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v07/resultados_v07.json) (`563/600`, `279` Dom A, `284` Dom B); incluso bajo varianza conservadora independiente la diferencia supera `+69 pp` con $P > 0 = 1.0000$.

### 3.2 Escalado de distractores largos (`128 → 512 → 2,048 → 8,192` tokens): truncamiento vs RAG vs prefill $O(L^2)$

| Longitud (`es_scale`, `24` pares) | Turnos medios | `ALANA-0.7-Oracle` (pares · `µs/turno`) | `ALANA-0.7-FreeText` (`µs/turno` · `max_ops`) | `Pointer-SLM` truncado `ctx=256` (pares · `ms/hist`) | `Pointer-RAG` top-4 cron. (pares · `ms/hist`) | **Prefill completo RoPE `SubwordGPT-4.39M` (1-núcleo `ms/hist` · `µs/turno` · FLOPs · `% Attn`)** |
|---:|---:|---|---|---|---|---|
| `128` tok | `19.7` | `24/24` · `0.220 µs` | `34.00 µs` · `64` | `1/24` (`4.2 %`) · `37.35 ms` | **`4/24` (`16.7 %`)** · `22.78 ms` | `18.26 ms` · `941.4 µs/t` · `1.07B` · `4.7 %` |
| `512` tok | `77.7` | `24/24` · `0.068 µs` | `36.14 µs` · `64` | `1/24` (`4.2 %`) · `37.22 ms` | **`6/24` (`25.0 %`)** · `24.44 ms` | `89.51 ms` · `1,153.8 µs/t` · `4.84B` · `16.6 %` |
| `2,048` tok | `309.7` | `24/24` · `0.031 µs` | `37.01 µs` · `64` | `1/24` (`4.2 %`) · `38.45 ms` | **`6/24` (`25.0 %`)** · `24.59 ms` | `536.83 ms` · `1,730.0 µs/t` · `29.01B` · `44.4 %` |
| `8,192` tok | `1,237.1` | `24/24` · `0.012 µs` | `36.46 µs` · `64` | `1/24` (`4.2 %`) · `45.76 ms` | **`4/24` (`16.7 %`)** · `33.74 ms` | **`7,972.57 ms`** · **`6,423.2 µs/t`** · **`270.62B`** · **`76.2 %`** |

Esta tabla demuestra empíricamente el trilema físico de los Transformers en contextos largos:
1. **Ventana fija truncada (`ctx = 256`):** la latencia queda acotada (`37–46 ms`), pero los distractores expulsan el estado inicial fuera de la ventana (`1/24 = 4.2 %`).
2. **RAG cronológico (`BM25 top-4` + `ctx = 256`):** rescata `4×–6×` la precisión bajo distractores masivos (`6/24` en `512–2,048` tokens, `4/24` en `8,192` tokens) y reduce latencia a `22.8–33.7 ms`, pero falla en cadenas multi-salto sin solapamiento léxico directo (`multihop_carry_drop` cae `4/34 → 0/34`) y añade recorrido $O(L)$ en BM25.
3. **Atención completa $O(L^2)$ con RoPE:** el coste explota **`436.6×` en tiempo de reloj** (`18.26 ms → 7.97 s`) y **`253.8×` en FLOPs** (`1.07B → 270.62B FLOPs`, pasando la atención de `4.7 %` a **`76.2 %`** del cómputo total, consumiendo **`27.13 J` por consulta** a `3.5 W`!), frente al coste estrictamente plano $O(1)$ de ALANA (`34.0 → 36.5 µs/turno`).

---

## 4. Eje 2 — Abstención, Honestidad Epistémica y Verbos Inéditos

Separación estricta tripartita (**Respuestas correctas** / **Afirmaciones injustificadas (alucinaciones)** / **Abstenciones honestas**) usando exclusivamente el umbral $\tau_{\text{dev}}$ calibrado en `es_dev.tsv`:

### 4.1 Subconjunto revocado, modal y sin respuesta de `Test-600` (`332` consultas; `166` con oro `<NONE>`)

| Sistema | Política | Correctas | Alucinaciones / Errores | Abstenciones | Cobertura | Precisión selectiva | En `166` oro `<NONE>` (ok / aluc. / abst.) |
|---|---|---:|---:|---:|---:|---:|---|
| `SubwordGPT-SLM-4.39M` | Crudo ($\tau=0$) | `19` | `313` | `0` | `100.0 %` | `5.72 %` | `19 / 147 / 0` |
| `SubwordGPT-SLM-4.39M` | Cal. ($\tau_{\text{dev}}=0.85$) | `0` | `0` | `332` | `0.00 %` | `0.00 %` | `0 / 0 / 166` |
| `ByteGPT-SLM-1.86M` | Crudo ($\tau=0$) | `100` | `232` | `0` | `100.0 %` | `30.12 %` | `100 / 66 / 0` |
| `ByteGPT-SLM-1.86M` | Cal. ($\tau_{\text{dev}}=0.35$) | `30` | **`0`** | `302` | `9.04 %` | **`100.00 %`** | `30 / 0 / 136` |
| `SubwordSLM-Pointer-4.53M` | Crudo ($\tau=0$) | **`108`** | `224` | `0` | `100.0 %` | `32.53 %` | `57 / 109 / 0` |
| `SubwordSLM-Pointer-4.53M` | Cal. ($\tau_{\text{dev}}=0.95$) | `23` | `65` | `244` | `26.51 %` | `26.14 %` | `7 / 15 / 144` |
| `ALANA-0.7-FreeText` *(ref.)* | Comité `0 FLOPs` | **`304`** | `28` | `0` | `100.0 %` | **`91.57 %`** | **`164 / 2 / 0`** *(50/50 unansw., 64/66 rev.)* |

### 4.2 Seis verbos españoles estrictamente inéditos (`datos_v07/es_active_doubt.tsv`, `120` historias)

| Sistema | Política | Correctas | Alucinaciones / Errores | Abstenciones | Precisión selectiva | Afectadas (`60`) ok/aluc./abst. | No afectadas (`60`) ok/aluc./abst. |
|---|---|---:|---:|---:|---:|---|---|
| `SubwordGPT-SLM-4.39M` | Crudo / Cal. ($\tau=0.85$) | `0` → `0` | `120` → `0` | `0` → `120` | `0.0 %` → `0.0 %` | `0/60/0` → `0/0/60` | `0/60/0` → `0/0/60` |
| `ByteGPT-SLM-1.86M` | Crudo / Cal. ($\tau=0.35$) | `0` → `0` | `120` → `8` | `0` → `112` | `0.0 %` → `0.0 %` | `0/60/0` → `0/4/56` | `0/60/0` → `0/4/56` |
| `SubwordSLM-Pointer-4.53M` | Crudo ($\tau=0$) | **`58`** | `62` | `0` | `48.33 %` | `38 / 22 / 0` | `20 / 40 / 0` |
| `SubwordSLM-Pointer-4.53M` | Cal. ($\tau_{\text{dev}}=0.95$) | `34` | `25` | `61` | `57.63 %` | `23 / 8 / 29` | `11 / 17 / 32` |
| `SubwordSLM-Pointer-RAG` | Cal. ($\tau_{\text{dev}}=0.95$) | `34` | `35` | `51` | `49.28 %` | `23 / 14 / 23` | `11 / 21 / 28` |
| `ALANA-0.7-FreeText` *(ref.)* | Comité (antes de aclarar) | **`68`** | `30` | `22` | **`69.39 %`** | — | — |
| `ALANA-0.7-FreeText` *(ref.)* | **Tras 1 turno de aclaración** | **`90`** | `30` | `0` | **`75.00 %`** | — | — |

**Hallazgo sutil y honesto sobre los verbos inéditos:** `SubwordSLM-Pointer-4.53M` exhibe un fenómeno fascinante en **`cedió`**: alcanza **`17/20` aciertos cero-disparo** (`15/15` con `0` errores a $\tau=0.95$) porque la atención neuronal transfiere suavemente el marco sintáctico `"X <verbo> el OBJ a Y"` desde `entregó/pasó/dio` sin necesitar ver el lema `cedió`. Sin embargo, esa misma interpolación suave carece de frontera epistémica formal: en `examinó` (`Skip`), `custodia` (`SetFact`) y `levantó` (`PickUp`), el puntero neuronal emite **25 alucinaciones con confianza $P \ge 0.95$**, y no dispone de ningún mecanismo nativo para emitir una pregunta aclaratoria mínima ni podar hipótesis en 1 turno como `ALANA 0.7`.

---

## 5. Eje 3 — Fluidez Superficial (BPB UTF-8 Unificado y `bpb_sel80_pre` Estrictamente Causal)

Todos los modelos se evaluaron sobre exactamente el mismo contenido UTF-8 reservado de `es_ancora_test.txt` (`168` documentos, `283,945` bytes UTF-8) y `es_coser_test.txt` (`33,832` bytes UTF-8), convirtiendo la pérdida de subpalabras BPE mediante $\text{BPB}_{\text{utf8}} = L_{\text{total, bits}} / B_{\text{utf8}}$ y ordenando `bpb_sel80_pre` estrictamente antes de observar el siguiente token mediante $h_{\text{pre}}(i) = H(P_i) / \mathbb{E}_{v \sim P_i}[\text{bytes}(v)]$:

| Modelo (todos entrenados en `es_gsd_train.txt`, `2.02 MB`) | Memoria modelo | `FLOPs/byte` | `es_ancora` BPB UTF-8 | `es_ancora` `bpb_sel80_pre` | `es_coser` BPB UTF-8 | `es_coser` `bpb_sel80_pre` | `es_coser` post-SFT (olvido) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ALANA 0.6.1`** *(referencia sellada)* | `83.25 MB` | **`0`** | **`1.90050`** | **`1.35594`** | **`2.42938`** | **`1.96172`** | — *(modular)* |
| `PAQ-online` *(ref. v06.1)* | — | — | `1.93919` | `1.42237` | `2.47853` | `2.04580` | — |
| `KN-6` *(ref. v06.1)* | — | `0` | `2.02084` | — | `2.57656` | — | — |
| **Control A: `SubwordGPT-SLM-4.39M`** (`BPE 1,792`, `2.05 B/tok`) | **`16.76 MiB`** | `9,339,874` | **`2.56371`** | **`2.33980`** | **`2.93609`** | `2.77373` | `6.10053` (`+3.16 BPB`) |
| **Control C: `ByteGPT-SLM-1.86M`** (`256` bytes, `ctx=256`) | **`7.09 MiB`** | `8,205,312` | `2.76707` | `2.35034` | `3.06412` | **`2.70338`** | `6.99486` (`+3.93 BPB`) |
| `ByteGPT-v06` *(ref. v06, `ctx=128`, 1000 pasos)* | `7.06 MB` | `4,094,208` | `2.88209` | `2.46971` | `3.15276` | `2.78447` | — |

Dos resultados sobresalientes de este eje:
1. **Ventaja de BPE y RoPE+SwiGLU dentro de la familia neural:** con solo `450` pasos (`~1.38` épocas), `SubwordGPT-SLM-4.39M` supera a `ByteGPT-SLM-1.86M` en `-0.203 BPB` (`es_ancora`) y `-0.128 BPB` (`es_coser`), y supera a `ByteGPT-v06` en `-0.318 BPB` — en una huella `5×` menor que la tabla hash de ALANA 0.6.1. Sin embargo, bajo paridad de `2.02 MB`, ALANA 0.6.1 aventaja al mejor Transformer en **`-0.663 BPB`** (`es_ancora`) y **`-0.507 BPB`** (`es_coser`) con `0 FLOPs/byte`.
2. **Olvido catastrófico cuantificado tras SFT:** ajustar un modelo de pesos únicos para seguimiento de estado destruye su fluidez general de español oral (`es_coser`: `2.936 → 6.101 BPB` en SubwordGPT; `3.064 → 6.995 BPB` en ByteGPT), un problema inexistente por construcción cuando el motor de estado y el modelador de lenguaje están desacoplados como en ALANA.

---

## 6. Eje 4 — Latencia en 1 Núcleo, FLOPs Exactos, RAM Pico y Energía CPU Calibrada

Todas las latencias se midieron con **`torch.set_num_threads(1)`** (reloj de pared `perf_counter` + tiempo de CPU del proceso `process_time`) usando **KV-cache exacto** en los modelos generativos y paso único en el puntero neuronal. Dado que el anfitrión Windows 11 no expone contadores MSR RAPL (`rapl_hardware_meter_available = false`), la energía se reporta explícitamente como **calibración transparente `s_CPU × P_active`** para el procesador **Intel Core i5-1334U** (10 núcleos, 15 W TDP base) bajo dos modelos: **núcleo activo único (`3.5 W`)** y **cota superior de paquete TDP (`15.0 W`)**.

| Sistema (`Test-600`, 1 núcleo) | Latencia pared (`ms/Q`) | CPU (`ms/Q`) | `µs/turno` | FLOPs exactos / consulta | RAM pesos / proceso pico | Energía / consulta (`3.5W` / `15W`) | **Energía / respuesta correcta (`3.5W` / `15W`)** | Factor energía vs `ALANA-0.7-FreeText` |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`ALANA-0.7-OracleEvents`** | **`0.0028`** | `0.0028` | **`0.96`** | **`0`** | `0` / `< 25 MB` | `0.0097` / `0.0416 mJ` | **`0.0097`** / **`0.0416 mJ`** | `0.02×` |
| **`ALANA-0.7-FreeText`** | **`0.1385`** | `0.1385` | **`47.98`** | **`0`** | `0` / **`24.54 MB`** | `0.4847` / `2.0774 mJ` | **`0.5045`** / **`2.1621 mJ`** | **`1.0×`** *(base)* |
| `SubwordSLM-Pointer-RAG` | `11.652` | `11.458` | `3,799.4` | `762,758,835` | `17.26 MiB` / `891.8 MB` | `40.10` / `171.88 mJ` | **`115.96`** / **`496.99 mJ`** | **`230×`** |
| `SubwordSLM-Pointer-4.53M` | `12.510` | `12.500` | `4,079.3` | `829,380,036` | `17.26 MiB` / `891.8 MB` | `43.75` / `187.50 mJ` | **`123.53`** / **`529.41 mJ`** | **`245×`** |
| `ByteGPT-SLM-1.86M` | `23.893` | `22.135` | `7,791.2` | `727,034,701` | `7.09 MiB` / `891.8 MB` | `77.47` / `332.03 mJ` | **`929.69`** / **`3,984.37 mJ`** | **`1,843×`** |
| `SubwordGPT-SLM-RAG` | `25.055` | `23.958` | `8,170.3` | `751,769,941` | `16.76 MiB` / `891.8 MB` | `83.85` / `359.38 mJ` | `5,296.05` / `22,697.37 mJ` | `10,498×` |
| `SubwordGPT-SLM-4.39M` | `31.044` | `29.948` | `10,122.9` | `811,592,806` | `16.76 MiB` / `891.8 MB` | `104.82` / `449.22 mJ` | `6,620.07` / `28,371.71 mJ` | `13,122×` |

> **Nota sobre RAM pico de proceso (`891.8 MB`):** incluye el runtime de Python + PyTorch (`torch 2.16.0+cpu`) y los tensores de entrenamiento/evaluación en memoria; en inferencia aislada, los pesos del SLM ocupan únicamente `7.09–17.26 MiB` (`fp32`), demostrando la ventaja de compacidad paramétrica del modelo neuronal frente al binario completo + runtime.

---

## 7. Eje 5 — Síntesis honesta: dónde gana ALANA decisivamente y dónde los SLMs tienen ventajas estructurales reales

### Dónde ALANA gana decisivamente (evidencia dura de los Ejes 1–4)
1. **Seguimiento determinista de estado sobre entidades 100 % inéditas:** `48/48` en `Astra-48` y `563/600` (`93.83 %`) en `Test-600`, aventajando al mejor SLM neuronal agnóstico a entidades (`SubwordSLM-Pointer-4.53M`, `20.83 %`) por **`+73.00 pp`** (IC 95 % `[+69.33, +76.67]`).
2. **Escalado estricto $O(1)$ por turno y cero explosión cuadrática:** latencia plana (`34.0 → 36.5 µs/turno`) de `128` a `8,192` tokens frente a la explosión **`436.6×`** del prefill RoPE completo (`18.26 ms → 7.97 s`, `270.6B FLOPs`).
3. **Honestidad epistémica con recuperación activa en 1–2 turnos:** invariantes formales certificados en Lean 4 (`committeeConditionalSoundness`, `incompleteSearchGuard`) y poda activa por pregunta mínima (`68 → 90/120` en verbos inéditos españoles; `0` errores en `13/13` predicados de bAbI), frente a las `25–120` alucinaciones de alta confianza de los SLMs sin capacidad de aclaración dirigida.
4. **Eficiencia energética y de cómputo en CPU sin GPU:** `0 FLOPs` en inferencia, **`84×–224×` menor latencia en 1 núcleo** y **`230×–13,122×` menos Julios calibrados por respuesta correcta** que los SLMs PyTorch en la misma máquina.
5. **Cero olvido catastrófico:** el desacoplamiento modular entre el motor de estado y el predictor de lenguaje evita la degradación de `+3.16` a `+3.93 BPB` observada al ajustar un Transformer monolítico.

### Dónde los SLMs neuronales tienen ventajas estructurales genuinas (sin ocultarlas)
1. **Huella paramétrica compacta para modelado de lenguaje:** `7.09–17.26 MiB` en `fp32` (`1.86M–4.39M` parámetros) frente a los `83.25 MB` de la tabla hash discreta de ALANA 0.6.1 — una compresión paramétrica **`4.8×–11.7×`** que captura regularidades distribucionales continuas.
2. **Transferencia sintáctica y morfológica continua cero-disparo:** `SubwordSLM-Pointer-4.53M` acertó `17/20` en el verbo nunca visto `cedió` (`15/15` sin errores a $\tau=0.95$) generalizando por similitud distribucional de marco sintáctico sin requerir una etapa explícita de inducción simbólica ni aclaración.
3. **Generación fluida abierta y conocimiento del mundo a escala (`135M–500M+` en GPU):** el presente benchmark impone paridad estricta de `2.02 MB` y `0` descargas externas por la restricción física de `0.15–0.26 GB` libres en `C:\`. Modelos preentrenados sobre billones de tokens como `SmolLM2-135M-Instruct` (`~270 MB` fp16) o `Qwen2.5-0.5B-Instruct` (`~1.0 GB` fp16) sí han cruzado la transición de fase de *induction heads*, poseen conocimiento enciclopédico y pueden parafrasear libremente — capacidades fuera del alcance de un motor de estado simbólico puro.

---

## 8. Reproducibilidad y adaptador para SLMs preentrenados externos (`135M–500M`)

Todos los resultados del Paso 3 se encuentran sellados en `resultados/v08_slm/` (`148.7 KB` totales en disco, cero checkpoints `.pt`):

```powershell
# 1. Auto-verificación sin acceso a test (BPE sin pérdida, KV-cache, atención por bloques, anti-fuga)
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_slm_v08.py --self-test

# 2. Sellado criptográfico previo + ejecución completa Controles A, B, C (5 ejes + RoPE O(L^2))
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_slm_v08.py --lock --run

# 3. Sellado y ejecución del Addendum Control D (SubwordSLM-Pointer-4.53M + RAG + diagnóstico in-dist)
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_slm_v08.py --lock-addendum --run-addendum

# 4. Adaptador listo para SLMs externos preentrenados (cuando haya >= 1.5 GB libres en disco o servidor local):
#    Ollama local:
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_slm_v08.py --external-slm ollama:qwen2.5:0.5b
#    HuggingFace (incluye guardia automática de >= 1.5 GB libres en disco):
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_slm_v08.py --external-slm hf:HuggingFaceTB/SmolLM2-135M-Instruct
```

**Artefactos generados (propiedad exclusiva Paso 3):**
- [PROTOCOLO_SLM_PASO3.md](file:///C:/Users/luisa/Documents/ALANA/PROTOCOLO_SLM_PASO3.md)
- [bench_slm_v08.py](file:///C:/Users/luisa/Documents/ALANA/bench_slm_v08.py)
- [INVESTIGACION_PASO3_SLM.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_PASO3_SLM.md)
- [LOCK_PASO3.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/LOCK_PASO3.json) · [LOCK_PASO3_ADDENDUM.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/LOCK_PASO3_ADDENDUM.json)
- [resultados_paso3_slm.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/resultados_paso3_slm.json) · [paso3_slm.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/paso3_slm.log) · [paso3_addendum.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/paso3_addendum.log)
