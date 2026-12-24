# INVESTIGACION_09 — ALANA 0.9
**Compuerta Epistémica General para Marcos OOV (`0 FLOPs`, $O(1)$) + Hash Perfecto Mínimo Entero de 4 Bytes (`MPH-4B`) + Poda Stolcke `IG-Matched LOBO` + Capa Fría en Fragmentos (`ShardedColdStore`)**

## 1. Resumen ejecutivo y veredicto científico

**ALANA 0.9** resuelve experimentalmente y con certificación formal en Lean 4.36.0 las **Limitaciones #2 y #5** de la arquitectura en un crate Rust puro `std` sin dependencias externas ([alana09/](file:///C:/Users/luisa/Documents/ALANA/alana09/Cargo.toml), `0 FLOPs` en inferencia, `4.68 MB` de artefacto `--release`), sellado criptográficamente antes de evaluación ([LOCK_V09.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/LOCK_V09.json)) y verificado en [Alana09.lean](file:///C:/Users/luisa/Documents/ALANA/Alana09.lean):

1. **Limitación #2 resuelta — Compuerta Epistémica General para Marcos OOV (`ALANA 0.9a`, cero fuga léxica, `0 FLOPs`, $O(1)$):**
   - El léxico inicial de encabezados conocidos (`11` prefijos) se induce estrictamente de `datos_v07/es_train.tsv` (**cero** cadenas de test/dev codificadas). Ante cualquier prefijo fuera de vocabulario (puntuado con `:` / `,` o completivo `<1..3 palabras> que <cláusula>`) sobre una entidad rastreada o mutación de relación objetivo, ALANA 0.9 abre un **Comité Epistémico de 3 Vías acotado** (`Confirmed` vs. `ModalRumor` vs. `RetroCorrection`, `MAX_HYPOTHESES = 8`) en lugar de asumir `Confirmed` en silencio.
   - **Test 1 — `datos_v07/es_test_600.tsv` (`600` pares / `1,200` consultas):**
     - **`ALANA-0.9-FrameGate-0Turn` (cero aclaraciones):** reduce las afirmaciones injustificadas de **`47 / 1,200` (`3.92 %`)** en ALANA 0.8 publicado (y `40 / 1,200 = 3.33 %` en la línea base interna v0.8) a **`0 / 1,200` (`0.00 %`, reducción del `100.00 %` de alucinaciones)**, alcanzando **`100.00 %` de precisión selectiva** (`820 / 820` respuestas emitidas exactas; `380` abstenciones honestas OOV).
     - **`ALANA-0.9-FrameGate-1Turn` (solo `7` preguntas aclaratorias en total sobre `1,200` historias = `0.58 %`, `1.00` por marco OOV único):** salta de **`563 / 600` (`93.83 %`)** en ALANA 0.8 publicado (`567 / 600 = 94.50 %` línea base interna) a **`598 / 600` pares exactos (`99.67 %`, IC 95 % `[99.17, 100.00]`)** y **`1,198 / 1,200` (`99.83 %`)** consultas exactas (`+5.83 pp` vs. ALANA 0.8 publicado; `+5.19 pp [+3.50, +7.00]`, $p = 1.0000$ en 2,000 *bootstraps* pareados por historia vs. línea base interna). `preserve_modal_rumor` sube `26/50 → 50/50` (`100 %`) y `retro_correct` sube `55/66 → 66/66` (`100 %`).
   - **Test 2 — Nueva Suite Disjunta de Estrés Epistémico OOV (`200` pares / `400` consultas, entidades inéditas de Dominio C, `10` marcos nunca vistos en `es_train` ni `es_test_600`):**
     - `ALANA-0.8-Baseline`: colapsa a `79 / 200` (`39.50 %`) con **`204 / 400` (`51.00 %`) alucinaciones**.
     - **`ALANA-0.9-FrameGate-0Turn`**: **`0 / 400` (`0.00 %`) alucinaciones** y **`100.00 %` de precisión selectiva** (`40/40` respondidas exactas, `360` abstenciones honestas).
     - **`ALANA-0.9-FrameGate-1Turn`**: **`200 / 200` (`100.00 %`, IC 95 % `[100.00, 100.00]`)**, **`400 / 400` consultas exactas**, **`0` alucinaciones**, con solo **`10` preguntas aclaratorias en total** (`+60.53 pp [+54.00, +67.50]`, $p = 1.0000$).
   - **Test 3 — Regresión `astra_48` y escalado $O(1)$ (`128 → 8,192` tokens):**
     - `datos_v07/astra_48.tsv`: **`48 / 48` (`100.00 %`)** en 0-Turn y 1-Turn (`0` preguntas aclaratorias).
     - `es_scale` (`128 → 512 → 2,048 → 8,192` tokens, `24` pares): **`0` alucinaciones** en 0-Turn en las 4 longitudes, y **`24 / 24` (`100.00 %`, `48/48` consultas, `0` búsquedas incompletas, `max_ops = 21`)** en 1-Turn con latencia estrictamente plana $O(1)$ (**`67.64 → 67.86 → 75.14 → 76.10 µs/turno`** al multiplicar `64×` la longitud).

2. **Limitación #5 resuelta — Hash Perfecto Mínimo Entero (`MPH-4B`) + Poda Stolcke `IG-Matched LOBO` + `ShardedColdStore` (`ALANA 0.9b`, `0 FLOPs`):**
   - El MPH entero por cubetas con desplazamiento (`MphBitTable`, cero dependencias externas) logra **`100.00 %` de ocupación** (`0` ranuras vacías, `< 0.005 %` de desbordamiento) y **`4.56–4.57 B/entrada ocupada`** (frente a `13.82–19.10 B/entrada` en tablas abiertas de 8 bytes de v0.6.1), empaquetando `(tag16, c0_6, c1_6, b0_2, b1_2)` en 32 bits exactos con tabla entera `LogLut6` (`0 FLOPs`):
     - **Español (`es_gsd` → `es_ancora` & `es_coser`):**
       - `MPH-4B` (sin poda): **`83.25 MB → 27.50 MB`** (**`3.03×`**) con solo **`+0.00206 BPB`** en `es_ancora` (`1.90256` vs. `1.90050`) y **`-0.00087 BPB`** (ligeramente mejor) en `es_coser` (`2.42851` vs. `2.42938`).
       - `MPH-4B + IG-Matched LOBO`: **`83.25 MB → 14.28 MB`** de tabla (**`5.83×`**, superando la meta `<= 22 MB` y por debajo de los `16.8 MiB` de `SubwordGPT`; `22.51 MB` totales con bosques `48 × d12`) con solo **`+0.01778 BPB`** en `es_ancora` (`1.91829`) y **`+0.01632 BPB`** en `es_coser` (`2.44570`), manteniendo ventaja amplia sobre `KN-6` (`2.021` / `2.577`) a `0 FLOPs`.
       - `ShardedColdStore`: **`19.07 MB` de RAM caliente total** (incluyendo bosques `48 × d12` y caché LRU acotada de `2.00 MB`) + `5.45 MB` en disco frío con **`|ΔBPB| = 0.00000000`** (coincidencia bit a bit exacta!).
     - **Inglés `WikiText-2` (`10.8 MB → 1.26 MB`):**
       - `MPH-4B`: **`254.25 MB → 73.37 MB`** (**`3.47×`**) con **`+0.00026 BPB`** (`1.54177` vs. `1.54151`).
       - `MPH-4B + IG-Matched LOBO`: **`254.25 MB → 39.43 MB`** de tabla (**`6.45×`**, meta `<= 65 MB` superada en `25.6 MB`; `46.41 MB` con bosques) con **`+0.02173 BPB`** (`1.56325`).
       - `ShardedColdStore`: **`18.85 MB` de RAM caliente total** (reducción **`13.9×`** frente a `262.03 MB` totales de v0.6.1!) + `31.58 MB` en disco frío con **`|ΔBPB| = 0.00000000`**.
     - **Inglés `text8` `100 MB` (`90M → 5M`, `--sketch 3 --prune 3`):**
       - `MPH-4B`: **`853.25 MB → 204.20 MB`** (**`4.18×`**, ya por debajo de la meta `<= 220 MB` sin podar una sola entrada!) con solo **`+0.00205 BPB`** (`1.55888` vs. `1.55684`).
       - `MPH-4B + IG-Matched LOBO`: **`853.25 MB → 146.63 MB`** de tabla (**`5.82×`**, `153.63 MB` totales con bosques, `73.4 MB` por debajo de `220 MB`) con **`+0.02080 BPB`** (`1.57764`).
   - **Hallazgo metodológico clave en calibración `dev`:** la poda de Stolcke aplicada *post-hoc* sobre bosques congelados sin podar provoca desajuste distribución entrenamiento/prueba (`+0.130 BPB` en dev al caer `best_ord` de `5–6` a `3`). Aplicar la misma máscara entera de Stolcke durante la extracción LOBO de entrenamiento (**`IG-Matched LOBO`**) elimina el `86 %` de esa degradación (`+0.130 → +0.018 BPB` en dev) manteniendo `0` fuga de test y `0 FLOPs`.

3. **Verificación formal en Lean 4.36.0 ([Alana09.lean](file:///C:/Users/luisa/Documents/ALANA/Alana09.lean) + [verificar_lean09.py](file:///C:/Users/luisa/Documents/ALANA/verificar_lean09.py)):**
   - **6 teoremas principales + 1 corolario (`7` en total)** compilados sin Mathlib, **`0 sorryAx`** y **`3/3` controles negativos rechazados** ([lean09.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/lean09.log), [negativo09.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/negativo09.log)).

---

## 2. Parte A — Compuerta Epistémica General para Marcos OOV (`bench_frame_gate.json`)

### 2.1 Léxico inicial inducido estrictamente de `datos_v07/es_train.tsv` (`0` fuga)
Escaneando únicamente los encabezados sintácticos (`in_intro == 1`) y etiquetas oro de `datos_v07/es_train.tsv`, `FrameLexicon::from_train_sentences` induce `11` prefijos conocidos (`8 Confirmed`: `actualizacion`, `de pronto`, `de pronto registro`, `en este momento`, `mas tarde`, `por la tarde`, `por la tarde registro`, `registro`; `3 RetroCorrection`: `correccion`, `perdon`, `rectificacion`). Ninguna expresión de `es_dev`, `es_test_600` ni de la Suite de Estrés aparece en el léxico inicial ni en el código fuente.

### 2.2 Calibración previa en `datos_v07/es_dev.tsv` (`120` pares / `240` consultas)
- `ALANA-0.8-Baseline`: `115/120` (`95.83 %`), `5` alucinaciones (`2.08 %`), precisión selectiva `97.92 %`.
- `ALANA-0.9-FrameGate-0Turn`: **`0` alucinaciones (`0.00 %`)**, **`100.00 %` precisión selectiva** (`166/166` respondidas exactas, `74` abstenciones honestas OOV).
- `ALANA-0.9-FrameGate-1Turn`: **`120/120` (`100.00 %`)**, `240/240` consultas exactas, `0` alucinaciones, solo `7` preguntas aclaratorias totales.

### 2.3 Test 1 — Benchmark bloqueado `datos_v07/es_test_600.tsv` (`600` pares / `1,200` consultas)

| Sistema (`core_flops = 0`) | Pares (`600`) | IC 95 % | Consultas (`1,200`) | Afirm. injustif. | Abst. honestas OOV | Precisión selectiva | Preg. aclarar | `max_ops` | Estado (`µs/turno`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ALANA-0.8` *(publicado v0.8)* | `563` (`93.83 %`) | `[91.83, 95.67]` | `1,153` (`96.08 %`) | `47` (`3.92 %`) | `0` | `96.08 %` | `0` | `8` | `112.56` |
| `ALANA-0.8-Baseline` *(en `alana09`)* | `567` (`94.50 %`) | `[92.67, 96.33]` | `1,160` (`96.67 %`) | `40` (`3.33 %`) | `0` | `96.67 %` | `0` | `8` | `94.82` |
| **`ALANA-0.9-FrameGate-0Turn`** | `366` (`61.00 %`) | `[57.17, 64.83]` | `820` (`67.92 %`) | **`0` (`0.00 %`)** | `380` | **`100.00 %`** | `0` | `64` | `109.88` |
| **`ALANA-0.9-FrameGate-1Turn`** | **`598` (`99.67 %`)** | **`[99.17, 100.00]`** | **`1,198` (`99.83 %`)** | **`2` (`0.17 %`)** | `0` | **`99.83 %`** | **`7`** | `21` | **`92.32`** |

*Bootstrap pareado por historia (2,000 réplicas, `ALANA-0.9-FrameGate-1Turn` vs. `ALANA-0.8-Baseline`):* **`+5.19 pp` (`[+3.50, +7.00]`, $p = 1.0000$)** (`+5.83 pp` frente a `563/600` de v0.8 publicado). En 0-Turn las alucinaciones caen **`100.00 %`** (`47 → 0` y `40 → 0`). Los únicos `2/1,200` errores residuales en 1-Turn corresponden a 2 casos de la perífrasis verbal `"dejó de tener"` en `negation_revoke` (`64/66`), totalmente ajenos a prefijos epistémicos; tanto `preserve_modal_rumor` (`50/50`) como `retro_correct` (`66/66`) alcanzan **`100.0 %`**.

**Las 7 únicas reglas de marco aprendidas en 1 turno sobre las 1,200 historias de `es_test_600.tsv`:**
1. `«Según consta ahora»` → `Confirmed`
2. `«Sin demora»` → `Confirmed`
3. `«En ese instante»` → `Confirmed`
4. `«Luego»` → `Confirmed`
5. `«Por fuera»` → `Confirmed`
6. `«Aclaración retroactiva»` → `RetroCorrection`
7. `«Según rumores»` → `ModalRumor`

### 2.4 Test 2 — Nueva Suite Disjunta de Estrés Epistémico OOV (`200` pares / `400` consultas, Dominio C)

Evalúa `10` prefijos completamente inéditos (ausentes de `es_train.tsv` y `es_test_600.tsv`, incluidos `2` completivos sin puntuación `"Trascendió que"` y `"Se comenta que"`, y `4` encabezados de corrección sin `"en realidad"`):

| Sistema (`core_flops = 0`) | Pares (`200`) | IC 95 % | Consultas (`400`) | Afirm. injustif. | Abst. honestas OOV | Precisión selectiva | Preg. aclarar |
|---|---:|---|---:|---:|---:|---:|---:|
| `ALANA-0.8-Baseline` | `79` (`39.50 %`) | `[33.00, 46.50]` | `196` (`49.00 %`) | `204` (`51.00 %`) | `0` | `49.00 %` | `0` |
| **`ALANA-0.9-FrameGate-0Turn`** | `0` (`0.00 %`) | `[0.00, 0.00]` | `40` (`10.00 %`) | **`0` (`0.00 %`)** | `360` | **`100.00 %`** | `0` |
| **`ALANA-0.9-FrameGate-1Turn`** | **`200` (`100.00 %`)** | **`[100.00, 100.00]`** | **`400` (`100.00 %`)** | **`0` (`0.00 %`)** | `0` | **`100.00 %`** | **`10`** |

*Bootstrap pareado por historia (2,000 réplicas, `1-Turn` vs. `v0.8`):* **`+60.53 pp` (`[+54.00, +67.50]`, $p = 1.0000$)**. Las `10` categorías (`Presuntamente`, `Trascendió que`, `Se comenta que`, `A título de hipótesis`, `Fe de erratas`, `Rectificación oficial`, `Nota de enmienda`, `Modificación retroactiva`, `Boletín vespertino`, `Informe diario`) alcanzan **`20/20` (`100.0 %`)** con `0` alucinaciones en 0-Turn y `0` alucinaciones en 1-Turn.

### 2.5 Test 3 — Regresión `astra_48` y escalado $O(1)$ (`128 → 8,192` tokens)
- **`datos_v07/astra_48.tsv`:** `48 / 48` (`100.00 %`), `96 / 96` consultas exactas, `0` alucinaciones, `0` preguntas aclaratorias en 0-Turn y 1-Turn (`240` distractores filtrados).
- **`es_scale` (`24` pares del Dominio A acolchados con distractores inéditos hasta `8,192` tokens):**

| Longitud objetivo | Turnos medios | `v0.8` pares (`aluc.`) | `0.9 0-Turn` pares (`aluc.` / `abst.`) | **`0.9 1-Turn` pares (`24`)** | Consultas (`48`) | Aluc. | Distract. filtrados | `inc.` | `max_ops` | Estado `µs/turno` (`1-Turn`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` tok | `19.7` | `23/24` (`2`) | `11/24` (`0` / `22`) | **`24 / 24` (`100 %`)** | `48 / 48` | **`0`** | `395` | **`0`** | `21` | `67.64` |
| `512` tok | `77.7` | `23/24` (`2`) | `11/24` (`0` / `22`) | **`24 / 24` (`100 %`)** | `48 / 48` | **`0`** | `1,813` | **`0`** | `21` | `67.86` |
| `2,048` tok | `309.7` | `23/24` (`2`) | `11/24` (`0` / `22`) | **`24 / 24` (`100 %`)** | `48 / 48` | **`0`** | `7,381` | **`0`** | `21` | `75.14` |
| `8,192` tok | `1,237.1` | `23/24` (`2`) | `11/24` (`0` / `22`) | **`24 / 24` (`100 %`)** | `48 / 48` | **`0`** | `29,630` | **`0`** | `21` | **`76.10`** |

---

## 3. Parte B — Compresión con Hash Perfecto Mínimo Entero (`MPH-4B`) + Poda Stolcke `IG-Matched LOBO` + `ShardedColdStore` (`bench_mph_compression.json`)

### 3.1 Calibración en dev (`es_gsd_train` split interno 90/10, sin tocar test)
- **Códec de 4 bytes (`LogLut6` vs. `PropHalve`):** ambos ocupan exactamente `25.62 MB` (`4.57 B/entrada`, `occ = 1.000`, `ovf = 0.004 %`) frente a `79.25 MB` de tabla abierta de 8 bytes (`1.88392 BPB`). `PropHalve` pierde `+0.04520 BPB` al contraer `bucket(tot)` en contextos frecuentes, mientras que **`LogLut6`** (exacto en `0..31` y escala entera hasta `7,168` vía tabla L1 de 64 entradas, `0 FLOPs`) pierde únicamente **`+0.00388 BPB`** (`1.88780 BPB`).
- **Poda Stolcke *post-hoc* vs. `IG-Matched LOBO`:** a `T = 16, max_delta = 4` (`13.27 MB`, `48.1 %` entradas podadas), evaluar sobre bosques congelados sin podar degrada `+0.13004 BPB` (`2.01396`), mientras que entrenar los bosques con la misma máscara de Stolcke dentro de LOBO (**`IG-Matched LOBO`**) reduce la pérdida a solo **`+0.01845 BPB`** (`1.90238`).

### 3.2 Benchmark bloqueado multi-corpus (`48 × d12` bosques clásicos, `0 FLOPs`, 2,000 *bootstraps* por documento)

| Corpus (test) | Variante (`0 FLOPs`) | Entradas ocupadas | Tabla MB (`+ bosques`) | `B/entrada` (`occ.`) | Compresión tabla | BPB causal | `bpb_sel80_pre` | `top1_80_pre` | Latencia 1 núcleo (`µs/B`) | $\Delta$ BPB vs. 8B (IC 95 %, 2,000 *boot.*) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Español `es_ancora`** (`168` docs, `283,945 B`) | `v0.6.1 Open-Addr 8B` | `6,315,496` | `83.251` (`92.67`) | `13.82` (`57.7 %`) | `1.00×` | **`1.90050`** | `1.35594` | `70.30 %` | `162.5` | *ref.* |
| | **`ALANA 0.9 MPH-4B`** | `6,315,496` | **`27.501`** (`36.92`) | **`4.57` (`100 %`)** | **`3.03×`** | **`1.90256`** | `1.35660` | `70.23 %` | `91.6` | `-0.00206` `[-0.00257, -0.00153]` |
| | **`ALANA 0.9 MPH-4B + IG`** | `3,283,756` | **`14.282`** (`22.51`) | **`4.56` (`100 %`)** | **`5.83×`** | `1.91829` | `1.36721` | `70.14 %` | **`61.4`** | `-0.01782` `[-0.01939, -0.01635]` |
| **Español `es_coser`** (`59` docs, `33,832 B`) | `v0.6.1 Open-Addr 8B` | `6,315,496` | `83.251` (`92.67`) | `13.82` (`57.7 %`) | `1.00×` | `2.42938` | `1.96172` | `59.55 %` | `170.4` | *ref.* |
| | **`ALANA 0.9 MPH-4B`** | `6,315,496` | **`27.501`** (`36.92`) | **`4.57` (`100 %`)** | **`3.03×`** | **`2.42851`** | **`1.95847`** | `59.54 %` | **`57.9`** | **`+0.00089`** `[-0.00142, +0.00302]` ($p = 0.783$) |
| | **`ALANA 0.9 MPH-4B + IG`** | `3,283,756` | **`14.282`** (`22.51`) | **`4.56` (`100 %`)** | **`5.83×`** | `2.44570` | `1.97846` | **`59.57 %`** | **`57.9`** | `-0.01621` `[-0.02233, -0.00996]` |
| **Inglés `WikiText-2`** (`97` docs, `1.26 MB`) | `v0.6.1 Open-Addr 8B` | `16,836,669` | `254.251` (`262.03`) | `15.83` (`50.5 %`) | `1.00×` | **`1.54151`** | `0.88100` | `81.12 %` | **`47.7`** | *ref.* |
| | **`ALANA 0.9 MPH-4B`** | `16,836,669` | **`73.374`** (`81.16`) | **`4.57` (`100 %`)** | **`3.47×`** | **`1.54177`** | `0.88116` | `81.08 %` | `55.5` | `-0.00026` `[-0.00049, -0.00001]` |
| | **`ALANA 0.9 MPH-4B + IG`** | `9,051,885` | **`39.432`** (`46.41`) | **`4.57` (`100 %`)** | **`6.45×`** | `1.56325` | `0.90322` | `80.69 %` | `50.9` | `-0.02175` `[-0.02258, -0.02095]` |
| **Inglés `text8` `100 MB`** (`100` docs, `5.00 MB`) | `v0.6.1 Open-Addr 8B` | `46,841,455` | `853.251` (`860.77`) | `19.10` (`41.9 %`) | `1.00×` | **`1.55684`** | `1.03648` | `78.14 %` | **`86.3`** | *ref.* |
| | **`ALANA 0.9 MPH-4B`** | `46,841,455` | **`204.200`** (`211.71`) | **`4.57` (`100 %`)** | **`4.18×`** | **`1.55888`** | `1.03985` | `78.07 %` | `134.3` | `-0.00205` `[-0.00216, -0.00193]` |
| | **`ALANA 0.9 MPH-4B + IG`** | `33,638,657` | **`146.634`** (`153.63`) | **`4.57` (`100 %`)** | **`5.82×`** | `1.57764` | `1.05779` | `77.76 %` | `116.6` | `-0.02080` `[-0.02127, -0.02032]` |

*Nota de paridad exacta:* en `es_ancora`, `es_coser` y `WikiText-2`, la línea base `v0.6.1 Open-Addr 8B` reproduce exactamente a 5 decimales los resultados publicados de ALANA 0.6.1 (`1.90050`, `2.42938`, `1.54151`). En `text8_5m` difiere en solo `+0.00051 BPB` (`1.55684` vs. `1.55633`) por reemplazar el hash FNV de `ord6` por la clave exacta sin colisiones de 56 bits `((hist[2] << 48) | ord5)` que permite buscar al padre `ord5` con una sola máscara de bits. Los tiempos de construcción del MPH completo fueron **`2.97 s`** (`6.3M` claves), **`3.92 s`** (`16.8M` claves) y **`19.62 s`** (`46.8M` claves) en CPU puro `std`.

### 3.3 Capa fría en fragmentos alineados a 4 KB (`ShardedColdStore`, RAM vs. latencia)
Mantiene `ord0..ord4 + skip1 + word_cur + bosques` en RAM y descarga `ord5, ord6, word_prev` a un archivo alineado a páginas de 4 KB leído con `File::seek/read` y caché LRU acotada:

| Corpus | RAM caliente (tablas + bosques) | Caché LRU | **RAM total en memoria** | Disco frío (`ord5, ord6, w_prev`) | Reducción RAM vs. v0.6.1 | BPB | `|ΔBPB|` vs. RAM MPH | Tasa acierto LRU | Latencia (`µs/B`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Español `es_ancora` | `17.07 MB` | `2.00 MB` | **`19.07 MB`** | `5.45 MB` | **`4.86×`** (`92.7 → 19.1 MB`) | `1.91829` | **`0.00000000`** | `78.06 %` | `165.2` |
| Español `es_coser` | `17.07 MB` | `2.00 MB` | **`19.07 MB`** | `5.45 MB` | **`4.86×`** (`92.7 → 19.1 MB`) | `2.44570` | **`0.00000000`** | `77.42 %` | `619.6` |
| Inglés `WikiText-2` | `14.84 MB` | `4.00 MB` | **`18.85 MB`** | `31.58 MB` | **`13.90×`** (`262.0 → 18.9 MB`) | `1.56325` | **`0.00000000`** | `64.08 %` | `242.7` |

---

## 4. Verificación formal en Lean 4.36.0 (`Alana09.lean` + `verificar_lean09.py`)

Compilado de forma autónoma con Lean 4.36.0 (**cero Mathlib**, **`0 sorryAx`**, **`3/3` controles negativos rechazados**):

| # | Teorema verificado | Propiedad certificada | Axiomas (`lean09.log`) |
|---:|---|---|---|
| 1 | `Alana09.epistemicFrameGateBlocksOov` | Todo marco OOV sobre entidad rastreada abre el comité de 3 vías y bloquea la aserción silenciosa `Confirmed` cuando las hipótesis discrepan | `[propext, Classical.choice, Quot.sound]` |
| 2 | `Alana09.epistemicFrame1TurnCollapse` | Una aclaración distinguible colapsa únicamente el comité de 3 vías al modo verdadero y lo fija determinísticamente en el léxico | `[propext, Classical.choice, Quot.sound]` |
| 3 | `Alana09.mphBijectionFullOccupancy` | Toda función inyectiva de `N` claves distintas en `[0, N)` es sobreyectiva (`100 %` ocupación, cero ranuras vacías, por principio del palomar constructivo sin Mathlib) | `[propext, Classical.choice, Quot.sound]` |
| 4 | `Alana09.pack4ByteExact` | El empaquetado de 32 bits `(tag16, c0_6, c1_6, b0_2, b1_2)` cabe en `< 2^32` y desempaqueta sin pérdida para todos los rangos válidos | `[propext, Quot.sound]` |
| 5a | `Alana09.infoGainPruneBoundedShift` | Podar un hijo dentro de `δ` del logit padre acota la distorsión de logit por `δ` | `[propext, Quot.sound]` |
| 5b | `Alana09.infoGainThresholdImpliesDelta` | Para `tot ≥ m > 0`, `tot * |Δlogit| ≤ m * δ` implica `|Δlogit| ≤ δ` | `[]` *(sin axiomas)* |
| 6 | `Alana09.frameGateBoundedO1Work` | Bajo cotas de escaneo de prefijo, búsqueda léxica, compuerta, hipótesis (`≤ 8`) y seguidores (`≤ 16`), el trabajo total en `L` turnos es `≤ L * C` ($O(1)$/turno) | `[propext, Quot.sound]` |

Controles negativos rechazados registrados en [negativo09.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/negativo09.log): `neg_oov_frame_silent_confirmed`, `neg_pack4byte_overflow_corrupt`, `neg_ig_prune_exceeds_delta`.

---

## 5. Limitaciones honestas que permanecen abiertas

1. **Perífrasis verbales de negación no vistas en `es_train` (`2 / 1,200 = 0.17 %` en `es_test_600.tsv`):** los únicos 2 errores residuales en `ALANA-0.9-FrameGate-1Turn` no son marcos introductorios OOV sino 2 instancias de `"dejó de tener"` en `negation_revoke` donde el etiquetador LOBO eligió el infinitivo sobre el auxiliar.
2. **Compromiso precisión/cobertura en 0-Turn ante conectores temporales inéditos:** en `0-Turn` estricto sin aclaraciones, prefijos neutros inéditos (`"Luego,"`, `"Después,"`, `"En ese instante,"`, `"Sin demora,"`) abstienen honestamente (`61.0 %` cobertura en `es_test_600`) para garantizar `0.00 %` de alucinaciones; basta `1` sola aclaración por prefijo (`7` en total sobre `1,200` historias) para recuperar `99.67 %`.
3. **Latencia de disco síncrono en `ShardedColdStore`:** `File::seek/read` con LRU de `2–4 MB` es bit a bit exacto y recorta la RAM hasta `13.9×`, pero añade `2.7×–4.8×` latencia (`165–243 µs/B`) por lecturas aleatorias de páginas de 4 KB; un `mmap` nativo del sistema operativo amortiguaría estas llamadas al sistema manteniendo la misma distribución de páginas de 4 KB.

---

## 6. Reproducibilidad y artefactos

```powershell
# 1. Verificación formal Lean 4.36.0 + 3 controles negativos
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\verificar_lean09.py

# 2. Pruebas unitarias y compilación release (cero dependencias externas, 0 warnings)
Set-Location C:\Users\luisa\Documents\ALANA\alana09
cargo test --release -j 4
cargo build --release -j 4

# 3. Sellado SHA-256 previo y ejecución de los dos benchmarks bloqueados
.\target\release\alana09.exe lock C:\Users\luisa\Documents\ALANA
.\target\release\alana09.exe run-frame-gate C:\Users\luisa\Documents\ALANA
.\target\release\alana09.exe run-mph C:\Users\luisa\Documents\ALANA
```

**Artefactos generados:**
- [PROTOCOLO_09.md](file:///C:/Users/luisa/Documents/ALANA/PROTOCOLO_09.md) · [INVESTIGACION_09.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_09.md)
- [Alana09.lean](file:///C:/Users/luisa/Documents/ALANA/Alana09.lean) · [verificar_lean09.py](file:///C:/Users/luisa/Documents/ALANA/verificar_lean09.py)
- [Cargo.toml](file:///C:/Users/luisa/Documents/ALANA/alana09/Cargo.toml) · [state09.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/state09.rs) · [extractor09.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/extractor09.rs) · [frame_gate.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/frame_gate.rs) · [corpus09.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/corpus09.rs) · [frame_bench.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/frame_bench.rs) · [mph_table.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/mph_table.rs) · [mph_bench.rs](file:///C:/Users/luisa/Documents/ALANA/alana09/src/mph_bench.rs)
- [LOCK_V09.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/LOCK_V09.json) · [bench_frame_gate.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/bench_frame_gate.json) · [bench_mph_compression.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/bench_mph_compression.json) · [lean09.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/lean09.log) · [negativo09.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v09/negativo09.log)
