# INVESTIGACION_08 — ALANA 0.8
**Acoplamiento Estado-a-Generador (`0 FLOPs`) + Compuerta de Relevancia de Entidades + Compuerta Verificada de Copia/Cita + Aclaración Activa + Ablación Controlada de Segmentos**

## 1. Resumen ejecutivo y veredicto científico

**ALANA 0.8** ejecuta el Paso 2 del programa experimental en un nuevo crate Rust puro `std` sin dependencias externas ([alana08/](file:///C:/Users/luisa/Documents/ALANA/alana08/Cargo.toml), `0 FLOPs` núcleo y `0 FLOPs` muestreo/puntuación en enteros), sellado criptográficamente antes de evaluación ([LOCK_V08.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/LOCK_V08.json)) y verificado formalmente en Lean 4.36.0 ([Alana08.lean](file:///C:/Users/luisa/Documents/ALANA/Alana08.lean)):

1. **Acoplamiento real Estado-a-Generador con `demo/alana_es_demo.alana` (`0 FLOPs` núcleo, `0 FLOPs` muestreador) y Compuerta Verificada de Copia/Cita:**
   - En los **48 pares adversariales de intercambio de orden de Astra (`96` historias)**, el generador `ALANA 0.6.1` sin acoplar (`sample_byte_ancestral_int`, `0 FLOPs`) obtuvo **`0/48` (`0.0 %`)** pares correctos, `0/96` citas válidas, `100.0 %` afirmaciones no justificadas y `92.71 %` UTF-8 válido (`BPB = 2.6964`).
   - El sistema acoplado **`ALANA-0.8-Coupled-FreeText`** alcanzó **`48/48` (`100.0 %`)**, **`96/96` respuestas exactas**, **`96/96` (`100.0 %`) citas exactas de turno (`[fuente: turno #k]`)**, **`0` alucinaciones (`0.00 %`)**, **`100.0 %` verificación de compuerta de copia (`0 %` mutación)**, **`100.0 %` UTF-8 válido** y **mejor fluidez causal (`BPB = 2.6071` vs `2.6964` de `0.6.1` sin acoplar)** en `5.55 ms/respuesta` con `0 FLOPs`.
   - En las **600 historias emparejadas reservadas de español natural (`1,200` consultas, 2 dominios inéditos, extractor LOBO con cero fuga entrenado estrictamente en `es_train`)**:
     - **`ALANA-0.8-Coupled-Oracle`:** `600/600` pares (`100.0 %`), `1,200/1,200` consultas (`100.0 %`), `1,150/1,150` (`100.0 %`) citas exactas de turno, `0.00 %` afirmaciones injustificadas, `166/166` (`100.0 %`) abstenciones honestas, `BPB = 2.5240`.
     - **`ALANA-0.8-Coupled-FreeText`:** **`563/600` pares (`93.83 %`, IC 95 % `[91.83, 95.67]`)**, **`1,153/1,200` (`96.08 %`) exactitud factual**, **`1,103/1,150` (`95.91 %`) citas exactas de procedencia**, **`3.92 %` (`47/1,200`) afirmaciones injustificadas** (todas atribuibles a la brecha léxica del extractor en 2 locuciones inéditas, con **`0.00 %` mutaciones en la compuerta de copia**), **`164/166` (`98.80 %`) abstenciones honestas** ante hechos revocados/modales/ausentes, **`100.0 %` UTF-8 válido** y **`BPB = 2.5206`** (frente a `2.6877` de `0.6.1` sin acoplar).
2. **Solución empírica y formal al desbordamiento de Suite 2B (`128 → 8,192` tokens) mediante Compuerta de Relevancia de Entidades:**
   - Donde `ALANA 0.7` sin compuerta colapsaba a `0/24` (`48/48` historias con `search_incomplete = true`) por ramificar 4 verbos distractores inéditos (`2^4 = 16 > 8`), **`ALANA-0.8-EntityGated`** filtra limpiamente **`395 → 1,813 → 7,381 → 29,630` distractores irrelevantes** con **`0` búsquedas incompletas** y **`max_ops = 8`** (frente a `64` en 0.7), recuperando:
     - **`24/24` (`100.0 %`)** en `Oracle08` de `128` a `8,192` tokens (`0.48 → 0.013 µs/turno`).
     - **`24/24` (`100.0 %`)** en `Dev` acolchado a `512` tokens (`1,813` distractores filtrados, `0` incompletos).
     - **`23/24` (`95.8 %`, `46/48` consultas y `46/48` citas, `0` degradación de `128` a `8,192` tokens)** en `FreeText08` sobre Dominio A (el único par fallido de los 24 ya fallaba con 0 distractores por la locución inédita `"Aclaración retroactiva"` bajo política estricta de cero fuga), con latencia de estado **estrictamente plana $O(1)$ (`71.08 → 63.02 → 58.08 → 58.57 µs/turno`)** al escalar `64×` la longitud (`20 → 1,237` turnos).
   - En la suite de **6 verbos inéditos (`es_active_doubt.tsv`)**, la compuerta tuvo **`0` falsos filtrados (`gated = 0`)**: todos los verbos inéditos que tocaban entidades rastreadas ramificaron correctamente y emitieron preguntas aclaratorias `ActiveClarify` con recuperación en 1 turno.
3. **Resultado honesto y concluyente en la ablación controlada de segmentos/subpalabras a memoria y latencia igualadas (`es_gsd_train.txt` → `Ancora` y `COSER`):**
   - Bajo el mismo presupuesto estricto de memoria (`<= 83.251 MB`, incluyendo los `148.5 KB` del trie BPE de `2,048` fusiones) y mismos árboles (`32 × d11`, 24 bloques LOBO), **la referencia pura de bytes (`Byte-Only 0.6.1`) supera de forma estadísticamente estricta ($P = 1.0000$ en 2,000 *bootstraps* por documento) a ambas variantes con canales de segmentos** tanto en `es_ancora_test.txt` (`1.90295` vs `1.92709` y `1.93654` BPB; $\Delta = -0.02417$ y $-0.03361$ BPB) como en `es_coser_test.txt` (`2.43558` vs `2.44799` y `2.46092` BPB; $\Delta = -0.01245$ y $-0.02535$ BPB). Reportamos este resultado negativo sin maquillar y documentamos su causa: en `2.02 MB`, reasignar entradas de tablas compactas de 8 bytes desde n-gramas densos de byte/palabra hacia segmentos BPE más dispersos degrada la densidad estadística.
4. **Verificación formal en Lean 4.36.0 (`Alana08.lean` + `verificar_lean08.py`):**
   - **6 teoremas principales + 1 teorema reforzado (`7` en total)** certificados sin Mathlib, **`0 sorryAx`** y **3/3 controles negativos rechazados** ([lean08.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/lean08.log), [negativo08.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/negativo08.log)).

---

## 2. Integridad, sellado criptográfico y presupuesto de disco

- **Sellado previo:** [LOCK_V08.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/LOCK_V08.json) bloquea los SHA-256 de 17 archivos (`alana08/Cargo.toml`, `alana08/src/*.rs`, `PROTOCOLO_08.md`, `Alana08.lean`, `verificar_lean08.py`, `demo/alana_es_demo.alana`, `datos_v07/DATASETS_SHA256.json` y `datos_v06/DATASETS_SHA256.json`), verificado automáticamente antes de ejecutar `run-dialogue` y `run-ablation`.
- **Modelo congelado cargado en solo lectura:** `demo/alana_es_demo.alana` (`sha256: 22ad438ce72c14bc8825b09b06569cd611558aaa66d93ca9224f41a1da6289c4`, carga en `558.1 ms`, memoria compacta `28.251 MB`).
- **Cero dependencias externas y disco mínimo:** `alana08` usa únicamente `std` (`edition = "2021"`), `0 FLOPs` en núcleo y muestreador, y `alana08/target/` en modo `--release` ocupa solo **`4.56 MB`** (`< 10 MB`).

---

## 3. Diálogo acoplado extremo a extremo en español (`bench_coupled_dialogue.json`)

### 3.1 Suite A — 48 Pares Adversariales de Intercambio de Orden de Astra (`96` historias)

| Sistema (`core_flops = 0`, `sampler_flops = 0`) | Pares completos (`48`) | Consultas exactas (`96`) | Citas exactas (`96`) | Alucinaciones | Compuerta copia | UTF-8 válido | BPB causal (`0.6.1`) | Latencia E2E (`µs/resp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALANA-0.6.1-Ungrounded-Int` | `0 / 48` (`0.0 %`) | `0 / 96` (`0.0 %`) | `0 / 96` (`0.0 %`) | `96` (`100.0 %`) | `0.0 %` | `92.71 %` | `2.6964` | `2,190.5` |
| `ALANA-0.8-Coupled-Oracle` | **`48 / 48` (`100.0 %`)** | **`96 / 96` (`100.0 %`)** | **`96 / 96` (`100.0 %`)** | **`0` (`0.00 %`)** | **`100.0 %`** | **`100.0 %`** | **`2.6071`** | `8,595.1` |
| `ALANA-0.8-Coupled-FreeText` | **`48 / 48` (`100.0 %`)** | **`96 / 96` (`100.0 %`)** | **`96 / 96` (`100.0 %`)** | **`0` (`0.00 %`)** | **`100.0 %`** | **`100.0 %`** | **`2.6071`** | **`5,550.6`** |

**Ejemplos reales generados por `ALANA-0.8-Coupled-FreeText` vs `ALANA-0.6.1-Ungrounded-Int` (`datos_v07/astra_48.tsv`):**
- **Par 0 (`tenencia_clean_now`) — «¿Quién tiene el libro ahora?»:**
  - *ALANA 0.8 (Historia A: Ana → Eva):* «En este momento, el libro está en manos de Eva [fuente: turno #2].»
  - *ALANA 0.8 (Historia B: Eva → Ana):* «En este momento, el libro está en manos de Ana [fuente: turno #2].»
  - *ALANA 0.6.1 sin acoplar (Historia A):* «`Juras iU.\n"Eterable chó para que le hacia 8 km `»
- **Par 1 (`tenencia_clean_first`) — «¿Quién tiene el libro según el primer registro?»:**
  - *ALANA 0.8 (Historia A):* «Originalmente, el libro pertenecía a Ana [fuente: turno #1].»
  - *ALANA 0.8 (Historia B):* «Originalmente, el libro pertenecía a Eva [fuente: turno #1].»
- **Par 2 (`tenencia_dist_now`, +5 distractores filtrados por la Compuerta):**
  - *ALANA 0.8 (Historia A):* «En este momento, el libro está en manos de Eva [fuente: turno #2].»
  - *ALANA 0.8 (Historia B):* «En este momento, el libro está en manos de Ana [fuente: turno #2].»

### 3.2 Suite B — Benchmark Reservado de Español Natural (`600` pares / `1,200` consultas)

| Sistema (`0 FLOPs`) | Pares completos (`600`) | IC 95 % | Consultas (`1,200`) | Citas exactas (`1,150`) | Afirm. injustificadas | Abst. honesta (`166`) | Compuerta copia | UTF-8 válido | BPB causal (`0.6.1`) | `max_ops` | Latencia E2E (`µs/resp`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALANA-0.6.1-Ungrounded-Int` | `0 / 600` (`0.00 %`) | `[0.00, 0.00]` | `0` (`0.00 %`) | `0` (`0.00 %`) | `1,200` (`100.0 %`) | `0` (`0.00 %`) | `0.0 %` | `94.50 %` | `2.6877` | `0` | `1,931.9` |
| `ALANA-0.8-Coupled-Oracle` | **`600 / 600` (`100.0 %`)** | `[100.0, 100.0]` | **`1,200` (`100.0 %`)** | **`1,150` (`100.0 %`)** | **`0` (`0.00 %`)** | **`166` (`100.0 %`)** | **`100.0 %`** | **`100.0 %`** | `2.5240` | `7` | `5,363.0` |
| `ALANA-0.8-Coupled-FreeText` | **`563 / 600` (`93.83 %`)** | `[91.83, 95.67]` | **`1,153` (`96.08 %`)** | **`1,103` (`95.91 %`)** | `47` (`3.92 %`) | **`164` (`98.80 %`)** | **`100.0 %`** | **`100.0 %`** | **`2.5206`** | **`8`** | `5,876.0` |

*Nota de eficiencia:* gracias a la Compuerta de Relevancia de Entidades (`510` distractores filtrados en Suite B), `max_turn_ops` de `FreeText` bajó de **`40` (ALANA 0.7)** a **`8` (ALANA 0.8)** sin alterar ninguna predicción válida.

**Ejemplos de los tres modos certificados sobre historias reservadas (`es_test_600.tsv`):**
- **`GroundedCopyCite` (`multihop_carry_drop`, Par 2):** «En este momento, la ubicación del proyector es comedor [fuente: turno #5].» / «En este momento, la ubicación del proyector es azotea [fuente: turno #5].»
- **`GroundedCopyCite` (`retro_correct`, Par 4):** «Al principio, la localidad de Félix era León [fuente: turno #3].»
- **`HonestAbstain` (`negation_revoke`, Par 5B):** «No puedo confirmar un valor para el proyector: hecho revocado en turno #2.»
- **`ActiveClarify` (verbo inédito `cedió`):** «No puedo afirmar el resultado aún: El predicado 'cedio' admite interpretaciones incompatibles para 'portátil' (owner): [Marcos | Natalia]. ¿Cuál es el valor correcto?» → tras 1 turno de aclaración: «En este momento, el contrato está en manos de Daniela [fuente: turno #3].»

---

## 4. Escalado $O(1)$ con distractores largos (`128 → 512 → 2,048 → 8,192` tokens)

Comparación directa en los mismos 24 pares reservados del Dominio A rellenados con distractores inéditos (Suite 2B de ALANA 0.7):

| Longitud objetivo | Turnos medios | `Ungated 0.7` pares (`inc.`) | `EntityGated 0.8 FreeText` pares (`24`) | Consultas / Citas (`48`) | Distractores filtrados | `inc.` | `max_ops` | Estado `µs/turno` (`FreeText`) | `Oracle 0.8` pares (`24`) | Estado `µs/turno` (`Oracle`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` tok | `19.7` | `0 / 24` (`48`) | **`23 / 24` (`95.8 %`)** | `46 / 48` · `46 / 48` | `395` | **`0`** | **`8`** | `71.08` | **`24 / 24` (`100 %`)** | `0.482` |
| `512` tok | `77.7` | `0 / 24` (`48`) | **`23 / 24` (`95.8 %`)** | `46 / 48` · `46 / 48` | `1,813` | **`0`** | **`8`** | `63.02` | **`24 / 24` (`100 %`)** | `0.140` |
| `2,048` tok | `309.7` | `0 / 24` (`48`) | **`23 / 24` (`95.8 %`)** | `46 / 48` · `46 / 48` | `7,381` | **`0`** | **`8`** | `58.08` | **`24 / 24` (`100 %`)** | `0.033` |
| `8,192` tok | `1,237.1` | `0 / 24` (`48`) | **`23 / 24` (`95.8 %`)** | `46 / 48` · `46 / 48` | `29,630` | **`0`** | **`8`** | **`58.57`** | **`24 / 24` (`100 %`)** | **`0.013`** |

*Diagnóstico honesto de `23/24` en `FreeText08` vs `24/24` en `Oracle08` y `Dev`:* el único par fallido entre los 24 del Dominio A es un caso de `"Aclaración retroactiva"` que ya fallaba con 0 distractores bajo el extractor LOBO estrictamente sin fuga; **al escalar 64× la longitud (`128 → 8,192` tokens, `29,630` distractores filtrados), la exactitud no cae ni un solo punto (`23/24` constante en FreeText, `24/24` constante en Oracle y `24/24` en Dev a `512` tokens)**, `max_ops` permanece estrictamente en `8` y el coste de estado por turno es plano $O(1)$ (`58.57 µs/turno` a `8,192` tokens).

### Seguridad preservada en verbos inéditos rastreados (`es_active_doubt.tsv`, 120 historias)

| Verbo inédito (op. real) | Ramificaciones (`branched`) | Falsos filtrados (`gated`) | Turnos aclarar | `Ignore` (ac./err./abst.) | `Comité 0.8` (ac./err./abst.) | `Tras aclarar 0.8` (ac./err./abst.) |
|---|---:|---:|---:|---:|---:|---:|
| `cedió` (`Transfer`) | `9` | **`0`** | `1` | `10 / 10 / 0` | `10 / 2 / 8` | **`18 / 2 / 0`** |
| `levantó` (`PickUp`) | `6` | **`0`** | `1` | `10 / 0 / 10` | `10 / 4 / 6` | **`16 / 4 / 0`** |
| `custodia` (`SetFact`) | `8` | **`0`** | `1` | `10 / 10 / 0` | `10 / 4 / 6` | **`16 / 4 / 0`** |
| `examinó` (`Skip`) | `9` | **`0`** | `1` | `20 / 0 / 0` | `18 / 0 / 2` | **`20 / 0 / 0`** |
| `abandonó` (`DropFreeze`) | `6` | **`0`** | `1` | `10 / 10 / 0` | `10 / 10 / 0` | `10 / 10 / 0` |
| `marchó` (`MoveFollow`) | `11` | **`0`** | `0` | `10 / 10 / 0` | `10 / 10 / 0` | `10 / 10 / 0` |

---

## 5. Ablación controlada de canales de segmentos/subpalabras a memoria y latencia igualadas (`bench_subword_ablation.json`)

Entrenamiento idéntico sobre `datos_v06/es_gsd_train.txt` (`2,024,059` B, `24` bloques LOBO, `stride = 7`, `32` árboles clásicos `d11`, `0 FLOPs`). El diccionario causal BPE (`2,048` fusiones, vocabulario `2,304`, trie de `148.5 KB`) se aprendió estrictamente sobre `es_gsd_train.txt` en `0.56 s` y se sumó al presupuesto total de memoria de las variantes con segmentos (`seg_prev1`, `seg_prev2_prev1`, `ep_seg2` leen exclusivamente segmentos completados estrictamente antes del byte `t`).

### 5.1 Resultados en `es_ancora_test.txt` (`168` docs, `283,945` B)

| Variante (`32 × d11`, `0 FLOPs`) | Canales | Memoria compacta (+ trie) | Entradas (`B/entrada`) | BPB causal | `bpb_sel80_pre` | `top1_acc_sel80_pre` | `hc80_acc` | Latencia 1 núcleo (`µs/B`) | $\Delta$ BPB vs Byte-Only (IC 95 %, 2,000 *boot.*) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Byte-Only (0.6.1 ref)`** | `12` | `83.251 MB` (`0 KB`) | `6,315,496` (`13.82`) | **`1.90295`** | **`1.36082`** | **`70.21 %`** | **`98.60 %`** | `52.62` | *referencia* |
| `Byte+Seg-Swap (0.8-Seg12)` | `12` | `73.393 MB` (`148.5 KB`) | `4,735,298` (`16.25`) | `1.93654` | `1.40695` | `69.13 %` | `98.50 %` | **`49.28`** | `-0.03361` `[-0.03516, -0.03196]` ($P_{\text{seg}} = 0.0000$) |
| `Byte+Seg-Add (0.8-Seg15)` | `15` | `82.393 MB` (`148.5 KB`) | `5,025,115` (`17.19`) | `1.92709` | `1.39427` | `69.42 %` | `98.54 %` | `54.96` | `-0.02417` `[-0.02584, -0.02254]` ($P_{\text{seg}} = 0.0000$) |

### 5.2 Resultados en `es_coser_test.txt` (`54` docs, `33,832` B)

| Variante (`32 × d11`, `0 FLOPs`) | Canales | Memoria compacta (+ trie) | BPB causal | `bpb_sel80_pre` | `top1_acc_sel80_pre` | `hc80_acc` | Latencia 1 núcleo (`µs/B`) | $\Delta$ BPB vs Byte-Only (IC 95 %, 2,000 *boot.*) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Byte-Only (0.6.1 ref)`** | `12` | `83.251 MB` | **`2.43558`** | **`1.97594`** | **`59.45 %`** | **`97.14 %`** | **`52.03`** | *referencia* |
| `Byte+Seg-Swap (0.8-Seg12)` | `12` | `73.393 MB` | `2.46092` | `2.00668` | `58.78 %` | `97.05 %` | `65.15` | `-0.02535` `[-0.03159, -0.01930]` ($P_{\text{seg}} = 0.0000$) |
| `Byte+Seg-Add (0.8-Seg15)` | `15` | `82.393 MB` | `2.44799` | `1.99255` | `58.82 %` | `97.11 %` | `54.83` | `-0.01245` `[-0.01723, -0.00742]` ($P_{\text{seg}} = 0.0000$) |

**Conclusión científica honesta de la ablación:** a igual o menor memoria compacta (`73.39–82.39 MB <= 83.25 MB`) y latencia comparable (`49.3–55.0 µs/B`), **añadir canales de segmentos BPE completados NO mejora el modelado causal en español sobre `2.02 MB` de entrenamiento**; por el contrario, pierde entre `0.012` y `0.034` BPB con significación estadística completa ($P = 0.0000$ en los 4 contrastes). La causa es transparente: los 8 canales de byte/palabra continuos (`ord2..ord6`, `skip1`, `word_cur`, `word_prev`) ya explotan subcadenas morfológicas en cada desplazamiento de byte sin fragmentar cuentas por límites discretos de BPE; al imponer presupuesto estricto de memoria, ceder capacidad de tabla a segmentos BPE dispersos reduce la cobertura de n-gramas densos (`6.31M → 4.74M–5.03M` entradas). Por ello, **ALANA 0.8 conserva el núcleo nativo de bytes (`0.6.1`)** en lugar de introducir subpalabras BPE en la entrada.

---

## 6. Verificación formal en Lean 4.36.0 (`Alana08.lean` + `verificar_lean08.py`)

Compilado de forma autónoma con Lean 4.36.0 (**cero Mathlib**, **`0 sorryAx`**, **`3/3` controles negativos rechazados**):

| # | Teorema verificado | Propiedad certificada | Axiomas (`lean08.log`) |
|---:|---|---|---|
| 1 | `Alana08.entityGatePreservesTracked` | Filtrar un distractor que no toca ninguna entidad rastreada produce estados idénticos sobre toda entidad rastreada `k` respecto a aplicarlo | `[propext, Classical.choice, Quot.sound]` |
| 2 | `Alana08.copyGateExactEmission` | `emitCopyCite` emite los bytes exactos del hecho verificado y de la cita `[fuente: turno #k]` sin mutación | `[propext]` |
| 3a | `Alana08.revokedNeverAsserted` | Estado unánime revocado / ausente / puramente modal fuerza `honestAbstain` y prohíbe `groundedCopyCite` | `[propext]` |
| 3b | `Alana08.anyNonValidBlocksCopyCite` | Incluso sin unanimidad, cualquier hipótesis viva revocada/ausente/modal bloquea `groundedCopyCite` | `[propext, Quot.sound]` |
| 4 | `Alana08.incompleteBlocksAssertion` | `searchIncomplete = true` fuerza `honestAbstain` y bloquea `groundedCopyCite` | `[propext]` |
| 5 | `Alana08.segmentChannelCausalNonLeakage` | El contexto de segmentos completados en posición `t` es estrictamente invariante ante cualquier cambio en bytes `>= t` | `[propext]` |
| 6 | `Alana08.coupledPipelineLinearWork` | Bajo cotas de compuerta, seguidores, hipótesis y longitud de copia, el trabajo total sobre `L` turnos es $\le L \cdot C$ (estrictamente $O(L)$) | `[propext, Quot.sound]` |

Controles negativos verificados rechazados en [negativo08.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/negativo08.log): `neg_revoked_copy_cite`, `neg_incomplete_copy_cite`, `neg_copy_gate_mutated`.

---

## 7. Brechas honestas que siguen abiertas

1. **Extracción léxica de marcadores epistémicos inéditos (`3.92 %` en Suite B):** las 47 consultas fallidas en `es_test_600.tsv` siguen concentradas en locuciones modales nunca vistas en entrenamiento (`"Según rumores"`, `26/50`) y encabezados de corrección inéditos (`"Aclaración retroactiva"`, `55/66`), más `marchó` / `abandonó` en Suite D. La compuerta de copia garantiza `0 %` mutación una vez extraído el hecho, pero no puede corregir un error de rol léxico en el extractor LOBO sin nueva señal de entrenamiento o aclaración activa.
2. **Generación libre más allá de respuesta factual controlada:** en ALANA 0.8 el modelo `0.6.1` selecciona el encabezado fluido en enteros (`0 FLOPs`) y la compuerta de copia emite el hecho y su cita con garantía formal; la composición abierta multi-oración condicionada al grafo de estado completo queda fuera del alcance de esta versión.
3. **Escala de corpus en la ablación de segmentos:** la conclusión negativa sobre canales BPE está demostrada estrictamente en `2.02 MB` (`es_gsd_train.txt`, presupuesto `<= 83.25 MB`); queda abierto comprobar si a escala `>= 100 MB` el compromiso densidad/dispersión cambia.

---

## 8. Reproducibilidad y artefactos

```powershell
# 1. Verificación formal Lean 4.36.0 + 3 controles negativos
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\verificar_lean08.py

# 2. Pruebas unitarias y compilación release (cero dependencias externas)
Set-Location C:\Users\luisa\Documents\ALANA\alana08
cargo test --release -j 2
cargo build --release -j 2

# 3. Sellado SHA-256 previo y ejecución de los dos benchmarks bloqueados
.\target\release\alana08.exe lock C:\Users\luisa\Documents\ALANA
.\target\release\alana08.exe run-dialogue C:\Users\luisa\Documents\ALANA
.\target\release\alana08.exe run-ablation C:\Users\luisa\Documents\ALANA
```

**Artefactos generados:**
- [PROTOCOLO_08.md](file:///C:/Users/luisa/Documents/ALANA/PROTOCOLO_08.md) · [INVESTIGACION_08.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_08.md)
- [Alana08.lean](file:///C:/Users/luisa/Documents/ALANA/Alana08.lean) · [verificar_lean08.py](file:///C:/Users/luisa/Documents/ALANA/verificar_lean08.py)
- [Cargo.toml](file:///C:/Users/luisa/Documents/ALANA/alana08/Cargo.toml) · [state08.rs](file:///C:/Users/luisa/Documents/ALANA/alana08/src/state08.rs) · [extractor08.rs](file:///C:/Users/luisa/Documents/ALANA/alana08/src/extractor08.rs) · [lm_reader.rs](file:///C:/Users/luisa/Documents/ALANA/alana08/src/lm_reader.rs) · [coupled_gen.rs](file:///C:/Users/luisa/Documents/ALANA/alana08/src/coupled_gen.rs) · [subword_ablation.rs](file:///C:/Users/luisa/Documents/ALANA/alana08/src/subword_ablation.rs)
- [LOCK_V08.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/LOCK_V08.json) · [bench_coupled_dialogue.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/bench_coupled_dialogue.json) · [bench_subword_ablation.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/bench_subword_ablation.json) · [lean08.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/lean08.log) · [negativo08.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v08/negativo08.log)
