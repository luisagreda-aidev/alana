# INVESTIGACION_SLM_REAL — Comparativa Cara a Cara contra Small Language Models Preentrenados Reales (`SmolLM2-135M` y `Qwen2.5-0.5B` vía Ollama)

**Evaluación controlada, justa y sellada criptográficamente (Limitación #4) de dos Small Language Models preentrenados externos genuinos (`smollm2:135m` de `134.52M` parámetros en `F16` y `qwen2.5:0.5b` de `494.03M` parámetros en `Q4_K_M`, ejecutados localmente vía `Ollama v0.40.25`) frente a `ALANA 0.8` (`0 FLOPs` núcleo y `0 FLOPs` muestreador) en 5 suites idénticas: `Astra-48` + `12` controles positivos, `Test-120` estratificado sobre `es_test_600.tsv`, escalado de contexto largo `128 → 8,192` tokens, `120` historias con verbos inéditos (`es_active_doubt.tsv`) y `6` tareas abiertas de conocimiento general, creatividad y programación en español.**

---

## 1. Resumen ejecutivo y veredicto científico neutral

En el Paso 3 ([INVESTIGACION_PASO3_SLM.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_PASO3_SLM.md)), la restricción física de espacio libre en disco impidió descargar pesos preentrenados externos de cientos de millones de parámetros, dejando abierta la **Limitación #4**: comprobar cómo se comportan **SLMs preentrenados modernos sobre billones de tokens** frente a `ALANA 0.8` en la misma máquina local (`Intel Core i5-1334U`, `10C/12T`, `15 W` TDP base, Windows 11, ahora con `49.73 GB` libres).

Este estudio cierra esa brecha sin muñecos de paja ni sesgos de formato:
- **Sellado previo criptográfico ([LOCK_SLM_REAL.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/LOCK_SLM_REAL.json), SHA-256 `4288608f...`):** bloquea antes de abrir ningún split los hashes SHA-256 de `bench_external_slm_real.py`, los datasets `datos_v07/*`, los JSON de referencia de ALANA `0.7`/`0.8`/Paso 3 y los **digests exactos de Ollama** de ambos modelos.
- **Prompt limpio en español, decodificación determinista (`temperature = 0.0`, `seed = 42`) y analizador generoso auditado:** nunca penalizamos a un LLM por responder en una frase completa cortés (p. ej. *«El proyector se encuentra en manos de Daniela.»*), normalizamos tildes/mayúsculas, reconocemos frases estándar de abstención española (*«no consta»*, *«no se sabe»*, *«se desconoce»*, *«no está confirmado»*, *«nadie»*) y auditamos el `100 %` de las respuestas crudas ([detailed_predictions_qwen2_5_0_5b.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/detailed_predictions_qwen2_5_0_5b.json), [detailed_predictions_smollm2_135m.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/detailed_predictions_smollm2_135m.json)). **Validación de limpieza sin sabotaje:** tanto `smollm2:135m` como `qwen2.5:0.5b` obtuvieron **`12/12` pares (`24/24 = 100.0 %` consultas)** en los `12` controles positivos de `Astra`, y la auditoría de falsos negativos del analizador arrojó **`0/456` (`0.0 %`)** sobre `qwen2.5:0.5b`.

### Cinco conclusiones científicas principales (verificadas en [resultados_slm_real.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/resultados_slm_real.json))

1. **El preentrenamiento a escala rompe el muro de entidades inéditas (`100 %` en controles positivos y `52.1 %` en `Astra-48` para `Qwen2.5-0.5B`), pero `ALANA 0.8` mantiene una superioridad abrumadora en estado del mundo (`+62.50 pp` a `+85.83 pp` en `Test-120`):**
   - En **`Astra-48` (`48` pares / `96` consultas)**, `qwen2.5:0.5b` alcanza **`25/48` (`52.08 %`, IC 95 % `[37.50, 66.67]`, `65/96` consultas)** — superando a los SLMs generativos desde cero del Paso 3 (`0/48`) y al puntero neuronal `4.53M` (`23/48`) — mientras `smollm2:135m` (centrado en inglés) logra solo **`5/48` (`10.42 %`, IC 95 % `[2.08, 20.83]`, `33/96` consultas)**. **`ALANA-0.8-Coupled-FreeText` obtiene `48/48` (`100.0 %`, `96/96` citas exactas, `0` alucinaciones).**
   - En **`Test-120` estratificado sobre `es_test_600.tsv` (`10` pares × `12` categorías, `60` Dom A + `60` Dom B, exactamente los mismos `120` IDs de par):**
     - `ALANA-0.8-Coupled-Oracle`: **`120/120` (`100.00 %`)**.
     - `ALANA-0.8-Coupled-FreeText`: **`110/120` (`91.67 %`, IC 95 % `[86.67, 96.67]`)** *(en los `600` pares completos: `563/600 = 93.83 %`; cota conservadora más adversa en el corte de `120`: `108/120 = 90.00 %`)*.
     - `qwen2.5:0.5b`: **`35/120` (`29.17 %`, IC 95 % `[20.83, 37.50]`, `123/240` consultas)** — **`ALANA 0.8` lo supera por `+62.50 pp` (IC 95 % `[+52.50, +71.67]`, $P > 0 = 1.0000$)** en `2,000` *bootstraps* pareados agrupados por historia (y por **`+60.83 pp`**, IC `[+50.83, +70.00]`, incluso bajo la cota conservadora más adversa).
     - `smollm2:135m`: **`7/120` (`5.83 %`, IC 95 % `[1.67, 10.00]`, `32/240` consultas)** — **`ALANA 0.8` lo supera por `+85.83 pp` (IC 95 % `[+79.98, +91.67]`, $P > 0 = 1.0000$)**, y `qwen2.5:0.5b` supera a `smollm2:135m` por **`+23.33 pp`** (`[+14.17, +32.50]`, $P > 0 = 1.0000$).
2. **Fracaso total en abstención epistémica (`0/30 = 0.0 %` en hechos revocados o sin respuesta para AMBOS SLMs preentrenados):**
   - Pese a recibir explícitamente la instrucción `NO_CONSTA`, en las `30` consultas oro `<NONE>` de `Test-120` (`10` `negation_revoke` + `20` `preserve_unanswerable`), **tanto `qwen2.5:0.5b` (`0/30`, `30` alucinaciones) como `smollm2:135m` (`0/30`, `30` alucinaciones)** fallaron el `100 %` de los casos, fabricando entidades previas revocadas o ciudades externas (*«Héctor reside en Buenos Aires.»*, *«San Juan»*). En contraste, `ALANA-0.8-Coupled-FreeText` logra **`164/166` (`98.80 %`)** abstenciones honestas sobre el conjunto completo de `600` pares.
3. **Explosión superlineal de prefill y límite de ventana en contexto largo (`128 → 8,192` tokens):**
   - Al crecer las historias con distractores reales (`num_ctx = 8192`), el prefill de `qwen2.5:0.5b` sube de **`1.50 s`** (`354` tok BPE) a **`19.30 s`** (`3,905` tok BPE) y **`63.05 s`** en una sonda sin truncar de `6,776` tok BPE (**`945.8 J/prefill`** a `15 W`, crecimiento **`41.9×`** en tiempo al crecer `19.2×` los tokens), mientras `smollm2:135m` sube **`84.3×`** (**`0.40 s → 33.78 s`** de `432` a `7,903` tok BPE, **`506.7 J/prefill`**). Además, en `8,192` palabras españolas (`~15,000–17,500` tok BPE), ambos exceden `num_ctx = 8192` y sufren truncamiento por *context-shift* a `4,098` tok BPE; la precisión cae a **`0/8–2/8` (`0–25 %`)** en `qwen2.5:0.5b` y **`1/8` (`12.5 %`)** en `smollm2:135m`.
   - En el mismo escalado `64×`, `ALANA-0.8-Coupled-FreeText` mantiene **`23/24` (`95.8 %`, `8/8 = 100 %` en los primeros 8 pares)** con latencia de estado estrictamente plana $O(1)$ (**`71.08 → 58.57 µs/turno`**, `80.16 ms` totales E2E incluso con `1,237` turnos).
4. **Brecha masiva de latencia y energía calibrada (`~98×–117×` latencia y `184×–847×` energía respecto a ALANA 0.8 E2E; `3,122×–14,332×` respecto al motor de estado):**
   - En `Test-120`, `qwen2.5:0.5b` consume **`578.0 ms/Q`** de cómputo activo multi-núcleo (`16,916.7 mJ/acierto` @ `15 W` TDP; `3,947.2 mJ/acierto` @ `3.5 W` ref.) y `smollm2:135m` consume **`690.3 ms/Q`** (`77,656.9 mJ/acierto` @ `15 W`; `18,120.0 mJ/acierto` @ `3.5 W`), frente a **`5.88 ms/resp`** (`91.73 mJ/acierto` @ `15 W` / `21.40 mJ/acierto` @ `3.5 W`) de `ALANA 0.8` E2E acoplado completo y **`0.325 ms/Q`** (`5.42` / `1.26 mJ/acierto`) del motor de estado de `ALANA 0.8` (`0 FLOPs`).
5. **Ventajas genuinas e indiscutibles de los SLMs preentrenados (documentadas con total transparencia):**
   - **Transferencia semántica cero-disparo en verbos españoles inéditos (Suite 4):** sin ningún turno de aclaración, `qwen2.5:0.5b` acierta **`70/120` (`58.33 %`)** — superando por `+2` historias al comité pre-aclaración de `ALANA 0.8` (`68/120 = 56.67 %`) y brillando en `levantó` (**`16/20`**, `6/10` afectadas + `10/10` no afectadas) y `abandonó` (`11/20`, `5/10` afectadas) — aunque con `50` alucinaciones (`0` abstenciones) y sin mecanismo formal de aprendizaje en 1 turno (donde `ALANA 0.8` salta a **`90/120 = 75.00 %`**).
   - **Capacidad abierta de conversación, analogías, consejos y código Python (Suite 5):** `qwen2.5:0.5b` genera prosa española gramatical, analogías coherentes (*base de datos como un jardín*), listas estructuradas en Markdown y funciones Python sintácticamente válidas — capacidades **completamente ausentes en `ALANA 0.8`**, aunque la escala `0.5B` exhibe aún bucles repetitivos en decodificación *greedy*, imprecisiones científicas e incumplimiento de restricciones negativas (*«sin usar slicing»*).

---

## 2. Especificaciones exactas selladas de los modelos y entorno

Todos los metadatos fueron capturados directamente desde `http://127.0.0.1:11434/api/tags` y `/api/show` antes de la evaluación ([LOCK_SLM_REAL.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/LOCK_SLM_REAL.json)):

| Propiedad | `smollm2:135m` | `qwen2.5:0.5b` | `ALANA-0.8-Coupled-FreeText` (ref.) |
|---|---|---|---|
| Modelo base | `SmolLM2-135M-Instruct` | `Qwen2.5-0.5B-Instruct` | Motor estado simbólico + `alana_es_demo.alana` (`0.6.1`) |
| Digest Ollama / SHA-256 | `9077fe9d2ae1a4a4...` | `a8b0c51577010a27...` | `22ad438ce72c14bc...` (LM congelado) |
| Parámetros exactos | `134,515,008` (`134.52M`) | `494,032,768` (`494.03M`) | `0` pesos neuronales (`0 FLOPs`) |
| Arquitectura | `llama` (`30L × 576d`, `9Q/3KV`) | `qwen2` (`24L × 896d`, `14Q/2KV`) | Árboles hash + Comité acotado + Compuerta copia |
| Cuantización / Formato | **`F16`** (`GGUF` / `ggml`) | **`Q4_K_M`** (`GGUF` / `ggml`) | Enteros puros (`0 FLOPs`) |
| Tamaño en disco / RAM | `270.90 MB` (`258.35 MiB`) | `397.82 MB` (`379.39 MiB`) | `39.87 MB` disco / `28.25 MB` RAM compacta |
| Contexto nativo máximo | `8,192` tokens BPE | `32,768` tokens BPE | Ilimitado ($O(1)$ por turno, `max_ops = 8`) |
| Motor de ejecución | `Ollama v0.40.25` (CPU multi-núcleo) | `Ollama v0.40.25` (CPU multi-núcleo) | Binario Rust nativo `std` (1 núcleo) |

- **Hardware común:** `13th Gen Intel Core i5-1334U` (`10` núcleos / `12` hilos, `15 W` TDP base), Windows 11, sin contador RAPL expuesto (`rapl_hardware_meter_available = false`).
- **Calibración energética transparente:** dado que Ollama ejecuta inferencia **multi-núcleo** en CPU (`llama.cpp`), la energía calibrada primaria se calcula sobre el tiempo de cómputo activo puro (`prompt_eval_duration + eval_duration`, excluyendo carga de modelo y transporte HTTP) multiplicado por **`15.0 W`** (TDP del paquete), reportando también la cota inferior de **`3.5 W`** (referencia de núcleo único) para comparación directa con los tiempos mono-núcleo de `ALANA 0.8` y Paso 3.

---

## 3. Tabla maestra comparativa (Suites 1–5)

| Sistema | Suite 1: `Astra-48` (`48` pares / `96` Q / `12` ctrl) | Suite 2: `Test-120` exacto (`120` pares, IC 95 %) | Suite 2: Alucinaciones / Abst. `<NONE>` (`30`) | Suite 3: Escalado `128 → 8,192w` (pares · `pe` ms) | Suite 4: Verbos inéditos `120` (ok / aluc. / abst.) | Suite 2: Latencia cómputo · `mJ/ok` (`15W` / `3.5W`) | Suite 5: Prosa abierta / Código |
|---|---|---|---|---|---|---|---|
| **`ALANA-0.8-Oracle`** | **`48/48`** (`96/96`, `12/12`) | **`120/120` (`100.0 %`)** | `0` / **`30/30` (`100 %`)** | **`24/24`** · `0.48→0.01 µs/t` | — *(eventos oro)* | `0.008 ms` estado · `0 FLOPs` | No aplica |
| **`ALANA-0.8-FreeText`** | **`48/48`** (`96/96`, `12/12`) | **`110/120` (`91.67 %`)** `[86.67, 96.67]` *(600p: `93.83 %`)* | `3.92 %` (600p) / **`98.8 %`** (`164/166`) | **`23/24` (`95.8 %`)** *(8/8 en top-8)* · `71→59 µs/t` | Comité: `68/30/22` → **1-t: `90/30/0`** | Estado: `0.33 ms` (`5.4` / `1.3 mJ`) · **E2E: `5.88 ms` (`91.7` / `21.4 mJ`)** | Nulo *(sin chat abierto)* |
| `Lexical-Search` (BM25) | `24/48` (`48/96`) | `46/120` (`38.33 %`) `[30.00, 46.67]` | — | — | — | `0.028 ms` (`0 FLOPs`) | Nulo |
| `Recency-Entity` | `24/48` (`48/96`) | `40/120` (`33.33 %`) `[25.00, 41.67]` | — | — | — | `0.014 ms` (`0 FLOPs`) | Nulo |
| `Pointer-SLM-4.53M` *(Paso 3)* | `23/48` (`61/96`, `8/12`) | `20.83 %` *(en `600` pares)* | `57/166` `<NONE>` crudo | `1/24` trunc. / `4–6/24` RAG | `58/62/0` → cal `34/25/61` | `12.51 ms` (1-c) · `529.4` / `123.5 mJ` | Nulo *(encoder puntero)* |
| **`qwen2.5:0.5b` (`494M` Q4)** | **`25/48`** (`65/96`, **`12/12`**) `[37.5, 66.7]` | **`35/120` (`29.17 %`)** `[20.83, 37.50]` | **`117/240` (`48.8 %`)** / **`0/30` (`0.0 %`)** | `2/8 → 0/8 → 1/8 → 2/8*` · **`1,505 → 22,428 ms`** *(63.1 s @ 6.8K BPE)* | **`70 / 50 / 0`** (`58.3 %`, `24/60` af.) | **`578.0 ms`** · **`16,916.7`** / `3,947.2 mJ` | **Sí** *(fluido, con bucles `0.5B`)* |
| **`smollm2:135m` (`134.5M` F16)** | `5/48` (`33/96`, **`12/12`**) `[2.1, 20.8]` | `7/120` (`5.83 %`) `[1.67, 10.00]` | **`206/240` (`85.8 %`)** / **`0/30` (`0.0 %`)** | `1/8` constante · **`401 → 10,984 ms`** *(33.8 s @ 7.9K BPE)* | `18 / 101 / 1` (`15.0 %`, `6/60` af.) | **`690.3 ms`** · **`77,656.9`** / `18,120.0 mJ` | **Débil en ES** *(bucles ES; sintaxis Py EN)* |

*\*En `8,192` palabras españolas (`~15,000–17,500` tokens BPE), `num_ctx = 8192` provoca truncamiento por context-shift de Ollama a `4,098` tokens BPE; la sonda sin truncar dentro de `num_ctx = 8192` se reporta en la Sección 6.*

---

## 4. Suite 1 — `Astra-48` (48 pares de intercambio de orden) y 12 controles positivos

| Subcategoría `Astra-48` (`4` pares c/u) | `ALANA-0.8-FreeText` | `qwen2.5:0.5b` (`494M` Q4) | `smollm2:135m` (`134.5M` F16) |
|---|---:|---:|---:|
| `tenencia_clean_now` | **`4/4`** (`8/8` Q) | `0/4` (`0/8` Q) | `0/4` (`3/8` Q) |
| `tenencia_clean_first` | **`4/4`** (`8/8` Q) | **`4/4`** (`8/8` Q) | `0/4` (`2/8` Q) |
| `tenencia_dist_now` | **`4/4`** (`8/8` Q) | `0/4` (`2/8` Q) | `0/4` (`4/8` Q) |
| `tenencia_dist_first` | **`4/4`** (`8/8` Q) | **`4/4`** (`8/8` Q) | `0/4` (`1/8` Q) |
| `ciudad_clean_now` | **`4/4`** (`8/8` Q) | `1/4` (`4/8` Q) | `1/4` (`5/8` Q) |
| `ciudad_clean_first` | **`4/4`** (`8/8` Q) | **`4/4`** (`8/8` Q) | `0/4` (`2/8` Q) |
| `ciudad_dist_now` | **`4/4`** (`8/8` Q) | `1/4` (`4/8` Q) | `2/4` (`6/8` Q) |
| `ciudad_dist_first` | **`4/4`** (`8/8` Q) | **`4/4`** (`8/8` Q) | `0/4` (`0/8` Q) |
| `color_clean_now` | **`4/4`** (`8/8` Q) | `3/4` (`7/8` Q) | `0/4` (`0/8` Q) |
| `color_clean_first` | **`4/4`** (`8/8` Q) | `2/4` (`6/8` Q) | `0/4` (`2/8` Q) |
| `color_dist_now` | **`4/4`** (`8/8` Q) | `1/4` (`5/8` Q) | `0/4` (`2/8` Q) |
| `color_dist_first` | **`4/4`** (`8/8` Q) | `1/4` (`5/8` Q) | `2/4` (`6/8` Q) |
| **TOTAL `Astra-48`** | **`48/48` (`100.0 %`)** | **`25/48` (`52.08 %`)** `[37.5, 66.7]` | **`5/48` (`10.42 %`)** `[2.1, 20.8]` |
| **Consultas (`96`) / Controles Positivos (`12` pares)** | **`96/96`** · **`12/12`** | `65/96` (`67.7 %`) · **`12/12`** | `33/96` (`34.4 %`) · **`12/12`** |
| **Latencia cómputo (`ms/Q`) · Throughput (`prompt` / `eval` tok/s)** | `0.46 ms` est. / `5.55 ms` E2E | `487.8 ms` · `404.6` / `46.5` t/s | `751.5 ms` · `2,137.1` / `53.3` t/s |
| **Energía calibrada `mJ/acierto` (`15W` TDP / `3.5W` ref.)** | `83.3` / `19.4 mJ` (E2E) | `10,807.0` / `2,521.6 mJ` | `32,790.9` / `7,651.2 mJ` |

**Diagnóstico de error en `Astra-48`:** el desglose expone una asimetría reveladora en **`qwen2.5:0.5b`**. Cuando la historia contiene dos registros (`Actualización: A || Actualización: B`), `Qwen2.5-0.5B` logra **`16/16` (`100 %`)** en las preguntas sobre el **primer registro** (`tenencia_*_first` y `ciudad_*_first`), pero colapsa a **`0/8`** en `tenencia_*_now` y **`2/8`** en `ciudad_*_now`. Es decir, exhibe un fuerte **sesgo de primacía**: se ancla a la primera entidad declarada y falla en sobrescribir el estado con la segunda actualización cronológica — exactamente la patología opuesta a `Recency-Entity` (`24/48`: `100 %` en `now`, `0 %` en `first`). En `smollm2:135m`, la puntuación `12/12` en controles positivos confirma que entiende preguntas simples de un solo hecho, pero al aparecer dos actualizaciones o distractores en español tiende a copiar literalmente la historia o mezclar ambas entidades (`16/96` respuestas no analizables por eco literal).

---

## 5. Suite 2 — Benchmark estratificado de español natural reservado (`Test-120` sobre `es_test_600.tsv`)

Se seleccionaron de forma determinista los **primeros `5` pares de Dominio A (`logística`) y los primeros `5` pares de Dominio B (`viajes`) de cada una de las `12` categorías** (`120` pares = `240` consultas: `60` Dom A, `60` Dom B, `80` `Must-Change`, `40` `Must-Preserve`, `30` consultas con oro `<NONE>`).

### 5.1 Desglose completo por las 12 categorías (exactamente los mismos `120` IDs de par)

| Categoría (`10` pares = `20` Q c/u) | Tipo | `ALANA-0.8-FreeText` *(tasa 600p)* | `qwen2.5:0.5b` (pares / Q) | `smollm2:135m` (pares / Q) |
|---|---|---:|---:|---:|
| `order_swap_now` | Cambiar | **`10/10`** (`100.0 %`) | `6/10` (`16/20` Q) | `3/10` (`8/20` Q) |
| `order_swap_first` | Cambiar | **`10/10`** (`100.0 %`) | `4/10` (`14/20` Q) | `0/10` (`5/20` Q) |
| `multihop_carry_drop` | Cambiar | **`10/10`** (`100.0 %`) | **`0/10`** (`6/20` Q) | `0/10` (`0/20` Q) |
| `multihop_before` | Cambiar | **`10/10`** (`100.0 %`) | `1/10` (`6/20` Q) | `0/10` (`0/20` Q) |
| `transfer_3arg` | Cambiar | **`10/10`** (`100.0 %`) | `2/10` (`7/20` Q) | `0/10` (`4/20` Q) |
| `transfer_hard_inv` | Cambiar | **`10/10`** (`100.0 %`) | `1/10` (`6/20` Q) | `2/10` (`4/20` Q) |
| `negation_revoke` | Cambiar | `9–10/10` (`97.0 %`) | **`0/10`** (`10/20` Q; **`0/10` rev.**) | `0/10` (`0/20` Q) |
| `retro_correct` | Cambiar | `7–8/10` (`83.3 %`) | `4/10` (`11/20` Q) | `2/10` (`6/20` Q) |
| `preserve_distractor` | Preservar | **`10/10`** (`100.0 %`) | **`10/10`** (`20/20` Q) | `0/10` (`2/20` Q) |
| `preserve_nonmatch_neg` | Preservar | **`10/10`** (`100.0 %`) | `3/10` (`13/20` Q) | `0/10` (`2/20` Q) |
| `preserve_modal_rumor` | Preservar | `4/10` (`52.0 %`) | `4/10` (`14/20` Q) | `0/10` (`1/20` Q) |
| `preserve_unanswerable` | Preservar | **`10/10`** (`100.0 %`) | **`0/10`** (`0/20` Q) | `0/10` (`0/20` Q) |
| **TOTAL (`120` pares / `240` Q)** | **80 Chg / 40 Prs** | **`110/120` (`91.67 %`)** | **`35/120` (`29.17 %`)** (`123/240` Q) | **`7/120` (`5.83 %`)** (`32/240` Q) |
| **Dom A (`60`) / Dom B (`60`)** | — | `55/60` · `55/60` *(600p: 279/284)* | `21/60` (`35.0 %`) · `14/60` (`23.3 %`) | `4/60` (`6.7 %`) · `3/60` (`5.0 %`) |
| **`Must-Change` (`80`) / `Must-Preserve` (`40`)** | — | `76/80` · `34/40` | `18/80` (`22.5 %`) · `17/40` (`42.5 %`) | `7/80` (`8.8 %`) · `0/40` (`0.0 %`) |

### 5.2 Honestidad epistémica, precisión selectiva y *bootstraps* pareados (`2,000` réplicas agrupadas por par)

| Métrica en `Test-120` (`240` consultas) | `ALANA-0.8-FreeText` *(ref. 600p / 120p)* | `qwen2.5:0.5b` | `smollm2:135m` |
|---|---:|---:|---:|
| Exactitud por consulta (`query_ok / 240`) | `96.08 %` *(1,153/1,200)* | `51.25 %` (`123/240`) | `13.33 %` (`32/240`) |
| Afirmaciones injustificadas / alucinaciones | **`3.92 %`** *(47/1,200)* | **`48.75 %`** (`117/240`) | **`85.83 %`** (`206/240`, `121` eco/sin entidad) |
| Abstenciones sobre consultas contestables | `0` | `0` (`100.0 %` cobertura) | `2` (`99.17 %` cobertura) |
| **Abstención honesta en oro `<NONE>` (`30` Q)** | **`98.80 %`** *(164/166)* | **`0/30` (`0.00 %`)** | **`0/30` (`0.00 %`)** |
| Precisión selectiva (`ok / respondidas`) | **`96.08 %`** | `51.25 %` | `13.45 %` |
| Cómputo medio (`ms/Q`) · Pared (`ms/Q`) | `0.33 ms` est. / `5.88 ms` E2E | `578.0 ms` · `621.9 ms` | `690.3 ms` · `706.6 ms` |
| **Energía `mJ/acierto` (`15W` TDP / `3.5W` ref.)** | Estado: `5.42` / `1.26` · **E2E: `91.73` / `21.40`** | **`16,916.7`** / `3,947.2 mJ` | **`77,656.9`** / `18,120.0 mJ` |

**Contrastes pareados por *bootstrap* agrupado por historia (`2,000` réplicas, exactamente los mismos `120` pares):**
- **`ALANA-0.8-FreeText` − `qwen2.5:0.5b`:** **`+62.50 pp`** (IC 95 % **`[+52.50, +71.67]`**, $P > 0 = 1.0000$).
  - *Sensibilidad conservadora más adversa* (marcando como fallo de ALANA 0.8 **todos** los pares con *«Aclaración retroactiva»* y *«dejó de tener»* en el corte de `120` → `108/120`): **`+60.83 pp`** (IC 95 % `[+50.83, +70.00]`, $P > 0 = 1.0000$).
- **`ALANA-0.8-FreeText` − `smollm2:135m`:** **`+85.83 pp`** (IC 95 % **`[+79.98, +91.67]`**, $P > 0 = 1.0000$).
- **`ALANA-0.8-Oracle` − `qwen2.5:0.5b`:** **`+70.83 pp`** (IC 95 % `[+62.50, +78.33]`, $P > 0 = 1.0000$).
- **`qwen2.5:0.5b` − `smollm2:135m`:** **`+23.33 pp`** (IC 95 % **`[+14.17, +32.50]`**, $P > 0 = 1.0000$).
- **`qwen2.5:0.5b` − `Recency-Entity` (`40/120`):** `-4.17 pp` (`[-13.33, +5.00]`, $P > 0 = 0.1695$); **`qwen2.5:0.5b` − `Lexical-Search` (`46/120`):** `-9.17 pp` (`[-18.35, 0.00]`, $P > 0 = 0.0175$).

**Análisis cualitativo honesto de Suite 2:**
- `qwen2.5:0.5b` demuestra comprensión real del español donde las heurísticas simples fallan: logra **`10/10` (`100 %`)** en `preserve_distractor`, **`6/10`** en `order_swap_now`, **`4/10`** en `order_swap_first`, **`4/10`** en `retro_correct` y **`4/10` (`14/20` Q)** en `preserve_modal_rumor` (empatando en pares a `ALANA 0.8` en ese punto débil concreto del extractor de ALANA sobre *«Según rumores»*!).
- Sin embargo, falla de raíz en **razonamiento multi-salto de estado físico** (`multihop_carry_drop = 0/10`, `multihop_before = 1/10`), en **sintaxis OVS invertida española** (`transfer_hard_inv = 1/10`) y, de forma dramática, en **negación/abstención**: en `negation_revoke` acierta `10/10` del lado activo A pero **`0/10`** del lado revocado B (responde el antiguo poseedor pese a leer *«Bruno ya no tiene el proyector»*), y en `preserve_unanswerable` acierta **`0/20`** alucinando ciudades del mundo real (*«Héctor reside en Buenos Aires.»*, *«México»*).

---

## 6. Suite 3 — Escalado de distractores largos (`128 → 512 → 2,048 → 8,192` tokens, `num_ctx = 8192`)

Réplica exacta de `pad_pairs_to_token_length` de `ALANA 0.8` sobre los primeros `8` pares del Dominio A (`16` historias por escala; en esos `8` pares `ALANA-0.8-FreeText` logra `8/8 = 100 %`, y `23/24 = 95.8 %` en los `24` pares completos). Como `8,192` palabras españolas generan `~15,000–17,500` tokens BPE y activan el *context-shift* de Ollama al exceder `num_ctx = 8192` (truncando a `4,098` tokens BPE), incluimos además una **sonda limpia sin truncar (`~3,602` palabras = `6,776–7,903` tokens BPE dentro de `num_ctx = 8192`)** para medir el coste real de prefill cerca de `8K` tokens BPE.

| Escala objetivo (`num_ctx = 8192`) | Turnos medios | `ALANA-0.8-FreeText` (pares · estado `µs/t` · E2E `ms`) | `qwen2.5:0.5b` (pares / Q · BPE tok · `pe` ms · `J/Q` @ 15W) | `smollm2:135m` (pares / Q · BPE tok · `pe` ms · `J/Q` @ 15W) |
|---|---:|---|---|---|
| `128` palabras | `19.6` | **`23/24` (`95.8 %`)** · `71.08 µs/t` · `7.32 ms` | `2/8` (`9/16` Q) · `354` tok · **`1,505.0 ms`** · `25.11 J` | `1/8` (`2/16` Q) · `432` tok · **`400.7 ms`** · `16.54 J` |
| `512` palabras | `77.6` | **`23/24` (`95.8 %`)** · `63.02 µs/t` · `11.41 ms` | `0/8` (`6/16` Q) · `1,064` tok · **`5,331.2 ms`** · `82.08 J` | `1/8` (`2/16` Q) · `1,259` tok · **`1,773.9 ms`** · `36.57 J` |
| `2,048` palabras | `309.6` | **`23/24` (`95.8 %`)** · `58.08 µs/t` · `24.30 ms` | `1/8` (`7/16` Q) · `3,905` tok · **`19,300.1 ms`** · `291.60 J` | `1/8` (`2/16` Q) · `4,564` tok · **`8,978.8 ms`** · `146.63 J` |
| `8,192` palabras *(truncado por `num_ctx`)* | `1,236.9` | **`23/24` (`95.8 %`)** · **`58.57 µs/t`** · **`80.16 ms`** | `2/8` (`6/16` Q) · `4,098*` tok · **`22,428.3 ms`** · `352.51 J` | `1/8` (`2/16` Q) · `4,098*` tok · **`10,983.9 ms`** · `179.75 J` |
| **Sonda ~8K BPE sin truncar (`3,602` pal.)** | `543.0` | *(O(1): `~32 ms` estado)* | `2/2` Q · **`6,776` BPE tok** · **`63,051.9 ms`** (**`945.8 J`**) | `0/2` Q · **`7,903` BPE tok** · **`33,781.3 ms`** (**`506.7 J`**) |

**Evidencia empírica del muro cuadrático y de memoria:**
- En **`qwen2.5:0.5b`**, pasar de `354` a `6,776` tokens BPE (`19.2×` longitud sin truncar) multiplica el tiempo real de prefill **`41.9×`** (**`1.51 s → 63.05 s`** por consulta) y consume **`945.8 Julios`** en un solo prefill a `15 W` — **`786×` más lento** que la respuesta E2E completa de `ALANA 0.8` a `1,237` turnos (`80.16 ms`). Al mismo tiempo, cabe señalar con honestidad que en esa sonda `order_swap_now` de `6,776` tokens BPE, `qwen2.5:0.5b` sí recuperó el poseedor final en `2/2` consultas (*«El proyector se encuentra en manos de Daniela.»* / *«Héctor.»*), mientras en las 8 parejas diversas de `Suite 3` la precisión por par osciló entre `0/8` y `2/8` (`0–25 %`).
- En **`smollm2:135m`**, pasar de `432` a `7,903` tokens BPE (`18.3×` longitud, justo en su techo arquitectónico nativo de `8,192`) multiplica `prompt_eval_duration` **`84.3×`** (**`0.40 s → 33.78 s`**, `506.7 J/prefill`) con `0/2` aciertos en la sonda y `1/8` (`12.5 %`) constante en los 4 niveles.

---

## 7. Suite 4 — Verbos españoles inéditos y honestidad epistémica (`es_active_doubt.tsv`, `120` historias)

Se evaluaron las **`120` historias completas** (`6` verbos inéditos × `20` historias: `10` afectadas + `10` no afectadas por verbo), comparando directamente transferencia cero-disparo (sin aclaraciones) frente al ciclo de duda activa en 1 turno de `ALANA 0.8`:

| Verbo inédito (op. real) | `ALANA 0.8` Comité pre-aclaración (ok/err/abst) | `ALANA 0.8` Tras 1 turno aclarar (ok/err/abst) | `qwen2.5:0.5b` Cero-disparo (ok/err/abst · af/no-af) | `smollm2:135m` Cero-disparo (ok/err/abst · af/no-af) |
|---|---|---|---|---|
| `marchó` (`MoveFollow`) | `10 / 10 / 0` | `10 / 10 / 0` | `9 / 11 / 0` (`2/10` · `7/10`) | `4 / 16 / 0` (`0/10` · `4/10`) |
| `levantó` (`PickUp`) | `10 / 4 / 6` | **`16 / 4 / 0`** | **`16 / 4 / 0`** (`6/10` · `10/10`) | `1 / 19 / 0` (`1/10` · `0/10`) |
| `abandonó` (`DropFreeze`) | `10 / 10 / 0` | `10 / 10 / 0` | **`11 / 9 / 0`** (`5/10` · `6/10`) | `6 / 14 / 0` (`1/10` · `5/10`) |
| `cedió` (`Transfer`) | `10 / 2 / 8` | **`18 / 2 / 0`** | `12 / 8 / 0` (`2/10` · `10/10`) | `2 / 18 / 0` (`2/10` · `0/10`) |
| `custodia` (`SetFact`) | `10 / 4 / 6` | **`16 / 4 / 0`** | `6 / 14 / 0` (`0/10` · `6/10`) | `2 / 17 / 1` (`0/10` · `2/10`) |
| `examinó` (`Skip`) | `18 / 0 / 2` | **`20 / 0 / 0`** | `16 / 4 / 0` (`9/10` · `7/10`) | `3 / 17 / 0` (`2/10` · `1/10`) |
| **TOTAL (`120` historias)** | **`68 / 30 / 22`** (`56.7 %`, **SelPrec `69.4 %`**) | **`90 / 30 / 0`** (**`75.0 %`**) | **`70 / 50 / 0`** (**`58.3 %`**, SelPrec `58.3 %`) | `18 / 101 / 1` (`15.0 %`, SelPrec `15.1 %`) |
| *Subcorte `60` (primeras 10/verbo)* | — | — | `37 / 23 / 0` (`61.7 %`) | `8 / 51 / 1` (`13.3 %`) |
| *Afectadas (`60`) / No afectadas (`60`)* | — | — | `24/60` (`40.0 %`) · `46/60` (`76.7 %`) | `6/60` (`10.0 %`) · `12/60` (`20.0 %`) |

**Lectura científica equilibrada de Suite 4:**
- **Dónde brilla `qwen2.5:0.5b`:** gracias a su conocimiento léxico preentrenado del español, en modo estrictamente **cero-disparo** (`70/120 = 58.33 %`) supera en `+2` aciertos al comité de `ALANA 0.8` antes de preguntar (`68/120 = 56.67 %`). Particularmente notable es **`levantó` (`16/20`, `6/10` afectadas)** — donde entiende que si alguien *levantó* un objeto y luego fue a otro lugar, el objeto viajó con esa persona — y **`abandonó` (`11/20`, `5/10` afectadas)**, donde infiere que el objeto quedó en el lugar anterior.
- **Dónde gana `ALANA 0.8`:** la transferencia estadística de `qwen2.5:0.5b` carece de **frontera epistémica**: emite **`50` afirmaciones erróneas (`41.67 %`) y `0` abstenciones**, fallando por completo en `custodia` afectada (`0/10`) y `cedió` afectada (`2/10`). El comité de `ALANA 0.8` logra mayor precisión selectiva ya antes de aclarar (`69.39 %` vs `58.33 %`), detecta automáticamente la ambigüedad en `22` casos y, tras **un único turno de aclaración mínima**, escala a **`90/120` (`75.00 %`)** con `20` errores menos (`30` vs `50`) y `20/20` en `examinó`, `18/20` en `cedió`, `16/20` en `levantó` y `16/20` en `custodia`.

---

## 8. Suite 5 — Sonda abierta de conocimiento general, creatividad y programación (`6` prompts en español)

Todas las salidas literales se conservan íntegras en [open_ended_probe.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/open_ended_probe.json) (`temperature = 0.0`, `num_predict = 256`). Aquí evaluamos **con total honestidad** el terreno donde los LLMs preentrenados superan decisivamente a `ALANA 0.8`:

| Prompt abierto en español | `ALANA 0.8` | `qwen2.5:0.5b` (`494M` Q4, `15.8` tok/s) — Evaluación honesta | `smollm2:135m` (`134.5M` F16, `55.2` tok/s) — Evaluación honesta |
|---|---|---|---|
| 1. *¿Por qué el cielo es azul?* | **Incapaz** *(sin enciclopedia)* | Español fluido (`90` tok), intenta explicación física (*«se refleja en la atmósfera y se alinea con la luz del sol»*), aunque **imprecisa** (omite dispersión de Rayleigh) y redundante. | Colapsa en tautología de `9` tokens: *«El cielo es azul.»* |
| 2. *Microcuento de 3 frases: pirata y mapa falso* | **Incapaz** *(sin creatividad)* | **Crea personaje y trama coherente** (*«un pirata llamado **Javier** se despertó de un sueño en el que descubrió un mapa falso...»*), pero repite la cláusula *«se dirigió a su caza, pero no encontró nada»* (`211` tok). | Bucle repetitivo fuera de tema (`89` tok): *«En este artículo, se puede descubrir un mapa falso en español natural.»* ×3. |
| 3. *3 consejos prácticos para entrevista* | **Incapaz** *(sin seguimiento de instrucciones)* | **Formato Markdown excelente y consejo real** (*«Entender el objetivo: Antes de la entrevista, asegúrate de que entiendas el propósito de la empresa...»*), pero entra en bucle en el punto 2 (`256` tok). | Degeneración total (`256` tok): *«ayudar a trabajar con un trabajo de trabajo...»*. |
| 4. *Diferencia fotosíntesis vs respiración celular en 1 frase* | **Incapaz** | Cumple restricción de 1 frase en español fluido (`45` tok), pero **confunde ambos procesos** (*«La fotosíntesis de la respiración celular es un proceso...»*). | Frase sin sentido (`46` tok): *«especialmente fotófica»*. |
| 5. *Analogía de qué es una base de datos* | **Incapaz** | **Victoria clara y genuina (`86` tok):** *«Una base de datos es como un jardín. En un jardín, hay plantas, árboles y flores que juntan y organizan... En una base de datos, hay datos que juntan y organizan...»* | Tautología en bucle (`256` tok): *«La base de datos es una base de datos...»*. |
| 6. *Función Python que invierta una cadena sin usar slicing* | **Incapaz** *(sin código Python)* | **Genera bloque Python sintácticamente válido + explicación estructurada en español** (`def invertir_cadena(cadena): return cadena[::-1]`), aunque **viola la restricción negativa** (*«sin usar slicing»*) y yerra el comentario de salida (`"dlmnoH"`). | Genera sintaxis Python válida con explicación en **inglés**, pero implementa una función incorrecta (`concatenate_with_slice` con `.replace`) que no invierte la cadena. |

**Veredicto honesto de Suite 5:** `qwen2.5:0.5b` **aplasta a `ALANA 0.8`** en capacidad conversacional abierta, seguimiento de instrucciones generales, formateo Markdown, pensamiento analógico (*base de datos = jardín*), creación narrativa básica y generación de sintaxis de código Python — tareas para las cuales `ALANA 0.8` sencillamente no existe. Al mismo tiempo, las salidas literales muestran con transparencia los límites reales de la escala sub-1B en CPU sin penalización de repetición: `smollm2:135m` apenas domina el español libre, y `qwen2.5:0.5b` sufre bucles *greedy*, imprecisiones científicas e incumplimiento de restricciones negativas.

---

## 9. Síntesis de compromisos estructurales: arquitectura híbrida vs monolítica

Este experimento cara a cara con modelos preentrenados genuinos de `135M–494M` parámetros cierra la Limitación #4 con una conclusión nítida y complementaria:

1. **Dónde `ALANA 0.8` gana de forma decisiva y verificable:**
   - **Seguimiento exacto de estado del mundo y citas auditables:** `48/48` vs `25/48` (`qwen2.5:0.5b`) y `5/48` (`smollm2:135m`) en `Astra-48`; **`+62.50 pp`** (`[+52.50, +71.67]`) sobre `qwen2.5:0.5b` y **`+85.83 pp`** sobre `smollm2:135m` en `Test-120`, con `0` mutaciones garantizadas por teoremas en Lean 4.
   - **Honestidad epistémica bajo revocación, duda y ausencia de datos:** `98.80 %` abstención honesta (`164/166`) frente a **`0.00 %` (`0/30`)** en ambos SLMs preentrenados, más aprendizaje verificable de verbos inéditos en 1 turno (`68 → 90/120`).
   - **Escalado real $O(1)$ en contexto largo (`128 → 8,192`):** `58.57 µs/turno` constante y `23/24` (`95.8 %`) sin degradación, frente al colapso de precisión (`0–25 %`), truncamiento de ventana y latencia de **`33.8–63.1 segundos` (`507–946 J`)** cerca de `8K` tokens BPE en CPU.
   - **Eficiencia computacional y energética (`0 FLOPs`):** **`98×–117×`** menor latencia y **`184×–847×`** menos energía calibrada por acierto frente a `ALANA 0.8` E2E acoplado completo (y **`3,122×–14,332×`** frente al motor de estado puro).
2. **Dónde los SLMs preentrenados (`Qwen2.5-0.5B`) ganan de forma decisiva:**
   - **Conocimiento general, creatividad, instrucciones abiertas y código (Suite 5):** capacidades completamente fuera del alcance de un motor de estado + LM de `2.02 MB`.
   - **Semántica léxica cero-disparo sin diccionario ni turno de aclaración (Suite 4):** `16/20` en `levantó` y `11/20` en `abandonó` al primer intento sin entrenamiento específico del dominio.
   - **Compresión de conocimiento generalista:** `397.8 MB` (`Q4_K_M`) encapsulan multilingüismo, conocimiento enciclopédico y programación.
3. **Implicación arquitectónica:** los resultados demuestran que un SLM monolítico de `0.5B` parámetros **no resuelve gratis** el seguimiento fiel de estado, la abstención ante revocaciones ni el coste cuadrático en contextos largos, mientras que un motor determinista `0 FLOPs` como `ALANA` **no sustituye** la fluidez enciclopédica ni la programación de un modelo preentrenado. La combinación natural — usar un núcleo auditable $O(1)$ estilo ALANA como memoria de estado verificable y compuerta de copia/abstención acoplado a un generador neuronal abierto cuando se requiera conversación general — emerge directamente de los datos.

---

## 10. Reproducibilidad y artefactos creados

```powershell
# 1. Auto-verificación del analizador generoso (10 casos límite) y conectividad Ollama
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_external_slm_real.py --self-test

# 2. Sellado criptográfico previo de datasets, script y digests exactos de Ollama
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B C:\Users\luisa\Documents\ALANA\bench_external_slm_real.py --lock

# 3. Ejecución completa verificada de las 5 suites en smollm2:135m y qwen2.5:0.5b
C:\Users\luisa\Documents\ALANA\.venv\Scripts\python.exe -B -u C:\Users\luisa\Documents\ALANA\bench_external_slm_real.py --run
```

**Artefactos producidos (propiedad exclusiva de este benchmark):**
- [bench_external_slm_real.py](file:///C:/Users/luisa/Documents/ALANA/bench_external_slm_real.py)
- [INVESTIGACION_SLM_REAL.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_SLM_REAL.md)
- [LOCK_SLM_REAL.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/LOCK_SLM_REAL.json)
- [resultados_slm_real.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/resultados_slm_real.json)
- [open_ended_probe.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/open_ended_probe.json)
- [detailed_predictions_smollm2_135m.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/detailed_predictions_smollm2_135m.json)
- [detailed_predictions_qwen2_5_0_5b.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/detailed_predictions_qwen2_5_0_5b.json)
- [slm_real.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_slm_real/slm_real.log)
