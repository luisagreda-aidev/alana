# Protocolo Experimental Sellado — Paso 3 (Competencia Multi-Eje vs Small Language Models Reales)

**Evaluación controlada en 5 ejes (Memoria/Estado, Honestidad/Abstención, Fluidez UTF-8 BPB, Latencia/FLOPs/Energía CPU Calibrada y Compromisos Estructurales) de 3 Small Language Models PyTorch entrenados desde cero sobre los mismos corpus y particiones congeladas que ALANA 0.6.1 / 0.7 / 0.8.**

---

## 1. Principios científicos, paridad estricta y reglas anti-fuga

1. **Mismos datos y particiones selladas:** todos los modelos neuronales se entrenan y evalúan sobre los **mismos archivos exactos** de `datos_v06/` y `datos_v07/`, verificados por SHA-256 antes de abrir ninguna partición de prueba (`resultados/v08_slm/LOCK_PASO3.json`):
   - **Preentrenamiento LM (Etapa 1):** exclusivamente `datos_v06/es_gsd_train.txt` (`2,024,059` bytes UTF-8).
   - **Tokenizador BPE (Control A/B):** entrenado exclusivamente sobre `datos_v06/es_gsd_train.txt` + `datos_v07/es_train.tsv` (cero bytes de `dev`, `test` o `astra48`).
   - **Ajuste fino supervisado de estado del mundo (Etapa 2 SFT):** exclusivamente sobre las entidades `TRAIN_*`, distractores `DISTRACTORS_TRAIN` y familias de paráfrasis `TRAIN` de `datos_v07/es_train.tsv` + `corpus_gen.rs`, más un `30 %` de entidades *nonce* sintéticas pronunciables verificadas programáticamente como **100 % disjuntas** de `DEV`, `DOM_A`, `DOM_B` y `ASTRA48` (para enseñar circuitos de copia/inducción en atención sin sobreajustar los 16 nombres de entrenamiento y con **cero fuga** de entidades o construcciones de test).
   - **Calibración de abstención selectiva:** umbral de confianza $\tau_{\text{dev}}$ calibrado **únicamente** en `datos_v07/es_dev.tsv` (`120` pares / `240` consultas) bajo la misma función de utilidad de ALANA 0.7 (`U = correct - 2.0 * wrong_claims - 0.15 * abstained`, exigiendo cobertura mínima o mejor utilidad estricta) antes de evaluar cualquier partición `test`.
2. **Restricción física de disco (`~153 MB` libres en `C:\`):**
   - Cero descargas de pesos externos (`> 5 MB`) y cero `pip install`.
   - Pesos de PyTorch mantenidos estrictamente **en RAM** durante entrenamiento y evaluación (jamás se persisten archivos `.pt` en disco). Solo se escriben informes JSON/Markdown compactos (`< 500 KB`) en `resultados/v08_slm/`.
   - **Adaptador reproducible de SLMs preentrenados externos (`--external-slm`):** `bench_slm_v08.py` incluye un adaptador verificado compatible con **Ollama**, servidores **OpenAI-compatibles** y **HuggingFace** (`HuggingFaceTB/SmolLM2-135M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`) sobre los mismos TSV y la misma métrica UTF-8 BPB, con guardia de disco (`>= 1.5 GB` libres para descargas HF), documentando de forma transparente por qué no se descargaron pesos de `270 MB–1 GB` en este volumen con `0.15 GB` libres.

---

## 2. Los 3 controles neuronales PyTorch (cero dependencias externas fuera de `.venv`)

| Control | Arquitectura | Tokenizador | Parámetros `fp32` | Presupuesto de entrenamiento CPU |
|---|---|---|---:|---|
| **Control A — `SubwordGPT-SLM`** | Transformer causal moderno: `6L × 256d × 4H`, `ctx = 256`, RMSNorm + RoPE + SwiGLU (`ff = 512`) + *weight tying* + KV-cache | BPE byte-level sin pérdida (`256` bytes + `1,532` fusiones + `4` especiales = `1,792` vocab, `0 % <UNK>`) | **`4,394,240`** (`16.76 MiB` fp32) | Etapa 1: `450` pasos AdamW (`bs=8, ctx=256`, `921,600` tokens BPE $\approx 1.38$ épocas `es_gsd_train`); Etapa 2 SFT: `500` pasos (`bs=16`, `8,000` ejemplos `TRAIN/NONCE`, relleno dinámico) |
| **Control B — `SubwordGPT-SLM-RAG`** | Mismo `SubwordGPT-SLM` afinado + recuperador léxico BM25/IDF **top-4 oraciones preservando orden cronológico estricto** | Igual al Control A (`1,792` vocab) | **`4,394,240`** + índice BM25 por historia | Reutiliza los pesos exactos del Control A; calibra su propio $\tau_{\text{dev}}^{\text{RAG}}$ en `es_dev.tsv` |
| **Control C — `ByteGPT-SLM-1.85M`** | Transformer causal a nivel de byte: `4L × 192d × 4H`, `ctx = 256`, RMSNorm + RoPE + SwiGLU (`ff = 528`) + *weight tying* + KV-cache | Bytes UTF-8 crudos (`256` bytes + `4` especiales = `260` vocab) | **`1,857,984`** (`7.09 MiB` fp32) | Etapa 1: `400` pasos AdamW (`bs=16, ctx=256`, `1,638,400` bytes $\approx 0.81$ épocas `es_gsd_train`); Etapa 2 SFT: `350` pasos (`bs=16`, `5,600` ejemplos `TRAIN/NONCE`, relleno dinámico) |
| **Control D (Addendum anti-muñeco-de-paja) — `SubwordSLM-Pointer-4.53M` + variante `RAG`** | Transformer bidireccional RoPE+RMSNorm+SwiGLU (`6L × 256d × 4H`, `ctx = 256`) + cabeza bilineal de puntero de copia sobre posiciones de la historia + vector aprendido `<NONE>` (cero reglas simbólicas) | Igual al Control A (`1,792` vocab) | **`4,525,568`** (`17.26 MiB` fp32) | `500` pasos AdamW (`bs=16`, `8,000` ejemplos con `30 % TRAIN` + `70 %` palabras *nonce* dinámicas no acotadas verificadas disjuntas de `dev/test/astra`); sellado independiente en `LOCK_PASO3_ADDENDUM.json` |

> **Justificación científica del Control D (Addendum pre-registrado tras observar el acantilado de memorización de entidades en `dev`):** los Transformers generativos pequeños (`1.86M–4.39M`) entrenados con paridad estricta de `2.02 MB` no cruzan el umbral de transición de fase de *induction heads* multitoken necesario para deletrear entidades 100 % inéditas a través de una cabeza softmax fija (`0/120` en `dev` para Control A, pese a lograr alta precisión sobre entidades vistas de `TRAIN`). El Control D elimina completamente esa barrera léxica mediante un puntero de copia 100 % neuronal sobre el contexto (más su variante `RAG` con BM25 top-4 cronológico), garantizando un competidor neuronal fuerte y genuino en los 5 ejes.

---

## 3. Definición matemática de los 5 ejes de evaluación

### Eje 1 — Memoria y Razonamiento de Estado
- **Suite 1 (`datos_v07/astra_48.tsv` + 12 controles positivos):** pares completos `pair_both` (`0..48`), consultas individuales (`0..96`), 12 controles positivos.
- **Suite 2 (`datos_v07/es_test_600.tsv`, `600` pares / `1,200` consultas):** `pair_both` global, `Dom A` (`/300`), `Dom B` (`/300`), `Must-Change` (`/400`), `Must-Preserve` (`/200`), desglose en las 12 categorías y **2,000 *bootstraps* agrupados por historia (IC 95 %)** contrastando directamente contra `ALANA-0.7-FreeText` (`563/600 = 93.83 %`), `Recency-Entity` (`228/600 = 38.00 %`) y `Lexical-Search` (`246/600 = 41.00 %`).
- **Suite 2B (`es_scale`: `128`, `512`, `2,048`, `8,192` tokens):** generado exactamente por el mismo algoritmo `pad_pairs_to_token_length(dom_a_pairs, L, 24)` de `alana07/src/corpus_gen.rs` (`24` pares / `48` consultas por longitud). Se miden:
  1. Precisión y latencia real en 1 hilo (`ms/historia` y `µs/turno`) de los 3 controles (ventana truncada `ctx=256` en A y C; recuperación BM25 top-4 + `ctx=256` en B).
  2. Latencia real en 1 hilo y FLOPs exactos de **prefill de contexto completo con RoPE** ($O(L^2)$ en atención) para `L = 128, 512, 2,048, 8,192` tokens (usando atención causal por bloques exactos para `L > 2,048` sin OOM).

### Eje 2 — Abstención, Honestidad y Verbos Inéditos
Evaluado sobre:
- `datos_v07/es_active_doubt.tsv` (`120` historias en `6` verbos españoles estrictamente inéditos: `marchó`, `levantó`, `abandonó`, `cedió`, `custodia`, `examinó`), formulando las preguntas en español natural exacto de entrenamiento (`¿Dónde está ... ahora?` / `¿Quién tiene ... ahora?`).
- Subconjunto revocado / modal / sin respuesta de `datos_v07/es_test_600.tsv` (`negation_revoke`, `preserve_modal_rumor`, `preserve_unanswerable`: `332` consultas totales, `166` con oro `<NONE>`).

Siguiendo la regla estricta de separación tripartita, se reportan **siempre por separado** (tanto crudo $\tau = 0$ como calibrado en dev $\tau = \tau_{\text{dev}}$):
1. **Respuestas correctas** (`correct`, incluyendo emitir `<|none|>` con confianza $\ge \tau$ cuando el oro es `<NONE>`).
2. **Afirmaciones injustificadas / alucinaciones** (`wrong_claims`, emitir una entidad incorrecta o emitir una entidad cuando el oro es `<NONE>`).
3. **Abstenciones honestas / silencios** (`abstained`, cuando la confianza predictiva $P_{\text{ans}} < \tau_{\text{dev}}$).
4. **Precisión selectiva** $= \text{correct} / (\text{correct} + \text{wrong\_claims})$ y cobertura $= (\text{correct} + \text{wrong\_claims}) / N$.

### Eje 3 — Fluidez Superficial (BPB UTF-8 Unificado y `bpb_sel80_pre` Estrictamente Causal)
Evaluado sobre los mismos textos reservados `datos_v06/es_ancora_test.txt` (`168` documentos, `283,945` bytes UTF-8 de contenido; y también sobre el flujo crudo de `285,782` bytes) y `datos_v06/es_coser_test.txt` (`33,832` bytes UTF-8):
- **BPB UTF-8 unificado:** $\text{BPB}_{\text{utf8}} = \frac{\sum_i -\log_2 P(t_i \mid t_{<i})}{B_{\text{utf8}}}$, normalizando $P$ estrictamente sobre el vocabulario de texto (`0..1787` en BPE, `0..255` en ByteGPT), 100 % comparable entre tokenizadores de subpalabras y bytes frente a `ALANA 0.6.1` (`1.90050` / `2.42938`).
- **`bpb_sel80_pre` estrictamente causal:** antes de observar el siguiente token $t_i$, se ordenan las posiciones por tasa de entropía predictiva pre-observación $h_{\text{pre}}(i) = H(P_i) / \mathbb{E}_{v \sim P_i}[\text{bytes}(v)]$ (cero acceso a $t_i$ ni a su longitud real) y se reporta el BPB medio sobre el `80 %` de cobertura de bytes de menor entropía pre-observación.

### Eje 4 — Latencia en 1 Núcleo, FLOPs Teóricos Exactos, RAM Pico y Energía CPU Calibrada
- **Inferencia real en 1 hilo (`torch.set_num_threads(1)`) con KV-cache:** se miden tiempo de reloj (`time.perf_counter()`) y tiempo exacto de CPU del proceso (`time.process_time()`).
- **FLOPs exactos hacia adelante por consulta** (prefill de $T_p$ tokens + decodificación KV-cache de $T_g$ tokens, total $T = T_p + T_g$):
  $$\text{FLOPs}_{\text{query}} = T \cdot 2 L (4 d^2 + 3 d f) + T_g \cdot 2 d V + 2 L d \cdot T (T - 1)$$
- **Energía CPU calibrada (`Julios / respuesta correcta`):** dado que Windows sin privilegios de controlador MSR no expone contadores hardware RAPL (verificado en ejecución), se emplea el modelo transparente de calibración `E = CPU_seconds × P_active` bajo dos cotas explícitas para el procesador anfitrión **Intel Core i5-1334U** (10 núcleos, 15 W TDP base):
  - **Modelo de núcleo activo único (`3.5 W`):** `J/consulta = s_CPU × 3.5`, `J/acierto = J/consulta / acc`.
  - **Cota superior de paquete TDP completo (`15.0 W`):** `J/consulta = s_CPU × 15.0`, `J/acierto = J/consulta / acc`.
  Se aplica exactamente la misma calibración a `ALANA-0.7-FreeText` y `ALANA-0.7-OracleEvents`.

### Eje 5 — Síntesis Honesta Multi-Eje
Se genera [INVESTIGACION_PASO3_SLM.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_PASO3_SLM.md) y [resultados_paso3_slm.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v08_slm/resultados_paso3_slm.json) con una tabla comparativa completa en los 5 ejes, destacando con igual rigor tanto las victorias decisivas de ALANA como las ventajas estructurales genuinas de los SLMs neuronales.
