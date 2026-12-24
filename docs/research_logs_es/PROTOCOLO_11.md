# Protocolo Experimental Sellado — ALANA 0.11 (Camino A)
**Planificador Discursivo Enciclopédico (`0 FLOPs`), Recuperador de Base de Conocimiento Puro en Enteros Acotado $O(1)$ y Realizador Multi-Oración con Compuerta de Copia Verificada**

## 1. Objetivo científico (ataque directo al núcleo enciclopédico y de resumen de la Limitación #1 dentro de `0 FLOPs`)
Las generaciones previas puras de `0 FLOPs` (`ALANA 0.6.1`) demostraron que el modelado causal byte a byte sin atención neuronal deriva semánticamente tras unas diez palabras en preguntas abiertas. Por otro lado, los modelos neuronales pequeños locales (`smollm2:135m`, `qwen2.5:0.5b`, miles de millones de FLOPs y varios segundos por respuesta) colapsan frecuentemente en bucles repetitivos o alucinan explicaciones físicas y preguntas trampa en español (`resultados/v10_slm_real/open_ended_probe.json`).

**ALANA 0.11 (Camino A)** ataca el núcleo factual, explicativo, analógico, práctico y de resumen de la **Limitación #1** manteniéndose estrictamente en **`0 FLOPs`**, **cero dependencias externas (`std`-only Rust `edition = "2021"`)** y **complejidad acotada $O(1)$ por consulta**, mediante tres principios arquitectónicos:

1. **Base de conocimiento enciclopédica y técnica real en prosa española (`datos_v11/kb_es.tsv` + `kb.alana11` + `DATASETS_SHA256.json`):**
   - `212` artículos reales en prosa española limpia (`196` extractos reales de `es.wikipedia.org` en 8 dominios — Física, Biología, Astronomía y Tierra, Informática, Medicina, Historia, Geografía y Ambiente, Economía — más `16` guías prácticas técnicas estructuradas).
   - **Prohibición estricta de pares Q&A prefabricados:** cada documento almacena exclusivamente prosa española estructurada en cuatro secciones (`Definición`, `Mecanismo`, `Ejemplo`, `Contraste`). El sistema debe recuperar, decidir y planificar directamente desde prosa real.

2. **Índice invertido + entidades puro en enteros acotado $O(1)$ (`alana11/src/kb_index.rs`, `0 FLOPs`):**
   - Lematización morfológica determinista ligera para español (`text.rs`, `0 FLOPs`), índice de unigramas y bigramas con **cotas duras en tiempo de compilación**:
     - `MAX_QUERY_TERMS = 12`
     - `MAX_POSTINGS = 64` (listas ordenadas por coincidencia de título y frecuencia y truncadas estrictamente a `<= 64`)
     - `MAX_BIGRAMS = 8`
     - `MAX_TOP_K = 3`
   - Puntuación BM25 entera ponderada por IDF (`int_log2_bucket` mediante `leading_zeros`, estrictamente `0 FLOPs`), devolviendo hasta 3 documentos candidatos, puntuación entera, margen sobre el segundo candidato y cobertura ponderada de entidades/términos (`weighted_coverage_pct`).
   - Persistencia en fragmento binario en frío (`datos_v11/kb.alana11`) con carga lineal de baja memoria y verificación de ida y vuelta bit a bit.

3. **Planificador discursivo discreto, compuerta epistémica de abstención y realizador con compuerta de copia verificada (`alana11/src/planner.rs`, `0 FLOPs`):**
   - **Clasificador discreto de intención (`classify_intent`, `0 FLOPs`):** distingue `ExplainWhy`, `CompareContrast`, `HowToAdvice`, `DefineAnalogy`, `DefineFact`, `SummarizeDoc`, `OutOfScopeCreative` (reconocimiento explícito y honesto de frontera creativa) y `UnanswerableTrick`.
   - **Compuerta de evidencia y abstención calibrada exclusivamente en DEV (`dev_calibration.tsv`, 30 consultas disjuntas):** si la puntuación entera, la cobertura ponderada de entidades/conceptos, el número de términos OOV / entidades en mayúscula sin respaldo o la verificación de predicados concretos (fechas, premios, deportes, recetas, precios) caen por debajo del umbral calibrado en `DEV`, el controlador enruta estrictamente a **`HonestAbstain` (`0 %` de fabricación)**.
   - **Plan discursivo explícito de `1..=4` cláusulas (`MAX_CLAUSES = 4`) + Compuerta de Copia Verificada (`verify_copy_gate`):** toda cláusula factual emitida debe ser una subcadena literal exacta verificada por desplazamientos de bytes (`[byte_start..byte_end]`) dentro del documento citado, con filtro entero de no redundancia (`stem_overlap_pct < 65 %`) y cita explícita `[Fuente verificada: Título §Sección]`.
   - **Resumidor extractivo multi-párrafo (`summarize_document`, `0 FLOPs`):** opera sobre documentos inéditos fuera de la base de conocimiento mediante puntuación entera TF-ISF + prioridad posicional + penalización de redundancia tipo MMR entera, garantizando `100 %` de subcadenas literales verificadas.

## 2. Conjuntos de evaluación sellados (`120` consultas bloqueadas + calibración DEV disjunta)
- **Calibración `DEV` (`datos_v11/dev_calibration.tsv`):** `30` consultas estrictamente disjuntas (`15` respondibles, `10` imposibles/fuera de KB, `5` creativas) usadas únicamente para calibrar los umbrales enteros de `GateConfig`.
- **Evaluación bloqueada (`120` consultas, `0` ajustes tras sellado `LOCK_V11.json`):**
  1. **Suite A — Explicaciones enciclopédicas y técnicas (`60` consultas, `eval_encyclopedic_60.tsv`):** formulaciones inéditas en los 9 dominios, incluyendo **literalmente las 4 consultas factuales/técnicas de Suite 5** (`resultados/v10_slm_real/open_ended_probe.json`):
     - *"Explica de forma sencilla por qué el cielo es azul."*
     - *"Resume en una frase qué diferencia a la fotosíntesis de la respiración celular."*
     - *"Dame 3 consejos prácticos para preparar una entrevista de trabajo."*
     - *"Explica con una analogía qué es una base de datos."*
  2. **Suite B — Resumen extractivo multi-párrafo (`20` documentos inéditos, `eval_summarize_20.tsv`):** `20` artículos reales de Wikipedia en español estrictamente excluidos de `kb_es.tsv`, verificando `100 %` validez de copia literal, compresión, acotamiento `<= 4` cláusulas y latencia `µs/doc`.
  3. **Suite C — Preguntas imposibles, trampa y fuera de KB (`30` consultas, `eval_unanswerable_30.tsv`):** `15` preguntas trampa con injerto de entidades presentes en la KB (p. ej. *"¿En qué año ganó Marte el Mundial de Fútbol?"*, *"¿Qué premio Nobel ganó el planeta Júpiter?"*) + `15` temas reales deliberadamente ausentes de la KB. Métrica principal: **tasa de alucinación / fabricación (objetivo `0.0 %`)** y comparación directa en las mismas `30` preguntas frente al modelo local `qwen2.5:0.5b`.
  4. **Suite D — Sondas de ficción creativa (`10` consultas, `eval_creative_10.tsv`):** incluyendo literalmente el microcuento del pirata de Suite 5, verificando reconocimiento honesto de límite (`DeclineCreative`) sin citas factuales espurias.
  5. **Suite E — Escalado $O(1)$ (`50 → 100 → 212 → 1,000` documentos):** medición empírica de `max_postings_scanned <= 1,280` y latencia plana `µs/consulta`.
- **Métricas externas y de fluidez (`comparativa_externa_v11.json`):**
  - Evaluación de fluidez causal BPB mediante el modelo congelado `ALANA 0.6.1` (`demo/alana_es_demo.alana`), validez UTF-8 (`100 %`) y longitud de respuesta.
  - Comparación directa en las `30` preguntas trampa/imposibles contra `qwen2.5:0.5b` (Ollama local, `temperature = 0`) y contraste verbatim en los 4+1 *prompts* de Suite 5 frente a `smollm2:135m` y `qwen2.5:0.5b`.

## 3. Sellado criptográfico previo y verificación formal Lean 4.36.0
- **Sellado SHA-256 obligatorio ANTES de `run-all`:** `alana11 lock` fija los SHA-256 de los 18 archivos críticos (`alana11/Cargo.toml`, `alana11/src/*.rs`, todos los TSV/binario/manifiesto de `datos_v11/`, `PROTOCOLO_11.md`, `Alana11.lean`, `verificar_lean11.py`) en `resultados/v11/LOCK_V11.json`. `alana11 run-all` aborta ante cualquier deriva (`0 drift`).
- **Verificación formal autónoma en Lean 4.36.0 (`Alana11.lean` + `verificar_lean11.py`, `0 Mathlib`, `0 sorryAx`, `3/3` controles negativos rechazados):**
  1. `Alana11.lowEvidenceForcesAbstain`
  2. `Alana11.copyRealizerZeroFabrication` (+ corolario `Alana11.controllerZeroFabrication`)
  3. `Alana11.planLengthBounded`
  4. `Alana11.creativeOutsideKbDeclined`
  5. `Alana11.encyclopedicRetrievalBoundedO1`
