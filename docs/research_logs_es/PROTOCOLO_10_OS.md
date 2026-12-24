# Protocolo Experimental Sellado — ALANA 1.0 Hybrid Cognitive OS (Camino B)
**Acoplamiento Híbrido Verificado: Núcleo Simbólico `0 FLOPs` en Rust (`ALANA 0.8` + `ALANA 0.10`, $O(1)$) + Redactor Neuronal Local Preentrenado (`qwen2.5:0.5b` vía Ollama) bajo Compuerta Determinista Obligatoria de Verificación Post-Generación (`verify_or_fallback`) y Verificación Formal en Lean 4.36.0**

---

## 1. Tesis científica y arquitectura (Camino B)

Los estudios previos ([INVESTIGACION_08.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_08.md), [INVESTIGACION_10.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_10.md) e [INVESTIGACION_SLM_REAL.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_SLM_REAL.md)) establecieron una complementariedad estructural exacta entre dos paradigmas:

- **ALANA (`0.8` + `0.10`, `0 FLOPs`, $O(1)$ por turno):** logra `100 %` en `Astra-48`, `91.7–93.8 %` en `es_test_600` (`98.8 %` de abstención honesta en `<NONE>`), escalado estrictamente plano $O(1)$ hasta `8,192` tokens, álgebra atómica de 6 micro-operaciones (`comprar`, `intercambiar`, `prestar/devolver`, aritmética entera `i64`), simulación contrafactual no mutante de 2 pasos (`100 %`) y detección exacta de contradicciones (`100 %`, `0` falsas alarmas) — pero **carece** de conocimiento general abierto, escritura creativa y generación de código.
- **`qwen2.5:0.5b` preentrenado (`494.03M` parámetros, `Q4_K_M`, Ollama):** genera prosa española abierta, analogías, consejos y código Python — pero **colapsa** en estado del mundo (`29.17 %` en `Test-120`), falla **`0/30` (`0.0 %`)** en abstención sobre hechos revocados/incontestables (`48.75 %` de alucinaciones), y sufre explosión superlineal de *prefill* (`1.50 s → 63.05 s` en sonda de `6,776` tokens BPE, `945.8 J/prefill`).

**ALANA 1.0 — Camino B (`Hybrid Cognitive OS`)** demuestra empírica y formalmente (en Lean 4.36.0) que acoplar ambos mundos mediante un **Enrutador Cognitivo Determinista (`0 FLOPs`)**, **Compresión Acotada de Contexto ($\le 40$ palabras)** y una **Compuerta Determinista Obligatoria Post-Generación (`verify_or_fallback`, `0 FLOPs`)** combina lo mejor de ambos sin comprometer ninguna garantía epistémica:

1. **Enrutador Cognitivo Determinista Puro en Enteros (`route_turn`, `0 FLOPs`):**
   - **Modo 1 (`STATE_FACTUAL`):** invoca el puente nativo compilado `alana08_bridge.exe` (que compila sin modificar los módulos verificados de `alana08/src/`) → produce un **Paquete Certificado de Verdad Base** (`status ∈ {GroundedFact, Abstain, Revoked, Clarify}`, `answer`, `turn_cite`, `cite_tag`, `fallback_text`), comprimiendo incluso `8,192` palabras (`1,237` turnos) a **`<= 40` palabras**.
   - **Modo 2 (`COMPOUND_ARITH_SIM`):** invoca el puente nativo compilado `alana10_bridge.exe` (que compila sin modificar los módulos verificados de `alana10/src/`) → ejecuta el álgebra de 6 micro-operaciones, simulador contrafactual no mutante y guarda de contradicciones → produce un Paquete Certificado con `answer`, `signed_margin`, `contradiction_kind`, `cite_tag` y `fallback_text`.
   - **Modo 3 (`OPEN_CREATIVE_CHAT`):** enruta directamente a `qwen2.5:0.5b` (Ollama) y envuelve la salida con la etiqueta epistémica explícita e irrevocable `[Modo: Redactor Neuronal Abierto · qwen2.5:0.5b · sin verificación formal de estado]` (`EpistemicTag.UnverifiedCreative`), estrictamente disjunta de `FormallyGrounded`.
2. **Compuerta Determinista Obligatoria Post-Generación (`verify_or_fallback`, `0 FLOPs`):**
   - Para `GroundedFact` (Modos 1 y 2): envía **únicamente** el paquete acotado ($\le 40$ palabras, `num_ctx = 512`, `num_predict = 64`, `temperature = 0.0`, `seed = 42`) a `qwen2.5:0.5b` solicitando una frase breve en español natural que preserve literalmente el dato y la cita.
   - Audita inmediatamente el borrador con 5 controles deterministas: (a) UTF-8 válido y longitud acotada ($\le 240$ caracteres), (b) dato/cifra/margen exacto presente literalmente, (c) etiqueta de cita (`[fuente: turno #k]` o `[simulación N pasos]`) presente literalmente y sin citas espúreas, (d) cero entidades competidoras de la historia o pools alucinadas y cero cifras espúreas, (e) cero deriva hacia falsa abstención.
   - Si **PASA**: emite el borrador fluido de `qwen2.5:0.5b` marcado `[Verificado por ALANA OS]`.
   - Si **FALLA**: rechaza deterministamente el borrador, registra la razón y el texto literal interceptado en `verifier_catches` y emite el *fallback* certificado de ALANA (`0 %` corrupción factual).
3. **Política Estricta de Cero Fugas (`ZERO_LEAKAGE_DIRECT`) para `Abstain` / `Revoked` / `Clarify` / `Contradiction`:**
   - **NUNCA** invoca a `qwen2.5:0.5b` (`0 ms` de cómputo neuronal, `0` tokens neuronales, `0 %` probabilidad de sobrescritura o alucinación); emite directamente el mensaje certificado de ALANA.

---

## 2. Benchmark sellado en 6 ejes (`resultados/v10_os/resultados_v10_os.json`)

Comparativa directa cara a cara entre **`ALANA 1.0 Hybrid Cognitive OS`**, **`qwen2.5:0.5b` independiente** y **`ALANA 0.8` independiente**:

1. **Suite 1 — `Astra-48` (`48` pares de intercambio de orden = `96` consultas, `datos_v07/astra_48.tsv`):**
   `pair_both`, `query_ok`, precisión de citas `[fuente: turno #k]`, `0` alucinaciones, `verifier_pass_rate`, `verifier_catches`, latencia real (`ms/Q`) y energía calibrada (`mJ/acierto` @ `15 W` TDP y `3.5 W` ref.).
2. **Suite 2 — `Test-120` estratificado (`120` pares = `240` consultas, EXACTAMENTE los mismos `120` IDs de par de `resultados/v10_slm_real/resultados_slm_real.json`):**
   `pair_both`, `Dom A/B`, `Must-Change`, `Must-Preserve`, abstenciones honestas en los `30` casos oro `<NONE>` (`qwen2.5:0.5b` independiente = `0/30`), `verifier_catches` y **`2,000` *bootstraps* pareados agrupados por historia** frente a `qwen2.5:0.5b` independiente sobre exactamente los mismos `120` pares.
3. **Suite 3 — Escalado de distractores largos `128 → 512 → 2,048 → 8,192` palabras (`8` pares Dominio A × `4` escalas = `64` consultas + sonda sin truncar `3,602` palabras / `6,776` BPE tok):**
   Demuestra compresión de contexto de **`8,192` palabras (`~15,000` tok BPE) → `~25–35` palabras (`~90` tok BPE)**, exactitud estable (`8/8` vs `0/8–2/8` de `qwen2.5:0.5b`) y **latencia plana** frente a la explosión `1.72 s → 23.68 s` (`63.84 s` en la sonda sin truncar).
4. **Suite 4 — Razonamiento Compuesto, Intercambio Atómico, Simulación *What-If* 2 Pasos y Contradicciones (`40` casos representativos deterministas de `ALANA 0.10`):**
   - `10` casos `comprar` (primeros `5` pares de `Comprar` en `generate_suite1_pairs(400, false, 20261010)`),
   - `10` casos `intercambiar` (primeros `5` pares de `Intercambiar` en `generate_suite1_pairs(400, false, 20261010)`),
   - `10` casos *what-if* de 2 pasos (primeros `10` `WhatIf2Step` en `generate_suite2_cases(false, 20261020)`),
   - `10` contradicciones reales estratificadas (`3` `InsufficientFunds`, `2` `InsufficientStock`, `3` `OwnershipMismatch`, `2` `HolderMismatch` en `generate_suite2_cases(false, 20261020)`).
   Evaluación en vivo de **`qwen2.5:0.5b` independiente** vs **`ALANA 1.0 Hybrid OS`** sobre los mismos `40` casos.
5. **Suite 5 — Sonda abierta creativa y conversacional (`6` prompts españoles idénticos a `open_ended_probe.json`):**
   *cielo azul*, *pirata*, *entrevista*, *fotosíntesis*, *base de datos*, *Python reverse* — verificando enrutamiento `6/6` a `OPEN_CREATIVE_CHAT`, etiquetado `6/6` `UnverifiedCreative` (`0/6` `FormallyGrounded`) y producción íntegra de prosa y código.
6. **Auditoría exacta del Verificador y Balance Energético:**
   Tasa global `verifier_pass_rate` / `verifier_catch_rate`, histograma de motivos de intercepción, ejemplos literales donde `qwen2.5:0.5b` intentó omitir citas o alucinar entidades/cifras y fue bloqueado por `verify_or_fallback`, desglose real de latencia (`ALANA 0 FLOPs` vs `qwen2.5:0.5b`) y energía calibrada (`mJ/acierto` @ `15 W` / `3.5 W`).

---

## 3. Sellado criptográfico previo y verificación formal Lean 4.36.0

- **Sellado SHA-256 obligatorio previo a la ejecución (`resultados/v10_os/LOCK_V10_OS.json`):** congela hashes SHA-256 de todos los fuentes de `alana_os/` (Python + Rust bridges + binarios compilados), `PROTOCOLO_10_OS.md`, `Alana10OS.lean`, `verificar_lean10os.py`, los datasets `datos_v07/*`, los JSON de referencia de `v08`/`v10`/`v10_slm_real`, y el digest exacto de `qwen2.5:0.5b` en Ollama. `bench_v10_os.py --run` aborta ante cualquier deriva (`0 drift`).
- **Verificación formal autónoma en Lean 4.36.0 (`Alana10OS.lean` + `verificar_lean10os.py`, `0 Mathlib`, `0 sorryAx`, `3/3` controles negativos rechazados):**
  1. `Alana10OS.verifierBlocksHallucinatedDraft`
  2. `Alana10OS.verifierEnforcesAbstention`
  3. `Alana10OS.hybridContextCompressionLinear`
  4. `Alana10OS.epistemicModeDisjoint`

## 4. Transparencia metodológica (lo que este sistema ES y NO ES)
- El **núcleo cognitivo** (enrutador, motores `ALANA 0.8`/`0.10`, simulador contrafactual, compuerta `verify_or_fallback` y ruta de abstención/contradicción) opera estrictamente a **`0 FLOPs`** y en **$O(1)$ por turno**.
- Sin embargo, en **modo Híbrido completo**, las respuestas `GroundedFact` redactadas por `qwen2.5:0.5b` y el modo `OPEN_CREATIVE_CHAT` **SÍ ejecutan FLOPs neuronales** en el SLM local (por diseño, para ganar fluidez natural y capacidad creativa/conversacional abierta). Esta distinción se declara explícitamente en todas las tablas y en `INVESTIGACION_10_OS.md`.
