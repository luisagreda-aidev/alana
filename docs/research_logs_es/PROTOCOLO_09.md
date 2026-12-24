# Protocolo Experimental Sellado — ALANA 0.9
**Compuerta Epistémica General OOV (`0 FLOPs`) + Hash Perfecto Mínimo Entero de 4 Bytes (`MPH-4B`) + Poda por Ganancia de Información de Stolcke (`IG-Matched LOBO`) + Almacén Frío en Fragmentos (`ShardedColdStore`)**

## 1. Objetivos científicos
ALANA 0.9 ataca directamente las **Limitaciones #2 y #5** documentadas tras ALANA 0.6.1 y ALANA 0.8 en un nuevo crate Rust puro `std` sin dependencias externas ([alana09/](file:///C:/Users/luisa/Documents/ALANA/alana09/Cargo.toml), `edition = "2021"`, `0 FLOPs` en inferencia):

1. **Parte A — `ALANA 0.9a` (Compuerta Epistémica General para Marcos OOV, `0 FLOPs`, $O(1)$):**
   - **Diseño estrictamente cero-fuga:** el léxico inicial de prefijos introductorios conocidos (`FrameLexicon::from_train_sentences`) se extrae exclusivamente de `datos_v07/es_train.tsv` (**jamás** se codifican locuciones de test/dev como `"Según rumores"` o `"Aclaración retroactiva"`).
   - **Detección sintáctica general de marcos epistémicos:** cubre tanto encabezados puntuados antes de `:` o `,` (`in_intro == 1`, excluyendo subordinadas `aunque/mientras/pese/cuando/porque`) como cláusulas completivas sin puntuación (`<1..3 palabras> que <cláusula principal>`, p. ej. `"Trascendió que..."`, `"Se comenta que..."`).
   - **Comité Epistémico de 3 Vías acotado (`MAX_HYPOTHESES = 8`):** ante cualquier prefijo fuera de vocabulario (OOV) sin señal epistémica principal conocida que pase la **Compuerta de Relevancia de Entidad/Relación**, ALANA 0.9 **nunca** asume `Confirmed` en silencio; abre las 3 hipótesis (`Confirmed` vs. `ModalRumor` vs. `RetroCorrection`):
     - Si todas las hipótesis vivas coinciden unánimemente en la consulta → responde con `0` errores.
     - Si discrepan → abstiene honestamente (`OovFrameAmbiguity`) y sintetiza **UNA pregunta aclaratoria mínima en español**:
       `«Cuando introduces una frase con «<frame>», ¿debo tratarla como dato confirmado, rumor/duda o corrección retroactiva?»`
     - Al recibir 1 aclaración (`learn_frame_rule`), memoriza `<frame> -> EpistemicMode` permanentemente en $O(1)$ (`0 FLOPs`).
   - **Evaluaciones bloqueadas (`resultados/v09/bench_frame_gate.json`):**
     - **Test 1:** `datos_v07/es_test_600.tsv` (`600` pares / `1,200` consultas): `ALANA-0.8-Baseline` vs. `ALANA-0.9-FrameGate-0Turn` vs. `ALANA-0.9-FrameGate-1Turn` con 2,000 *bootstraps* pareados por historia e IC 95 %.
     - **Test 2:** Suite de Estrés Epistémico OOV totalmente disjunta (`200` pares / `400` consultas, entidades de Dominio C disjuntas de train/dev/A/B/Astra, `10` prefijos epistémicos nunca vistos ni en `es_train` ni en `es_test_600`: `"Presuntamente,"`, `"Trascendió que"`, `"Se comenta que"`, `"A título de hipótesis:"`, `"Fe de erratas:"`, `"Rectificación oficial:"`, `"Nota de enmienda:"`, `"Modificación retroactiva:"`, `"Boletín vespertino:"`, `"Informe diario:"`).
     - **Test 3:** Regresión en `datos_v07/astra_48.tsv` (`48/48`) y escalado $O(1)$ `es_scale` (`128 → 512 → 2,048 → 8,192` tokens).

2. **Parte B — `ALANA 0.9b` (Hash Perfecto Mínimo Entero `MPH-4B` + Poda Stolcke `IG-Matched LOBO` + `ShardedColdStore`, `0 FLOPs`):**
   - **Minimal Perfect Hash puro en enteros (`MphBitTable`, `0` dependencias):** partición por cubetas con desplazamiento CHD ($\lambda = 3.5$, semillas `u16` = `0.57 B/clave`, respaldo compacto de desbordamiento `< 0.05 %` asignado directamente a huecos libres) logrando **`100.0 %` de ocupación** en el vector principal `slots: Vec<u32>` (**cero ranuras vacías**).
   - **Empaquetado exacto en 4 bytes (`u32`):** `(tag16: 16b, c0_6: 6b, c1_6: 6b, b0_2: 2b, b1_2: 2b)` con tabla de decodificación entera `LogLut6` (`0..31` exactos, `32..63` escala exponencial entera hasta `7,168` en 1 acceso L1, `0 FLOPs`) + `LUT_B2 = [0, 1, 4, 16]` (calibrado estrictamente sobre el split interno 90/10 de `es_gsd_train.txt`: $\Delta = +0.00388$ BPB frente a tabla de 8 bytes!).
   - **Poda por Ganancia de Información de Stolcke (`IG-Matched LOBO`, `T = 16`, `max_delta = 4`, calibrado en dev):** poda entradas de alto orden (`ord4`, `ord5`, `ord6`, `word_prev`) frente a su ancestro superviviente efectivo cuando `tot * |int_logit(child) - int_logit(parent)| < 16` y `|Δlogit| <= 4`, aplicando la misma máscara exclusivamente sobre bloques de entrenamiento LOBO para eliminar el desajuste entrenamiento/prueba.
   - **Capa fría en fragmentos alineados a 4 KB (`ShardedColdStore`):** mantiene `ord0..ord4 + skip1 + word_cur + bosques` en RAM y lee `ord5, ord6, word_prev` bajo demanda mediante `File::seek/read` con caché LRU acotada de páginas de 4 KB (`100 %` idéntico bit a bit a `MPH-4B + IG` en RAM).
   - **Evaluación bloqueada (`resultados/v09/bench_mph_compression.json`):** `v0.6.1 Open-Addr 8B` vs. `ALANA 0.9 MPH-4B` vs. `ALANA 0.9 MPH-4B + IG Prune` (+ `ShardedColdStore`) con 2,000 *bootstraps* pareados por documento sobre:
     1. Español `es_gsd_train.txt` → `es_ancora_test.txt` y `es_coser_test.txt` (`24` bloques, `stride = 7`, `48 × d12`)
     2. Inglés `WikiText-2` (`10.8 MB → 1.26 MB`, `24` bloques, `stride = 29`, `sketch = 2`, `prune = 2`, `48 × d12`)
     3. Inglés `text8` `100 MB` (`90M → 5M`, `25` bloques, `stride = 197`, `sketch = 3`, `prune = 3`, `48 × d12`)

## 2. Reglas anti-fuga y sellado SHA-256 previo (`LOCK_V09.json`)
- Verificación bit a bit contra `datos_v07/{es_train,es_dev,es_test_600,astra_48}.tsv` y verificación de piscinas disjuntas de entidades (incluyendo el nuevo Dominio C).
- Sellado obligatorio previo a evaluación en `resultados/v09/LOCK_V09.json` cubriendo `alana09/Cargo.toml`, todos los archivos `alana09/src/*.rs`, `PROTOCOLO_09.md`, `Alana09.lean`, `verificar_lean09.py`, `datos_v07/DATASETS_SHA256.json` y `datos_v06/DATASETS_SHA256.json`.

## 3. Verificación formal en Lean 4.36.0 (`Alana09.lean` + `verificar_lean09.py`)
Cero Mathlib, `0 sorryAx`, `6` teoremas principales (+ corolario `infoGainThresholdImpliesDelta`) y `3/3` controles negativos rechazados (`neg_oov_frame_silent_confirmed`, `neg_pack4byte_overflow_corrupt`, `neg_ig_prune_exceeds_delta`):
1. `Alana09.epistemicFrameGateBlocksOov`
2. `Alana09.epistemicFrame1TurnCollapse`
3. `Alana09.mphBijectionFullOccupancy`
4. `Alana09.pack4ByteExact`
5. `Alana09.infoGainPruneBoundedShift` (+ `Alana09.infoGainThresholdImpliesDelta`)
6. `Alana09.frameGateBoundedO1Work`
