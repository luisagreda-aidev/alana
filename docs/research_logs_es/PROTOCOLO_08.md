# Protocolo Experimental Sellado — ALANA 0.8
**Acoplamiento Estado-a-Generador (`0 FLOPs`) + Compuerta de Relevancia de Entidades + Compuerta Verificada de Copia/Cita + Aclaración Activa + Ablación Controlada de Segmentos**

## 1. Objetivo científico
Responder experimentalmente y con pruebas formales a las dos fronteras abiertas tras ALANA 0.7 y el dictamen experimental (`Dictamen.md`):
1. **Resolver el desbordamiento de hipótesis ante distractores largos inéditos (`Suite 2B` de ALANA 0.7):** introducir una **Compuerta de Relevancia de Entidades (`Entity-Relevance Gate`)** demostrablemente inocua sobre entidades rastreadas que filtra predicados inéditos irrelevantes como notas de auditoría acotadas (`DistractorIgnored`, `MAX_AUDIT_NOTES = 16`) sin multiplicar hipótesis globales, manteniendo intacta la ramificación y la guardia `search_incomplete` cuando un verbo inédito sí afecta a una entidad rastreada.
2. **Acoplar el motor de estado $O(1)$ al generador lingüístico `ALANA 0.6.1` (`demo/alana_es_demo.alana`, solo lectura, `0 FLOPs` núcleo y `0 FLOPs` muestreo/puntuación en enteros):** bajo tres modos certificados (`GroundedCopyCite`, `ActiveClarify`, `HonestAbstain`) con compuerta determinista verificada de copia y cita (`[fuente: turno #k]`), garantizando `0 %` de mutación de hechos verificados y rechazo honesto con causa epistémica exacta ante hechos revocados, ausentes, puramente modales o búsqueda incompleta.
3. **Ejecutar la ablación controlada de canales de segmentos/subpalabras a memoria y latencia estrictamente igualadas** sobre los mismos textos de español (`datos_v06/es_gsd_train.txt` → `es_ancora_test.txt` y `es_coser_test.txt`), evaluando exactamente en BPB UTF-8 causal, `bpb_sel80_pre`, `top1_acc_sel80_pre`, memoria compacta (incluyendo el trie de segmentos) y `µs/byte` en un núcleo.

## 2. Arquitectura congelada (`alana08/`, Rust puro `std`, cero dependencias externas)
- `alana08/src/state08.rs`: Motor de estado del mundo $O(1)$ con índice incremental `tracked_entities`, comité acotado (`MAX_HYPOTHESES = 8`, `MAX_FOLLOWERS = 16`, `MAX_HISTORY_PER_KEY = 16`, `MAX_AUDIT_NOTES = 16`) y `step_unseen_predicate_gated`.
- `alana08/src/extractor08.rs`: Extractor LOBO puro en enteros (`0 FLOPs`) entrenado estrictamente sobre `datos_v07/es_train.tsv` (**cero fuga de test**; nunca se codifican locuciones reservadas como `"Según rumores"` o `"Aclaración retroactiva"`).
- `alana08/src/lm_reader.rs` + `alana08/src/coupled_gen.rs`: Cargador de solo lectura con verificación SHA-256 de `demo/alana_es_demo.alana`, muestreador ancestral `0 FLOPs` en enteros (`sample_byte_ancestral_int`), selector de encabezados fluidos en enteros (`0 FLOPs`) y compuerta verificada de copia/cita (`emit_copy_cite_gate`).
- `alana08/src/subword_ablation.rs`: Aprendiz BPE causal puro en enteros (`2,048` fusiones aprendidas estrictamente sobre `es_gsd_train.txt`), trie determinista estrictamente causal (solo segmentos completados estrictamente antes del byte `t`) y comparación controlada con 24 bloques LOBO y bosques `32 × d11` entre:
  - `Byte-Only (0.6.1 ref, 12ch)`
  - `Byte+Seg-Swap (0.8-Seg12)`: memoria $\le$ referencia y 12 canales (latencia igualada)
  - `Byte+Seg-Add (0.8-Seg15)`: 15 canales con poda ajustada solo en train para que `compact_mem_mb + trie <= Byte-Only`.

## 3. Reglas estrictas anti-fuga y sellado SHA-256 previo
- Verificación bit-a-bit contra `datos_v07/{es_train,es_dev,es_test_600,astra_48,es_active_doubt}.tsv` y `datos_v06/DATASETS_SHA256.json`.
- Sellado previo obligatorio en `resultados/v08/LOCK_V08.json` cubriendo `alana08/Cargo.toml`, todos los archivos `alana08/src/*.rs`, `PROTOCOLO_08.md`, `Alana08.lean`, `verificar_lean08.py`, `demo/alana_es_demo.alana`, `datos_v07/DATASETS_SHA256.json` y `datos_v06/DATASETS_SHA256.json`.
- Cualquier cambio en código o protocolo invalida el sello y bloquea la ejecución hasta volver a sellar.

## 4. Verificación formal en Lean 4.36.0 (`Alana08.lean` + `verificar_lean08.py`)
Cero Mathlib, `0 sorryAx`, 6 teoremas principales (+ corolario reforzado) y 3 controles negativos rechazados (`neg_revoked_copy_cite`, `neg_incomplete_copy_cite`, `neg_copy_gate_mutated`):
1. `Alana08.entityGatePreservesTracked`
2. `Alana08.copyGateExactEmission`
3. `Alana08.revokedNeverAsserted` (+ `Alana08.anyNonValidBlocksCopyCite`)
4. `Alana08.incompleteBlocksAssertion`
5. `Alana08.segmentChannelCausalNonLeakage`
6. `Alana08.coupledPipelineLinearWork`
