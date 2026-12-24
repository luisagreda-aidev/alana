# Protocolo Experimental Sellado — ALANA 0.7
**Motor de Estado del Mundo $O(1)$ Acotado + Comité de Duda Activa + Extractor LOBO de Español Libre sin Pesos (`0 FLOPs`)**

## 1. Objetivo científico
Superar simultáneamente las dos fronteras identificadas tras ALANA 0.6 y el diagnóstico experimental de contraste:
1. **El muro de indistinguibilidad por permutación de orden de ALANA 0.6** (`48/48` pares de intercambio de orden con distribuciones bit-a-bit idénticas en la memoria episódica de 3 y 5 bytes).
2. **La fragilidad de analizadores rígidos hechos a mano sobre gramáticas controladas** (tipo `w[0] / w[-1]` de bAbI o plantillas fijas), construyendo un **extractor lingüístico de español natural puro en enteros (`0 FLOPs`, cero pesos continuos, cero bibliotecas externas de PLN, cero etiquetas UPOS)** basado en bosques discretos LOBO (*Leave-One-Block-Out* sobre bloques disjuntos de familias de paráfrasis) acoplado a un motor de estado del mundo estrictamente $O(1)$ por turno y un comité acotado de hipótesis con duda activa.

## 2. Arquitectura congelada (`alana07/`, Rust puro `std`, cero dependencias externas)
1. **Módulo 1 — Motor de Estado del Mundo $O(1)$, Procedencia e Historia (`alana07/src/state.rs`):**
   - Cotas estrictas en tiempo de compilación: `MAX_FOLLOWERS = 16`, `MAX_HISTORY_PER_KEY = 16`, `MAX_HYPOTHESES = 8`.
   - Repertorio completo de operaciones (`WorldOp`): `SetFact`, `Transfer`, `MoveFollow`, `PickUp`, `DropFreeze`, `NegateRevoke`, `RetroCorrect`, `TentativeModal`, `Skip`.
   - Tres vistas de consulta con procedencia exacta (`turn_id`, `source_id`, `certainty`): `QueryNow`, `QueryFirst`, `QueryBefore`.
   - **Comité Acotado de Hipótesis (`CommitteeState`):** mantiene hasta `MAX_HYPOTHESES = 8` mundos alternativos ante predicados desconocidos, decisiones del extractor con margen bajo o afirmaciones modales. Si el espacio de candidatos excede la cota, marca `search_incomplete = true` y rechaza certificar consensos incompletos. Responde únicamente bajo acuerdo unánime completo; en caso contrario se abstiene y genera la pregunta aclaratoria mínima que divide las hipótesis vivas, permitiendo poda activa en 1–2 turnos (`revise_from_answer`).
2. **Módulo 2 — Extractor LOBO de Español Libre `0 FLOPs` (`alana07/src/extractor.rs`):**
   - **Etapa A (Etiquetador de Roles $O(L)$):** 20 esquemas discretos multiescala (forma superficial, sufijos morfológicos, ventana contextual izquierda/derecha, profundidad de cláusula subordinada en una pasada $O(L)$, registro causal de verbo principal ya visto) alimentando memoria LOBO con exclusión por familia completa de paráfrasis y bosques discretos `ObliviousTree` en enteros (`0 FLOPs`). Emite márgenes enteros exactos; las decisiones bajo umbral calibrado en `dev` alimentan interpretaciones alternativas al Comité.
   - **Etapa B (Inducción Indexada de Predicados por Consecuencias):** induce el mapeo `firma_predicado -> WorldOp` usando exclusivamente pares pregunta-respuesta (cero etiquetas de frases de apoyo) mediante índice invertido `predicado -> episodios` acotado, evitando el coste cuadrático de reescaneo completo.
   - **Etapa C (Analizador de Preguntas LOBO `0 FLOPs`):** clasifica tipo temporal (`Now`, `First`, `Before`), relación objetivo y entidades de consulta mediante bosques discretos LOBO.

## 3. Reglas estrictas anti-fuga y separación de particiones
- **Entidades 100 % disjuntas** entre `train`, `dev`, `test_dominio_A` (Logística Doméstica/Oficina), `test_dominio_B` (Viajes/Periodismo/Correcciones) y los 48 pares originales de Astra (`Ana, Eva, Luis, Raúl, Leo, Lima, Quito, Bogotá, Madrid, libro, puerta, rojo, verde, azul, negro`).
- **Familias de paráfrasis y preguntas 100 % disjuntas** entre `train` y `test` (construcciones inéditas: objetos antepuestos, cláusulas subordinadas distractoras inéditas, verbos/perífrasis de negación, fe de erratas retroactivas, marcadores modales, preguntas con inversión temporal `Antes de llegar a L, ¿dónde se hallaba E?`).
- **Calibración única en `dev`:** el umbral de margen bajo del extractor se fija exclusivamente en `dev` antes de abrir los conjuntos `test`.
- **Sellado criptográfico previo:** antes de ejecutar la evaluación final se genera `resultados/v07/LOCK_V07.json` con los SHA-256 de todo el código fuente (`alana07/Cargo.toml`, `alana07/src/*.rs`), `PROTOCOLO_07.md`, `Alana07.lean`, `datos_v07/DATASETS_SHA256.json` y el manifiesto bAbI (`84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c`).

## 4. Batería de 4 benchmarks y comparación factorial (6 sistemas)
1. **Suite 1 — 48 Pares Adversariales de Intercambio de Orden (exactos de `prueba.rs`) + 12 controles positivos:** contraste directo con el techo `0/48` pares completos de ALANA 0.6.
2. **Suite 2 — Benchmark Reservado de Español Natural (`n = 600` historias emparejadas / `1,200` consultas en 2 dominios inéditos):**
   - Pares *debe-cambiar* (intercambio de orden presente/histórico, transporte multi-salto + soltado, traspasos 3-argumentos, revocaciones, correcciones retroactivas) y pares de control *debe-preservar* (distractores, negaciones no aplicables, afirmaciones modales no destructivas, consultas sin respuesta).
   - Escalado de distractores de `128`, `512`, `2,048` y `8,192` tokens para auditar latencia plana $O(1)$ por turno (`µs/turno`) y número acotado de operaciones de lectura/escritura por turno.
3. **Suite 3 — Duda Activa y Recuperación de Predicados Inéditos:** verbos españoles inéditos retenidos y ablación uno-a-uno de los 13 predicados de bAbI, comparando `(a) Ignorar desconocido`, `(b) Abstención total`, `(c) Comité unánime` y `(d) Aclaración activa en 1–2 turnos`.
4. **Suite 4 — Estándar Inglés `bAbI` QA1 / QA2 / QA3 (`3,000` preguntas oficiales de test)** sobre el motor unificado en Rust.

### Sistemas en comparación factorial (con 2,000 remuestreos *bootstrap* agrupados por historia e IC 95 %)
1. `Recency-Entity` (control simple de recencia por entidad).
2. `Lexical-Search` (control BM25 / solapamiento léxico por oración).
3. `ALANA 0.6` (referencia verificada `0/48` en pares de orden).
4. `ALANA 0.7-OracleEvents` (motor de estado con eventos oro — aísla memoria de análisis NL).
5. `ALANA 0.7-FreeText` (sistema completo extremo a extremo `0 FLOPs` sobre español crudo inédito).
6. `ALANA 0.7-NoCommittee` (ablación sin comité de hipótesis ni duda activa).

## 5. Verificación formal en Lean 4.36.0 (`Alana07.lean` + `verificar_lean07.py`)
Cero Mathlib, `0 sorryAx`, 8 teoremas certificados (`stateDistinguishesOrderSwapNow`, `stateDistinguishesOrderSwapFirst`, `strictO1TurnWork`, `carryFollowPropagates`, `dropFreezeDetaches`, `negationPreservesHistory`, `committeeConditionalSoundness`, `incompleteSearchGuard`) y 3 controles negativos rechazados por el verificador.
