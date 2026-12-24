# Protocolo Experimental Sellado — ALANA 0.10
**Álgebra Componible de 6 Micro-Operaciones (`0 FLOPs`, $O(1)$) + Síntesis Autónoma de Programas desde Consecuencias Q&A + Aritmética Entera con Signo (`i64`) + Simulación Contrafactual Acotada ($D \le 4$) + Detección Automática de Contradicciones**

## 1. Objetivo científico (ataque directo a la Limitación #3)
Resolver de raíz la **Limitación #3** de las versiones previas (`ALANA 0.7 / 0.8`), cuyo motor de mundo con 8 operaciones fijas no podía representar operaciones compuestas como el **intercambio atómico simultáneo de dos objetos** (contraejemplo explícito de `Dictamen.md`), la **compra con conservación simultánea de dinero y cambio de propiedad**, la **distinción entre propietario legal y portador físico (`prestar`/`devolver`)**, la **aritmética entera con signo**, ni la **simulación contrafactual multi-paso sin mutación del estado real**:

1. **Álgebra Componible de 6 Micro-Operaciones (`alana10/src/algebra.rs`, `0 FLOPs`, estrictamente $O(1)$):**
   Sustituir las operaciones fijas por 6 primitivas componibles con cotas estrictas en tiempo de compilación (`MAX_PROG_LEN = 4`, `MAX_LINKS = 16`, `MAX_HISTORY = 16`, `MAX_HYPOTHESES = 8`, `MAX_SIM_DEPTH = 4`, `MAX_CONTRADICTIONS = 16`):
   - `Bind(Slot, RelId, SlotRef)`: escritura relacional con lecturas atómicas del lado derecho desde una instantánea previa al paso (`SnapshotRel`) para evitar sobrescritura en intercambios simultáneos.
   - `Unbind(Slot, RelId)`: revocación conservando procedencia histórica completa.
   - `Link(Slot, Slot)`: enlace portador–seguidor ($\le 16$) con propagación de ubicación.
   - `Unlink(Slot, Slot)`: desenlace preservando la ubicación del objeto solo cuando existe enlace activo.
   - `AddInt(Slot, AttrId, DeltaExpr)`: aritmética entera exacta `i64` (`+amt`, `-amt`, `+1`, `-1`) sobre atributos numéricos (`saldo`, `stock`, `edad`, `hora`).
   - `Guard(Cond)`: verificación transaccional de precondiciones (`IntGe`, `HasRel`, `NotSameLocationConflict`, `Both`); cualquier fallo aborta el paso completo, preserva intacto el estado consistente previo y registra una alerta estructurada `ContradictionAlert`.

2. **Síntesis Autónoma de Programas Discretos desde Consecuencias Q&A (`alana10/src/synthesizer.rs`, `0 FLOPs`):**
   - **Regla científica estricta:** el sintetizador **NUNCA** recibe anotaciones de operación ni identificadores de frases de apoyo. Recibe únicamente historias multi-turno en español + respuestas Q&A y busca sobre la gramática tipada por aridad (`len = 0..=4`) usando **evaluación indexada por episodio** ($O(1)$ por historia no afectada) y desempate MDL por longitud mínima.
   - Debe redescubrir de forma completamente autónoma los micro-programas ejecutables de `comprar`, `intercambiar`, `prestar`, `devolver`, `gastar`, `pagar`, `consumir`, `cobrar`, `ingresar`, `reabastecer`, `transferir`, `entregar`, `ir`, `coger`, `soltar`, `tiene` y `está`.
   - **Duda Activa sobre Programas (`ProgramCommittee`):** ante verbos compuestos inéditos en prueba (`adquirió`, `permutó`, `desembolsó`, `reembolsó`), mantiene hasta `MAX_HYPOTHESES = 8` programas candidatos generados por aridad, responde únicamente bajo consenso unánime (`0` errores) y formula una pregunta aclaratoria mínima en español que identifica el micro-programa exacto en `1–2` turnos. Incorpora además la Compuerta de Relevancia de Entidades $O(1)$ para filtrar distractores irrelevantes.

3. **Simulador Contrafactual Multi-Paso No Mutante (`alana10/src/simulator.rs`, `0 FLOPs`, profundidad $D \le 4$):**
   - Clona estrictamente $O(1)$ solo el subconjunto acotado de entidades afectadas (`extract_bounded_slice`), ejecuta `1..=4` acciones hipotéticas recibiendo `&WorldState10` de forma inmutable (garantía en tiempo de compilación de cero mutación del estado real) y responde consultas de factibilidad (1 paso) y planificación condicional *what-if* (2–4 pasos) con margen/déficit exacto y citas de turno.

4. **Extractor LOBO Puro en Enteros (`alana10/src/extractor10.rs`, `0 FLOPs`, cero fuga):**
   - Bosques de decisión *oblivious* en enteros (`RoleTagger10` de 10 roles y `QuestionParser10` de 9 tipos de consulta), entrenados estrictamente sobre el conjunto `TRAIN` (entidades y familias de paráfrasis `TrainA`) sin codificar vocabulario exclusivo del conjunto reservado `TestB`.

## 2. Conjuntos de evaluación sellados y controles anti-fuga
- **Disyunción verificada:** `verify_disjoint_pools_10()` certifica intersección vacía entre `TRAIN`, `DEV`, `TEST_A` y `TEST_B` en personas, objetos, lugares y almacenes.
- **Familias de paráfrasis disjuntas:** `TrainA` (entrenamiento) vs `TestB` (evaluación reservada con adverbiales inéditos, clíticos dativos `le`, inversiones de orden `compra a A2 el I1`, `intercambia con A2 el I1 por el I2` y sustantivos interrogativos inéditos como `propietario`, `titular`, `efectivo`, `existencias`, `inconsistencia`).
- **4 Suites bloqueadas (`resultados/v10/resultados_v10.json`):**
  1. **Suite 1 (`400` pares / `800` consultas):** `comprar`, `intercambiar`, `prestar+devolver`, aritmética multi-paso y transporte/soltar clásico; comparación de `Recency-Entity`, `Lexical-Search`, `ALANA-0.8-FixedOps`, `ALANA-0.10-OracleEvents` y `ALANA-0.10-FreeText` con `2,000` *bootstraps* pareados agrupados por par de historias (IC 95 %).
  2. **Suite 2 (`200` casos):** `80` factibilidad 1 paso + `60` *what-if* 2 pasos (verificando no-mutación real y margen/déficit exacto) + `30` contradicciones reales (`InsufficientFunds`, `InsufficientStock`, `OwnershipMismatch`, `HolderMismatch`) + `30` controles válidos (midiendo recuerdo de detección, preservación de estado y tasa de falsas alarmas).
  3. **Suite 3 (`4` verbos compuestos inéditos × `20` historias = `80` historias):** `adquirió`, `permutó`, `desembolsó`, `reembolsó`, comparando `Ignore`, `ProgramCommittee` pre-aclaración (`0` errores) y recuperación exacta tras `1–2` turnos aclaratorios.
  4. **Suite 4 (escalado $O(1)$ de `128 → 512 → 2,048 → 4,096` tokens):** 24 pares compuestos (48 historias + 48 simulaciones contrafactuales 2 pasos) rellenados con distractores de verbos inéditos; medición de exactitud, `max_ops`, `µs/turno` y `µs/simulación`.

## 3. Sellado criptográfico previo y verificación formal Lean 4.36.0
- **Sellado SHA-256 obligatorio:** `alana10 lock` fija los SHA-256 de 13 archivos (`alana10/Cargo.toml`, todos los `alana10/src/*.rs`, `PROTOCOLO_10.md`, `Alana10.lean`, `verificar_lean10.py`) en `resultados/v10/LOCK_V10.json`. `alana10 run-all` aborta si existe cualquier deriva (`0 drift`).
- **Verificación formal autónoma en Lean 4.36.0 (`Alana10.lean` + `verificar_lean10.py`, `0 Mathlib`, `0 sorryAx`, `3/3` controles negativos rechazados):**
  1. `Alana10.purchaseConservesTotalMoney` (+ `Alana10.guardedPurchaseConservesTotalMoney`)
  2. `Alana10.guardedPurchaseNonNegative`
  3. `Alana10.atomicSwapInvolution`
  4. `Alana10.simulatorNonMutating`
  5. `Alana10.contradictionGuardPreservesState`
  6. `Alana10.programCommitteeSoundness`
  7. `Alana10.microOpEngineLinearWork`
