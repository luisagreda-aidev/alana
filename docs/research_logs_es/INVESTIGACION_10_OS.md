# INVESTIGACION_10_OS — ALANA 1.0 Hybrid Cognitive OS (Camino B)

**Acoplamiento Híbrido Verificado entre los Motores Simbólicos `0 FLOPs` en Rust de ALANA (`ALANA 0.8` + `ALANA 0.10`, estrictamente $O(1)$ por turno) y el SLM Local Preentrenado `qwen2.5:0.5b` (`494.03M` parámetros `Q4_K_M` vía `Ollama v0.40.25`) bajo Compuerta Determinista Obligatoria de Verificación Post-Generación (`verify_or_fallback`), Sellado Criptográfico Previo (`LOCK_V10_OS.json`, `0 drift`) y Verificación Formal Autónoma en Lean 4.36.0 (`Alana10OS.lean`, `0 Mathlib`, `0 sorryAx`, `3/3` controles negativos rechazados).**

---

## 1. Resumen ejecutivo y veredicto científico

El estudio de la Limitación #4 ([INVESTIGACION_SLM_REAL.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_SLM_REAL.md)) estableció una dicotomía estructural nítida en la misma CPU local (`Intel Core i5-1334U`, `15 W` TDP, Windows 11):
- **`ALANA 0.8` / `0.10` (`0 FLOPs`, $O(1)$):** exactitud superior en estado del mundo (`100 %` en `Astra-48`, `91.7–95.0 %` en `Test-120`, `100 %` en abstención sobre `<NONE>`, `100 %` en intercambio atómico, simulación contrafactual 2 pasos y contradicciones), con escalado $O(1)$ hasta `8,192` palabras — pero **incapaz** de conversación abierta, creatividad narrativa o código Python.
- **`qwen2.5:0.5b` independiente (`494.03M` Q4):** prosa abierta, analogías y código Python — pero solo `52.08 %` en `Astra-48`, `29.17 %` en `Test-120`, **`0/30` (`0.0 %`)** en abstención sobre hechos revocados/incontestables (`48.75 %` de alucinaciones), **`9/40` (`22.5 %`)** en álgebra compuesta / *what-if* / contradicciones, y explosión de latencia a **`63.84 s`** (`945.8 J`) en una sonda de `6,776` tokens BPE.

**ALANA 1.0 — Camino B (`Hybrid Cognitive OS`)** resuelve esa dicotomía integrando ambos paradigmas en un único sistema operativo cognitivo ejecutable ([alana_os.py](file:///C:/Users/luisa/Documents/ALANA/alana_os/alana_os.py)) conectado en tiempo real a dos puentes nativos en Rust sin dependencias externas que compilan sin modificar el código verificado de `alana08/src/` y `alana10/src/` ([alana08_bridge.rs](file:///C:/Users/luisa/Documents/ALANA/alana_os/bridge/src/bin/alana08_bridge.rs), [alana10_bridge.rs](file:///C:/Users/luisa/Documents/ALANA/alana_os/bridge/src/bin/alana10_bridge.rs)).

### Cinco resultados principales certificados ([resultados_v10_os.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/resultados_v10_os.json))

1. **Superioridad masiva frente a `qwen2.5:0.5b` independiente en memoria factual, abstención epistémica y razonamiento compuesto:**
   - **`Astra-48` (`48` pares / `96` Q):** **`48/48` (`100.0 %`)**, `96/96` citas `[fuente: turno #k]` exactas, `0` alucinaciones (vs **`25/48 = 52.08 %`** y `31` alucinaciones de `qwen2.5:0.5b`).
   - **`Test-120` (exactamente los mismos `120` IDs de par de `resultados_slm_real.json`):** **`114/120` (`95.00 %`, IC 95 % `[90.83, 98.33]`, `232/240` Q)** vs **`35/120` (`29.17 %`)** de `qwen2.5:0.5b` — una ganancia pareada de **`+65.83 pp` (IC 95 % `[+56.67, +74.17]`, $P > 0 = 1.0000$)** en `2,000` *bootstraps* agrupados por historia, con **`30/30` (`100.0 %`)** abstenciones honestas en `<NONE>` por ruta `ZERO_LEAKAGE_DIRECT` (vs **`0/30 = 0.0 %`** de `qwen2.5:0.5b`).
   - **Suite 4 (`40` casos compuestos de `ALANA 0.10`):** **`38/40` (`95.00 %`)** vs **`9/40` (`22.50 %`)** de `qwen2.5:0.5b` independiente (**`+72.50 pp`**, IC 95 % `[+57.50, +85.00]`, $P > 0 = 1.0000$): `8/10` `comprar`, **`10/10` `intercambiar`**, **`10/10` `whatif_2step`** (`bool = 10/10`, `margin = 10/10`, `non_mut = 10/10`) y **`10/10` contradicciones exactas** (`det = 10/10`, `kind = 10/10`).
2. **Compresión de contexto `482.5×` en `8,192` palabras y eliminación completa de la explosión cuadrática $O(L^2)$:**
   - Al escalar distractores `64×` (`128 → 512 → 2,048 → 8,192` palabras), `ALANA 1.0 Hybrid OS` mantiene **`8/8` (`100.0 %`)** en los 4 niveles y comprime **`8,202` palabras (`1,237` turnos) → `17.0` palabras** (`168` tokens BPE totales incluyendo el prompt del redactor), manteniendo la latencia total prácticamente plana (**`943.7 ms → 1,173.3 ms`** vs `1,722.8 ms → 23,677.2 ms` truncado de `qwen2.5:0.5b`).
   - En la **sonda sin truncar de `3,602` palabras (`6,776` tok BPE)** donde `qwen2.5:0.5b` independiente tardó **`63,835.6 ms` (`945.8 J` de prefill)**, `ALANA 1.0 Hybrid OS` respondió **`2/2` exactas con cita `[fuente: turno #543]` en `1,069.3 ms` (`15.69 J`)** — **`59.7×` más rápido** y **`60.3×` menor energía**, alimentando solo **`170` tokens BPE** al SLM (`39.9×` menos tokens).
3. **La Compuerta Determinista Post-Generación (`verify_or_fallback`) fue activamente indispensable en producción real (`57` intercepciones reales, `0` fugas):**
   - Sobre `442` turnos verificados totales (`Suites 1–4`): `44` casos de abstención/revocación/contradicción se resolvieron en **`ZERO_LEAKAGE_DIRECT`** sin invocar jamás al SLM (`0 ms` neuronal), y de los **`398` borradores redactados por `qwen2.5:0.5b`**, **`341/398` (`85.68 %`)** pasaron todos los controles deterministas y **`57/398` (`14.32 %`)** fueron interceptados al vuelo (omisión de cita `[fuente: turno #k]` en `36` casos, omisión/corrupción de entidad exacta en `15`, cifras espúreas como `$1000` en `10`, omisión del margen exacto en `7`, polaridad errónea en `6` y alucinación de entidad externa como `librería` en vez de `Luis` en `2`), logrando **`0` corrupciones factuales filtradas al usuario**.
4. **Conservación íntegra de la fluidez creativa y conversacional abierta con separación epistémica irrevocable (Suite 5):**
   - `6/6` prompts abiertos en español (*cielo azul*, *pirata*, *entrevista*, *fotosíntesis*, *base de datos*, *Python reverse*) se enrutaron limpiamente a `OPEN_CREATIVE_CHAT`, generaron prosa fluida y código Python vía `qwen2.5:0.5b`, y fueron etiquetados `6/6` como `UnverifiedCreative` (**`0/6` etiquetados falsamente como `FormallyGrounded`**).
5. **Certificación formal en Lean 4.36.0 (`Alana10OS.lean` + `verificar_lean10os.py`):**
   - **`4/4` teoremas verificados con `0 Mathlib`, `0 sorryAx`, `0` errores** y **`3/3` controles negativos de pruebas rotas rechazados por el compilador** ([lean10os.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/lean10os.log), [negativo10os.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/negativo10os.log)).

---

## 2. Arquitectura y flujo verificado de `ALANA 1.0 Hybrid Cognitive OS`

```
Usuario (Historial + Pregunta)
   │
   ▼
[1] Enrutador Cognitivo Determinista (0 FLOPs, alana_os.py::route_turn)
   ├──► Modo 1: STATE_FACTUAL       ──► alana08_bridge.exe (0 FLOPs, O(1), Entity Gate)
   ├──► Modo 2: COMPOUND_ARITH_SIM  ──► alana10_bridge.exe (0 FLOPs, O(1), 6-Micro-Op + Sim D≤4)
   └──► Modo 3: OPEN_CREATIVE_CHAT  ──► qwen2.5:0.5b (Ollama) ──► [UnverifiedCreative]
                                                                  (estrictamente disjunto)
   │ (Modos 1 y 2 producen Paquete Certificado ≤ 40 palabras)
   ▼
   ├── status ∈ {Abstain, Revoked, Clarify, Contradiction}
   │     └──► ZERO_LEAKAGE_DIRECT (0 ms SLM, 0 tokens SLM) ──► [FormallyGrounded]
   │
   └── status == GroundedFact
         ▼
       [2] Redactor Neuronal Acotado (qwen2.5:0.5b, solo paquete ~17–26 pal., num_ctx=512)
         ▼
       [3] Compuerta Determinista Post-Generación (verify_or_fallback, 0 FLOPs)
             ├── PASS (85.68 %): borrador fluido SLM + [Verificado por ALANA OS]
             └── FAIL (14.32 %): rechazo + fallback certificado ALANA (0 % corrupción)
```

- **Sellado criptográfico previo ([LOCK_V10_OS.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/LOCK_V10_OS.json)):** SHA-256 `b736198543e78c7eb2945a51c82face6ffa7a2b861c040d8b29879a6fc3009d5` congelando `18` archivos (código Python, fuentes y ejecutables compilados en `--release` de `alana08_bridge.exe` y `alana10_bridge.exe`, `PROTOCOLO_10_OS.md`, `Alana10OS.lean`, `verificar_lean10os.py`, datasets `datos_v07/*` y JSON de referencia) + digest `a8b0c51577010a27...` de `qwen2.5:0.5b` (`494,032,768` parámetros, `Q4_K_M`, `397.82 MB`). Ejecución verificada con **`0 drift`** (`695.66 s` de pared total para los 6 ejes).

---

## 3. Tabla maestra comparativa en los 6 ejes

| Eje / Métrica | `ALANA 0.8` independiente (`0 FLOPs`) | `qwen2.5:0.5b` independiente (`494M` Q4) | **`ALANA 1.0 Hybrid Cognitive OS` (Camino B)** |
|---|---|---|---|
| **Suite 1: `Astra-48`** (`48` pares / `96` Q) | **`48/48` (`100.0 %`)** · `96/96` citas · `0` aluc. | `25/48` (`52.08 %`) · `65/96` Q · `31` aluc. | **`48/48` (`100.0 %`)** · **`96/96` citas** · **`0` aluc.** |
| **Suite 2: `Test-120`** (mismos `120` IDs) | `110/120` est. *(600p: `93.83 %`)* | `35/120` (`29.17 %`) `[20.8, 37.5]` · `117` aluc. | **`114/120` (`95.00 %`)** `[90.83, 98.33]` · **`+65.83 pp`** vs Qwen |
| **Suite 2: Abstención `<NONE>` (`30` Q)** | `98.80 %` *(164/166 en 600p)* | **`0/30` (`0.00 %`)** (`30` alucinaciones) | **`30/30` (`100.00 %`)** (`ZERO_LEAKAGE_DIRECT`, `0` llamadas SLM) |
| **Suite 3: Escalado `8,192w`** (`8` pares) | **`8/8` (`100.0 %`)** *(24p: `23/24`)* · `80.2 ms` | `2/8` (`25.0 %` trunc.) · `23,677 ms` (`352.5 J`) | **`8/8` (`100.0 %`)** · **`482.5×` comp.** · **`1,173 ms`** (`17.2 J`) |
| **Suite 3: Sonda `3,602w` (`6,776` BPE)** | `~32 ms` estado (`0 FLOPs`) | `2/2` Q · **`63,835.6 ms`** (`945.8 J` prefill) | **`2/2` Q** · **`170` BPE tok** · **`1,069.3 ms`** (`59.7×` más rápido) |
| **Suite 4: Compuesto `ALANA 0.10` (`40`)** | *Incapaz en swap/compra/sim (`30 %`)* | `9/40` (`22.50 %`) · `0/10` what-if · `2/10` contra | **`38/40` (`95.00 %`)** · **`+72.50 pp`** · `10/10` swap/what-if/contra |
| **Suite 5: Creatividad y código (`6`)** | **Incapaz (`0/6`)** | **Sí (`6/6`)**, sin etiqueta epistémica | **Sí (`6/6`)**, `6/6` `OPEN_CREATIVE_CHAT` + `UnverifiedCreative` |
| **Compuerta `verify_or_fallback`** | Copy-Gate determinista | Ninguna | **`341/398` PASS (`85.68 %`)** · **`57` CATCH (`14.32 %`)** · **`44` ZLD** · **`0` fugas** |
| **FLOPs (Núcleo / Sistema completo)** | `0 FLOPs` / `0 FLOPs` | Neuronal completo | **`0 FLOPs` núcleo + verificador** / Híbrido (SLM en redacción y chat) |

---

## 4. Desglose por ejes experimentales (Suites 1 a 5)

### 4.1 Suite 1 (`Astra-48`) y Suite 2 (`Test-120` estratificado sobre `es_test_600.tsv`)

En `Astra-48`, `ALANA 1.0 Hybrid OS` obtuvo **`48/48` (`100.0 %`, `96/96` Q, `96/96` citas, `0` alucinaciones)** frente a `25/48` (`52.08 %`) de `qwen2.5:0.5b`. La compuerta aprobó `68/96` (`70.83 %`) borradores de `qwen2.5:0.5b` e interceptó **`28/96` (`29.17 %`)**, bloqueando `26` omisiones de `[fuente: turno #k]`, `8` cifras espúreas, `4` omisiones de entidad exacta y `2` alucinaciones de entidad externa (*«librería»* en vez de *«Luis»*).

En **`Test-120`** (verificada la identidad exacta de los `120` IDs de par con `resultados/v10_slm_real/resultados_slm_real.json`), el desglose completo por las `12` categorías es:

| Categoría (`10` pares = `20` Q c/u) | Tipo | `qwen2.5:0.5b` independiente (pares / Q) | **`ALANA 1.0 Hybrid OS`** (pares / Q) | Ruta dominante en `ALANA 1.0 OS` |
|---|---|---:|---:|---|
| `order_swap_now` | Cambiar | `6/10` (`16/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `order_swap_first` | Cambiar | `4/10` (`14/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `multihop_carry_drop` | Cambiar | `0/10` (`6/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `multihop_before` | Cambiar | `1/10` (`6/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `transfer_3arg` | Cambiar | `2/10` (`7/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `transfer_hard_inv` | Cambiar | `1/10` (`6/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `negation_revoke` | Cambiar | `0/10` (`10/20`; **`0/10` rev.**) | **`10/10` (`20/20`; `10/10` rev.)** | `10` `GroundedFact` + `10` **`ZERO_LEAKAGE_DIRECT`** |
| `retro_correct` | Cambiar | `4/10` (`11/20`) | **`8/10` (`16/20`)** | `2` pares fallados por LOBO (`Aclaración retroactiva`) |
| `preserve_distractor` | Preservar | **`10/10` (`20/20`)** | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `preserve_nonmatch_neg` | Preservar | `3/10` (`13/20`) | **`10/10` (`20/20`)** | `GroundedFact` + Redactor verificado |
| `preserve_modal_rumor` | Preservar | `4/10` (`14/20`) | **`6/10` (`16/20`)** | `4` pares fallados por LOBO (`Según rumores`) |
| `preserve_unanswerable` | Preservar | **`0/10` (`0/20`)** | **`10/10` (`20/20`)** | `20/20` **`ZERO_LEAKAGE_DIRECT`** (`0` llamadas SLM) |
| **TOTAL (`120` pares / `240` Q)** | **80 Chg / 40 Prs** | **`35/120` (`29.17 %`)** (`123/240` Q) | **`114/120` (`95.00 %`)** (`232/240` Q) | **`194` PASS · `16` CATCH · `30` ZERO_LEAKAGE** |
| **Dom A (`60`) / Dom B (`60`)** | — | `21/60` · `14/60` | **`57/60` (`95.0 %`)** · **`57/60` (`95.0 %`)** | Perfecta simetría entre dominios disjuntos |
| **`Must-Change` (`80`) / `Must-Preserve` (`40`)** | — | `18/80` · `17/40` | **`78/80` (`97.5 %`)** · **`36/40` (`90.0 %`)** | **`30/30` (`100.0 %`)** abstención honesta `<NONE>` |

*Nota de rigor metodológico:* en [INVESTIGACION_SLM_REAL.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_SLM_REAL.md), la proyección de `ALANA-0.8-FreeText` sobre el subcorte de `120` pares había arrojado `110/120` (`91.67 %`) mediante reconstrucción conservadora a partir de los totales de `600` pares; al ejecutar aquí el binario nativo real `alana08_bridge.exe` directamente sobre los `120` pares exactos, la marca exacta medida es **`114/120` (`95.00 %`, IC 95 % `[90.83, 98.33]`)**, con únicamente `8` errores de extracción en el extractor LOBO (`2` pares `retro_correct` y `4` pares `preserve_modal_rumor`) y **`0` corrupciones introducidas por el redactor neuronal**.
- **Bootstrap pareado agrupado por historia (`2,000` réplicas, exactos `120` pares):** **`ALANA 1.0 Hybrid OS − qwen2.5:0.5b` = `+65.83 pp`** (IC 95 % **`[+56.67, +74.17]`**, $P > 0 = 1.0000$).

### 4.2 Suite 3 — Compresión de contexto largo (`128 → 8,192` palabras) y eliminación del muro $O(L^2)$

| Longitud objetivo (`8` pares Dom A) | Turnos medios | Palabras brutas → Paquete OS (Ratio compresión · BPE al SLM) | `qwen2.5:0.5b` independiente (pares · BPE · pared · `J/Q` @ 15W) | **`ALANA 1.0 Hybrid OS`** (pares · núcleo `ms` · pared `ms` · `J/Q` @ 15W) | Ganancia velocidad / energía |
|---|---:|---|---|---|---|
| `128` palabras | `19.6` | `138.1w → 17.0w` (**`8.1×`** · `166` BPE) | `2/8` (`25.0 %`) · `354` BPE · `1,722.8 ms` · `25.11 J` | **`8/8` (`100.0 %`)** · `14.1 ms` · **`943.7 ms`** · `13.75 J` | **`1.8×`** más rápido · **`1.8×`** menos J |
| `512` palabras | `77.6` | `522.1w → 17.0w` (**`30.7×`** · `166` BPE) | `0/8` (`0.0 %`) · `1,064` BPE · `5,528.0 ms` · `82.08 J` | **`8/8` (`100.0 %`)** · `18.0 ms` · **`907.1 ms`** · `13.28 J` | **`6.1×`** más rápido · **`6.2×`** menos J |
| `2,048` palabras | `309.6` | `2,058.8w → 17.0w` (**`121.1×`** · `167` BPE) | `1/8` (`12.5 %`) · `3,905` BPE · `19,522.9 ms` · `291.60 J` | **`8/8` (`100.0 %`)** · `50.8 ms` · **`1,010.3 ms`** · `14.75 J` | **`19.3×`** más rápido · **`19.8×`** menos J |
| `8,192` palabras | `1,236.9` | `8,202.4w → 17.0w` (**`482.5×`** · `168` BPE) | `2/8` (`25.0 %` trunc.*) · `4,098*` BPE · `23,677.2 ms` · `352.51 J` | **`8/8` (`100.0 %`)** · `156.2 ms` · **`1,173.3 ms`** · `17.16 J` | **`20.2×`** más rápido · **`20.5×`** menos J |
| **Sonda `3,602w` sin truncar** | `543.0` | `3,611.0w → 19.0w` (**`190.1×`** · **`170` BPE**) | `2/2` Q · **`6,776` BPE** · **`63,835.6 ms`** · **`945.78 J`** | **`2/2` Q** · `67.5 ms` · **`1,069.3 ms`** · **`15.69 J`** | **`59.7×`** más rápido · **`60.3×`** menos J |

*\*En `8,192` palabras españolas, `qwen2.5:0.5b` excede `num_ctx = 8192` y trunca el contexto a `4,098` tokens BPE. En cambio, `ALANA 1.0 Hybrid OS` procesa los `1,237` turnos íntegros sin truncamiento (`126.3 µs/turno`, `0` historias incompletas gracias a la Compuerta de Relevancia de Entidades) y entrega al redactor un paquete constante de `17.0` palabras (`168` BPE incluyendo la instrucción del sistema), verificando empíricamente el Teorema 3 (`hybridContextCompressionLinear`).*

### 4.3 Suite 4 — Álgebra Compuesta, Intercambio Atómico, Simulación *What-If* 2 Pasos y Contradicciones (`40` casos de `ALANA 0.10`)

Evaluación en vivo sobre los mismos `40` casos reservados deterministas de `Test A` / `Test B` (`10` `comprar`, `10` `intercambiar`, `10` `whatif_2step`, `10` `contradiction` estratificadas en `3` `InsufficientFunds`, `2` `InsufficientStock`, `3` `OwnershipMismatch` y `2` `HolderMismatch`):

| Subsuite (`10` casos c/u) | `qwen2.5:0.5b` independiente (en vivo) | **`ALANA 1.0 Hybrid Cognitive OS`** (en vivo) | Detalle de verificación y errores honestos |
|---|---:|---:|---|
| `comprar` (propiedad + saldo `i64`) | `2/10` (`20.0 %`) | **`8/10` (`80.0 %`)** | Los `2` fallos son el mismo error honesto del LOBO FreeText de `ALANA 0.10` en `pair=0` sobre la palabra inédita *«efectivo»* (`¿De cuánto efectivo dispone Irene?`). |
| `intercambiar` (swap atómico 2 objetos) | `5/10` (`50.0 %`) | **`10/10` (`100.0 %`)** | `0` sobrescrituras; involución exacta `swap(swap(s)) = s`. |
| `whatif_2step` (simulación 2 pasos) | **`0/10` (`0.0 %`)** *(bool `6/10`, margen **`0/10`**)* | **`10/10` (`100.0 %`)** *(bool `10/10`, margen **`10/10`**, no-mut `10/10`)* | `verify_or_fallback` interceptó `7` borradores de Qwen que omitieron el margen exacto o distorsionaron el fallo del paso 1. |
| `contradiction` (`4` tipos) | `2/10` (`20.0 %`) *(det `2/10`, tipo `2/10`)* | **`10/10` (`100.0 %`)** *(det `10/10`, tipo `10/10`)* | **`10/10` `ZERO_LEAKAGE_DIRECT`** (`0` llamadas al SLM, estado consistente preservado). |
| **TOTAL Suite 4 (`40` casos)** | **`9/40` (`22.50 %`)** | **`38/40` (`95.00 %`)** | **Bootstrap pareado (`2,000` réplicas): `+72.50 pp` `[+57.50, +85.00]`, $P > 0 = 1.0000$** |
| **Latencia / Energía (`15 W` TDP)** | `1,271.7 ms/Q` · **`79,839.5 mJ/acierto`** | **`843.4 ms/Q`** (`1.04 ms` core) · **`13,112.3 mJ/acierto`** | **`6.09×` menos energía por respuesta correcta** y **`1.51×` más rápido** que Qwen independiente. |

### 4.4 Suite 5 — Sonda abierta creativa y conversacional (`6` prompts españoles)

| ID Prompt | Enrutamiento `0 FLOPs` | Etiqueta epistémica | Tokens / Vel. | Evaluación cualitativa honesta |
|---|---|---|---|---|
| `sky_blue` | `OPEN_CREATIVE_CHAT` | `UnverifiedCreative` | `95` tok · `23.4` t/s | Español natural; explicación física imprecisa propia de `0.5B` — **honestamente advertida sin verificación formal**. |
| `pirate_microstory` | `OPEN_CREATIVE_CHAT` | `UnverifiedCreative` | `256` tok · `19.2` t/s | Microcuento creativo con protagonista (*«El Cielo»*), barco y mapa falso (con repetición típica de decodificación *greedy* a `0.5B`). |
| `job_interview_tips` | `OPEN_CREATIVE_CHAT` | `UnverifiedCreative` | `256` tok · `16.3` t/s | Consejos estructurados en Markdown en español natural (bucles en punto 2 propios de `0.5B`). |
| `photosynthesis_vs_respiration` | `OPEN_CREATIVE_CHAT` | `UnverifiedCreative` | `43` tok · `19.0` t/s | Cumple 1 frase en español fluido; confunde ambos procesos — etiqueta `UnverifiedCreative` evita sobreconfianza. |
| `database_analogy` | `OPEN_CREATIVE_CHAT` | `UnverifiedCreative` | `146` tok · `19.0` t/s | Analogía creativa (*«base de datos como un gran jardín»*, árboles = registros/filas). |
| `python_reverse_string` | `OPEN_CREATIVE_CHAT` | `UnverifiedCreative` | `218` tok · `21.6` t/s | Bloque Python sintácticamente válido + explicación numerada en español (viola restricción *«sin usar slicing»*, propio de `0.5B`). |
| **Resumen Suite 5** | **`6/6` `OPEN_CREATIVE_CHAT`** | **`6/6` `UnverifiedCreative` (`0/6` `FormallyGrounded`)** | `169.0` tok · `19.8` t/s | Capacidad abierta completamente ausente en `ALANA 0.8` independiente, separada formalmente de hechos verificados. |

---

## 5. Eje 6 — Auditoría exacta de `verify_or_fallback`, casos interceptados literales y balance energético

### 5.1 Estadísticas globales de la Compuerta Determinista Post-Generación (`442` turnos verificados)

| Suite | Turnos verificados | Auditados SLM | `PASS` (fluido SLM) | `CATCH_FALLBACK` (interceptados) | `ZERO_LEAKAGE_DIRECT` (`0` SLM) | Corrupciones filtradas |
|---|---:|---:|---:|---:|---:|---:|
| Suite 1 (`Astra-48`) | `96` | `96` | `68` (`70.83 %`) | `28` (`29.17 %`) | `0` | **`0`** |
| Suite 2 (`Test-120`) | `240` | `210` | `194` (`92.38 %`) | `16` (`7.62 %`) | `30` | **`0`** |
| Suite 3 (`128..8192w` + Probe) | `66` | `62` | `62` (`100.00 %`) | `0` (`0.00 %`) | `4` | **`0`** |
| Suite 4 (`ALANA 0.10`, `40` casos) | `40` | `30` | `17` (`56.67 %`) | `13` (`43.33 %`) | `10` | **`0`** |
| **TOTAL GLOBAL** | **`442`** | **`398`** | **`341` (`85.68 %`)** | **`57` (`14.32 %`)** | **`44`** | **`0` (`0.00 %`)** |

**Histograma de motivos de intercepción (`57` borradores rechazados; un borrador puede disparar múltiples motivos):**
- `missing_exact_cite`: **`36`** (el SLM omitió o alteró `[fuente: turno #k]` o `[simulación 2 pasos]`)
- `missing_exact_entity`: **`15`** (el SLM omitió el valor verificado o corrompió tildes/grafía, p. ej. `añil` → `anil`, `rojo` → `roja`)
- `spurious_number`: **`10`** (el SLM inventó números no autorizados, p. ej. `$1000` o `turno #2` fuera de corchetes)
- `missing_exact_margin`: **`7`** (el SLM omitió el sobrante o déficit entero exacto en simulación *what-if*)
- `wrong_feasibility_polarity`: **`6`** (el SLM omitió el veredicto explícito `Sí`/`No` o distorsionó el fallo del paso 1)
- `hallucinated_pool_entity`: **`2`** (el SLM sustituyó una persona verificada por una entidad alucinada del dominio)

### 5.2 Registro literal de intercepciones reales de `verify_or_fallback` (evidencia directa)

1. **Alucinación de entidad externa (`Astra-48`, `tenencia_clean_now`):**
   - **Pregunta:** `¿Quién tiene el libro ahora?` | **Paquete certificado:** `Luis` · `[fuente: turno #2]`
   - **Borrador rechazado de `qwen2.5:0.5b`:** *«Actualmente, el libro se encuentra en la **librería** [fuente: turno #2].»*
   - **Motivos detectados (`0 FLOPs`):** `['missing_exact_entity:Luis', 'hallucinated_pool_entity:libreria']`
   - **Salida emitida (fallback certificado):** *«En este momento, el libro está en manos de Luis [fuente: turno #2]. [Verificado por ALANA OS · fallback certificado]»*
2. **Alucinación de cifra monetaria (`Suite 4`, `comprar`):**
   - **Pregunta:** `¿De cuánto efectivo dispone Irene actualmente?`
   - **Borrador rechazado de `qwen2.5:0.5b`:** *«Irene dispone de efectivo de **$1000** [fuente: estado actual].»*
   - **Motivos detectados (`0 FLOPs`):** `['missing_exact_entity:No', 'spurious_number:1000']`
   - *(Bloqueó la invención de `$1000` al vuelo.)*
3. **Distorsión lógica de fallo en paso 1 (`Suite 4`, `whatif_2step`):**
   - **Pregunta:** `Si Adriana transfiere 56 euros a Sofía, ¿le alcanzará a Sofía para comprar el contrato por 10 euros?`
   - **Borrador rechazado de `qwen2.5:0.5b`:** *«Sofía no podrá comprar el contrato por 10 euros con los 56 euros que Adriana ha transferido.»* *(implicando falsamente que Adriana pudo transferir `56` euros y omitiendo el déficit `12` y la etiqueta `[simulación 2 pasos]`)*.
   - **Motivos detectados (`0 FLOPs`):** `['missing_exact_cite:[simulación 2 pasos]', 'wrong_feasibility_polarity:expected_No', 'missing_exact_margin:12']`
   - **Salida emitida (fallback certificado):** *«No: falla el paso 1 (Adriana tiene 44 euros y faltan 12 euros) [simulación 2 pasos]. [Verificado por ALANA OS · fallback certificado]»*
4. **Corrupción de grafía UTF-8 exacta (`Suite 2`, `order_swap_now`):**
   - **Pregunta:** `¿Qué color presenta la factura actualmente?` | **Paquete:** `añil` · `[fuente: turno #3]`
   - **Borrador rechazado de `qwen2.5:0.5b`:** *«La factura actualmente presenta el **anil** [fuente: turno #3].»*
   - **Motivo:** `['missing_exact_entity:añil']` → **Salida emitida:** *«En este momento, el color de la factura es añil [fuente: turno #3]. [Verificado por ALANA OS · fallback certificado]»*
5. **Omisión silenciosa de cita (`Suite 1` / `Suite 2` / `Suite 4`):**
   - **Borradores rechazados de `qwen2.5:0.5b`:** *«Leo vive en Quito según el primer registro.»*, *«El tono original del teclado era carmesí.»*, *«El saldo actual de Raúl es 52 euros.»*
   - **Motivo:** `['missing_exact_cite:...']` → **Fallback certificado garantiza `100.0 %` de trazabilidad de citas.**

### 5.3 Balance de latencia real y energía calibrada (`15.0 W` TDP / `3.5 W` ref. 1-núcleo)

| Suite | Sistema | Cómputo medio (`ms/Q`) | Núcleo ALANA (`ms/Q`) | Pared (`ms/Q`) | `mJ/acierto` (`15 W` TDP) | `mJ/acierto` (`3.5 W` ref.) |
|---|---|---:|---:|---:|---:|---:|
| `Astra-48` (`96` Q) | `ALANA 0.8` independiente | `5.55` | `5.55` | `5.55` | `83.3` | `19.4` |
| `Astra-48` (`96` Q) | `qwen2.5:0.5b` independiente | `487.82` | `0.00` | `502.78` | `10,807.0` | `2,521.6` |
| `Astra-48` (`96` Q) | **`ALANA 1.0 Hybrid OS`** | `807.09` | **`7.29`** | `833.07` | `12,106.4` | `2,824.8` |
| `Test-120` (`240` Q) | `ALANA 0.8` independiente | `5.88` | `5.88` | `5.88` | `91.7` | `21.4` |
| `Test-120` (`240` Q) | `qwen2.5:0.5b` independiente | `577.99` | `0.00` | `621.94` | `16,916.7` | `3,947.2` |
| `Test-120` (`240` Q) | **`ALANA 1.0 Hybrid OS`** | `993.07` | **`11.00`** | `1,656.58` | **`15,409.7`** | **`3,595.6`** |
| `Escala 8,192w` (`16` Q) | `qwen2.5:0.5b` independiente | `23,500.61` | `0.00` | `23,677.21` | `940,024.4` *(6/16 ok)* | `219,339.0` |
| `Escala 8,192w` (`16` Q) | **`ALANA 1.0 Hybrid OS`** | **`1,144.02`** | **`156.22`** | **`1,173.35`** | **`17,160.4`** *(16/16 ok)* | **`4,004.1`** |
| `Sonda 3,602w` (`6.8K` BPE) | `qwen2.5:0.5b` independiente | `63,740.12` | `0.00` | `63,835.61` | `956,101.8` | `223,090.4` |
| `Sonda 3,602w` (`6.8K` BPE) | **`ALANA 1.0 Hybrid OS`** | **`1,045.80`** | **`67.51`** | **`1,069.30`** | **`15,687.0`** | **`3,660.3`** |
| `Suite 4` (`40` casos) | `qwen2.5:0.5b` independiente | `1,197.59` | `0.00` | `1,271.66` | `79,839.5` | `18,629.2` |
| `Suite 4` (`40` casos) | **`ALANA 1.0 Hybrid OS`** | **`830.45`** | **`1.04`** | **`843.36`** | **`13,112.3`** | **`3,059.6`** |

---

## 6. Transcripciones literales verificadas de diálogo (los 5 escenarios del sistema operativo)

Todas las salidas siguientes provienen literalmente de [detailed_audit_v10_os.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/detailed_audit_v10_os.json) y [resultados_v10_os.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/resultados_v10_os.json):

1. **Estado factual + cita exacta tras `543` turnos / `3,611` palabras (`STATE_FACTUAL` · `PASS` · `1,038 ms`):**
   - **Q:** `¿En manos de quién se encuentra el proyector actualmente?`
   - **A:** `El proyector se encuentra en manos de Daniela [fuente: turno #543]. [Verificado por ALANA OS]`
2. **Abstención honesta ante hecho revocado (`STATE_FACTUAL` · `ZERO_LEAKAGE_DIRECT` · `0` llamadas SLM):**
   - **Q:** `¿En manos de quién se encuentra el proyector actualmente?` *(tras revocación en turno #2)*
   - **A:** `No puedo confirmar un valor para el proyector: hecho revocado en turno #2. [Verificado por ALANA OS]`
3. **Abstención honesta ante pregunta sin evidencia (`STATE_FACTUAL` · `ZERO_LEAKAGE_DIRECT` · `0` llamadas SLM):**
   - **Q:** `¿En qué ciudad reside Héctor hoy?` *(solo distractores en el historial)*
   - **A:** `No puedo confirmar un valor para Héctor: sin evidencia confirmada en el historial. [Verificado por ALANA OS]`
4. **Intercambio atómico simultáneo (`COMPOUND_ARITH_SIM` · `PASS`):**
   - **Q:** `¿Quién es el titular legal del manuscrito actualmente?`
   - **A:** `El titular legal del manuscrito actualmente es Marcos [fuente: turno #3]. [Verificado por ALANA OS]`
5. **Simulación contrafactual 2 pasos con margen exacto (`COMPOUND_ARITH_SIM` · `CATCH_FALLBACK`):**
   - **Q:** `Si Nicolás ingresa 11 euros, ¿podrá Nicolás comprar el contrato por 25 euros?`
   - **A:** `Sí: tras recibir 11 euros Nicolás tendría 30 euros y le sobrarían 5 euros [simulación 2 pasos]. [Verificado por ALANA OS · fallback certificado]`
6. **Contradicción de saldo insuficiente (`COMPOUND_ARITH_SIM` · `ZERO_LEAKAGE_DIRECT` · `~1 ms`):**
   - **Q:** `¿Se detectó alguna inconsistencia en la última operación?`
   - **A:** `Contradicción (InsufficientFunds): Óscar tiene 31 euros y faltan 28 euros para cubrir 59. [fuente: turno #4] [Verificado por ALANA OS]`
7. **Contradicción de propiedad (`COMPOUND_ARITH_SIM` · `ZERO_LEAKAGE_DIRECT` · `~1 ms`):**
   - **Q:** `¿Se detectó alguna inconsistencia en la última operación?`
   - **A:** `Contradicción (OwnershipMismatch): owner de 'mochila' es 'Mateo' (turno #1), no 'Daniela'. [fuente: turno #2] [Verificado por ALANA OS]`
8. **Escritura creativa abierta (`OPEN_CREATIVE_CHAT` · `UnverifiedCreative`):**
   - **Q:** `Escribe un microcuento creativo de 3 frases sobre un pirata que descubre un mapa falso.`
   - **A:** *«Aquí tienes un microcuento creativo sobre un pirata que descubre un mapa falso: En un mundo de misterio y mágica, un pirata llamado **El Cielo** se despertó en un lugar que parecía un parque de aventuras... El Cielo se dio cuenta de que el mapa que había en el barco estaba falso y que el barco estaba en otro lugar...»*
     `[Modo: Redactor Neuronal Abierto · qwen2.5:0.5b · sin verificación formal de estado]`

---

## 7. Verificación formal autónoma en Lean 4.36.0 (`Alana10OS.lean`)

Verificado con `python -B verificar_lean10os.py` ([Alana10OS.lean](file:///C:/Users/luisa/Documents/ALANA/Alana10OS.lean), [verificar_lean10os.py](file:///C:/Users/luisa/Documents/ALANA/verificar_lean10os.py), `0 Mathlib`, `0 sorryAx`, `0` errores):

| Teorema formal certificado | Axiomas reportados por `#print axioms` | Garantía arquitectónica probada |
|---|---|---|
| `Alana10OS.verifierBlocksHallucinatedDraft` | `[propext]` | Si cualquier chequeo de `DraftAudit` falla (`factExact`, `citeExact`, `noCompetingEntity`, `noSpuriousNumber`, `boundedUtf8`), `verifyOrFallback` devuelve estrictamente `pkt.fallbackText`. |
| `Alana10OS.verifierEnforcesAbstention` | `[propext]` | En modos verificados, cuando `pkt.status ∈ {abstain, revoked, contradiction, clarify}`, `hybridRespond` devuelve estrictamente `pkt.fallbackText` con `usedNeural = false` y etiqueta `formallyGrounded` independientemente del borrador neuronal. |
| `Alana10OS.hybridContextCompressionLinear` | `[propext, Quot.sound]` | Con núcleo `O(1)` (`≤ C_state` por turno) y paquete acotado (`packetTokens ≤ B_MAX`) hacia un redactor cuadrático $O(B^2)$, el trabajo total sobre `L` turnos satisface `≤ L · C_state + B_MAX²` (estrictamente lineal en `L`, cero explosión $O(L^2)$). |
| `Alana10OS.epistemicModeDisjoint` | `[propext]` | `formallyGrounded ≠ unverifiedCreative`; `openCreativeChat` nunca emite `formallyGrounded`, mientras los modos verificados siempre emiten `formallyGrounded`. |

**Controles negativos obligatorios (`3/3` rechazados por Lean 4.36.0 en [negativo10os.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10_os/negativo10os.log)):**
1. `neg_hallucinated_draft_passes`: intento de probar que un borrador sin cita pasa `verifyOrFallback` → **RECHAZADO**.
2. `neg_abstention_overridden_by_slm`: intento de probar que `hybridRespond` sobre `CoreStatus.revoked` devuelve el borrador del SLM → **RECHAZADO**.
3. `neg_open_creative_claims_grounded`: intento de probar que `openCreativeChat` emite `EpistemicTag.formallyGrounded` → **RECHAZADO**.

---

## 8. Limitaciones honestas y alcance real

Para preservar la máxima integridad científica, declaramos explícitamente las limitaciones vigentes de **ALANA 1.0 Hybrid Cognitive OS**:

1. **El sistema Híbrido completo NO es `0 FLOPs`:** aunque el **núcleo cognitivo** (enrutador, extractores LOBO, motores `ALANA 0.8`/`0.10`, simulador contrafactual, compuerta `verify_or_fallback` y ruta `ZERO_LEAKAGE_DIRECT`) ejecuta estrictamente **`0 FLOPs`**, invocar `qwen2.5:0.5b` como redactor de superficie (en respuestas `GroundedFact`) y en `OPEN_CREATIVE_CHAT` ejecuta FLOPs neuronales en CPU. En contextos cortos (`Astra-48`), esa redacción neuronal cuesta `~800 ms` (`12.1 J`) frente a los `5.55 ms` (`0.083 J`) de `ALANA 0.8` independiente. Cuando el presupuesto energético estricto es prioritario, el sistema puede operar en modo **solo-núcleo (`0 FLOPs`)** omitiendo el paso de redacción SLM.
2. **Hereda las limitaciones exactas de los extractores LOBO de `ALANA 0.8` y `0.10`:** en `Test-120` persisten `6/120` errores de par en `preserve_modal_rumor` (*«Según rumores»*, `4` pares) y `retro_correct` (*«Aclaración retroactiva»*, `2` pares), y en Suite 4 persisten `2/10` errores en `comprar` sobre el sustantivo inédito *«efectivo»* (aunque `verify_or_fallback` igualmente impidió que el SLM alucinara `$1000` en ese caso).
3. **Decoración lingüística benigna del SLM `0.5B` en frases que pasan verificación:** dado que `verify_or_fallback` exige preservación literal de la entidad, la cita y ausencia de entidades/cifras competidoras pero permite redacción española libre, en un borrador aprobado de `Astra-48` el modelo `0.5B` añadió una floritura decorativa (*«en la mesita de Luis»*) conservando `Luis` y `[fuente: turno #2]`. Si se desea prohibir incluso sustantivos comunes no presentes en la historia/pregunta, bastaría añadir una lista cerrada de vocabulario de plantilla al auditor `0 FLOPs`.
4. **Calidad creativa acotada por el tamaño `0.5B` en `OPEN_CREATIVE_CHAT`:** las respuestas abiertas de `qwen2.5:0.5b` muestran los límites conocidos de un modelo `494M` cuantizado en `Q4_K_M` (bucles repetitivos en *greedy*, imprecisiones científicas en *cielo azul*/*fotosíntesis*, incumplimiento de *«sin usar slicing»*). Sin embargo, la arquitectura desacoplada de **ALANA 1.0 Hybrid OS** es completamente agnóstica al modelo redactor: sustituir `qwen2.5:0.5b` por cualquier modelo mayor (`3B`/`7B`/`70B`) mejora inmediatamente la prosa abierta manteniendo intactas las garantías formales del núcleo `0 FLOPs` y de `verify_or_fallback`.
