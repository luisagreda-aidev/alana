# INVESTIGACION_10 — ALANA 0.10
**Álgebra Componible de 6 Micro-Operaciones (`0 FLOPs`, $O(1)$) + Síntesis Autónoma de Programas desde Consecuencias Q&A + Aritmética Entera con Signo (`i64`) + Simulación Contrafactual Acotada ($D \le 4$) + Detección Automática de Contradicciones**

## 1. Resumen ejecutivo y veredicto científico

**ALANA 0.10** ataca directamente la **Limitación #3** de las versiones previas (`ALANA 0.7 / 0.8`) mediante un nuevo crate Rust puro `std` sin ninguna dependencia externa ([alana10/Cargo.toml](file:///C:/Users/luisa/Documents/ALANA/alana10/Cargo.toml), `0 FLOPs` en inferencia, ejecución, simulación y síntesis; tamaño `--release` total en `alana10/target/` = `4.69 MB`), sellado criptográficamente antes de evaluación ([LOCK_V10.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/LOCK_V10.json), `0 drift` verificado sobre 13 archivos) y certificado formalmente en Lean 4.36.0 ([Alana10.lean](file:///C:/Users/luisa/Documents/ALANA/Alana10.lean)):

1. **Síntesis Autónoma de Programas desde Consecuencias Q&A (cero anotaciones de operación, cero IDs de frases de apoyo):**
   - A partir únicamente de historias multi-turno en español y respuestas Q&A, el sintetizador discreto ([synthesizer.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/synthesizer.rs)) descubre de forma completamente autónoma las **34 firmas verbales** (100 % exactitud en entrenamiento: **`766/766`** tanto en `Oracle` como extremo a extremo en `FreeText`) con una **aceleración de `16.91×`** mediante evaluación indexada por episodio (`26,848` evaluaciones frente a `454,080` ingenuas).
   - Redescubre los micro-programas exactos compuestos de longitud `1..=4` para:
     - **`comprar`** (4 micro-ops): `[Guard(saldo(actor1)>=amt && owner(item1)==actor2); Bind(item1, owner, actor1); AddInt(actor1, saldo, -amt); AddInt(actor2, saldo, +amt)]`
     - **`intercambiar`** (3 micro-ops, **resolviendo directamente el contraejemplo explícito de `Dictamen.md`**): `[Guard(owner(item1)==actor1 && owner(item2)==actor2); Bind(item1, owner, pre_owner(item2)); Bind(item2, owner, pre_owner(item1))]`
     - **`prestar`** (3 micro-ops): `[Guard(owner(item1)==actor1); Bind(item1, holder, actor2); Bind(item1, lender, actor1)]` (separa propietario legal de portador físico)
     - **`devolver`** (3 micro-ops): `[Guard(holder(item1)==actor1); Bind(item1, holder, actor2); Unbind(item1, lender)]`
     - **`gastar` / `pagar`** (`Saldo`) y **`consumir`** (`Stock`): `[Guard(attr(actor1)>=amt); AddInt(actor1, attr, -amt)]`
     - **`cobrar` / `ingresar`** (`Saldo`) y **`reabastecer`** (`Stock`): `[AddInt(actor1, attr, +amt)]`
     - **`transferir`**: `[Guard(saldo(actor1)>=amt); AddInt(actor1, saldo, -amt); AddInt(actor2, saldo, +amt)]`
     - **`entregar`, `coger`, `soltar`, `ir`**: operaciones clásicas de 0.7/0.8 redescubiertas como programas componibles de `1–3` micro-ops.

2. **Suite 1 — Razonamiento Compuesto Reservado (`400` pares / `800` consultas, entidades y paráfrasis estrictamente disjuntas):**
   - `Recency-Entity`: `80/400` pares (`20.00 %`, IC 95 % `[16.00, 24.00]`) · `240/800` consultas.
   - `Lexical-Search`: `80/400` pares (`20.00 %`, IC 95 % `[16.25, 24.00]`) · `241/800` consultas.
   - `ALANA-0.8-FixedOps`: `120/400` pares (`30.00 %`, IC 95 % `[25.25, 34.50]`) · `387/800` consultas — confirma estructuralmente la **Limitación #3**: alcanza `160/160` en transporte/soltar clásico, pero colapsa en `comprar` (`40/160`), `intercambiar` (`100/160`), `prestar/devolver` (`80/160`) y aritmética con signo (`7/160`).
   - **`ALANA-0.10-OracleEvents`:** **`400/400` pares (`100.00 %`, IC 95 % `[100.00, 100.00]`)** · **`800/800` consultas (`160/160` en las 5 categorías)**.
   - **`ALANA-0.10-FreeText` (`0 FLOPs` LOBO estrictamente sin fuga + programas sintetizados):** **`356/400` pares (`89.00 %`, IC 95 % `[86.00, 91.75]`)** · **`712/800` consultas**, logrando **`160/160` (`100 %`)** en `intercambiar`, `prestar+devolver` y `transport_drop`.
   - **Ventaja estadística pareada (`2,000` *bootstraps* agrupados por par):** `ALANA-0.10-FreeText` supera a `ALANA-0.8-FixedOps` por **`+59.00 pp` (IC 95 % `[+54.25, +63.75]`, $P = 1.0000$)** y a `Recency-Entity` / `Lexical-Search` por **`+69.00 pp` ($P = 1.0000$)**.

3. **Suite 2 — Simulación Contrafactual Multi-Paso No Mutante y Detección de Contradicciones (`200` casos):**
   - Tanto **`ALANA-0.10-OracleEvents`** como **`ALANA-0.10-FreeText`** alcanzan **`100.0 %`** en todas las sub-métricas:
     - **Factibilidad 1 paso (`80` casos balanceados 40/40):** **`80/80`** exactitud booleana, **`80/80`** margen/déficit entero exacto, **`80/80`** estado real idénticamente inmutado.
     - **Planificación *What-If* 2 pasos (`60` casos, incluyendo fallos en paso 1 y paso 2):** **`60/60`** exactitud booleana, **`60/60`** margen/déficit exacto, **`60/60`** estado real idénticamente inmutado.
     - **Detección de Contradicciones (`30` reales + `30` controles válidos):** **`30/30` (`100.0 %`)** recuerdo de detección, **`30/30` (`100.0 %`)** clasificación exacta del tipo de contradicción (`InsufficientFunds`, `InsufficientStock`, `OwnershipMismatch`, `HolderMismatch`), **`30/30` (`100.0 %`)** preservación intacta del estado previo, **`0/30` (`0.0 %`)** falsas alarmas y **`30/30` (`100.0 %`)** confirmación correcta de actualizaciones válidas.

4. **Suite 3 — Duda Activa sobre Verbos Compuestos Inéditos (`adquirió`, `permutó`, `desembolsó`, `reembolsó`, `80` historias):**
   - Los **4/4 verbos compuestos inéditos** recuperan su **micro-programa exacto en `1–2` turnos aclaratorios** (`2` turnos para `adquirió`, `permutó`, `reembolsó`; `1` turno para `desembolsó`) con **`0` falsos filtrados** de la compuerta de entidades tanto en `Oracle` como en `FreeText`.
   - En `Oracle`: **`0/80` errores antes de aclarar** (`40/80` respuestas por consenso unánime + `40/80` preguntas aclaratorias) → **`80/80` (`100.0 %`, `0` errores)** tras 1–2 turnos aclaratorios. En `FreeText`, `permutó` alcanza `0` errores antes y `20/20` (`0` errores) después; en los 3 verbos monetarios los errores residuales (`2/20`, `8/20`, `8/20`) se deben exclusivamente a la paráfrasis interrogativa inédita `"¿De cuánto efectivo dispone...?"` del analizador LOBO sin fuga (analizado honestamente en la Sección 7).

5. **Suite 4 — Escalado $O(1)$ (`128 → 512 → 2,048 → 4,096` tokens):**
   - Al crecer `32×` la longitud (`19.1 → 585.9` turnos medios), la exactitud permanece estrictamente constante (**`24/24`** en `Oracle`, **`21/24`** en `FreeText`, `0` búsquedas incompletas tras filtrar hasta `27,938` / `8,378` distractores), **`max_ops = 8` constante**, la latencia por turno es plana $O(1)$ (**`10.67 → 4.99 µs/turno`** en `Oracle`; **`100.10 → 92.83 µs/turno`** en `FreeText`), y la simulación contrafactual 2 pasos sobre porción local acotada (`extract_bounded_slice`) permanece en **`32–60 µs/sim`** con **`192/192` (`100 %`)** no-mutación real.

6. **Verificación Formal Autónoma en Lean 4.36.0 (`Alana10.lean` + `verificar_lean10.py`):**
   - **7 teoremas requeridos + 1 corolario (`8` teoremas verificados)** sin Mathlib, **`0 sorryAx`** y **`3/3` controles negativos rechazados** ([lean10.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/lean10.log), [negativo10.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/negativo10.log)).

---

## 2. Integridad, pruebas unitarias y sellado criptográfico

- **Sellado previo:** [LOCK_V10.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/LOCK_V10.json) fija los SHA-256 de los 13 archivos críticos (`alana10/Cargo.toml`, `alana10/src/*.rs`, `PROTOCOLO_10.md`, `Alana10.lean`, `verificar_lean10.py`), verificado con **`0 drift`** antes y después de `run-all`.
- **Pruebas unitarias (`cargo test --release`):** **`9/9` superadas** en `0.53 s` con `0` advertencias de compilación, cubriendo disyunción estricta de entidades (`TRAIN`, `DEV`, `TEST_A`, `TEST_B`), involución sin sobrescritura de `intercambiar`, conservación monetaria y rechazo por guardia en `comprar`, separación `Owner`/`Holder`/`Lender` en `prestar`/`devolver`, conflicto espacial `NotSameLocationConflict`, historia `First`, no-mutación de `simulate_plan`, no-colisión de raíces de los 4 verbos inéditos y síntesis 100 % autónoma.
- **Presupuesto de cómputo y disco:** `0` crates externos, `0 FLOPs` en inferencia/ejecución/simulación, compilado `--release` (`4.69 MB` totales en `alana10/target/`), entrenamiento completo (LOBO + síntesis indexada + baseline) en `6.29 s`.

---

## 3. Suite 1 — Síntesis autónoma y razonamiento compuesto reservado (`400` pares / `800` consultas)

### 3.1 Comparación global con *bootstrap* agrupado por par (`2,000` réplicas, IC 95 %)

| Sistema (`0 FLOPs`) | Pares completos (`400`) | IC 95 % pares | Consultas (`800`) | `comprar` (`160`) | `intercambiar` (`160`) | `prestar/dev.` (`160`) | `aritmética` (`160`) | `transp./soltar` (`160`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Recency-Entity` | `80 / 400` (`20.00 %`) | `[16.00, 24.00]` | `240` (`30.00 %`) | `40` | `80` | `120` | `0` | `0` |
| `Lexical-Search` | `80 / 400` (`20.00 %`) | `[16.25, 24.00]` | `241` (`30.12 %`) | `40` | `80` | `120` | `1` | `0` |
| `ALANA-0.8-FixedOps` | `120 / 400` (`30.00 %`) | `[25.25, 34.50]` | `387` (`48.38 %`) | `40` | `100` | `80` | `7` | **`160`** |
| **`ALANA-0.10-OracleEvents`** | **`400 / 400` (`100.00 %`)** | **`[100.00, 100.00]`** | **`800` (`100.00 %`)** | **`160`** | **`160`** | **`160`** | **`160`** | **`160`** |
| **`ALANA-0.10-FreeText`** | **`356 / 400` (`89.00 %`)** | **`[86.00, 91.75]`** | **`712` (`89.00 %`)** | `132` | **`160`** | **`160`** | `100` | **`160`** |

**Contrastes pareados agrupados por historia (`2,000` réplicas):**
- `ALANA-0.10-FreeText − ALANA-0.8-FixedOps`: **`+59.00 pp`**, IC 95 % `[+54.25, +63.75]`, **$P = 1.0000$**.
- `ALANA-0.10-FreeText − Recency-Entity`: **`+69.00 pp`**, IC 95 % `[+64.75, +73.50]`, **$P = 1.0000$**.
- `ALANA-0.10-FreeText − Lexical-Search`: **`+69.00 pp`**, IC 95 % `[+64.50, +73.25]`, **$P = 1.0000$**.
- `ALANA-0.10-OracleEvents − ALANA-0.10-FreeText`: `+11.00 pp`, IC 95 % `[+8.00, +14.00]`, $P = 1.0000$ (aislando con exactitud la brecha léxica del analizador de preguntas LOBO bajo política estricta de cero fuga).

**Prueba directa de superación de la Limitación #3:** `ALANA-0.8-FixedOps` acierta el `100 %` (`160/160`) de transporte/soltar clásico, pero fracasa por diseño en el contraejemplo de intercambio atómico (`100/160`, solo mueve un objeto y corrompe la involución), en préstamos (`80/160`, confunde propietario legal y portador físico), en compras (`40/160`, carece de aritmética dual y guardia de saldo) y en aritmética entera (`7/160`). ALANA 0.10 resuelve las cinco categorías con las mismas 6 primitivas componibles.

---

## 4. Suite 2 — Simulación contrafactual multi-paso y detección de contradicciones (`200` casos)

| Sub-suite (`200` casos reservados) | `ALANA-0.10-OracleEvents` | `ALANA-0.10-FreeText` |
|---|---:|---:|
| **Factibilidad 1 paso (`80` casos: 40 factibles / 40 no factibles)** | **`80 / 80`** bool · **`80 / 80`** margen exacto · **`80 / 80`** no mutante | **`80 / 80`** bool · **`80 / 80`** margen exacto · **`80 / 80`** no mutante |
| **Planificación *What-If* 2 pasos (`60` casos: 30 / 30, fallos paso 1 y paso 2)** | **`60 / 60`** bool · **`60 / 60`** margen exacto · **`60 / 60`** no mutante | **`60 / 60`** bool · **`60 / 60`** margen exacto · **`60 / 60`** no mutante |
| **Contradicciones reales (`30` casos: fondos, stock, propiedad, tenencia)** | **`30 / 30`** recuerdo · **`30 / 30`** tipo exacto · **`30 / 30`** estado preservado | **`30 / 30`** recuerdo · **`30 / 30`** tipo exacto · **`30 / 30`** estado preservado |
| **Controles válidos (`30` casos equivalentes sin violación)** | **`0 / 30`** (`0.0 %`) falsas alarmas · **`30 / 30`** confirmados | **`0 / 30`** (`0.0 %`) falsas alarmas · **`30 / 30`** confirmados |

**Ejemplos reales producidos por `ALANA-0.10-FreeText` (`resultados_v10.json`):**
- *Factibilidad 1 paso:* `«¿Tiene suficiente saldo Óscar para comprar el sombrero por 27 euros?»` → `«No: Óscar tiene 25 euros y faltan 2 euros [fuente: turnos #1, #2].»`
- *What-If 2 pasos (éxito):* `«Si Nicolás ingresa 11 euros, ¿podrá Nicolás comprar el contrato por 25 euros?»` → `«Sí: tras recibir 11 euros Nicolás tendría 30 euros y le sobrarían 5 euros [simulación 2 pasos].»`
- *What-If 2 pasos (déficit tras paso 1):* `«Si Mateo transfiere 3 euros a Valeria, ¿le alcanzará a Valeria para comprar la mochila por 15 euros?»` → `«No: tras el paso previo Valeria tendría 13 euros y le faltarían 2 euros [simulación 2 pasos].»`
- *Contradicción (`InsufficientFunds`):* `«Posteriormente, Óscar compra a Irene el anillo por 59 euros.»` → `«Contradicción (InsufficientFunds): Óscar tiene 31 euros y faltan 28 euros para cubrir 59.»` (estado previo preservado: Óscar conserva `31` euros y el anillo sigue con Irene).
- *Contradicción (`OwnershipMismatch`):* `«En el acto, Bruno le entrega la medalla a Valeria.»` → `«Contradicción (OwnershipMismatch): owner de 'medalla' es 'Silvia' (turno #1), no 'Bruno'.»`

---

## 5. Suite 3 — Duda activa sobre verbos compuestos inéditos (`80` historias)

| Verbo inédito | Modo | `Ignore` (`ac./err.`) | `Comité` pre-aclarar (`ac./err./acl.`) | Falsos filtrados | Turnos aclarar | Programa recuperado exacto | Post-aclarar (`ac./err.`) |
|---|---|---:|---:|---:|---:|---|---:|
| `adquirió` | `Oracle` | `10 / 10` | `10 / 0 / 10` | **`0`** | `2` | `[Guard(saldo>=amt && owner==a2); Bind; AddInt(-); AddInt(+)]` | **`20 / 0`** |
| `permutó` | `Oracle` | `10 / 10` | `10 / 0 / 10` | **`0`** | `2` | `[Guard(own1 && own2); Bind(i1,pre2); Bind(i2,pre1)]` | **`20 / 0`** |
| `desembolsó` | `Oracle` | `10 / 10` | `10 / 0 / 10` | **`0`** | `1` | `[Guard(saldo(a1)>=amt); AddInt(a1, saldo, -amt)]` | **`20 / 0`** |
| `reembolsó` | `Oracle` | `10 / 10` | `10 / 0 / 10` | **`0`** | `2` | `[Guard(saldo(a1)>=amt); AddInt(a1,-amt); AddInt(a2,+amt)]` | **`20 / 0`** |
| `adquirió` | `FreeText` | `10 / 10` | `10 / 0 / 10` | **`0`** | `2` | **Idéntico (4/4 micro-ops exactos)** | `18 / 2` |
| `permutó` | `FreeText` | `10 / 10` | `10 / 0 / 10` | **`0`** | `2` | **Idéntico (3/3 micro-ops exactos)** | **`20 / 0`** |
| `desembolsó` | `FreeText` | `6 / 14` | `6 / 1 / 13` | **`0`** | `1` | **Idéntico (2/2 micro-ops exactos)** | `12 / 8` |
| `reembolsó` | `FreeText` | `6 / 14` | `6 / 8 / 6` | **`0`** | `2` | **Idéntico (3/3 micro-ops exactos)** | `12 / 8` |

**Ejemplo real de pregunta aclaratoria generada por `ProgramCommittee`:**
- `permutó`: `«El verbo inédito 'permuto|a11a21i11i21l0n0' admite programas incompatibles para maleta (owner): [Raúl | Óscar]. ¿Cuál es el valor correcto?»` → tras 2 respuestas aclaratorias identifica el programa de intercambio atómico exacto y logra `20/20` (`0` errores) tanto en `Oracle` como en `FreeText`.

---

## 6. Suite 4 — Escalado $O(1)$ (`128 → 512 → 2,048 → 4,096` tokens)

| Longitud objetivo | Turnos medios | `Oracle` pares (`24`) | `Oracle µs/turno` | `Oracle sim µs` | `Oracle gated` (`inc.`) | `FreeText` pares (`24`) | `FreeText µs/turno` | `FreeText sim µs` | `FreeText gated` (`inc.`) | `max_ops` | Sim. no mutante |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` tok | `19.1` | **`24 / 24`** | `10.67` | `48.17` | `730` (`0`) | **`21 / 24`** | `100.10` | `31.97` | `219` (`0`) | **`8`** | **`48 / 48`** |
| `512` tok | `73.9` | **`24 / 24`** | `5.87` | `59.76` | `3,360` (`0`) | **`21 / 24`** | `89.40` | `41.89` | `1,015` (`0`) | **`8`** | **`48 / 48`** |
| `2,048` tok | `293.3` | **`24 / 24`** | `5.95` | `46.13` | `13,892` (`0`) | **`21 / 24`** | `95.73` | `48.18` | `4,163` (`0`) | **`8`** | **`48 / 48`** |
| `4,096` tok | `585.9` | **`24 / 24`** | **`4.99`** | **`41.43`** | `27,938` (`0`) | **`21 / 24`** | **`92.83`** | **`45.74`** | `8,378` (`0`) | **`8`** | **`48 / 48`** |

**Conclusión de complejidad:** al multiplicar `32×` la longitud en tokens y `30.7×` los turnos medios, la exactitud es **estrictamente invariante (`0.00 pp` de degradación)**, `max_ops` permanece estrictamente acotado en `8`, `incomplete_searches = 0` en los 4 puntos, la latencia por turno es plana $O(1)$ (`4.99 µs/t` Oracle, `92.83 µs/t` FreeText) y la simulación contrafactual 2 pasos permanece plana en `~41–48 µs` gracias a `extract_bounded_slice`.

---

## 7. Verificación formal en Lean 4.36.0 (`Alana10.lean` + `verificar_lean10.py`)

Compilado de forma autónoma con Lean 4.36.0 (**cero Mathlib**, **`0 sorryAx`**, **`3/3` controles negativos rechazados**):

| # | Teorema verificado | Propiedad certificada | Axiomas (`lean10.log`) |
|---:|---|---|---|
| 1a | `Alana10.purchaseConservesTotalMoney` | `comprar` conserva idénticamente `money(buyer) + money(seller)` (incluyendo el caso degenerado `buyer = seller`) | `[propext, Classical.choice, Quot.sound]` |
| 1b | `Alana10.guardedPurchaseConservesTotalMoney` | `comprar` con guardia conserva la suma monetaria tanto si confirma como si rechaza por contradicción | `[propext, Classical.choice, Quot.sound]` |
| 2 | `Alana10.guardedPurchaseNonNegative` | Bajo `Guard(money(buyer) >= price)` y `price >= 0`, el saldo post-compra satisface `money(buyer) >= 0` | `[propext, Classical.choice, Quot.sound]` |
| 3 | `Alana10.atomicSwapInvolution` | `intercambiar` atómico intercambia propietarios sin sobrescritura y es su propia inversa (`swap (swap s) = s`) | `[propext, Classical.choice, Quot.sound]` |
| 4 | `Alana10.simulatorNonMutating` | El simulador acotado ($D \le 4$) deja el estado real del mundo idénticamente intacto (`realWorld = w`) | `[propext]` |
| 5 | `Alana10.contradictionGuardPreservesState` | Una guardia fallida devuelve `StepOutcome.contradiction` y conserva intacto el estado consistente previo | `[propext]` |
| 6 | `Alana10.programCommitteeSoundness` | El consenso unánime de un comité completo que contiene el micro-programa verdadero garantiza `0` errores | `[propext, Quot.sound]` |
| 7 | `Alana10.microOpEngineLinearWork` | Bajo cotas de programa ($\le 4$), enlaces ($\le 16$), hipótesis ($\le 8$) y simulación ($\le 4$), el trabajo total sobre $L$ turnos es $\le L \cdot C$ | `[propext, Quot.sound]` |

Controles negativos verificados rechazados en [negativo10.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/negativo10.log): `neg_insufficient_funds_commits`, `neg_swap_clobbers_owner`, `neg_disagreeing_committee_answers`.

---

## 8. Análisis honesto de fallos y limitaciones abiertas

1. **Brecha léxica del analizador de preguntas LOBO bajo política estricta de cero fuga (`11.00 pp` entre `Oracle` `100 %` y `FreeText` `89 %` en Suite 1, y errores en `desembolsó`/`reembolsó` en Suite 3 FreeText):**
   - El motor algebraico, el sintetizador de programas y el extractor declarativo `RoleTagger10` alcanzaron **`100 %`** en las 3 categorías no monetarias (`intercambiar 160/160`, `prestar/devolver 160/160`, `transport_drop 160/160`), **`100 %`** en los `200/200` casos de Suite 2 y **`4/4`** programas recuperados exactamente en Suite 3.
   - Sin embargo, el `100 %` de los 88 fallos de `FreeText` en Suite 1 (`28/160` en `comprar`, `60/160` en `arithmetic`), de los `3/24` pares de Suite 4 y de los `18/80` errores post-aclaración de Suite 3 (`adquirió 2`, `desembolsó 8`, `reembolsó 8`) se concentra en **dos paráfrasis interrogativas inéditas con sustantivos nunca vistos en entrenamiento ni codificados en `extractor10.rs`**:
     - `«¿De cuánto efectivo dispone X actualmente?»`: al contener los sustantivos inéditos `efectivo` y `dispone` junto a la preposición inicial `De`, `QuestionParser10` clasificó la pregunta como `HasContradiction` (`got='no'`) en lugar de `IntAttr(Saldo)`.
     - `«¿Qué existencias disponibles tiene X?»` y algunos casos de `«¿Qué saldo de euros mantiene X ahora?»`: sustantivos/verbos interrogativos inéditos en entrenamiento provocaron extracción errónea del tipo o entidad objetivo (`got='ninguno/desconocido'`).
   - Reportamos esta brecha sin maquillar: demuestra con transparencia que el límite remanente ya NO está en la expresividad del motor de mundo (`100 %` en Oracle), sino en la generalización léxica *zero-shot* de sinónimos nominales en preguntas dentro de un extractor puramente discreto sin *embeddings* densos.
2. **Pluralización menor en explicaciones españolas:** cuando el sobrante es exactamente `1`, el simulador emitió `«sobrarían 1 euros»` en lugar de `«sobraría 1 euro»` (detalle cosmético menor en `simulator.rs` sin impacto en exactitud numérica).
3. **Espacio gramatical tipado por aridad:** aunque el sintetizador no conoce jamás el significado de ningún verbo, su gramática de búsqueda enumera programas estructurados bien tipados por aridad (`len <= 4`) sobre las 6 primitivas; extender la síntesis a aridades arbitrarias o cadenas de `len > 4` sin explosión combinatoria sigue siendo una línea abierta de investigación.
4. **Reglas de desambiguación morfológica en preguntas de factibilidad:** la correspondencia entre infinitivos en preguntas de factibilidad (`comprar`, `pagar`, `consumir`, `transferir`) y los verbos conjugados aprendidos usa extracción regular de raíces españolas (`>= 3` caracteres); verbos altamente irregulares en infinitivo requerirían exposición de ambas formas o lematización morfológica completa.

---

## 9. Reproducibilidad y artefactos

```powershell
# 1. Verificación formal Lean 4.36.0 + 3 controles negativos
python -B C:\Users\luisa\Documents\ALANA\verificar_lean10.py

# 2. Pruebas unitarias y compilación release (cero dependencias externas, 0 warnings)
Set-Location C:\Users\luisa\Documents\ALANA\alana10
cargo test --release -j 2
cargo build --release -j 2

# 3. Sellado SHA-256 previo, ejecución de Suites 1–4 y verificación 0-drift
.\target\release\alana10.exe lock C:\Users\luisa\Documents\ALANA
.\target\release\alana10.exe run-all C:\Users\luisa\Documents\ALANA
.\target\release\alana10.exe verify-lock C:\Users\luisa\Documents\ALANA
```

**Artefactos generados:**
- [PROTOCOLO_10.md](file:///C:/Users/luisa/Documents/ALANA/PROTOCOLO_10.md) · [INVESTIGACION_10.md](file:///C:/Users/luisa/Documents/ALANA/INVESTIGACION_10.md)
- [Alana10.lean](file:///C:/Users/luisa/Documents/ALANA/Alana10.lean) · [verificar_lean10.py](file:///C:/Users/luisa/Documents/ALANA/verificar_lean10.py)
- [Cargo.toml](file:///C:/Users/luisa/Documents/ALANA/alana10/Cargo.toml) · [main.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/main.rs) · [algebra.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/algebra.rs) · [simulator.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/simulator.rs) · [extractor10.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/extractor10.rs) · [synthesizer.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/synthesizer.rs) · [corpus10.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/corpus10.rs) · [benchmark10.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/benchmark10.rs) · [circuits.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/circuits.rs) · [hash_sha.rs](file:///C:/Users/luisa/Documents/ALANA/alana10/src/hash_sha.rs)
- [LOCK_V10.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/LOCK_V10.json) · [resultados_v10.json](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/resultados_v10.json) · [lean10.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/lean10.log) · [negativo10.log](file:///C:/Users/luisa/Documents/ALANA/resultados/v10/negativo10.log)
