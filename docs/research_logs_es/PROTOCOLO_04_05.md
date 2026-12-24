# ALANA 0.4 + 0.5 · Plan de evaluación unificado en Rust nativo

Plan local bloqueado antes de entrenar y evaluar el motor unificado en Rust (`rust/target/release/alana.exe`, sin dependencias externas, `0 FLOPs` en inferencia de ALANA). Un solo binario agrupa dos experimentos separados y bloqueados por SHA-256 (`resultados/v04/LOCK.json`):

## Experimento A · ALANA 0.4 (Velocidad nativa + Memoria recurrente multiescala $O(L)$ + Episódica)
1. **Entrenamiento y desarrollo:** entrenar exclusivamente en Spanish GSD train de UD r2.15 (38.347 artículos, 29 bloques) con LOBO exacto (`omit=source`). Usar `GSD dev` exclusivamente para desarrollo y selección de arquitectura (circuitos *oblivious* vs. árboles discretos, esquemas multiescala). Ningún dato de examen ajusta memoria, esquemas ni circuitos.
2. **Memoria recurrente multiescala $O(1)$ por token ($O(L)$ por documento):**
   - *Escala local:* ventana inmediata y 16 ranuras base de ALANA 0.3.
   - *Escala clausular ($O(1)$ por paso):* token `prev2`, `nxt2` (p. ej. `el cabeza de familia`), registro recurrente del último sustantivo/verbo de contenido a la izquierda (`last_content_left`), próximo token verbal/adjetival a la derecha en la cláusula (`next_agree_right`, hasta 10 tokens) y artículo previo más cercano en la cláusula (`prev_det_left`, estrictamente $< i$).
   - *Escala episódica del documento ($O(1)$ por paso, estrictamente causal):* memoria temporal acotada por documento ($\le 256$ entradas) que registra asociaciones `(palabra → artículo)` vistas en **oraciones anteriores del mismo documento**, nunca en la oración actual ni futuras.
3. **Evaluación bloqueada en 6 corpus y controles justos:**
   - Evaluar en los **6 corpus de 0.3** (`GSD test`, `AnCora test`, `PUD test`, `AnCora dev`, `COSER hablado`, `AnCora train 250 docs`: 25.847 tokens, 22.296 respuestas a cobertura emparejada ~86,26 %) y al 100 % sin abstención.
   - Evaluar además el **subconjunto de dependencias largas / episódicas** (casos donde la palabra apareció en oraciones previas del mismo documento o con pistas a distancia > 1 palabra) y el comportamiento en `que _ virus necesitan` y `<bos> _ cabeza de familia`.
   - **Controles nativos en Rust:** (a) ALANA 0.3 reimplementada en Rust (mismas 16 ranuras locales), (b) Perceptrón promediado nativo en Rust sobre exactamente las mismas ranuras multiescala de ALANA 0.4, (c) ablación sin memoria episódica/multiescala, (d) ablación sin LOBO y (e) control negativo barajado.
   - **Velocidad real:** medir latencia de inferencia pura en CPU (`µs/consulta`) en Rust nativo frente a Python 0.3 (~700 µs/q) y frente al perceptrón nativo en Rust, además de verificar **0 discrepancias** en el oráculo LOBO nativo.

## Experimento B · ALANA 0.5 (Primer modelo de lenguaje generativo causal sin pesos ni floats)
1. **Tarea estrictamente causal byte a byte:** dado el prefijo exacto de bytes UTF-8 anteriores $x_{<t}$ (cero contexto futuro), predecir cada uno de los 8 bits del byte siguiente $x_t$ mediante circuitos discretos *oblivious* entrenados bajo **LOBO por bloque** (`GSD train`, 29 bloques, ~2,2 MB de texto real de español reconstruido desde `# text = `).
2. **Contextos causales multiescala $O(1)$ por byte:**
   - N-gramas de bytes (órdenes 0, 1, 2, 3, 4, 6, 8) condicionados al prefijo de bits actual del byte.
   - Palabra parcial actual, bigrama de palabra previa + parcial, *skip-gram* de palabra `t-2` + parcial, y sufijo de la palabra previa.
   - **Caché episódica causal del documento** (anillo acotado $\le 4.096$ entradas de continuaciones vistas antes en el mismo documento).
3. **Métrica estándar y controles justos sobre los mismos bytes:**
   - **Bits por Byte (BPB)** exactos ($\frac{1}{N}\sum -\log_2 P(x_t \mid x_{<t})$) gracias a la factorización exacta de 8 bits con probabilidades enteras estrictamente positivas en $[1, \text{UNIT}-1]$.
   - Evaluar en **4 corpus de examen** (deduplicados contra train y dev): `GSD test`, `AnCora test`, `PUD test` y **`COSER` hablado rural** (fuera de dominio extremo).
   - **Controles causales en los mismos bytes:**
     1. **N-grama Kneser-Ney interpolado de orden 6** (nativo en Rust, referencia clásica sin pesos).
     2. **Mezclador logístico causal con pesos flotantes** (regresión logística online / SGD con pesos en `f64` entrenada sobre **exactamente las mismas señales de contexto multiescala** que ALANA 0.5).
     3. **Ablaciones:** ALANA 0.5 sin memoria episódica del documento y sin LOBO.
   - **Generación libre y abstención selectiva:** generar texto libre en español desde prompts reales (`alana generate`) midiendo además **BPB selectivo / tasa de abstención** (identificando tokens de alta incertidumbre antes de emitirlos) y velocidad en **bytes/segundo en CPU**.

## Verificación formal en Lean 4 (`Alana04.lean`)
Demostrar sin `sorryAx` ni Mathlib:
1. Exactitud LOBO de memoria global + memoria episódica acotada por documento.
2. Coste estrictamente $O(1)$ por token → $O(L)$ lineal por documento (cero $O(L^2)$).
3. Trabajo exacto constante (`= depth`) y ausencia de ramificaciones de circuitos *oblivious*.
4. Positividad estricta y suma exactamente igual a 1 (normalización entera / racional) de la distribución causal de 8 bits sobre los 256 bytes, garantizando BPB finito y bien definido.
5. Controles negativos rechazados explícitamente por Lean 4.
