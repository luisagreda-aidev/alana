# ALANA 0.6 — Escala a 100 MB, Benchmarks Multilingües/Código, Frontera Pareto, Demo WebAssembly y Preprint Reproducible

> **Sellado previo a examen (`resultados/v06/LOCK_V06.json`):** `SHA-256 = 097a77ab13f28a7420d1d2cffa76c3921a16473c3bdbb7827f12c965666671bd` (`0` drift en todos los fuentes Rust, `Alana06.lean`, `ByteGPT` y los 16 splits de datos).  
> **Verificación formal (`Alana06.lean` + genealogía completa):** **9 teoremas nuevos** en Lean 4.36.0 puro (`0 Mathlib`, `0 sorryAx`, `3/3` controles negativos rechazados) → **50 teoremas formalmente certificados entre ALANA 0.1 y 0.6** (`12/12` controles negativos rechazados).  
> **Demo interactiva en vivo (`demo/`):** `alana06.wasm` (`250.2 KB`, cero dependencias) + `alana_es_demo.alana` (`38.0 MB`, verificación SHA-256 interna) + `demo/index.html` listo para GitHub Pages / Hugging Face Spaces a **\$0 de servidor y `0 FLOPs`**.  
> **Preprint listo para arXiv:** [paper/alana_paper.tex](paper/alana_paper.tex), [paper/references.bib](paper/references.bib), [paper/alana_paper.pdf](paper/alana_paper.pdf) y 4 figuras vectoriales en `paper/figs/`.

---

## 1. Salto A — Ingeniería de Escala (`2 MB → 100 MB` en RAM de portátil)

En ALANA 0.5, guardar `16.8M` entradas en `HashMap<u64, BitRec>` consumía `~40 B/entrada` (`~670 MB` para solo `2 MB` de texto). **ALANA 0.6** (`alana06/`, Rust `std` sin crates externos) introduce dos piezas acopladas que reducen la huella $\approx 5\times$ y permiten escalar a **`text8` 100 MB (`90,000,000 B` train → `5,000,000 B` test)** dentro de `16 GB` de RAM:

1. **Tabla abierta compacta de 8 bytes/entrada (`CompactBitTable`):** cada ranura `u64` empaqueta una huella no nula de 32 bits (ancho efectivo `48–56` bits junto al índice de tabla) y los 4 contadores `(c0: 12b, c1: 12b, b0: 4b, b1: 4b)` en los 32 bits bajos, con reducción proporcional `(c+1)/2` que preserva exactitud de razón y positividad estricta (probado en Lean 4: `packUnpackExact`, `pack32FitsU32`, `halvePreservesPos`, `scaleCountsPreservesPos0/1`).
2. **Prefiltro de conteo saturante de 2 bits (`TwoBitSketch`):** demostramos en Lean 4 (`singletonLoboZero`, `singleBlockLoboZero`) que toda clave *singleton* en entrenamiento tiene conteo LOBO **idénticamente 0** al omitir su bloque, y que el sketch de 2 bits tiene **cero falsos negativos** (`twoBitSketchZeroFalseNegatives`). Filtrar en Pasada 1 descarta el `70–80 %` de claves efímeras en órdenes altos antes de asignar memoria.
3. **Formato binario `.alana` con integridad SHA-256:** serializa la memoria compacta, bosques primarios LOBO, bosques sin-LOBO (para el interruptor didáctico en vivo), referencia compacta `KN-4` y el motor Caja de Cristal `ALANA 0.4` en un único archivo (`38.0 MB` para la demo de español; arranque en frío `235 ms` en CLI nativo / `~760–900 ms` en WASM).

---

## 2. Salto B — Benchmarks Internacionales, Multilingües, Código y `text8` 100 MB

Todos los modelos entrenaron exactamente sobre los mismos bytes UTF-8 crudos (sin tokenizador BPE) y fueron evaluados con bootstrap emparejado por documento (`2,000` remuestreos):

| Corpus (`Train / Test`) | **ALANA 0.6** (`0 FLOPs`) | **Sel @80%** (`hc80%`) | **0.6 Obliv.** (`0 FLOPs`) | **Sin Episódico** | **Sin LOBO** | **PAQ-Online** (`f64`) | **Mixer-Off** (`f64`) | **KN-6** (MKN) | $\Delta$ vs PAQ-On `[IC 95%]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `WikiText-2` (EN, `10.8M / 1.26M`) | **`1.5415`** | `0.8308` (`99.43%`) | `1.5943` (`140 KB/s`) | `1.5988` | `4.6604` | `1.5775` | `1.5911` | `1.6832` | **`+0.0359`** `[+.034, +.038]` (`p=1.000`) |
| **`text8` 100M** (EN, `90M / 5M`) | **`1.5563`** | `0.9280` (`99.46%`) | — | `1.6133` | `4.5620` | `1.5702` | `1.5808` | `1.7764` | **`+0.0139`** `[+.012, +.016]` (`p=1.000`) |
| `Python 3.12` (código, `9.6M / 966K`) | **`1.1583`** | `0.4788` (`99.73%`) | `1.3178` (`177 KB/s`) | `1.4613` | `4.7145` | `1.2128` | `1.2761` | `1.5418` | **`+0.0546`** `[+.045, +.063]` (`p=1.000`) |
| `German GSD` (DE, `1.61M / 99K`) | **`2.0165`** | `1.3732` (`98.34%`) | `2.0612` (`159 KB/s`) | `2.0176` | `6.9381` | `2.0868` | `2.0891` | `2.1298` | **`+0.0702`** `[+.066, +.074]` (`p=1.000`) |
| `Russian SynTagRus` (RU cirílico) | `1.2529` | `0.7923` (`99.83%`) | `1.3194` (`124 KB/s`) | `1.2681` | `6.7402` | **`1.2268`** | `1.2461` | `1.6675` | `−0.0237` `[−.028, −.014]` (`p=0.000`) |
| `Japanese GSD` (JA CJK sin espacios) | **`2.0166`** | `1.3824` (`98.39%`) | `2.0827` (`165 KB/s`) | `2.0203` | `10.2969` | `2.0333` | `2.0348` | `2.0481` | **`+0.0167`** `[+.011, +.022]` (`p=1.000`) |
| `Spanish AnCora` (ES prensa) | **`1.9005`** | `1.2943` (`98.61%`) | `1.9589` (`162 KB/s`) | `1.9058` | `6.7349` | `1.9392` | `1.9479` | `2.0208` | **`+0.0386`** `[+.035, +.042]` (`p=1.000`) |
| `Spanish COSER` (ES rural oral) | **`2.4294`** | `1.9228` (`97.14%`) | `2.4944` (`102 KB/s`) | `2.4399` | `7.3025` | `2.4785` | `2.5318` | `2.5766` | **`+0.0491`** `[+.040, +.058]` (`p=1.000`) |

### Hallazgos clave del barrido internacional
- **ALANA 0.6 (`0 FLOPs`, congelado) vence a `KN-6` en 8/8 corpus (`p = 1.000`) y vence al mezclador adaptativo `PAQ-Online` (`f64`) en 7/8 corpus (`p = 1.000`)**, incluido `text8` 100 MB (`46.84M` ranuras de 8 B en `853.3 MB`, `39.4 KB/s` mononúcleo, `2,813` comparaciones enteras/byte).
- **Salto gigante de la memoria episódica en código fuente:** en los 65 archivos `.py` inéditos de la biblioteca estándar de Python 3.12, el caché episódico acotado por archivo ahorra **`+0.3038 BPB`** por sí solo (`1.4613 → 1.1583 BPB`, `p = 1.000`), y ahorra `+0.057 BPB` tanto en `WikiText-2` como en `text8`.
- **Resultado negativo honesto en cirílico ruso:** en `ru_syntagrus`, ALANA 0.6 aplasta a `KN-6` (`+0.4071 BPB`), pero `PAQ-Online` (`1.2268`) y `Mixer-Off` (`1.2461`) superan ligeramente a ALANA (`1.2529`) debido a la separabilidad lineal de los bytes guía UTF-8 repetitivos (`0xD0`/`0xD1`) en documentos largos.
- **Colapso universal sin LOBO:** apagar LOBO destruye el modelo en todas las escrituras (`4.56` en `text8` 90 MB, `6.94` en alemán, `7.30` en `COSER`, **`10.30 BPB`** en japonés CJK — peor que azar uniforme `8.0 BPB`).

---

## 3. Salto C — Frontera Pareto (`LightGBM` GBDT + `ByteGPT` PyTorch 1.85M `fp32`)

| Corpus | Modelo | **BPB ($\downarrow$)** | **Sel @80%** | **FLOPs/B** | **1-Core `µs/B`** | **Huella (MB)** | **Entreno CPU (s)** |
|---|---|---:|---:|---:|---:|---:|---:|
| `WikiText-2` | **ALANA 0.6 Classic** | `1.5415` | `0.8308` | **`0`** | `28.1` | `254.3` | `210.9` |
| `WikiText-2` | **ALANA 0.6 Oblivious** | `1.5943` | — | **`0`** | **`7.1`** | `254.3` | `211.7` |
| `WikiText-2` | `LightGBM 120×63` (paridad*) | **`1.5218`** | — | `~2,000` | `46.8` | `260.6` | `33.2` |
| `WikiText-2` | `ByteGPT 1.85M` (`fp32`, 1200 st) | `2.4245` | `1.8565` | `4,094,208` | `10,476` AR (`81.9` chunk) | **`7.1`** | `751.4` |
| `Python Code` | **ALANA 0.6 Classic** | `1.1583` | `0.4788` | **`0`** | `25.7` | `280.3` | `118.8` |
| `Python Code` | **ALANA 0.6 Oblivious** | `1.3178` | — | **`0`** | **`5.7`** | `280.3` | `162.2` |
| `Python Code` | `LightGBM 120×63` (completo) | **`1.1129`** | **`0.4229`** | `~2,000` | `47.9` | `286.6` | `26.9` |
| `Python Code` | `ByteGPT 1.85M` (`fp32`, 1200 st) | `2.1051` | `1.5329` | `4,094,208` | `10,776` AR (`84.2` chunk) | **`7.1`** | `747.1` |
| `text8 100M` | **ALANA 0.6 Classic** | **`1.5563`** | **`0.9280`** | **`0`** | `25.4` | `853.3` | `742.1` |
| `text8 100M` | `ByteGPT 1.85M` (`fp32`, 1200 st) | `2.5789` | `2.2176` | `4,094,208` | `8,752` AR (`68.4` chunk) | **`7.1`** | `757.0` |
| `ES AnCora` | **ALANA 0.6** vs `ByteGPT` | **`1.9005`** vs `2.8821` | `1.2943` vs `2.4697` | **`0`** vs `4.09M` | **`39.4`** vs `10,563` AR | `83.3` vs **`7.1`** | `79.2` vs `639.0` |
| `ES COSER` | **ALANA 0.6** vs `ByteGPT` | **`2.4294`** vs `3.1528` | `1.9228` vs `2.7845` | **`0`** vs `4.09M` | **`58.2`** vs `11,130` AR | `83.3` vs **`7.1`** | `82.8` vs `639.0` |

\* **Hallazgo honesto de la auditoría de `LightGBM` en `WikiText-2`:** sin recortar los topes de conteo del entrenamiento al techo de 12 bits de `CompactBitMemory06`, el boosting secuencial de `LightGBM` sobreajustó `ord0.tot > 24` y colapsó a `1.9172 BPB` (`1.8624` en la muestra de 250 KB, con `bit 3: 0.349 → 0.615 b`). Al darle paridad exacta de rango + `pstate` categórica sobre el mismo corte de 250 KB que `ByteGPT`, `LightGBM` recupera su rendimiento justo de **`1.5218 BPB`** (`bit 3: 0.3482 b`), superando a ALANA 0.6 en `~0.02–0.045 BPB` a cambio de coma flotante y `1.7×–8.4×` más latencia. En contraste, los bosques discretos empaquetados de ALANA 0.6 resultaron naturalmente inmunes a la cuantización de 12 bits (`1.5415 BPB` sin recorte).

**Compromiso honesto Memoria–Cómputo frente a `ByteGPT`:** bajo igualdad de tiempo de entrenamiento en CPU (`~12 min`), ALANA 0.6 supera a `ByteGPT` en `0.72–1.02 BPB` con `0 FLOPs` y decodificación autorregresiva `220×–400×` más rápida. Un Transformer entrenado múltiples épocas en GPU con `10×–100×` más cómputo lograría menor BPB y coherencia semántica larga en solo `7.1 MB`; ALANA ocupa el vértice complementario de la frontera Pareto (`0 FLOPs`, entrenamiento instantáneo en CPU, adaptación episódica y verificación formal).

---

## 4. Salto D — Transición de Fase LOBO y Curvas de Escalado (`lobo_curves_wikitext2.json`)

1. **Barrido de número de bloques $B$ (prefijo de `2.5 MB` de `WikiText-2`):**
   - `B = 1` (sin LOBO): **`3.3114 BPB`** (`sel80 = 2.4484`) — memorización catastrófica.
   - `B = 2` (LOBO mínimo): **`1.6832 BPB`** (`sel80 = 0.9928`) — salto brusco de **`−1.628 BPB`**.
   - `B = 4`: `1.6801` → `B = 8`: `1.6540` → `B = 16`: `1.6482` → **`B = 28`: `1.6467 BPB`** (`sel80 = 0.9409`).
2. **Escalado con tamaño de corpus (`250 KB → 10.8 MB` en `WikiText-2`):**
   - `250 KB`: ALANA **`2.0233`** | NoLOBO `6.0930` | Mixer `2.1038` | KN6 `2.1328` (`19.0 MB`)
   - `1.0 MB`: ALANA **`1.7569`** | NoLOBO `5.5949` | Mixer `1.8322` | KN6 `1.8977` (`51.8 MB`)
   - `5.0 MB`: ALANA **`1.6019`** | NoLOBO `4.9936` | Mixer `1.6738` | KN6 `1.7354` (`157.8 MB`)
   - `10.8 MB`: ALANA **`1.5518`** | NoLOBO `4.6446` | Mixer `1.5977` | KN6 `1.6832` (`254.3 MB`)
   - **Conclusión estructural:** multiplicar los datos `43×` **no rescata** al modelo sin LOBO (`> 4.64 BPB`), mientras que con LOBO exacto ALANA 0.6 vence a `KN-6` y al mezclador logístico `f64` en **los 7 puntos de escala**.

---

## 5. Demo Pública en WebAssembly (`demo/`) y Artefactos del Paper (`paper/`)

- **Demo web estática (`demo/`):** ejecutar `cd demo && python -m http.server 8080` y abrir `http://localhost:8080`, o subir `demo/index.html`, `demo/alana06.wasm` (`242.3 KB`) y `demo/alana_es_demo.alana` (`38.0 MB`) directamente a **GitHub Pages** o **Hugging Face Spaces (Static SDK)**.
- **Preprint compilado:** [paper/alana_paper.pdf](paper/alana_paper.pdf) (compilado desde [paper/alana_paper.tex](paper/alana_paper.tex) y [paper/references.bib](paper/references.bib) con las 4 figuras vectoriales generadas por [generar_figuras_paper.py](generar_figuras_paper.py)).

---

## 6. Apéndice v0.6.1 — Auditoría Científica, Muestreador Ancestral `0 FLOPs`, Selectividad Pre-Observación y 52 Teoremas Lean 4

> **Sellado post-auditoría (`resultados/v06_1/LOCK_V06_1.json`):** `SHA-256 = a9a5d7e7bee48ed9691217c1fdcea3065ea08da209cdaf61214034102113575d` (conservando `resultados/v06/` intacto como archivo histórico pre-auditoría).  
> **Verificación formal ampliada (`Alana06.lean` + `verificar_lean06.py`):** **11 teoremas** (`+2`: `ancestralIntPathProbExact` y `preMarginTargetInvariant`, `0 Mathlib`, `0 sorryAx`, `3/3` controles negativos rechazados) → **52 teoremas Lean 4 en toda la genealogía v0.1–v0.6.1** (`12/12` controles negativos rechazados).  
> **Tests unitarios Rust (`cargo test --release`):** `6/6` aprobados, incluyendo `test_pre_margin_strictly_independent_of_target_byte` y `test_ancestral_int_sampler_exact_zero_flops` (`50,000` muestras con error máximo `< 0.01` frente a la distribución exacta de 256 bytes y proporción exacta `8/255` en comparaciones).

### 6.1 Separación honesta de FLOPs en generación (`sample_byte_ancestral_int` vs. `temp_topp_f64`)
La auditoría señaló que, aunque el núcleo de árboles discretos (`predict_int`) ejecuta `0 FLOPs`, la generación con temperatura y recorte `top_p` construye la distribución exhaustiva de 256 bytes (`255` consultas/byte) mediante aritmética `f64` (`log2`, `powf`), reportando antes `"flops": 0` de forma imprecisa. En **ALANA 0.6.1**:
- **`ancestral_int_0flops` (`sample_byte_ancestral_int`):** muestrea bit a bit (`k = 0..7`) con **solo 8 consultas al bosque/byte** y extracción entera insesgada `gen_range_u64_unbiased(UNIT)` (`bit = (u < p1)`), con **0 FLOPs totales** (`core_flops: 0`, `sampler_flops: 0`, `total_flops: 0`) y equivalencia distribucional exacta probada en Lean 4 (`ancestralIntPathProbExact`). En Node.js/WASM (`demo/alana06.wasm`, `242.3 KB` + `demo/alana_es_demo.alana`), genera `120 B` en **`26.7 ms`** (`222 µs/B`, `303,951` comparaciones, `100%` UTF-8 válido).
- **`temp_topp_f64` (opcional):** mantiene `core_flops: 0` y contabiliza exactamente cada operación flotante del muestreador (`647,536` `sampler_flops` para `120 B` = `5,396 FLOPs/B`, `255` consultas/byte, `145.5 ms` = `5.4×` más lento, `9,704,481` comparaciones = `31.9×` más). La interfaz `demo/index.html` ofrece ahora un interruptor explícito entre ambos modos con telemetría separada.

### 6.2 Selectividad estrictamente causal pre-observación (`bpb_sel80_pre` y `top1_acc_sel80_pre`)
La auditoría demostró que acumular márgenes a lo largo de la ruta del byte observado (`bpb_sel80_retro`) introduce optimismo retrospectivo a partir del bit `k ≥ 1` (sin afectar el BPB global ni a ALANA 0.4, que son 100 % causales). En **ALANA 0.6.1**, `predict_byte_pre_obs` calcula `(b_hat, pre_margin)` estrictamente **antes** de observar el byte objetivo `b` mediante recorrido voraz MAP de 8 bits (`0 FLOPs`, invariancia certificada por `preMarginTargetInvariant`):

| Corpus (`resultados/v06_1/`) | **BPB** (100% causal) | **`Sel@80% pre`** (causal) | **`Top-1@80% pre`** (256-way) | **`Sel@80% retro`** | $\Delta_{\text{retro}}$ (`pre−retro`) | `PAQ-On` `Sel@80% pre` (`Top-1`) | `B / entrada` ocupada |
|---|---:|---:|---:|---:|---:|---:|---:|
| `WikiText-2` (EN, `10.8M / 1.26M`) | `1.5479` | **`0.8885`** | **`81.01%`** | `0.8340` | `+0.0544` | `0.9542` (`79.79%`) | `15.83 B` |
| `Python 3.12` (código, `9.6M / 966K`) | `1.1590` | **`0.6223`** | **`90.26%`** | `0.4807` | `+0.1416` | `0.6832` (`88.75%`) | `16.08 B` |
| `German GSD` (DE, `1.61M / 99K`) | `2.0165` | **`1.4431`** | **`69.49%`** | `1.3732` | `+0.0699` | `1.5325` (`68.24%`) | `16.10 B` |
| `Russian SynTagRus` (RU cirílico) | `1.2492` | `0.8490` | **`80.33%`** | `0.7864` | `+0.0626` | **`0.8257`** (`79.61%`) | `16.00 B` |
| `Japanese GSD` (JA CJK) | `2.0166` | **`1.5257`** | **`68.93%`** | `1.3824` | `+0.1433` | `1.5296` (`68.35%`) | `20.69 B` |
| `Spanish AnCora` (ES prensa) | `1.9005` | **`1.3559`** | **`70.30%`** | `1.2943` | `+0.0616` | `1.4224` (`69.81%`) | `13.82 B` |
| `Spanish COSER` (ES rural oral) | `2.4294` | **`1.9617`** | **`59.55%`** | `1.9228` | `+0.0389` | `2.0458` (`58.97%`) | `13.82 B` |
| `text8` 100M (`v0.6` congelado) | `1.5563` | — *(v0.6 retro auditado)* | — | `0.9280` | — | — | **`19.10 B`** (`853.25 MiB / 46.84M`) |

Auditoría directa sobre el paquete de navegador **`demo/alana_es_demo.alana`** (`1,833,286` entradas, `28.251 MiB`, `16.16 B/entrada ocupada`, subcomando `audit-causal`):
- `es_ancora_test.txt` (`2,048 B`, 1 doc — contraste directo con el dictamen): `BPB = 1.8416`, `Sel@80% pre = 1.3039` (`72.22%`, `1,183/1,638` aciertos), `Sel@80% retro = 1.2292` (coincidencia exacta a 4 decimales con el dictamen, `Δ = +0.0747 BPB`).
- `es_ancora_test.txt` completo (`283,945 B`, 168 docs): `BPB = 1.9825`, `Sel@80% pre = 1.4602` (`Top-1 = 67.93%` vs. `57.56%` global), `Sel@80% retro = 1.3924` (`Δ = +0.0678 BPB`).
- `es_coser_test.txt` completo (`33,832 B`, 59 docs): `BPB = 2.4790`, `Sel@80% pre = 2.0403` (`Top-1 = 57.57%` vs. `48.67%` global), `Sel@80% retro = 1.9843` (`Δ = +0.0560 BPB`).

### 6.3 Claridad de sobrecoste en tablas abiertas e indistinguibilidad de orden (motivación de ALANA 0.7)
- **Sobrecoste real de direccionamiento abierto:** las ranuras ocupan `8 B/ranura`, pero el factor de carga `≤ 0.70` y el redondeo a potencias de 2 elevan el coste físico a **`13.8–20.7 B/entrada ocupada`** (exactamente **`19.10 B/entrada ocupada`** en `text8`: `853.25 MiB / 46.84M` entradas).
- **Indistinguibilidad por intercambio de orden (`48/48` pares):** al intercambiar dos actualizaciones consecutivas (*«El libro lo tiene Ana / El libro lo tiene Eva»* frente al orden inverso) sobre `alana_es_demo.alana`, `EpisodicBitCache` conserva conteos sin orden temporal hasta la expulsión FIFO (`4,096` entradas) y produce distribuciones de 256 bytes idénticas bit a bit en `48/48` pares (mientras `12/12` controles de recencia inmediata sí cambian). Esta limitación estructural motiva directamente la memoria explícita de estado temporal de **ALANA 0.7**.
