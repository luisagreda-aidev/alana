# Protocolo Experimental Sellado — ALANA 0.6 (Escala 100 MB, Multilingüe, Código y Frontera Pareto)

## 1. Objetivo científico
Evaluar rigurosamente la arquitectura **ALANA 0.6** (`0 FLOPs`, tablas compactas de 8 bytes/entrada, prefiltro de 2 bits para singletons en órdenes altos, circuitos discretos entrenados con LOBO exacto) a través de **7 corpus internacionales y multilingües** y frente a **5 controles modernos**:
1. **Kneser-Ney Modificado orden 6 (`KN-6`)** (Chen & Goodman 1999).
2. **Mezclador Logístico `f64` offline (`AdaGrad`)** sobre exactamente los mismos 12 canales.
3. **Mezclador Logístico adaptativo online estilo PAQ (`PAQ-Online`)** sobre los mismos 12 canales (actualiza pesos tras cada bit del flujo de prueba).
4. **LightGBM (`GBDT` en coma flotante, 120×63 hojas)** entrenado sobre exactamente las mismas matrices binarias LOBO de 104 características.
5. **ByteGPT (Mini-Transformer causal byte-level en PyTorch, 4 capas, 192 dim, ~1.85M parámetros `fp32`)** entrenado desde cero sobre exactamente los mismos bytes, trazando la frontera Pareto **BPB × FLOPs/byte × latencia CPU mononúcleo × RAM × BPB selectivo al 80%**.

## 2. Corpus sellados (`datos_v06/DATASETS_SHA256.json`)
- **Inglés estándar:** `WikiText-2` (`10.8 MB` train / `1.26 MB` test) y **`text8` 100 MB** (`90,000,000 B` train / `5,000,000 B` test estándar de Mahoney/Mikolov).
- **Código fuente real:** `Python 3.12 stdlib` (`9.60 MB` train en 592 archivos / `966 KB` test en 65 archivos inéditos, separación estricta por archivo con fronteras `===DOC===`).
- **Multilingüe UTF-8 (sin tokenizador BPE):**
  - Español (`UD GSD` → `AnCora` prensa y `COSER` rural oral)
  - Alemán (`UD German GSD`, morfología y composición nominal)
  - Ruso (`UD Russian SynTagRus`, cirílico UTF-8 de 2 bytes)
  - Japonés (`UD Japanese GSD`, CJK UTF-8 de 3 bytes sin espacios entre palabras)

## 3. Reglas anti-fuga y sellado previo
- Antes de abrir cualquier evaluación de examen de Fase 3 se escribe `resultados/v06/LOCK_V06.json` con los SHA-256 de `alana06/Cargo.toml`, `alana06/src/*.rs`, `Alana06.lean`, `bench_lgbm_v06.py`, `bench_transformer_v06.py` y `datos_v06/DATASETS_SHA256.json`.
- Todos los hiperparámetros quedan congelados antes de ejecutar la evaluación única.
- Todas las versiones previas (`ALANA 0.1–0.5` y `resultados/v04/LOCK.json`) permanecen intactas.
