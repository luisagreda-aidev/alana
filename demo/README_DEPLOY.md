# ALANA 0.6.1 — Demo Interactiva en Vivo (WebAssembly, 0 FLOPs)

Esta carpeta contiene un sitio 100 % estático listo para desplegarse gratis en **GitHub Pages** o **Hugging Face Spaces (Static SDK)**:

- `index.html`: interfaz accesible con 3 modos interactivos: generador 0.6.1 en vivo con interruptor entre **muestreo ancestral entero puro (`0 FLOPs` totales, 8 consultas/byte)** y **Temperatura / Top-p (núcleo `0 FLOPs` + muestreador `f64` con contador exacto)**, medidor de BPB / compresor frente a Kneser-Ney-4 con toggles de LOBO y memoria episódica, y playground Caja de Cristal 0.4.
- `alana06.wasm`: motor Rust compilado a `wasm32-unknown-unknown` (`242.3 KB`, cero dependencias externas, núcleo `0 FLOPs` + muestreador ancestral `0 FLOPs`).
- `alana_es_demo.alana`: modelo binario compacto (`38.0 MB`, `1,833,286` entradas compactas en tablas abiertas de 8 B/ranura; `16.16 B/entrada ocupada`) con verificación SHA-256 interna (arranque en frío `~328 ms` en CLI nativo / `~619 ms` en Node/WASM).

## Probar en local en 1 comando

```powershell
cd demo
python -m http.server 8080
```

Abre `http://localhost:8080` en cualquier navegador moderno.

## Desplegar gratis en GitHub Pages o Hugging Face Spaces

1. **GitHub Pages:** sube el contenido de `demo/` a una rama `gh-pages` (o carpeta `docs/`) y activa GitHub Pages.
2. **Hugging Face Spaces:** crea un Space nuevo con **SDK = Static** y sube `index.html`, `alana06.wasm` y `alana_es_demo.alana`. Coste de servidor: **\$0** (todo corre en la CPU del navegador a `0 FLOPs`).
