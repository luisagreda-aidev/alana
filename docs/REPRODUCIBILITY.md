# ALANA (v0.1 → v1.0) — Independent Audit & Reproducibility Guide

**Author:** Luis Eduardo Agreda Gonzalez (*Independent Researcher, Caracas, Venezuela · ORCID: 0009-0005-0761-9337*)  
**Zenodo Preprint DOI:** [10.5281/zenodo.25588514](https://doi.org/10.5281/zenodo.25588514)  
**Source Repository:** [https://github.com/luisagreda-aidev/alana](https://github.com/luisagreda-aidev/alana)  
**Model & Binary Artifacts:** [https://huggingface.co/luisagreda-aidev/alana](https://huggingface.co/luisagreda-aidev/alana)  
**Live 0-FLOPs Browser Demo:** [https://huggingface.co/spaces/luisagreda-aidev/alana-demo](https://huggingface.co/spaces/luisagreda-aidev/alana-demo)

---

## 1. Cryptographic Integrity of Pre-Evaluation Locks (`139/139` files, `0 drift`)

Every major experimental milestone (`v0.4`, `v0.6.1`, `v0.7`, `v0.8`, `Paso 3 PyTorch SLMs`, `v0.9`, `v0.10`, `Pretrained SLM Duel`, `v0.11`, and `v1.0 Hybrid OS`) was sealed prior to held-out evaluation in an immutable JSON manifest stored under `results/*/LOCK*.json`.

To keep the public repository cleanly organized for international researchers without altering a single byte of any pre-evaluation locked file or lock manifest, `scripts/verify_locks.py` transparently resolves each original pre-release relative path to its organized release location (`crates/`, `proofs/`, `benchmarks/`, `datasets/`, `results/`, `docs/research_logs_es/`, `demo/`) and verifies exact byte-for-byte SHA-256 equality:

```bash
python scripts/verify_locks.py
```

Expected output:
```text
ALL 10 PRE-EVALUATION CRYPTOGRAPHIC LOCKS VERIFIED: 139/139 files exact (0 drift)
```

---

## 2. Building & Testing All 7 Zero-Dependency Rust Crates (`std`-only)

Every Rust crate in `crates/` uses **zero external dependencies** (`[dependencies]` is empty in every `Cargo.toml`) and compiles cleanly with stable Rust (`rustc >= 1.78`):

```bash
python scripts/verify_rust_all.py
```

This runs `cargo test --release` across:
- `crates/alana04_05` (ALANA 0.4 glass-box classifier + ALANA 0.5 causal UTF-8 byte LM)
- `crates/alana06` (ALANA 0.6/0.6.1 8-byte tables, 2-bit sketch, 0-FLOPs ancestral sampler, WASM target)
- `crates/alana07` (ALANA 0.7 $O(1)$ world-state engine + hypothesis committee + LOBO Spanish extractor)
- `crates/alana08` (ALANA 0.8 Entity-Relevance Gating + Copy/Citation Gate + BPE ablation)
- `crates/alana09` (ALANA 0.9a OOV Epistemic Frame Gate + ALANA 0.9b `MPH-4B` + `IG-Matched LOBO` + `ShardedColdStore`)
- `crates/alana10` (ALANA 0.10 6-micro-op algebra + autonomous synthesizer + 2-step counterfactual simulator)
- `crates/alana11` (ALANA 0.11 Path A 100% 0-FLOPs encyclopedic planner & copy-only realizer)
- `crates/alana_os/bridge` (native release stdio bridges importing `crates/alana08/src/` and `crates/alana10/src/` unmodified)

---

## 3. Machine-Checked Formal Verification in Standalone Lean 4.36.0 (`93` Theorems)

All 11 proof files in `proofs/` depend strictly on the bare **Lean 4.36.0 core** (**zero Mathlib**, **zero `sorryAx`**) and are accompanied by **30 intentionally corrupted negative proof controls** verified rejected by the Lean kernel:

```bash
python scripts/verify_lean_all.py
```

---

## 4. Regenerating All 8 Publication Figures & Compiling Both PDFs

All 8 figures (`paper/figs/fig1..fig8.{pdf,png}`) are computed deterministically from the locked JSON files in `results/`:

```bash
python paper/generate_figures.py
```

To recompile the English (`paper/alana_paper_en.pdf`, 19 pp.) and Spanish (`paper/alana_paper_es.pdf`, 16 pp.) manuscripts using `tectonic` or `pdflatex + bibtex`:

```bash
cd paper
tectonic alana_paper_en.tex
tectonic alana_paper_es.tex
```

---

## 5. Running the Live WebAssembly Demo & ALANA 1.0 Hybrid Cognitive OS

- **Browser WASM Demo (0 FLOPs, offline):**
  ```bash
  cd demo && python -m http.server 8080
  # Visit http://localhost:8080
  ```
- **ALANA 1.0 Hybrid Cognitive OS (Path B):** requires local [Ollama](https://ollama.com/) with `ollama pull qwen2.5:0.5b`:
  ```bash
  python crates/alana_os/alana_os.py --demo
  python crates/alana_os/alana_os.py --repl
  ```
