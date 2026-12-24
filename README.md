# ALANA (v0.1 → v1.0)

**ALANA: Zero-FLOPs Discrete Circuits, Composable World-State Synthesis, and Verified Hybrid Cognitive Orchestration**

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281/zenodo.25588514-0077B5?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25588514)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--0761--9337-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-0761-9337)
[![Lean 4](https://img.shields.io/badge/Lean%204.36.0-93%20Theorems%20%7C%200%20sorryAx-6A3D9A)](proofs/)
[![Zero FLOPs Core](https://img.shields.io/badge/Core%20Compute-0%20FLOPs%20%7C%20O(1)-0D5C5C)](paper/alana_paper_en.pdf)
[![Rust](https://img.shields.io/badge/Rust-7%20Crates%20%7C%200%20Deps-DEA584?logo=rust&logoColor=black)](crates/)
[![SHA-256 Locks](https://img.shields.io/badge/SHA--256%20Locks-10%2F10%20(139%20files%2C%200%20drift)-2A9D8F)](scripts/verify_locks.py)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Shards-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/luisagreda-aidev/alana)
[![Live WASM Demo](https://img.shields.io/badge/Live%20WASM%20Demo-HF%20Space%200--FLOPs-1D3557)](https://huggingface.co/spaces/luisagreda-aidev/alana-demo)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

- **Author:** Luis Eduardo Agreda Gonzalez (*Independent Researcher, Caracas, Venezuela*)
- **Preprints (DOI `10.5281/zenodo.25588514`):** [English PDF (19 pp.)](paper/alana_paper_en.pdf) · [Spanish PDF (16 pp.)](paper/alana_paper_es.pdf) · [30 Verified Citations](paper/references.bib)
- **Live Browser Demo (242 KB WASM, 0 FLOPs, Zero GPUs):** [huggingface.co/spaces/luisagreda-aidev/alana-demo](https://huggingface.co/spaces/luisagreda-aidev/alana-demo)
- **Model Weights, Binary Shards & Formal Proofs:** [huggingface.co/luisagreda-aidev/alana](https://huggingface.co/luisagreda-aidev/alana)

---

<p align="center">
  <img src="paper/figs/fig1_architecture_overview.png" alt="ALANA Unified Architecture" width="96%"/>
</p>

## Abstract & Research Vision

**ALANA (v0.1–v1.0)** is a unified, zero-dependency Rust and WebAssembly cognitive architecture that separates **verifiable linguistic indexing, mutable world-state reasoning, autonomous micro-program synthesis, and epistemic verification**—all executing strictly at **0 floating-point operations (0 FLOPs)** and **$O(1)$ per-turn complexity**—from optional neural prose rendering.

Every experimental phase across `v0.4–v1.0` was cryptographically sealed prior to evaluation across **10 independent SHA-256 lock manifests** (`139/139` files verified, `0 drift`) and machine-checked by **93 standalone Lean 4.36.0 theorems** (`0 Mathlib`, `0 sorryAx`, `30/30` intentionally broken negative proof controls verified rejected) on a single commodity laptop CPU (**zero GPUs**).

---

## Six Key Verified Results

| Research Pillar | Version | Core Mechanism | Headline Locked Result (Zero GPUs) | Lean 4 |
|---|---|---|---|---:|
| **1. Exact LOBO 0-FLOPs LM & Ancestral Sampler** | `v0.1–0.6.1` | 8-bit UTF-8 causal factorization, 12 $O(1)$ channels, exact LOBO counterfactual subtraction, 0-FLOPs integer ancestral sampler, 242 KB WASM | Beats KN-6 on **8/8** cross-script/code/100 MB benchmarks and online adaptive PAQ `f64` on **7/8** ($p=1.000$); **`1.5563 BPB`** (`text8` 100M), **`1.1583 BPB`** (`Python` 3.12); $B=1 	o B=2$ phase drop **`−1.63 BPB`** | 52 thms |
| **2. Pure-Integer `MPH-4B` + Stolcke Compression** | `v0.9b` | Split-bucket Minimal Perfect Hash (`100%` occupancy, `4.56 B/entry`) + `IG-Matched LOBO` + bit-exact `ShardedColdStore` | **`5.8×–6.45×`** table compression: Spanish `83.25 → 14.28 MB` (< `SubwordGPT 16.8 MiB`), `WikiText-2` `254 → 39.4 MB`, `text8` `853 → 146.6 MB`; **`~19 MB`** hot RAM (`|ΔBPB| = 0`) | 4 thms |
| **3. $O(1)$ World State & OOV Epistemic Frame Gate** | `v0.7–0.9a` | Dual-view state + historical provenance, Entity-Relevance Gate (`29,630` distractors), 3-way syntactic OOV framing committee | **`48/48` (`100%`)** `Astra-48`, **`0/1,200` (`0.00%`)** hallucinations (0-turn) → **`598/600` (`99.67%`)** `Test-600` (only 7 clarifying Qs), **`200/200` (`100%`)** on 10 unseen framing cues, **`24/24`** at `8,192` tokens (`76 µs/turn`) | 19 thms |
| **4. Composable 6-Micro-Op Synthesis & Simulation** | `v0.10` | `Bind`, `Unbind`, `Link`, `Unlink`, signed `AddInt`, `Guard`; indexed Q&A program synthesis (`0` op labels) + non-mutating 2-step simulator | Synthesizes **`34/34`** verb micro-programs (4-op money-conserving `comprar`, 3-op atomic `intercambiar`); **`356/400` (`89.0%` FreeText, `100%` Oracle, `+59.0 pp` vs `0.8`)**; **`200/200` (`100%`)** 2-step What-If & contradiction guard (`0/30` FA) | 8 thms |
| **5. Path A — 100% 0-FLOPs Encyclopedic Planner** | `v0.11` | `212` real Spanish Wikipedia/guide docs (`1.27 MB` shard, `1.84 MB` RAM), hard $O(1)$ posting cap (`64`), IDF coverage gate, copy-only realizer | **`60/60` (`100%`)** copy-gated explanations (`0.46 ms`), **`20/20`** unseen summaries (`0.17 ms`), **`29/30` (`96.7%`)** trick abstentions (`0` fabrications vs. `80%` absurd fabrications by `Qwen2.5-0.5B` at `173,372×` slower) | 6 thms |
| **6. Path B — Verified Hybrid Cognitive OS** | `v1.0` | 0-FLOPs Rust core (`0.8+0.10`) + `qwen2.5:0.5b` behind `482.5×` context compression & mandatory `verify_or_fallback` gate | **`48/48`** `Astra-48`, **`114/120` (`95.0%`, `+65.8 pp` vs Qwen)** `Test-120` (`30/30` `<NONE>` via `ZERO_LEAKAGE_DIRECT`), **`8/8`** at `8,192w` (`1.07 s` vs `63.8 s`, **`59.7×` faster**), **`38/40` (`95.0%`, `+72.5 pp`)** compound `0.10`, **`57/398` (`14.3%`)** neural drafts caught (**`0` leaked corruptions**) | 4 thms |

---

<p align="center">
  <img src="paper/figs/fig7_slm_duel_and_o1_scaling.png" alt="Pretrained SLM Duel and O(1) Context Compression" width="95%"/>
</p>

<p align="center">
  <img src="paper/figs/fig8_dual_paths_and_verifier.png" alt="ALANA 0.11 Trick Guard and ALANA 1.0 Verifier Audit" width="95%"/>
</p>

---

## Repository Structure

```text
alana/
├── benchmarks/      # External baselines & duels (LightGBM, ByteGPT, PyTorch SLMs, SmolLM2/Qwen2.5 Ollama)
├── crates/          # 7 zero-dependency Rust crates (alana04_05..alana11) + alana_os (Hybrid Cognitive OS & bridges)
├── datasets/        # Locked evaluation datasets (v07, v08, v11 Spanish encyclopedic KB & SHA-256 manifests)
├── demo/            # Client-side 242 KB 0-FLOPs WebAssembly live demo (index.html, alana06.wasm, alana_es_demo.alana)
├── docs/            # English Architecture & Reproducibility guides + archived pre-evaluation Spanish protocols/logs
├── legacy/          # Historical v0.1–v0.3 Python prototype lineage (unit tests, oracles, interactive HTML panels)
├── paper/           # English (19 pp.) & Spanish (16 pp.) DOI-stamped PDFs, LaTeX sources, references.bib, 8 vector figs
├── proofs/          # All 11 standalone Lean 4.36.0 proof files (93 theorems, 0 Mathlib, 0 sorryAx) & verifiers
├── results/         # All 10 pre-evaluation SHA-256 lock manifests + exact locked JSON outputs & Lean logs
├── scripts/         # Unified one-command English verification runners (locks, Lean 4, Rust crates)
├── CITATION.cff     # Machine-readable citation metadata (DOI: 10.5281/zenodo.25588514)
├── LICENSE          # MIT License
├── README.md        # Project overview
└── SHA256SUMS.txt   # Master cryptographic SHA-256 manifest
```

---

## Quick Start & Independent Audit

Full step-by-step instructions are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```bash
# 1. Verify all 10 pre-evaluation SHA-256 lock manifests (139/139 files, 0 drift)
python scripts/verify_locks.py

# 2. Build & test all 7 zero-dependency Rust crates + Hybrid OS native bridges
python scripts/verify_rust_all.py

# 3. Verify all 93 standalone Lean 4.36.0 theorems + 30 broken-proof negative controls
python scripts/verify_lean_all.py

# 4. Regenerate all 8 publication figures (vector PDF + 300-DPI PNG) directly from locked JSONs
python paper/generate_figures.py

# 5. Launch the 0-FLOPs WebAssembly browser demo locally (or visit the live HF Space above)
cd demo && python -m http.server 8080

# 6. Run the ALANA 1.0 Hybrid Cognitive OS interactive CLI (requires local Ollama + qwen2.5:0.5b)
python crates/alana_os/alana_os.py --demo
```

---

## Citation

```bibtex
@misc{agreda2026alana,
  title        = {{ALANA}: Zero-{FLOPs} Discrete Circuits, Composable World-State Synthesis, and Verified Hybrid Cognitive Orchestration},
  author       = {Agreda Gonzalez, Luis Eduardo},
  year         = {2026},
  month        = dec,
  howpublished = {Zenodo Preprint, Independent Researcher, Caracas, Venezuela},
  doi          = {10.5281/zenodo.25588514},
  url          = {https://doi.org/10.5281/zenodo.25588514},
  note         = {ORCID: 0009-0005-0761-9337; 93 standalone Lean 4.36.0 theorems; GitHub: https://github.com/luisagreda-aidev/alana}
}
```
