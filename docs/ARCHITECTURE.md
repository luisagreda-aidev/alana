# ALANA (v0.1 → v1.0) — Technical Lineage & Architecture Overview

This document provides an English engineering roadmap across all versions of the **ALANA** lineage (detailed mathematical proofs and empirical tables are in [paper/alana_paper_en.pdf](../paper/alana_paper_en.pdf); archival Spanish version-by-version lab protocols and research logs are preserved verbatim in [research_logs_es/](research_logs_es/)).

| Version | Location | Scientific Milestone | Formal Proofs (Lean 4) |
|---|---|---|---|
| **v0.1–v0.3** | `legacy/` | Presence-based RAM neurons, categorical LOBO subtraction, autonomous neurogenesis & pruning | `Alana.lean` (1), `Alana02.lean` (16), `Alana03.lean` (13) |
| **v0.4–v0.5** | `crates/alana04_05/` | Zero-dependency Rust core, $O(L)$ multiscale selective circuits (`−42.6%` error, `4.3–7.2 µs/q`), first 0-FLOPs causal UTF-8 byte LM | `Alana04.lean` (11) |
| **v0.6–v0.6.1** | `crates/alana06/`, `demo/` | 8-byte compact tables (`text8` 100 MB = `1.5563 BPB`), 2-bit singleton sketch, exact 0-FLOPs pure-integer ancestral sampler, strictly causal `Sel@80% pre`, `242 KB` WASM demo | `Alana06.lean` (11) |
| **v0.7** | `crates/alana07/` | Strictly $O(1)$ dual-view world state (current + historical provenance), bounded Hypothesis Committee (`MAX_HYPOTHESES=8`), LOBO natural-Spanish extractor (`48/48` order-swap, `3,000/3,000` bAbI) | `Alana07.lean` (9) |
| **v0.8** | `crates/alana08/` | Entity-Relevance Gating (`29,630` distractors filtered at `8,192` tokens), verified Copy/Citation Gate, controlled BPE-segment negative ablation, 4-SLM PyTorch competition (`+73.0 pp` over `Pointer-SLM`) | `Alana08.lean` (7) |
| **v0.9a / 0.9b** | `crates/alana09/` | Syntactic OOV Epistemic Frame Gate (`0.00%` 0-turn hallucinations, `598/600 = 99.67%` `Test-600`, `200/200` OOV Stress) + Pure-Integer `MPH-4B` (`4.56 B/entry`, `100%` occ.) + `IG-Matched LOBO` (`5.8×–6.45×` smaller) + bit-exact `ShardedColdStore` (`~19 MB` hot RAM) | `Alana09.lean` (7) |
| **v0.10** | `crates/alana10/` | Composable 6-micro-op algebra (`Bind`, `Unbind`, `Link`, `Unlink`, `AddInt`, `Guard`), autonomous Q&A program synthesis (`34/34` verbs, `+59.0 pp` over `0.8`), non-mutating 2-step counterfactual simulator & contradiction guard (`200/200 = 100%`) | `Alana10.lean` (8) |
| **v0.11 (Path A)** | `crates/alana11/`, `datasets/v11/` | `100%` 0-FLOPs Encyclopedic Discourse Planner (`212` real docs, `1.27 MB` shard, `1.84 MB` RAM), `60/60` copy-gated explanations (`0.46 ms`), `20/20` summaries, `29/30` (`96.7%`) trick abstentions vs. `Qwen2.5-0.5B`'s `80%` fabrications | `Alana11.lean` (6) |
| **v1.0 (Path B)** | `crates/alana_os/` | Verified Hybrid Cognitive OS coupling `0.8 + 0.10` Rust bridges + `qwen2.5:0.5b` behind `482.5×` context compression, `ZERO_LEAKAGE_DIRECT` abstention, mandatory `verify_or_fallback` (`57/398` drafts caught, `0` leaks), and disjoint `UnverifiedCreative` tagging | `Alana10OS.lean` (4) |
| **Total** | — | **7 Rust crates + Hybrid OS + 10 SHA-256 Locks (`139/139`, `0 drift`)** | **93 Theorems (`0 sorryAx`, `30/30` neg. ctrls)** |
