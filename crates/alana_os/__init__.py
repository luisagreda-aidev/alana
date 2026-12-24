"""ALANA 1.0 — Camino B: Hybrid Cognitive OS.

Couples ALANA's formally verified 0-FLOPs O(1) Rust engines (`alana08_bridge` + `alana10_bridge`)
with local pretrained `qwen2.5:0.5b` (Ollama) under a Mandatory Deterministic Post-Generation
Verification Gate (`verify_or_fallback`) and explicit disjoint epistemic provenance tags.
"""

from .alana_os import (
    AlanaHybridOS,
    CertifiedPacket,
    CognitiveRoute,
    DraftAuditResult,
    EpistemicTag,
    HybridTurnResult,
    OllamaTiming,
    route_turn,
    verify_or_fallback,
)

__all__ = [
    "AlanaHybridOS",
    "CertifiedPacket",
    "CognitiveRoute",
    "DraftAuditResult",
    "EpistemicTag",
    "HybridTurnResult",
    "OllamaTiming",
    "route_turn",
    "verify_or_fallback",
]
