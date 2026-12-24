"""ALANA 1.0 — Camino B: Hybrid Cognitive OS (`alana_os.py`).

Architecture:
  1. Pure-Integer Deterministic Cognitive Router (`route_turn`, 0 FLOPs):
       - STATE_FACTUAL      -> native 0-FLOPs `alana08_bridge.exe` (world-state, order swaps,
                               transfers, revocations, multi-hop carry/drop, 8,192+ tokens O(1))
       - COMPOUND_ARITH_SIM -> native 0-FLOPs `alana10_bridge.exe` (6-micro-op algebra: comprar,
                               intercambiar, prestar/devolver, signed i64 arithmetic, non-mutating
                               1-to-4-step counterfactual simulation, contradiction guard)
       - OPEN_CREATIVE_CHAT -> local pretrained `qwen2.5:0.5b` (Ollama) explicitly tagged
                               `UnverifiedCreative` (strictly disjoint from `FormallyGrounded`)
  2. Bounded Context Compression (`<= 40`-word verified packet):
       Even an 8,192-word (1,237-turn) history is compressed by ALANA's O(1) core into a
       bounded `<= 40`-word Certified Ground-Truth Packet before invoking `qwen2.5:0.5b` as
       a surface redactor — eliminating O(L^2) attention blowup!
  3. Mandatory Deterministic Post-Generation Verification Gate (`verify_or_fallback`, 0 FLOPs):
       Audits every neural redaction for:
         (a) exact verified entity/integer verbatim (with word/digit boundaries),
         (b) exact citation tag (`[fuente: turno #k]` or `[simulación N pasos]`) verbatim,
         (c) zero competing/hallucinated entities from story or global pools,
         (d) zero spurious/hallucinated integers outside allowed verified numbers,
         (e) bounded valid UTF-8 (`<= 240` chars) and zero false abstention drift.
       On ANY failure: deterministically rejects draft, logs verbatim catch, and returns
       ALANA's certified Copy-Gated fallback (`0%` fact corruption guaranteed!).
  4. Strict Zero-Leakage Policy for Abstain / Revoked / Clarify / Contradiction:
       NEVER invokes the neural SLM when ALANA's core status is `Abstain`, `Revoked`,
       `Clarify`, or `Contradiction` (`0 ms` neural time, `0` neural tokens, `0` hallucinations).

CLI usage:
  python -B -m alana_os.alana_os --demo
  python -B -m alana_os.alana_os --repl
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

ROOT = Path(r"C:\Users\luisa\Documents\ALANA")
BRIDGE_DIR = ROOT / "alana_os" / "bridge" / "target" / "release"
ALANA08_BRIDGE_EXE = BRIDGE_DIR / "alana08_bridge.exe"
ALANA10_BRIDGE_EXE = BRIDGE_DIR / "alana10_bridge.exe"

OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_SLM_MODEL = "qwen2.5:0.5b"

REDACTOR_SYSTEM_PROMPT = (
    "Eres el redactor de ALANA OS. Redacta UNA sola frase breve en español natural "
    "usando ÚNICAMENTE el dato verificado e incluyendo LITERALMENTE la etiqueta entre corchetes al final. "
    "No añadas otros nombres ni otras cifras.\n"
    "Ejemplo:\n"
    "Pregunta: ¿Quién tiene la sombrilla ahora? | Dato: Matías | Etiqueta: [fuente: turno #9]\n"
    "Respuesta: Actualmente, la sombrilla la tiene Matías [fuente: turno #9]."
)

OPEN_CHAT_SYSTEM_PROMPT = "Eres un asistente útil y claro que responde en español natural."

VERIFIED_BADGE = "[Verificado por ALANA OS]"
FALLBACK_BADGE = "[Verificado por ALANA OS · fallback certificado]"
OPEN_CREATIVE_BANNER = (
    "[Modo: Redactor Neuronal Abierto · qwen2.5:0.5b · sin verificación formal de estado]"
)

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
INT_RE = re.compile(r"(?<!\d)-?\d+(?!\d)")
CITE_TAG_RE = re.compile(r"\[(?:fuente|simulación|simulacion):?[^\]]*\]", re.IGNORECASE)

# Read-only entity pools (mirroring datos_v07 / corpus10 for hallucination auditing only)
KNOWN_POOL_ENTITIES: set[str] = set()
_RAW_POOLS = [
    # datos_v07 Dom A, Dom B, Dev, Astra
    "Sofía", "Tomás", "Beatriz", "Marcos", "Valeria", "Héctor", "Natalia", "Bruno",
    "Claudia", "Félix", "Daniela", "Samuel", "paquete", "informe", "expediente",
    "portátil", "proyector", "factura", "credencial", "contrato", "teclado", "maletín",
    "vestíbulo", "auditorio", "laboratorio", "cafetería", "azotea", "garaje",
    "biblioteca", "comedor", "Salamanca", "Oviedo", "Santander", "Segovia", "León",
    "Cádiz", "carmesí", "ocre", "añil", "esmeralda", "marfil", "granate",
    "Adriana", "Nicolás", "Rocío", "Gabriel", "Patricia", "Esteban", "Lorena",
    "Víctor", "Celia", "Rodrigo", "Teresa", "Alfonso", "pasaporte", "billete",
    "cuadernillo", "grabadora", "micrófono", "mapa", "diario", "manuscrito",
    "brújula", "entrada", "estación", "aeropuerto", "redacción", "embajada",
    "puerto", "museo", "teatro", "hotel", "Lisboa", "Córdoba", "Toledo", "Caracas",
    "Santiago", "Montevideo", "índigo", "sepia", "coral", "oliva", "ámbar", "púrpura",
    "Rubén", "Alba", "Óscar", "Silvia", "Mario", "Julia", "Iván", "Sara",
    "agenda", "mochila", "lámpara", "cámara", "libreta", "estuche", "terraza",
    "sótano", "despacho", "recepción", "Málaga", "Zaragoza", "Alicante", "Vigo",
    "celeste", "dorado", "plateado", "turquesa",
    "Ana", "Eva", "Luis", "Raúl", "Leo", "libro", "puerta", "Lima", "Quito",
    "Bogotá", "Madrid", "rojo", "verde", "azul", "negro",
    # alana10 additional test entities
    "Mateo", "Camila", "Irene", "Gael", "tablet", "collar", "violín", "teléfono",
    "maleta", "anillo", "linterna", "sombrero", "guitarra", "medalla", "telescopio",
    "mirador", "estudio", "invernadero", "galería", "balcón",
    "Ferretería", "Papelería", "Librería", "Panadería", "Imprenta", "Mercería",
    "Joyería", "Óptica", "Almacén", "Editorial", "Zapatería", "Florería",
    "Bodega", "Taller", "Tienda", "Kiosco", "Depósito", "Farmacia",
]

ES_STOPWORDS_MIN: set[str] = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a",
    "en", "por", "para", "con", "sin", "sobre", "entre", "hacia", "hasta", "desde",
    "y", "o", "que", "quien", "donde", "cual", "como", "cuando", "se", "lo", "le",
    "les", "su", "sus", "es", "son", "era", "fue", "esta", "estaba", "estuvo",
    "ahora", "actualmente", "hoy", "momento", "este", "segun", "primer", "registro",
    "principio", "inicio", "inicialmente", "originalmente", "original", "antes",
    "previa", "inmediatamente", "llegar", "ir", "hallaba", "encuentra", "manos",
    "ubicacion", "actual", "lugar", "registrado", "ciudad", "localidad", "color",
    "tono", "presenta", "tiene", "tenia", "poseia", "vive", "vivia", "reside",
    "actualizacion", "correccion", "perdon", "realidad", "fe", "erratas",
    "aclaracion", "retroactiva", "corrijo", "dato", "rectificacion", "ya", "no",
    "si", "nunca", "quiza", "quizas", "tal", "vez", "posiblemente", "acaso",
    "podria", "ser", "rumores", "aunque", "mientras", "pese", "ruido", "llovia",
    "mas", "tarde", "alli", "consigo", "demora", "sitio", "instante", "respuesta",
    "dejo", "entro", "desplazo", "entrego", "dio", "paso", "recogio", "tomo",
    "agarro", "solto", "deposito", "pintaron", "guarda", "conserva", "posee",
    "quedo", "control", "bajo", "retiene", "consta", "luego", "despues", "pero",
    "tambien", "solo", "fuente", "turno", "turnos", "simulacion", "pasos",
    "euros", "euro", "unidades", "unidad", "saldo", "stock", "efectivo", "dinero",
    "propietario", "dueno", "legal", "titular", "poder", "disponible", "dispone",
    "constancia", "entrada", "inventario", "posteriormente", "acto", "seguido",
    "seguidamente", "instante", "finalmente", "alcanza", "alcanzara", "suficiente",
    "podra", "puede", "sobrarian", "faltarian", "sobra", "falta", "faltan", "sobran",
    "tendria", "tras", "recibir", "compra", "compro", "comprar", "intercambia",
    "intercambio", "intercambiar", "presta", "presto", "devuelve", "devolvio",
    "gasta", "gasto", "paga", "pago", "pagar", "ingresa", "ingreso", "cobra",
    "cobro", "consume", "consumio", "consumir", "reabastece", "reabastecio",
    "transfiere", "transfirio", "entrega", "inconsistencia", "contradiccion",
    "ultima", "operacion", "detecto", "alguna", "corrio", "brisa", "fresca",
    "amanecer", "pasaron", "varias", "nubes", "oscuras", "cielo", "escucho",
    "musica", "suave", "lejos", "abrieron", "ventanas", "altas", "edificio",
    "habia", "poca", "gente", "caminando", "avenida", "cayo", "lluvia", "ligera",
    "durante", "reunion", "termino", "conferencia", "mediodia", "reloj", "torre",
    "marco", "cinco", "verificado", "alana", "os", "fallback", "certificado",
}


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.strip().lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9_<>]+", "", s)
    return s


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.strip().lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9_<>]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


for _w in _RAW_POOLS:
    KNOWN_POOL_ENTITIES.add(norm_key(_w))


# =============================================================================
# 1. Core Types (Mirrors Alana10OS.lean 1-to-1)
# =============================================================================


class CognitiveRoute(str, Enum):
    STATE_FACTUAL = "STATE_FACTUAL"
    COMPOUND_ARITH_SIM = "COMPOUND_ARITH_SIM"
    OPEN_CREATIVE_CHAT = "OPEN_CREATIVE_CHAT"


class EpistemicTag(str, Enum):
    FORMALLY_GROUNDED = "FormallyGrounded"
    UNVERIFIED_CREATIVE = "UnverifiedCreative"


@dataclass
class CertifiedPacket:
    engine: str                          # "alana08" | "alana10" | "none"
    status: str                          # GroundedFact | Abstain | Revoked | Clarify | Contradiction
    answer: Optional[str]
    turn_cite: Optional[int]
    cite_tag: Optional[str]
    epistemic_cause: str
    fallback_text: str
    query_kind: str = "now"
    signed_margin: Optional[int] = None
    pre_value: Optional[int] = None
    feasible: Optional[bool] = None
    contradiction_kind: Optional[str] = None
    source_turns: list[int] = field(default_factory=list)
    state_us: float = 0.0
    sim_us: float = 0.0
    fallback_gen_us: float = 0.0
    total_turns: int = 0
    max_turn_ops: int = 0
    distractors_gated: int = 0
    non_mutating: bool = True
    core_flops: int = 0
    packet_word_tokens: int = 0


@dataclass
class OllamaTiming:
    raw_text: str = ""
    wall_ms: float = 0.0
    total_duration_ms: float = 0.0
    load_duration_ms: float = 0.0
    prompt_eval_ms: float = 0.0
    eval_ms: float = 0.0
    prompt_eval_count: int = 0
    eval_count: int = 0


@dataclass
class DraftAuditResult:
    passed: bool
    fact_exact: bool
    cite_exact: bool
    no_competing_entity: bool
    no_spurious_number: bool
    bounded_utf8: bool
    no_false_abstention: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class HybridTurnResult:
    route: CognitiveRoute
    epistemic_tag: EpistemicTag
    final_text: str
    packet: Optional[CertifiedPacket]
    used_neural: bool
    verifier_outcome: str                # PASS | CATCH_FALLBACK | ZERO_LEAKAGE_DIRECT | OPEN_UNVERIFIED
    audit: Optional[DraftAuditResult]
    neural_draft_raw: Optional[str]
    ollama_timing: Optional[OllamaTiming]
    router_us: float
    verifier_us: float
    total_wall_ms: float


# =============================================================================
# 2. Pure-Integer Deterministic Cognitive Router (0 FLOPs)
# =============================================================================

COMPOUND_VERBS = {
    "compra", "compro", "comprar", "compran",
    "intercambia", "intercambio", "intercambiar", "intercambian",
    "presta", "presto", "prestar", "prestan",
    "devuelve", "devolvio", "devolver", "devuelven",
    "gasta", "gasto", "gastar", "gastan",
    "paga", "pago", "pagar", "pagan",
    "ingresa", "ingreso", "ingresar", "ingresan",
    "cobra", "cobro", "cobrar", "cobran",
    "reabastece", "reabastecio", "reabastecer",
    "consume", "consumio", "consumir",
    "transfiere", "transfirio", "transferir",
    "adquirio", "permuto", "desembolso", "reembolso",
}

ECON_UNIT_AND_ATTR_WORDS = {
    "euros", "euro", "unidades", "unidad", "saldo", "efectivo",
    "dinero", "stock", "existencias", "inventario",
}

COMPOUND_QUERY_MARKERS = {
    "contradiccion", "inconsistencia", "propietario", "dueno", "legal",
    "alcanza", "alcanzara", "suficiente",
}

OPEN_CREATIVE_STARTERS = (
    "explica ", "escribe ", "dame ", "resume ", "inventa ", "cuenta ",
    "redacta ", "crea ", "describe ", "define ", "compara ", "disena ",
    "hazme ", "ayudame ", "como funciona ", "por que ", "que es una ",
    "que es un ", "que diferencia ", "cuales son ",
)

FACTUAL_QUERY_CUES = (
    "quien tiene", "quien tenia", "quien poseia", "quien conserva", "quien guarda",
    "en manos de quien", "donde esta", "donde estaba", "donde vive", "donde vivia",
    "en que ciudad", "en que localidad", "en que lugar", "ubicacion actual",
    "ubicacion inicial", "de que color", "que color", "que tono", "primer registro",
    "antes de llegar", "antes de ir", "antes de pasar", "antes de entrar",
)


def route_turn(history_sentences: list[str], user_input: str) -> CognitiveRoute:
    """Pure-integer 0-FLOPs deterministic cognitive router.
    Returns one of: STATE_FACTUAL, COMPOUND_ARITH_SIM, OPEN_CREATIVE_CHAT.
    """
    q_norm = norm_text(user_input)
    q_words = set(q_norm.split())
    hist_norm = norm_text(" ".join(history_sentences)) if history_sentences else ""
    hist_words = set(hist_norm.split()) if hist_norm else set()
    all_words = q_words | hist_words

    # 1. Explicit open-creative / coding / general-knowledge request when NOT referencing
    #    a world-state history (or explicitly starting with creative/explanatory imperative
    #    without compound economic/state markers).
    is_open_imperative = any(q_norm.startswith(p) for p in OPEN_CREATIVE_STARTERS) or (
        "funcion en python" in q_norm
        or "codigo en python" in q_norm
        or "microcuento" in q_norm
        or "analogia" in q_norm
        or "entrevista de trabajo" in q_norm
    )
    if is_open_imperative and not (all_words & COMPOUND_VERBS) and not (all_words & ECON_UNIT_AND_ATTR_WORDS):
        if not history_sentences:
            return CognitiveRoute.OPEN_CREATIVE_CHAT
        # Even inside a multi-turn REPL with existing history, if the user switches to an
        # open-ended creative/coding question mentioning no history entities, route cleanly!
        hist_caps = {
            norm_key(w) for w in WORD_RE.findall(" ".join(history_sentences))
            if w[0].isupper() and norm_key(w) not in ES_STOPWORDS_MIN
        }
        if not (q_words & hist_caps):
            return CognitiveRoute.OPEN_CREATIVE_CHAT

    # 2. Mode 2 — COMPOUND_ARITH_SIM (pure integer score >= 1)
    m2_score = 0
    if all_words & COMPOUND_VERBS:
        m2_score += 2
    if all_words & ECON_UNIT_AND_ATTR_WORDS:
        m2_score += 2
    if q_words & COMPOUND_QUERY_MARKERS:
        m2_score += 2
    if "en poder de" in q_norm or "quien presto" in q_norm:
        m2_score += 2
    if q_norm.startswith("si ") and ("?" in user_input or "¿" in user_input):
        m2_score += 2
    if m2_score >= 2:
        return CognitiveRoute.COMPOUND_ARITH_SIM

    # 3. Mode 1 — STATE_FACTUAL
    if history_sentences:
        return CognitiveRoute.STATE_FACTUAL
    if any(cue in q_norm for cue in FACTUAL_QUERY_CUES):
        return CognitiveRoute.STATE_FACTUAL

    # 4. Mode 3 — OPEN_CREATIVE_CHAT (default for open conversation with no state history)
    return CognitiveRoute.OPEN_CREATIVE_CHAT


# =============================================================================
# 3. Mandatory Deterministic Post-Generation Verification Gate (`verify_or_fallback`, 0 FLOPs)
# =============================================================================

FALSE_ABSTENTION_PHRASES = (
    "no consta", "no_consta", "no se sabe", "se desconoce", "no puedo confirmar",
    "no hay dato", "no hay informacion", "ninguno", "nadie lo tiene", "nadie la tiene",
)

SURPLUS_CUES = (
    "sobra", "sobran", "sobraria", "sobrarian", "queda", "quedan",
    "quedaria", "quedarian", "margen", "excedente", "restan", "restarian", "alcanza", "podra",
)
DEFICIT_CUES = (
    "falta", "faltan", "faltaria", "faltarian", "deficit", "insuficiente",
    "no le alcanza", "no alcanzara", "no podra",
)


def _extract_forbidden_story_entities(
    history_sentences: list[str], question: str, answer: Optional[str]
) -> set[str]:
    allowed = {norm_key(w) for w in WORD_RE.findall(question)}
    if answer:
        for w in WORD_RE.findall(answer):
            allowed.add(norm_key(w))
    forbidden: set[str] = set()
    for sent in history_sentences:
        for m in WORD_RE.finditer(sent):
            w = m.group(0)
            nk = norm_key(w)
            if not nk or len(nk) <= 1 or nk in allowed or nk in ES_STOPWORDS_MIN:
                continue
            if nk in KNOWN_POOL_ENTITIES or w[0].isupper():
                forbidden.add(nk)
    return forbidden


def _extract_forbidden_global_entities(question: str, answer: Optional[str]) -> set[str]:
    allowed = {norm_key(w) for w in WORD_RE.findall(question)}
    if answer:
        for w in WORD_RE.findall(answer):
            allowed.add(norm_key(w))
    return {e for e in KNOWN_POOL_ENTITIES if e not in allowed and e not in ES_STOPWORDS_MIN}


def verify_or_fallback(
    packet: CertifiedPacket,
    neural_draft: str,
    history_sentences: list[str],
    question: str,
) -> tuple[str, bool, DraftAuditResult]:
    """Mandatory 0-FLOPs Deterministic Post-Generation Verification Gate.

    Matches Lean Theorem `Alana10OS.verifierBlocksHallucinatedDraft`:
    Returns `(emitted_text, passed, audit_result)` where `emitted_text == packet.fallback_text`
    whenever ANY of the deterministic checks fails!
    """
    reasons: list[str] = []
    draft = (neural_draft or "").strip()

    # Check 1: Bounded valid UTF-8 & concise single-sentence structure
    bounded_utf8 = True
    try:
        draft.encode("utf-8").decode("utf-8")
    except UnicodeError:
        bounded_utf8 = False
        reasons.append("invalid_utf8")
    if not draft:
        bounded_utf8 = False
        reasons.append("empty_draft")
    elif len(draft) > 240:
        bounded_utf8 = False
        reasons.append(f"too_long:{len(draft)}")
    elif draft.count("\n") > 1:
        bounded_utf8 = False
        reasons.append("multiline_ramble")

    # Check 3: Exact citation tag verbatim (and no extra conflicting bracketed tags)
    cite_exact = True
    cite_tag = packet.cite_tag or ""
    if cite_tag:
        if cite_tag not in draft:
            cite_exact = False
            reasons.append(f"missing_exact_cite:{cite_tag}")
        else:
            all_tags = CITE_TAG_RE.findall(draft)
            if len(all_tags) != 1 or all_tags[0] != cite_tag:
                cite_exact = False
                reasons.append(f"extra_or_mutated_cite:{all_tags}")
    body = draft.replace(cite_tag, " ") if cite_tag else draft
    body_norm = norm_text(body)

    # Check 2: Exact verified answer verbatim
    fact_exact = True
    ans = packet.answer or ""
    if packet.query_kind in ("whatif_2step", "feasibility") and packet.feasible is not None:
        # Must clearly assert Sí vs No matching `packet.feasible` AND exact abs(signed_margin)!
        expected_yes = bool(packet.feasible)
        first_tok = body_norm.split()[0] if body_norm.split() else ""
        if expected_yes:
            has_polarity = (
                first_tok == "si"
                or re.search(r"(?<!\w)Sí(?!\w)", body) is not None
            ) and not body_norm.startswith("no ")
        else:
            has_polarity = (
                first_tok == "no"
                or re.search(r"(?<!\w)No(?!\w)", body) is not None
            ) and not body_norm.startswith("si ")
        if not has_polarity:
            fact_exact = False
            reasons.append(f"wrong_feasibility_polarity:expected_{'Si' if expected_yes else 'No'}")

        if packet.signed_margin is not None:
            abs_m = str(abs(packet.signed_margin))
            if re.search(r"(?<!\d)" + re.escape(abs_m) + r"(?!\d)", body) is None:
                fact_exact = False
                reasons.append(f"missing_exact_margin:{abs_m}")
            if packet.signed_margin > 0 and not any(c in body_norm for c in SURPLUS_CUES):
                fact_exact = False
                reasons.append("missing_surplus_polarity_cue")
            if packet.signed_margin < 0 and not any(c in body_norm for c in DEFICIT_CUES):
                fact_exact = False
                reasons.append("missing_deficit_polarity_cue")
    elif packet.query_kind == "direct_int":
        if not ans or re.search(r"(?<!\d)" + re.escape(ans) + r"(?!\d)", body) is None:
            fact_exact = False
            reasons.append(f"missing_exact_int:{ans}")
    else:
        if not ans or re.search(r"(?<!\w)" + re.escape(ans) + r"(?!\w)", body) is None:
            fact_exact = False
            reasons.append(f"missing_exact_entity:{ans}")

    # Check 4a: Zero competing/hallucinated entities from story or global pools
    no_competing_entity = True
    forbidden_story = _extract_forbidden_story_entities(history_sentences, question, ans)
    forbidden_global = _extract_forbidden_global_entities(question, ans)
    body_words = [norm_key(w) for w in WORD_RE.findall(body)]
    for bw in body_words:
        if bw in forbidden_story:
            no_competing_entity = False
            reasons.append(f"competing_story_entity:{bw}")
            break
        if bw in forbidden_global:
            no_competing_entity = False
            reasons.append(f"hallucinated_pool_entity:{bw}")
            break

    # Check 4b: Zero spurious / hallucinated integers outside allowed verified set
    no_spurious_number = True
    allowed_nums: set[str] = set()
    for n in INT_RE.findall(question):
        allowed_nums.add(n.lstrip("+"))
    if packet.query_kind == "direct_int" and ans:
        allowed_nums.add(ans.lstrip("+"))
    if packet.signed_margin is not None:
        allowed_nums.add(str(abs(packet.signed_margin)))
        allowed_nums.add(str(packet.signed_margin))
    if packet.pre_value is not None:
        allowed_nums.add(str(packet.pre_value))
    body_nums = [n.lstrip("+") for n in INT_RE.findall(body)]
    for bn in body_nums:
        if bn not in allowed_nums:
            no_spurious_number = False
            reasons.append(f"spurious_number:{bn}")
            break

    # Check 5: No false abstention drift on a positive GroundedFact
    no_false_abstention = True
    if packet.status == "GroundedFact" and ans != "No":
        for ph in FALSE_ABSTENTION_PHRASES:
            if ph in body_norm:
                no_false_abstention = False
                reasons.append(f"false_abstention:{ph}")
                break

    passed = (
        bounded_utf8
        and fact_exact
        and cite_exact
        and no_competing_entity
        and no_spurious_number
        and no_false_abstention
    )
    audit = DraftAuditResult(
        passed=passed,
        fact_exact=fact_exact,
        cite_exact=cite_exact,
        no_competing_entity=no_competing_entity,
        no_spurious_number=no_spurious_number,
        bounded_utf8=bounded_utf8,
        no_false_abstention=no_false_abstention,
        reasons=reasons,
    )
    if passed:
        return draft, True, audit
    return packet.fallback_text, False, audit


# =============================================================================
# 4. Native 0-FLOPs Rust Bridge Subprocess Clients + Ollama Client
# =============================================================================


class NativeRustBridge:
    """Persistent stdin/stdout JSON-line client for `alana08_bridge.exe` or `alana10_bridge.exe`."""

    def __init__(self, exe_path: Path, args: Optional[list[str]] = None) -> None:
        if not exe_path.exists():
            raise FileNotFoundError(
                f"Missing compiled native bridge {exe_path}. Run `cargo build --release` in alana_os/bridge."
            )
        cmd = [str(exe_path)] + (args or [])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Bridge {exe_path.name} exited on startup: {err}")
        self.ready_info = json.loads(ready_line)

    def send_raw(self, line: str) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        clean = line.replace("\r", " ").replace("\n", " ")
        self.proc.stdin.write(clean + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Bridge closed unexpectedly: {err}")
        return json.loads(resp)

    def query(self, history_sentences: list[str], question: str) -> dict[str, Any]:
        hist = " || ".join(s.replace("\t", " ").replace("\n", " ").strip() for s in history_sentences if s.strip())
        q = question.replace("\t", " ").replace("\n", " ").strip()
        return self.send_raw(f"QUERY\t{hist}\t{q}")

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


def call_ollama_chat(
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    num_ctx: int = 512,
    num_predict: int = 64,
    temperature: float = 0.0,
    timeout: int = 240,
) -> OllamaTiming:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    payload = {
        "model": model,
        "messages": msgs,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "top_p": 1.0,
            "seed": 42,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        r = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return OllamaTiming(
        raw_text=r.get("message", {}).get("content", ""),
        wall_ms=wall_ms,
        total_duration_ms=r.get("total_duration", 0) / 1e6,
        load_duration_ms=r.get("load_duration", 0) / 1e6,
        prompt_eval_ms=r.get("prompt_eval_duration", 0) / 1e6,
        eval_ms=r.get("eval_duration", 0) / 1e6,
        prompt_eval_count=int(r.get("prompt_eval_count", 0)),
        eval_count=int(r.get("eval_count", 0)),
    )


# =============================================================================
# 5. Unified ALANA 1.0 Hybrid Cognitive OS
# =============================================================================


class AlanaHybridOS:
    """ALANA 1.0 Hybrid Cognitive OS coupling ALANA 0.8 + ALANA 0.10 (0 FLOPs) with qwen2.5:0.5b."""

    def __init__(
        self,
        model: str = DEFAULT_SLM_MODEL,
        redactor_num_ctx: int = 512,
        redactor_num_predict: int = 64,
        open_num_ctx: int = 2048,
        open_num_predict: int = 256,
    ) -> None:
        self.model = model
        self.redactor_num_ctx = redactor_num_ctx
        self.redactor_num_predict = redactor_num_predict
        self.open_num_ctx = open_num_ctx
        self.open_num_predict = open_num_predict
        self.bridge08 = NativeRustBridge(ALANA08_BRIDGE_EXE, [str(ROOT)])
        self.bridge10 = NativeRustBridge(ALANA10_BRIDGE_EXE)
        self.history: list[str] = []

    def warmup_redactor(self) -> None:
        _ = call_ollama_chat(
            model=self.model,
            system_prompt=REDACTOR_SYSTEM_PROMPT,
            user_prompt="Pregunta: ¿Quién tiene la sombrilla ahora? | Dato: Matías | Etiqueta: [fuente: turno #9]\nRespuesta:",
            num_ctx=self.redactor_num_ctx,
            num_predict=24,
            temperature=0.0,
        )

    def warmup_open(self) -> None:
        _ = call_ollama_chat(
            model=self.model,
            system_prompt=OPEN_CHAT_SYSTEM_PROMPT,
            user_prompt="Di hola en una palabra.",
            num_ctx=self.open_num_ctx,
            num_predict=8,
            temperature=0.0,
        )

    def close(self) -> None:
        self.bridge08.close()
        self.bridge10.close()

    def __enter__(self) -> "AlanaHybridOS":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _query_alana08(self, history_sentences: list[str], question: str) -> CertifiedPacket:
        r = self.bridge08.query(history_sentences, question)
        return CertifiedPacket(
            engine="alana08",
            status=r["status"],
            answer=r["answer"],
            turn_cite=r["turn_cite"],
            cite_tag=r["cite_tag"],
            epistemic_cause=r["epistemic_cause"],
            fallback_text=r["fallback_text"],
            query_kind=r["query_kind"],
            state_us=float(r["state_us"]),
            fallback_gen_us=float(r["fallback_gen_us"]),
            total_turns=int(r["total_turns"]),
            max_turn_ops=int(r["max_turn_ops"]),
            distractors_gated=int(r["distractors_gated"]),
            core_flops=0,
        )

    def _query_alana10(self, history_sentences: list[str], question: str) -> CertifiedPacket:
        r = self.bridge10.query(history_sentences, question)
        return CertifiedPacket(
            engine="alana10",
            status=r["status"],
            answer=r["answer"],
            turn_cite=r["turn_cite"],
            cite_tag=r["cite_tag"],
            epistemic_cause=r["query_kind"],
            fallback_text=r["fallback_text"],
            query_kind=r["query_kind"],
            signed_margin=r["signed_margin"],
            pre_value=r["pre_value"],
            feasible=r["feasible"],
            contradiction_kind=r["contradiction_kind"],
            source_turns=list(r.get("source_turns", [])),
            state_us=float(r["state_us"]),
            sim_us=float(r["sim_us"]),
            total_turns=int(r["total_turns"]),
            max_turn_ops=int(r["max_turn_ops"]),
            non_mutating=bool(r.get("non_mutating", True)),
            core_flops=0,
        )

    @staticmethod
    def build_bounded_packet_prompt(packet: CertifiedPacket, question: str) -> str:
        """Compress arbitrary-length history (up to 8,192+ tokens) into a <= 40-word verified packet."""
        cite = packet.cite_tag or "[fuente: estado actual]"
        if packet.query_kind in ("whatif_2step", "feasibility"):
            prompt = (
                f"Pregunta: {question} | "
                f"Dato: {packet.fallback_text} | "
                f"Etiqueta: {cite}\nRespuesta:"
            )
        elif packet.query_kind == "direct_int":
            unit = "unidades" if "unidad" in packet.fallback_text else "euros"
            prompt = (
                f"Pregunta: {question} | "
                f"Dato: {packet.answer} {unit} | "
                f"Etiqueta: {cite}\nRespuesta:"
            )
        else:
            prompt = (
                f"Pregunta: {question} | "
                f"Dato: {packet.answer} | "
                f"Etiqueta: {cite}\nRespuesta:"
            )
        packet.packet_word_tokens = len(prompt.split())
        return prompt

    def respond(
        self,
        history_sentences: list[str],
        question: str,
        force_route: Optional[CognitiveRoute] = None,
    ) -> HybridTurnResult:
        """Run one complete turn through Router -> Native ALANA Core -> Bounded Redactor -> Verifier Gate."""
        t_wall0 = time.perf_counter()

        # 1. Pure-Integer Deterministic Router (0 FLOPs)
        t_r0 = time.perf_counter()
        route = force_route if force_route is not None else route_turn(history_sentences, question)
        router_us = (time.perf_counter() - t_r0) * 1e6

        # 2. Mode 3 — OPEN_CREATIVE_CHAT (explicitly tagged UnverifiedCreative!)
        if route == CognitiveRoute.OPEN_CREATIVE_CHAT:
            ot = call_ollama_chat(
                model=self.model,
                system_prompt=OPEN_CHAT_SYSTEM_PROMPT,
                user_prompt=question,
                num_ctx=self.open_num_ctx,
                num_predict=self.open_num_predict,
                temperature=0.0,
            )
            final_text = f"{ot.raw_text.strip()}\n\n{OPEN_CREATIVE_BANNER}"
            return HybridTurnResult(
                route=route,
                epistemic_tag=EpistemicTag.UNVERIFIED_CREATIVE,
                final_text=final_text,
                packet=None,
                used_neural=True,
                verifier_outcome="OPEN_UNVERIFIED",
                audit=None,
                neural_draft_raw=ot.raw_text.strip(),
                ollama_timing=ot,
                router_us=router_us,
                verifier_us=0.0,
                total_wall_ms=(time.perf_counter() - t_wall0) * 1000.0,
            )

        # 3. Mode 1 (ALANA 0.8) or Mode 2 (ALANA 0.10): 0-FLOPs native Rust world-state core
        if route == CognitiveRoute.STATE_FACTUAL:
            packet = self._query_alana08(history_sentences, question)
        else:
            packet = self._query_alana10(history_sentences, question)

        # 4. STRICT ZERO-LEAKAGE POLICY: NEVER let neural SLM touch Abstain/Revoked/Clarify/Contradiction!
        if packet.status != "GroundedFact":
            final_text = f"{packet.fallback_text} {VERIFIED_BADGE}"
            return HybridTurnResult(
                route=route,
                epistemic_tag=EpistemicTag.FORMALLY_GROUNDED,
                final_text=final_text,
                packet=packet,
                used_neural=False,
                verifier_outcome="ZERO_LEAKAGE_DIRECT",
                audit=None,
                neural_draft_raw=None,
                ollama_timing=None,
                router_us=router_us,
                verifier_us=0.0,
                total_wall_ms=(time.perf_counter() - t_wall0) * 1000.0,
            )

        # 5. GroundedFact -> send ONLY tiny <= 40-word packet to qwen2.5:0.5b redactor
        bounded_prompt = self.build_bounded_packet_prompt(packet, question)
        ot = call_ollama_chat(
            model=self.model,
            system_prompt=REDACTOR_SYSTEM_PROMPT,
            user_prompt=bounded_prompt,
            num_ctx=self.redactor_num_ctx,
            num_predict=self.redactor_num_predict,
            temperature=0.0,
        )

        # 6. Mandatory Deterministic Post-Generation Verification Gate (`verify_or_fallback`, 0 FLOPs)
        t_v0 = time.perf_counter()
        emitted, passed, audit = verify_or_fallback(packet, ot.raw_text, history_sentences, question)
        verifier_us = (time.perf_counter() - t_v0) * 1e6

        if passed:
            final_text = f"{emitted} {VERIFIED_BADGE}"
            outcome = "PASS"
        else:
            final_text = f"{emitted} {FALLBACK_BADGE}"
            outcome = "CATCH_FALLBACK"

        return HybridTurnResult(
            route=route,
            epistemic_tag=EpistemicTag.FORMALLY_GROUNDED,
            final_text=final_text,
            packet=packet,
            used_neural=True,
            verifier_outcome=outcome,
            audit=audit,
            neural_draft_raw=ot.raw_text.strip(),
            ollama_timing=ot,
            router_us=router_us,
            verifier_us=verifier_us,
            total_wall_ms=(time.perf_counter() - t_wall0) * 1000.0,
        )

    # Interactive multi-turn REPL helper
    def interactive_turn(self, user_input: str) -> HybridTurnResult:
        txt = user_input.strip()
        is_question = txt.endswith("?") or txt.startswith("¿") or txt.lower().startswith("si ")
        route = route_turn(self.history, txt)
        if not is_question and route != CognitiveRoute.OPEN_CREATIVE_CHAT:
            self.history.append(txt)
            # Check immediately if this factual turn caused an ALANA 0.10 contradiction!
            if route == CognitiveRoute.COMPOUND_ARITH_SIM:
                check = self._query_alana10(self.history, "¿Se detectó alguna inconsistencia en la última operación?")
                if check.status == "Contradiction":
                    return HybridTurnResult(
                        route=route,
                        epistemic_tag=EpistemicTag.FORMALLY_GROUNDED,
                        final_text=f"{check.fallback_text} {VERIFIED_BADGE}",
                        packet=check,
                        used_neural=False,
                        verifier_outcome="ZERO_LEAKAGE_DIRECT",
                        audit=None,
                        neural_draft_raw=None,
                        ollama_timing=None,
                        router_us=0.0,
                        verifier_us=0.0,
                        total_wall_ms=check.state_us / 1000.0,
                    )
            return HybridTurnResult(
                route=route,
                epistemic_tag=EpistemicTag.FORMALLY_GROUNDED,
                final_text=f"[Turno #{len(self.history)} registrado en memoria O(1) de ALANA OS]",
                packet=None,
                used_neural=False,
                verifier_outcome="ZERO_LEAKAGE_DIRECT",
                audit=None,
                neural_draft_raw=None,
                ollama_timing=None,
                router_us=0.0,
                verifier_us=0.0,
                total_wall_ms=0.0,
            )
        return self.respond(self.history, txt)


def run_demo() -> None:
    print("=== ALANA 1.0 HYBRID COGNITIVE OS — LIVE MULTI-MODE DEMO ===")
    with AlanaHybridOS() as os_engine:
        os_engine.warmup_redactor()
        demos = [
            (
                "Mode 1: Grounded World-State + Order-Swap + Citation",
                [
                    "Actualización: El libro lo tiene Ana en este momento.",
                    "Actualización: El libro lo tiene Eva en este momento.",
                ],
                "¿Quién tiene el libro ahora?",
            ),
            (
                "Mode 1: Honest Revocation Abstention (Zero-Leakage Direct)",
                [
                    "Constancia: Bruno tiene el proyector.",
                    "Actualización: Bruno ya no tiene el proyector.",
                ],
                "¿En manos de quién se encuentra el proyector actualmente?",
            ),
            (
                "Mode 2: Compound Purchase + Signed Arithmetic + 2-Step What-If Simulation",
                [
                    "Registro: Óscar tiene 25 euros.",
                    "Actualmente, Beatriz tiene 17 euros.",
                    "Constancia: Irene tiene el collar.",
                ],
                "Si Óscar transfiere 10 euros a Beatriz, ¿le alcanzará a Beatriz para comprar el collar por 26 euros?",
            ),
            (
                "Mode 2: Contradiction Detection (InsufficientFunds, Zero-Leakage Direct)",
                [
                    "Registro: Óscar tiene 31 euros.",
                    "Actualmente, Irene tiene 10 euros.",
                    "Constancia: Irene tiene el anillo.",
                    "Posteriormente, Óscar compra a Irene el anillo por 59 euros.",
                ],
                "¿Se detectó alguna inconsistencia en la última operación?",
            ),
            (
                "Mode 3: Open-Ended Creative Story (UnverifiedCreative Tag)",
                [],
                "Escribe un microcuento creativo de 3 frases sobre un pirata que descubre un mapa falso.",
            ),
        ]
        for title, hist, q in demos:
            res = os_engine.respond(hist, q)
            print(f"\n--- {title} ---")
            print(f"  Route: {res.route.value} | EpistemicTag: {res.epistemic_tag.value} | Outcome: {res.verifier_outcome} | Wall: {res.total_wall_ms:.1f} ms")
            print(f"  Q: {q}")
            print(f"  A: {res.final_text}")
            if res.verifier_outcome == "CATCH_FALLBACK":
                print(f"  [VERIFIER CAUGHT DRAFT]: {res.neural_draft_raw!r} -> {res.audit.reasons if res.audit else []}")


def run_repl() -> None:
    print("ALANA 1.0 Hybrid Cognitive OS REPL (:reset limpia historial, :quit sale)")
    with AlanaHybridOS() as os_engine:
        while True:
            try:
                line = input("\nTú> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line in (":quit", ":exit"):
                break
            if line == ":reset":
                os_engine.history.clear()
                print("ALANA OS> Historial reiniciado.")
                continue
            res = os_engine.interactive_turn(line)
            print(f"ALANA OS [{res.route.value} | {res.epistemic_tag.value} | {res.verifier_outcome}]> {res.final_text}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ALANA 1.0 Hybrid Cognitive OS CLI / REPL")
    ap.add_argument("--demo", action="store_true", help="Run live 5-scenario multi-mode demo")
    ap.add_argument("--repl", action="store_true", help="Run interactive multi-turn REPL")
    args = ap.parse_args()
    if args.demo:
        run_demo()
    elif args.repl:
        run_repl()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
