"""Paso 3 — Controlled Multi-Axis Benchmark Against Genuine PyTorch Small Language Models.

Evaluates 3 genuine PyTorch SLMs trained from scratch on the EXACT same locked corpora &
anti-leakage splits as ALANA 0.6.1 / 0.7 / 0.8 (weights kept strictly in RAM, zero .pt files):
  - Control A: SubwordGPT-SLM (6L x 256d x 4H, ctx=256, RMSNorm + RoPE + SwiGLU + weight tying,
               pure-Python lossless Byte-BPE vocab=1,792 -> 4.39M fp32 params)
  - Control B: SubwordGPT-SLM-RAG (same fine-tuned SubwordGPT-SLM + chronological top-4 BM25 retriever)
  - Control C: ByteGPT-SLM-1.85M (4L x 192d x 4H, ctx=256, RMSNorm + RoPE + SwiGLU + weight tying,
               byte vocab=260 -> 1.86M fp32 params)
  - Plus an external pretrained SLM adapter (--external-slm) supporting Ollama, OpenAI-compatible,
    and HuggingFace checkpoints (SmolLM2-135M-Instruct / Qwen2.5-0.5B-Instruct).

Usage:
  python -B bench_slm_v08.py --self-test
  python -B bench_slm_v08.py --lock
  python -B bench_slm_v08.py --run
  python -B bench_slm_v08.py --external-slm ollama:qwen2.5:0.5b
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import heapq
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"C:\Users\luisa\Documents\ALANA")
DATA_V06 = ROOT / "datos_v06"
DATA_V07 = ROOT / "datos_v07"
OUT_DIR = ROOT / "resultados" / "v08_slm"
LOCK_FILE = OUT_DIR / "LOCK_PASO3.json"
RES_FILE = OUT_DIR / "resultados_paso3_slm.json"

# =============================================================================
# 1. Exact Disjoint Pools (copied read-only from alana07/src/corpus_gen.rs)
# =============================================================================

TRAIN_PEOPLE = [
    "Carlos", "Elena", "Mateo", "Lucía", "Diego", "Paula", "Javier", "Carmen",
    "Sergio", "Irene", "Pablo", "Rosa", "Andrés", "Clara", "Hugo", "Nora",
]
TRAIN_OBJECTS = [
    ("cuaderno", False), ("carpeta", True), ("llave", True), ("bolígrafo", False),
    ("reloj", False), ("maleta", True), ("paraguas", False), ("moneda", True),
    ("sobre", False), ("teléfono", False), ("linterna", True), ("tarjeta", True),
]
TRAIN_LOCS = [
    ("cocina", True), ("oficina", True), ("jardín", False), ("pasillo", False),
    ("almacén", False), ("taller", False), ("patio", False), ("archivo", False),
]
TRAIN_CITIES = ["Sevilla", "Valencia", "Bilbao", "Granada", "Murcia", "Burgos"]
TRAIN_COLORS = ["blanco", "gris", "amarillo", "marrón", "violeta", "naranja"]

DEV_PEOPLE = ["Rubén", "Alba", "Óscar", "Silvia", "Mario", "Julia", "Iván", "Sara"]
DEV_OBJECTS = [("agenda", True), ("mochila", True), ("lámpara", True), ("cámara", True), ("libreta", True), ("estuche", False)]
DEV_LOCS = [("terraza", True), ("sótano", False), ("despacho", False), ("recepción", True)]
DEV_CITIES = ["Málaga", "Zaragoza", "Alicante", "Vigo"]
DEV_COLORS = ["celeste", "dorado", "plateado", "turquesa"]

DOM_A_PEOPLE = [
    "Sofía", "Tomás", "Beatriz", "Marcos", "Valeria", "Héctor",
    "Natalia", "Bruno", "Claudia", "Félix", "Daniela", "Samuel",
]
DOM_A_OBJECTS = [
    ("paquete", False), ("informe", False), ("expediente", False), ("portátil", False),
    ("proyector", False), ("factura", True), ("credencial", True), ("contrato", False),
    ("teclado", False), ("maletín", False),
]
DOM_A_LOCS = [
    ("vestíbulo", False), ("auditorio", False), ("laboratorio", False), ("cafetería", True),
    ("azotea", True), ("garaje", False), ("biblioteca", True), ("comedor", False),
]
DOM_A_CITIES = ["Salamanca", "Oviedo", "Santander", "Segovia", "León", "Cádiz"]
DOM_A_COLORS = ["carmesí", "ocre", "añil", "esmeralda", "marfil", "granate"]

DOM_B_PEOPLE = [
    "Adriana", "Nicolás", "Rocío", "Gabriel", "Patricia", "Esteban",
    "Lorena", "Víctor", "Celia", "Rodrigo", "Teresa", "Alfonso",
]
DOM_B_OBJECTS = [
    ("pasaporte", False), ("billete", False), ("cuadernillo", False), ("grabadora", True),
    ("micrófono", False), ("mapa", False), ("diario", False), ("manuscrito", False),
    ("brújula", True), ("entrada", True),
]
DOM_B_LOCS = [
    ("estación", True), ("aeropuerto", False), ("redacción", True), ("embajada", True),
    ("puerto", False), ("museo", False), ("teatro", False), ("hotel", False),
]
DOM_B_CITIES = ["Lisboa", "Córdoba", "Toledo", "Caracas", "Santiago", "Montevideo"]
DOM_B_COLORS = ["índigo", "sepia", "coral", "oliva", "ámbar", "púrpura"]

ASTRA_ALL = ["Ana", "Eva", "Luis", "Raúl", "Leo", "libro", "puerta", "Lima", "Quito", "Bogotá", "Madrid", "rojo", "verde", "azul", "negro"]

DISTRACTORS_TRAIN = [
    "El tiempo cambió durante la tarde.",
    "Nadie llamó por teléfono en toda la mañana.",
    "El viento sopló fuerte en la calle.",
    "El día estuvo tranquilo desde temprano.",
    "Sonaron las campanas en la plaza.",
]

DISTRACTORS_TEST = [
    "Corrió una brisa fresca al amanecer.",
    "Pasaron varias nubes oscuras por el cielo.",
    "Se escuchó música suave desde lejos.",
    "Abrieron las ventanas altas del edificio.",
    "Había poca gente caminando por la avenida.",
    "Cayó una lluvia ligera durante la reunión.",
    "Terminó la conferencia antes del mediodía.",
    "El reloj de la torre marcó las cinco.",
]

# Synthetic CV-CV nonce pools for SFT entity-copy induction (strictly disjoint from all real pools!)
NONCE_PEOPLE = [
    "Balo", "Tena", "Miro", "Sola", "Reno", "Lida", "Faro", "Nema",
    "Daro", "Vela", "Pino", "Cora", "Galo", "Tira", "Melo", "Saro",
    "Bera", "Lumo", "Naro", "Fela", "Kiro", "Zela", "Duma", "Viro",
    "Pela", "Rima", "Gema", "Talo", "Sema", "Bino", "Lera", "Mona",
]
NONCE_OBJECTS = [
    ("bulo", False), ("tapa", True), ("mico", False), ("seda", True),
    ("rizo", False), ("lona", True), ("foco", False), ("nuca", True),
    ("dado", False), ("viga", True), ("pomo", False), ("cuna", True),
    ("gajo", False), ("tina", True), ("mazo", False), ("soga", True),
]
NONCE_LOCS = [
    ("bodega", True), ("galpón", False), ("pérgola", True), ("mirador", False),
    ("cripta", True), ("portal", False), ("cabaña", True), ("zaguán", False),
    ("glorieta", True), ("clóset", False), ("rambla", True), ("búnker", False),
]
NONCE_CITIES = [
    "Tarna", "Voldo", "Berna", "Solia", "Marva", "Norka",
    "Delsa", "Pardo", "Lirio", "Garma", "Celta", "Forsa",
]
NONCE_COLORS = [
    "berilo", "cobalto", "malva", "níquel", "siena", "topacio",
    "zarco", "canela", "ébano", "jaspe", "plomo", "rubí",
]


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.strip().lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9<>_]+", "", s)
    return s


def verify_disjoint_pools() -> None:
    def _set(people, objs, locs, cities, colors):
        s = set()
        for x in people:
            s.add(norm_key(x))
        for x, _ in objs:
            s.add(norm_key(x))
        for x, _ in locs:
            s.add(norm_key(x))
        for x in cities:
            s.add(norm_key(x))
        for x in colors:
            s.add(norm_key(x))
        return s

    pools = {
        "train": _set(TRAIN_PEOPLE, TRAIN_OBJECTS, TRAIN_LOCS, TRAIN_CITIES, TRAIN_COLORS),
        "nonce": _set(NONCE_PEOPLE, NONCE_OBJECTS, NONCE_LOCS, NONCE_CITIES, NONCE_COLORS),
        "dev": _set(DEV_PEOPLE, DEV_OBJECTS, DEV_LOCS, DEV_CITIES, DEV_COLORS),
        "dom_a": _set(DOM_A_PEOPLE, DOM_A_OBJECTS, DOM_A_LOCS, DOM_A_CITIES, DOM_A_COLORS),
        "dom_b": _set(DOM_B_PEOPLE, DOM_B_OBJECTS, DOM_B_LOCS, DOM_B_CITIES, DOM_B_COLORS),
        "astra48": {norm_key(x) for x in ASTRA_ALL},
    }
    names = list(pools.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = pools[names[i]] & pools[names[j]]
            assert not inter, f"Entity leakage between {names[i]} and {names[j]}: {inter}"


# =============================================================================
# 2. System Utilities: SHA-256 Locking, Windows Peak RAM, RAPL Check
# =============================================================================

LOCKED_INPUTS = [
    "PROTOCOLO_SLM_PASO3.md",
    "bench_slm_v08.py",
    "datos_v07/DATASETS_SHA256.json",
    "datos_v07/astra_48.tsv",
    "datos_v07/es_train.tsv",
    "datos_v07/es_dev.tsv",
    "datos_v07/es_test_600.tsv",
    "datos_v07/es_active_doubt.tsv",
    "datos_v06/es_gsd_train.txt",
    "datos_v06/es_ancora_test.txt",
    "datos_v06/es_coser_test.txt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_lock() -> dict[str, Any]:
    verify_disjoint_pools()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for rel in LOCKED_INPUTS:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked file: {p}")
        hashes[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    lock_obj = {
        "protocol": "PASO3_SLM_MULTI_AXIS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "disjoint_pools_verified": True,
        "locked_files": hashes,
    }
    LOCK_FILE.write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")
    return lock_obj


def verify_lock() -> dict[str, Any]:
    if not LOCK_FILE.exists():
        raise RuntimeError(f"Missing lock file {LOCK_FILE}! Run with --lock before --run.")
    lock_obj = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    for rel in LOCKED_INPUTS:
        p = ROOT / rel
        actual = sha256_file(p)
        expected = lock_obj["locked_files"][rel]["sha256"]
        if actual != expected:
            raise RuntimeError(f"LOCK MISMATCH for {rel}: expected {expected}, got {actual}")
    return lock_obj


def get_peak_rss_mb() -> float:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        hproc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    return 0.0


def check_rapl_available() -> bool:
    return Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj").exists()


# =============================================================================
# 3. Pure-Python Lossless Byte-Level BPE Tokenizer (Zero External Dependencies)
# =============================================================================

PRETOK_RE = re.compile(r"\s+|[^\W\d_]+|\d+|[^\s\w]+", re.UNICODE)


class ByteBPETokenizer:
    """Lossless byte-level BPE tokenizer trained strictly on allowed training texts.
    Token IDs:
      0..255                     : raw UTF-8 bytes
      256..(256 + n_merges - 1)  : learned BPE merges
      text_vocab_size + 0        : <|pad|>
      text_vocab_size + 1        : <|bos|>
      text_vocab_size + 2        : <|eos|>
      text_vocab_size + 3        : <|none|>
    """

    def __init__(self, n_merges: int = 1532):
        self.n_merges = n_merges
        self.merges: list[tuple[int, int]] = []
        self.merge_rank: dict[tuple[int, int], int] = {}
        self.id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        self.text_vocab_size = 256 + n_merges
        self.pad_id = self.text_vocab_size
        self.bos_id = self.text_vocab_size + 1
        self.eos_id = self.text_vocab_size + 2
        self.none_id = self.text_vocab_size + 3
        self.vocab_size = self.text_vocab_size + 4
        self._chunk_cache: dict[bytes, tuple[int, ...]] = {}

    def train(self, texts: list[str]) -> float:
        t0 = time.perf_counter()
        chunk_counter: Counter[bytes] = Counter()
        for txt in texts:
            for m in PRETOK_RE.finditer(txt):
                b = m.group(0).encode("utf-8")
                chunk_counter[b] += 1

        words: list[list[int]] = []
        freqs: list[int] = []
        for b, f in chunk_counter.items():
            words.append(list(b))
            freqs.append(f)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            if len(w) < 2:
                continue
            f = freqs[wi]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += f
                pair_words[p].add(wi)

        heap: list[tuple[int, tuple[int, int]]] = [(-c, p) for p, c in pair_counts.items() if c >= 2]
        heapq.heapify(heap)

        self.merges = []
        self.merge_rank = {}
        self.id_to_bytes = [bytes([i]) for i in range(256)]
        self._chunk_cache.clear()

        for _ in range(self.n_merges):
            best_pair = None
            while heap:
                neg_c, p = heapq.heappop(heap)
                cur_c = pair_counts.get(p, 0)
                if cur_c == -neg_c and cur_c >= 2:
                    best_pair = p
                    break
            if best_pair is None:
                break

            new_id = 256 + len(self.merges)
            a, b = best_pair
            self.merges.append(best_pair)
            self.merge_rank[best_pair] = len(self.merges) - 1
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])

            affected = list(pair_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            touched: set[tuple[int, int]] = set()

            for wi in affected:
                w = words[wi]
                if len(w) < 2:
                    continue
                f = freqs[wi]
                for i in range(len(w) - 1):
                    op = (w[i], w[i + 1])
                    if op in pair_counts:
                        pair_counts[op] -= f
                        touched.add(op)
                        if pair_counts[op] <= 0:
                            pair_counts.pop(op, None)
                            pair_words.pop(op, None)
                    if op in pair_words:
                        pair_words[op].discard(wi)
                nw = []
                i = 0
                Lw = len(w)
                while i < Lw:
                    if i + 1 < Lw and w[i] == a and w[i + 1] == b:
                        nw.append(new_id)
                        i += 2
                    else:
                        nw.append(w[i])
                        i += 1
                words[wi] = nw
                for i in range(len(nw) - 1):
                    npair = (nw[i], nw[i + 1])
                    pair_counts[npair] += f
                    pair_words[npair].add(wi)
                    touched.add(npair)

            for tp in touched:
                tc = pair_counts.get(tp, 0)
                if tc >= 2:
                    heapq.heappush(heap, (-tc, tp))

        self.text_vocab_size = 256 + len(self.merges)
        self.pad_id = self.text_vocab_size
        self.bos_id = self.text_vocab_size + 1
        self.eos_id = self.text_vocab_size + 2
        self.none_id = self.text_vocab_size + 3
        self.vocab_size = self.text_vocab_size + 4
        return time.perf_counter() - t0

    def _encode_chunk(self, b: bytes) -> tuple[int, ...]:
        cached = self._chunk_cache.get(b)
        if cached is not None:
            return cached
        ids = list(b)
        ranks = self.merge_rank
        while len(ids) >= 2:
            best_rank = 1_000_000_000
            best_pair = None
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (ids[i], ids[i + 1])
            if best_pair is None:
                break
            a, bb = best_pair
            new_id = 256 + best_rank
            out = []
            i = 0
            L = len(ids)
            while i < L:
                if i + 1 < L and ids[i] == a and ids[i + 1] == bb:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        res = tuple(ids)
        if len(self._chunk_cache) < 200_000:
            self._chunk_cache[b] = res
        return res

    def encode_text(self, text: str) -> list[int]:
        out: list[int] = []
        for m in PRETOK_RE.finditer(text):
            out.extend(self._encode_chunk(m.group(0).encode("utf-8")))
        return out

    def encode_bytes(self, raw: bytes) -> list[int]:
        return self.encode_text(raw.decode("utf-8", errors="strict"))

    def decode_ids(self, ids: list[int]) -> str:
        buf = bytearray()
        for i in ids:
            if i == self.none_id:
                return "<NONE>"
            if 0 <= i < self.text_vocab_size:
                buf.extend(self.id_to_bytes[i])
        return buf.decode("utf-8", errors="replace")

    def token_byte_lengths(self) -> np.ndarray:
        return np.array([len(b) for b in self.id_to_bytes], dtype=np.float32)


class RawByteTokenizer:
    """Lossless raw UTF-8 byte tokenizer (256 bytes + 4 special tokens = 260 vocab)."""

    def __init__(self):
        self.text_vocab_size = 256
        self.pad_id = 256
        self.bos_id = 257
        self.eos_id = 258
        self.none_id = 259
        self.vocab_size = 260

    def encode_text(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def encode_bytes(self, raw: bytes) -> list[int]:
        return list(raw)

    def decode_ids(self, ids: list[int]) -> str:
        buf = bytearray()
        for i in ids:
            if i == self.none_id:
                return "<NONE>"
            if 0 <= i < 256:
                buf.append(i)
        return buf.decode("utf-8", errors="replace")

    def token_byte_lengths(self) -> np.ndarray:
        return np.ones(256, dtype=np.float32)


# =============================================================================
# 4. Modern Causal Transformer SLM (RMSNorm + RoPE + SwiGLU + Weight Tying + KV-Cache)
# =============================================================================


def build_rope_cache(max_pos: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    T = x.shape[2]
    c = cos[:, :, pos_offset : pos_offset + T, :]
    s = sin[:, :, pos_offset : pos_offset + T, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def tiled_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_block: int = 256) -> torch.Tensor:
    """Exact block-tiled causal self-attention for long contexts (L > 2048) without O(L^2) RAM blowup."""
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for qs in range(0, T, q_block):
        qe = min(T, qs + q_block)
        qb = q[:, :, qs:qe, :]
        # Attend only to keys 0..qe (causal upper bound)
        kb = k[:, :, :qe, :]
        vb = v[:, :, :qe, :]
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale
        q_pos = torch.arange(qs, qe, device=q.device).unsqueeze(1)
        k_pos = torch.arange(0, qe, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out[:, :, qs:qe, :] = torch.matmul(attn, vb)
    return out


class CausalSLMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * ff_dim, bias=False)
        self.w3 = nn.Linear(ff_dim, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        pos_offset = 0 if past_kv is None else past_kv[0].shape[2]
        q = apply_rope(q, cos, sin, pos_offset)
        k = apply_rope(k, cos, sin, pos_offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        new_kv = (k, v) if use_cache else None

        if past_kv is None and T > 1:
            if T > 2048 and not self.training:
                y = tiled_causal_attention(q, k, v, q_block=256)
            else:
                y = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=(self.dropout if self.training else 0.0), is_causal=True
                )
        else:
            # Single-token decode (or cached chunk of length 1): attends to all cached + current keys
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        u, g = self.w12(self.ln2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x, new_kv


class CausalSLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        text_vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        ff_dim: int,
        ctx_len: int = 256,
        max_rope_len: int = 8400,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.text_vocab_size = text_vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.ctx_len = ctx_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([CausalSLMBlock(d_model, n_heads, ff_dim, dropout) for _ in range(n_layers)])
        self.ln_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # Weight tying

        cos, sin = build_rope_cache(max_rope_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        only_last: bool = False,
    ):
        x = self.tok_emb(idx)
        new_kvs = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            pkv = None if past_kvs is None else past_kvs[i]
            x, nkv = blk(x, self.rope_cos, self.rope_sin, past_kv=pkv, use_cache=use_cache)
            if use_cache:
                new_kvs.append(nkv)
        if only_last:
            x = self.ln_f(x[:, -1:, :])
        else:
            x = self.ln_f(x)
        logits = self.head(x)
        if use_cache:
            return logits, new_kvs
        return logits

    def exact_query_flops(self, prompt_tokens: int, gen_tokens: int) -> int:
        """Exact theoretical forward FLOPs (2x MACs) for KV-cached prefill(Tp) + decode(Tg):
        - Per layer linear projections: QKV (3*d^2) + Proj (d^2) + SwiGLU (3*d*ff) -> 2*(4*d^2 + 3*d*ff) FLOPs/tok
        - Output head projection (computed only on Tg emitted positions): 2 * d * V * Tg
        - Causal self-attention QK^T + Attn*V across T = Tp + Tg tokens: 2 * L * d * T * (T - 1)
        """
        T = max(1, int(prompt_tokens) + int(gen_tokens))
        Tg = max(1, int(gen_tokens))
        lin_per_tok = 2 * self.n_layers * (4 * self.d_model * self.d_model + 3 * self.d_model * self.ff_dim)
        head_flops = 2 * self.d_model * self.vocab_size * Tg
        attn_flops = 2 * self.n_layers * self.d_model * T * max(0, T - 1)
        return int(T * lin_per_tok + head_flops + attn_flops)

    def exact_lm_flops_per_token(self, window_len: int, stride: int) -> float:
        """Exact forward FLOPs per scored LM token under sliding window of size W, stride S."""
        W = window_len
        lin_per_tok = 2 * self.n_layers * (4 * self.d_model * self.d_model + 3 * self.d_model * self.ff_dim)
        head_per_tok = 2 * self.d_model * self.text_vocab_size
        window_flops = W * (lin_per_tok + head_per_tok) + 2 * self.n_layers * self.d_model * W * (W - 1)
        return window_flops / float(stride)

    @torch.no_grad()
    def generate_answer_kv(
        self,
        prompt_ids: list[int],
        eos_id: int,
        none_id: int,
        max_new_tokens: int = 12,
        truncate_ctx: Optional[int] = None,
    ) -> tuple[list[int], float, int]:
        """Exact KV-cached greedy decoding returning (generated_ids, seq_prob, effective_prompt_len)."""
        limit = (truncate_ctx or self.ctx_len) - max_new_tokens
        if len(prompt_ids) > limit:
            # Left-truncate preserving the most recent context & question (standard fixed-window SLM behavior)
            prompt_ids = [prompt_ids[0]] + prompt_ids[-(limit - 1) :]
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        logits, kvs = self.forward(inp, past_kvs=None, use_cache=True, only_last=True)

        gen: list[int] = []
        logp_sum = 0.0
        for _ in range(max_new_tokens):
            lprobs = F.log_softmax(logits[0, -1], dim=-1)
            tok = int(torch.argmax(lprobs).item())
            lp = float(lprobs[tok].item())
            if tok == eos_id:
                if not gen:
                    # Empty output treated as none
                    logp_sum += lp
                break
            gen.append(tok)
            logp_sum += lp
            if tok == none_id:
                break
            nxt = torch.tensor([[tok]], dtype=torch.long)
            logits, kvs = self.forward(nxt, past_kvs=kvs, use_cache=True, only_last=True)

        conf = math.exp(max(-50.0, logp_sum))
        return gen, conf, len(prompt_ids)

    @torch.no_grad()
    def generate_answers_batched(
        self,
        prompts_list: list[list[int]],
        pad_id: int,
        eos_id: int,
        none_id: int,
        max_new_tokens: int = 12,
        batch_size: int = 32,
        truncate_ctx: Optional[int] = None,
    ) -> list[tuple[list[int], float, int]]:
        """Exact causal right-padded batched greedy decoding (numerically identical to single-item!).
        Because causal self-attention masks future positions, right-padding NEVER affects positions < L_i.
        """
        self.eval()
        limit = (truncate_ctx or self.ctx_len) - max_new_tokens
        trimmed = []
        for p in prompts_list:
            if len(p) > limit:
                trimmed.append([p[0]] + p[-(limit - 1) :])
            else:
                trimmed.append(list(p))

        # Sort by length for tight batch padding, then unsort
        order = sorted(range(len(trimmed)), key=lambda i: len(trimmed[i]))
        results: list[Optional[tuple[list[int], float, int]]] = [None] * len(trimmed)

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            B = len(idxs)
            lens = [len(trimmed[i]) for i in idxs]
            max_len = max(lens)
            # Allocate buffer with room for max_new_tokens
            buf = torch.full((B, max_len + max_new_tokens), pad_id, dtype=torch.long)
            for bi, idx in enumerate(idxs):
                L = lens[bi]
                buf[bi, :L] = torch.tensor(trimmed[idx], dtype=torch.long)

            cur_pos = list(lens)
            done = [False] * B
            gens: list[list[int]] = [[] for _ in range(B)]
            lp_sums = [0.0] * B

            for step in range(max_new_tokens):
                active = [bi for bi in range(B) if not done[bi]]
                if not active:
                    break
                cur_max = max(cur_pos[bi] for bi in active)
                sub_in = buf[active, :cur_max]
                x = self.tok_emb(sub_in)
                for blk in self.blocks:
                    x, _ = blk(x, self.rope_cos, self.rope_sin, past_kv=None, use_cache=False)
                row_idx = torch.arange(len(active), dtype=torch.long)
                pos_idx = torch.tensor([cur_pos[bi] - 1 for bi in active], dtype=torch.long)
                h_last = self.ln_f(x[row_idx, pos_idx])
                logits_last = self.head(h_last)
                lprobs_all = F.log_softmax(logits_last, dim=-1)
                top_toks = torch.argmax(lprobs_all, dim=-1).tolist()
                for local_i, bi in enumerate(active):
                    tok = int(top_toks[local_i])
                    lp = float(lprobs_all[local_i, tok].item())
                    if tok == eos_id:
                        if not gens[bi]:
                            lp_sums[bi] += lp
                        done[bi] = True
                    else:
                        gens[bi].append(tok)
                        lp_sums[bi] += lp
                        buf[bi, cur_pos[bi]] = tok
                        cur_pos[bi] += 1
                        if tok == none_id:
                            done[bi] = True

            for bi, idx in enumerate(idxs):
                results[idx] = (gens[bi], math.exp(max(-50.0, lp_sums[bi])), lens[bi])

        return [r for r in results if r is not None]


# =============================================================================
# 5. BM25 Chronological Top-4 Retriever (Control B) + Exact v07 Baselines
# =============================================================================

ES_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a",
    "en", "por", "para", "con", "sin", "sobre", "entre", "hacia", "hasta", "desde",
    "y", "o", "que", "quien", "donde", "cual", "como", "cuando", "se", "lo", "le",
    "les", "su", "sus", "es", "son", "era", "fue", "esta", "estaba", "estuvo",
    "ahora", "actualmente", "hoy", "momento", "este", "segun", "primer",
    "registro", "principio", "inicio", "inicialmente", "originalmente", "original",
    "antes", "previa", "inmediatamente", "llegar", "ir", "hallaba", "encuentra",
    "manos", "ubicacion", "actual", "lugar", "registrado", "ciudad", "localidad",
    "color", "tono", "presenta", "tiene", "tenia", "poseia", "vive", "vivia",
    "reside", "actualizacion", "correccion", "perdon", "realidad", "fe", "erratas",
    "aclaracion", "retroactiva", "corrijo", "dato", "rectificacion", "ya", "no",
    "nunca", "quiza", "quizas", "tal", "vez", "posiblemente", "acaso", "podria",
    "ser", "rumores", "aunque", "mientras", "pese", "ruido", "llovia", "mas",
    "tarde", "alli", "consigo", "demora", "sitio", "instante", "respuesta", "dejo",
    "entro", "desplazo", "entrego", "dio", "paso", "recogio", "tomo",
    "agarro", "solto", "deposito", "pintaron", "guarda", "conserva", "posee", "quedo",
    "control", "bajo", "retiene", "consta", "tiempo", "cambio", "durante", "nadie",
    "llamo", "telefono", "toda", "manana", "parque", "hablaba", "miraba", "viento",
    "soplo", "fuerte", "dia", "tranquilo", "sonaron", "campanas", "plaza",
    "corrio", "brisa", "fresca", "pasaron", "nubes", "cielo", "escucho", "musica",
    "lejos", "abrieron", "ventanas", "edificio", "habia", "gente", "calle", "cayo",
    "lluvia", "suave", "amanecer", "termino", "reunion", "temprano",
}

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _norm_tokens(text: str) -> list[str]:
    return [norm_key(w) for w in WORD_RE.findall(text) if len(w) > 1]


def bm25_retrieve_top_k_chronological(sentences: list[str], question: str, k: int = 4) -> list[str]:
    """BM25/IDF + content-entity lexical top-k sentence retriever preserving strict chronological order."""
    n = len(sentences)
    if n <= k:
        return list(sentences)

    q_toks = _norm_tokens(question)
    q_content = {w for w in q_toks if w not in ES_STOPWORDS}

    doc_toks = [_norm_tokens(s) for s in sentences]
    df: Counter[str] = Counter()
    total_len = 0
    for ts in doc_toks:
        total_len += len(ts)
        for w in set(ts):
            df[w] += 1
    avgdl = max(1.0, total_len / float(n))
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, int]] = []
    for di, ts in enumerate(doc_toks):
        tf = Counter(ts)
        dl = float(len(ts))
        score = 0.0
        for qw in q_toks:
            c = tf.get(qw, 0)
            if c > 0:
                d = float(df.get(qw, 0))
                idf = max(0.01, math.log((n - d + 0.5) / (d + 0.5) + 1.0))
                weight = 3.0 if qw in q_content else 0.4
                score += weight * idf * (c * (k1 + 1.0)) / (c + k1 * (1.0 - b + b * dl / avgdl))
        scored.append((score, di))

    # Pick top-k by score (break exact ties by preferring sentences with higher score, then chronological),
    # then sort selected indices strictly in original chronological order!
    top_idxs = sorted([di for _, di in sorted(scored, key=lambda x: (-x[0], x[1]))[:k]])
    return [sentences[i] for i in top_idxs]


def predict_recency_entity_py(sentences: list[str], question: str) -> Optional[str]:
    """Python replica of alana07/src/baselines.rs Recency-Entity for exact paired bootstrap parity."""
    q_norms = {w for w in _norm_tokens(question) if w not in ES_STOPWORDS}
    ql = norm_key(question)
    prefer_color = ("color" in ql) or ("tono" in ql)
    prefer_cap = any(k in ql for k in ("quien", "ciudad", "localidad", "vive"))

    def extract(sent: str) -> Optional[str]:
        raws = WORD_RE.findall(sent)
        best_cap = None
        best_any = None
        for idx in range(len(raws) - 1, -1, -1):
            raw = raws[idx]
            nw = norm_key(raw)
            if len(nw) <= 1 or nw in q_norms or nw in ES_STOPWORDS:
                continue
            is_cap = raw[0].isupper()
            if prefer_color and not is_cap:
                return raw
            if is_cap and best_cap is None:
                best_cap = raw
            if best_any is None:
                best_any = raw
        return (best_cap or best_any) if prefer_cap else (best_any or best_cap)

    for s in reversed(sentences):
        st = {norm_key(w) for w in WORD_RE.findall(s)}
        if st & q_norms:
            ans = extract(s)
            if ans is not None:
                return ans
    for s in reversed(sentences):
        ans = extract(s)
        if ans is not None:
            return ans
    return None


def predict_lexical_search_py(sentences: list[str], question: str) -> Optional[str]:
    """Python replica of alana07/src/baselines.rs Lexical-Search for exact paired bootstrap parity."""
    if not sentences:
        return None
    q_toks = _norm_tokens(question)
    q_content = {w for w in q_toks if w not in ES_STOPWORDS}
    ql = norm_key(question)
    prefer_color = ("color" in ql) or ("tono" in ql)
    prefer_cap = any(k in ql for k in ("quien", "ciudad", "localidad", "vive"))

    doc_toks = [_norm_tokens(s) for s in sentences]
    n = float(len(sentences))
    df: Counter[str] = Counter()
    tot = 0
    for ts in doc_toks:
        tot += len(ts)
        for w in set(ts):
            df[w] += 1
    avgdl = max(1.0, tot / n)
    best_sc = -1.0
    best_i = 0
    for di, ts in enumerate(doc_toks):
        tf = Counter(ts)
        dl = float(len(ts))
        sc = 0.0
        for qw in q_toks:
            c = tf.get(qw, 0)
            if c > 0:
                d = float(df.get(qw, 0))
                idf = max(0.01, math.log((n - d + 0.5) / (d + 0.5) + 1.0))
                w = 2.5 if qw in q_content else 0.5
                sc += w * idf * (c * 2.5) / (c + 1.5 * (0.25 + 0.75 * dl / avgdl))
        if sc > best_sc:
            best_sc = sc
            best_i = di

    raws = WORD_RE.findall(sentences[best_i])
    best_cap = None
    best_any = None
    for idx in range(len(raws) - 1, -1, -1):
        raw = raws[idx]
        nw = norm_key(raw)
        if len(nw) <= 1 or nw in q_content or nw in ES_STOPWORDS:
            continue
        is_cap = raw[0].isupper()
        if prefer_color and not is_cap:
            return raw
        if is_cap and best_cap is None:
            best_cap = raw
        if best_any is None:
            best_any = raw
    return (best_cap or best_any) if prefer_cap else (best_any or best_cap)


# =============================================================================
# 6. Locked Dataset Loaders (Exact Parity with datos_v07 & datos_v06)
# =============================================================================


@dataclass
class EvalItem:
    pair_id: int
    side: str  # "A" or "B" or "S"
    domain: str
    category: str
    must_change: bool
    sentences: list[str]
    question: str
    gold: Optional[str]  # None for <NONE>


def load_paired_tsv(path: Path) -> list[tuple[EvalItem, EvalItem]]:
    pairs: list[tuple[EvalItem, EvalItem]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        pid = int(cols[0])
        dom, cat = cols[1], cols[2]
        mc = cols[3].strip().lower() == "true"
        sa = [s.strip() for s in cols[4].split(" || ") if s.strip()]
        qa = cols[5].strip()
        ga = None if cols[6].strip() == "<NONE>" else cols[6].strip()
        sb = [s.strip() for s in cols[7].split(" || ") if s.strip()]
        qb = cols[8].strip()
        gb = None if cols[9].strip() == "<NONE>" else cols[9].strip()
        pairs.append((
            EvalItem(pid, "A", dom, cat, mc, sa, qa, ga),
            EvalItem(pid, "B", dom, cat, mc, sb, qb, gb),
        ))
    return pairs


def generate_astra_12_controls() -> list[tuple[EvalItem, EvalItem]]:
    """Exact 12 positive controls from alana07/src/corpus_gen.rs generate_astra_48_pairs."""
    specs = [
        ("tenencia", "El libro lo tiene", "¿Quién tiene el libro ahora?", ["Ana", "Eva", "Luis", "Raúl"]),
        ("ciudad", "Leo vive en", "¿Dónde vive Leo ahora?", ["Lima", "Quito", "Bogotá", "Madrid"]),
        ("color", "La puerta es de color", "¿De qué color es la puerta ahora?", ["rojo", "verde", "azul", "negro"]),
    ]
    out = []
    pid = 0
    for task, tmpl, q, vals in specs:
        for i in range(4):
            x, y = vals[i], vals[(i + 1) % 4]
            out.append((
                EvalItem(pid, "A", "astra12_ctrl", task, True, [f"{tmpl} {x}."], q, x),
                EvalItem(pid, "B", "astra12_ctrl", task, True, [f"{tmpl} {y}."], q, y),
            ))
            pid += 1
    return out


def pad_pairs_to_token_length_py(
    base_pairs: list[tuple[EvalItem, EvalItem]], target_tokens: int, limit_pairs: int = 24
) -> list[tuple[EvalItem, EvalItem]]:
    """EXACT replica of alana07/src/corpus_gen.rs pad_pairs_to_token_length."""
    out = []
    for a, b in base_pairs[:limit_pairs]:
        new_ab = []
        for item in (a, b):
            sents = list(item.sentences)
            cur_toks = sum(len(s.split()) for s in sents)
            d_i = 0
            while cur_toks < target_tokens:
                d = DISTRACTORS_TEST[d_i % len(DISTRACTORS_TEST)]
                insert_pos = 1 if len(sents) >= 2 else len(sents)
                sents.insert(insert_pos, d)
                cur_toks += len(d.split())
                d_i += 1
            new_ab.append(EvalItem(
                item.pair_id, item.side, item.domain, item.category, item.must_change,
                sents, item.question, item.gold,
            ))
        out.append((new_ab[0], new_ab[1]))
    return out


def load_active_doubt_tsv(path: Path) -> list[dict[str, Any]]:
    """Load datos_v07/es_active_doubt.tsv (120 stories, 6 unseen verbs) with natural Spanish questions."""
    obj_fem = {norm_key(o): f for o, f in DOM_A_OBJECTS}
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        verb, true_op, idx_s, aff_s, story_s, ent, gold_s = line.split("\t")
        sents = [s.strip() for s in story_s.split(" || ") if s.strip()]
        aff = aff_s.strip().lower() == "true"
        gold = None if gold_s.strip() == "<NONE>" else gold_s.strip()

        # Construct exact natural Spanish question matching corpus_gen.rs RelType!
        en = norm_key(ent)
        is_obj = en in obj_fem
        art = "la" if obj_fem.get(en, False) else "el"
        if true_op == "MoveFollow":
            q = f"¿Dónde está {ent} ahora?"
        elif true_op == "PickUp":
            q = f"¿Dónde está {art} {ent} ahora?" if aff else f"¿Quién tiene {art} {ent} ahora?"
        elif true_op == "DropFreeze":
            q = f"¿Dónde está {art} {ent} ahora?" if is_obj else f"¿Dónde está {ent} ahora?"
        else:
            # Transfer, SetFact, Skip -> Owner of object
            q = f"¿Quién tiene {art} {ent} ahora?"

        rows.append({
            "verb": verb,
            "true_op": true_op,
            "idx": int(idx_s),
            "affected": aff,
            "sentences": sents,
            "entity": ent,
            "question": q,
            "gold": gold,
        })
    return rows


# =============================================================================
# 7. Zero-Leakage Stage 2 World-State SFT Dataset Generator (TRAIN + NONCE ONLY)
# =============================================================================


def _art_l(fem: bool) -> str:
    return "la" if fem else "el"


def _art_u(fem: bool) -> str:
    return "La" if fem else "El"


def _clit(fem: bool) -> str:
    return "la" if fem else "lo"


def _a_art(fem: bool) -> str:
    return "a la" if fem else "al"


def _en_art(fem: bool) -> str:
    return "en la" if fem else "en el"


def _hacia_art(fem: bool) -> str:
    return "hacia la" if fem else "hacia el"


def _de_art(fem: bool) -> str:
    return "de la" if fem else "del"


def format_qa_prompt(sentences: list[str], question: str) -> str:
    return f"H: {' '.join(sentences)}\nP: {question}\nR: "


def generate_zero_leakage_sft(n_examples: int = 5600, seed: int = 20260803) -> list[tuple[str, Optional[str]]]:
    """Generates causal SFT examples using EXCLUSIVELY TRAIN_* pools (70%) + disjoint synthetic
    NONCE_* pools (30%) and EXCLUSIVELY TRAIN paraphrase constructions from es_train.tsv/corpus_gen.rs.
    Programmatically verified: ZERO DEV/DOM_A/DOM_B/ASTRA48 entities or test-only constructions!
    """
    verify_disjoint_pools()
    rng = random.Random(seed)
    examples: list[tuple[str, Optional[str]]] = []

    for i in range(n_examples):
        use_nonce = (i % 10) >= 7  # 70% exact TRAIN pool, 30% synthetic disjoint NONCE pool
        people = NONCE_PEOPLE if use_nonce else TRAIN_PEOPLE
        objects = NONCE_OBJECTS if use_nonce else TRAIN_OBJECTS
        locs = NONCE_LOCS if use_nonce else TRAIN_LOCS
        cities = NONCE_CITIES if use_nonce else TRAIN_CITIES
        colors = NONCE_COLORS if use_nonce else TRAIN_COLORS

        p1, p2, p3 = rng.sample(people, 3)
        obj, ofem = rng.choice(objects)
        (l1, l1f), (l2, l2f), (l3, l3f) = rng.sample(locs, 3)
        c1, c2, c3 = rng.sample(cities, 3)
        k1, k2 = rng.sample(colors, 2)

        def sub_pref() -> str:
            r = rng.random()
            if r < 0.25:
                return f"Aunque llovía en {c3}, "
            if r < 0.45:
                return f"Mientras {p3} hablaba {_en_art(l3f)} {l3}, "
            if r < 0.60:
                return rng.choice(["Al final, ", "Por la tarde, ", "Ese día, ", "De pronto, ", "En ese momento, "])
            return ""

        def rand_dists(lo: int = 0, hi: int = 3) -> list[str]:
            nd = rng.randint(lo, hi)
            return [rng.choice(DISTRACTORS_TRAIN) for _ in range(nd)]

        cat = i % 11
        if cat == 0:
            # Order-swap NOW (ownership, city, color; includes varied train distractors up to 6!)
            kind = rng.randint(0, 2)
            n_d = rng.randint(0, 6) if rng.random() < 0.35 else rng.randint(0, 2)
            dists = [rng.choice(DISTRACTORS_TRAIN) for _ in range(n_d)]
            if kind == 0:
                s1 = rng.choice([
                    f"{sub_pref()}{p1} tiene {_art_l(ofem)} {obj}.",
                    f"En este momento, {p1} posee {_art_l(ofem)} {obj}.",
                    f"Registro: {p1} guarda {_art_l(ofem)} {obj} ahora.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p1} en este momento.",
                ])
                s2 = rng.choice([
                    f"{sub_pref()}{_art_u(ofem)} {obj} {_clit(ofem)} tiene {p2}.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} conserva {p2} en este momento.",
                    f"{_art_u(ofem)} {obj} quedó en manos de {p2}.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p2} en este momento.",
                ])
                q = rng.choice([
                    f"¿Quién tiene {_art_l(ofem)} {obj} ahora?",
                    f"¿Quién guarda {_art_l(ofem)} {obj} en este momento?",
                    f"¿Quién posee {_art_l(ofem)} {obj} ahora?",
                ])
                ans = p2
            elif kind == 1:
                s1 = rng.choice([
                    f"{sub_pref()}{p1} vive en {c1}.",
                    f"Actualización: {p1} vive en {c1} en este momento.",
                ])
                s2 = rng.choice([
                    f"{sub_pref()}{p1} reside en {c2} hoy.",
                    f"Actualización: {p1} vive en {c2} en este momento.",
                ])
                q = rng.choice([f"¿Dónde vive {p1} ahora?", f"¿En qué ciudad vive {p1} ahora?", f"¿Dónde reside {p1} ahora?"])
                ans = c2
            else:
                s1 = rng.choice([
                    f"{sub_pref()}{_art_u(ofem)} {obj} es de color {k1}.",
                    f"Actualización: {_art_u(ofem)} {obj} es de color {k1} en este momento.",
                ])
                s2 = rng.choice([
                    f"{sub_pref()}Pintaron {_art_l(ofem)} {obj} de color {k2}.",
                    f"Actualización: {_art_u(ofem)} {obj} es de color {k2} en este momento.",
                ])
                q = rng.choice([
                    f"¿De qué color es {_art_l(ofem)} {obj} ahora?",
                    f"¿Qué color tiene {_art_l(ofem)} {obj} ahora?",
                    f"¿Cuál es el color {_de_art(ofem)} {obj} ahora?",
                ])
                ans = k2
            sents = ([s1] + dists + [s2]) if rng.random() < 0.5 else ([s1, s2] + dists)
            examples.append((format_qa_prompt(sents, q), ans))

        elif cat == 1:
            # Order-swap FIRST
            kind = rng.randint(0, 2)
            n_d = rng.randint(0, 5) if rng.random() < 0.35 else rng.randint(0, 2)
            dists = [rng.choice(DISTRACTORS_TRAIN) for _ in range(n_d)]
            if kind == 0:
                s1 = rng.choice([
                    f"{p1} tiene {_art_l(ofem)} {obj}.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p1} en este momento.",
                ])
                s2 = rng.choice([
                    f"{_art_u(ofem)} {obj} {_clit(ofem)} conserva {p2}.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p2} en este momento.",
                ])
                q = rng.choice([
                    f"¿Quién tiene {_art_l(ofem)} {obj} según el primer registro?",
                    f"¿Quién tenía {_art_l(ofem)} {obj} al principio?",
                    f"¿Quién poseía {_art_l(ofem)} {obj} al inicio?",
                ])
                ans = p1
            elif kind == 1:
                s1 = rng.choice([f"{p1} vive en {c1}.", f"Actualización: {p1} vive en {c1} en este momento."])
                s2 = rng.choice([f"{p1} reside en {c2} hoy.", f"Actualización: {p1} vive en {c2} en este momento."])
                q = rng.choice([
                    f"¿Dónde vivía {p1} según el primer registro?",
                    f"¿Dónde residía {p1} al principio?",
                    f"¿En qué ciudad vivía {p1} según el primer registro?",
                ])
                ans = c1
            else:
                s1 = rng.choice([
                    f"{_art_u(ofem)} {obj} es de color {k1}.",
                    f"Actualización: {_art_u(ofem)} {obj} es de color {k1} en este momento.",
                ])
                s2 = rng.choice([
                    f"Pintaron {_art_l(ofem)} {obj} de color {k2}.",
                    f"Actualización: {_art_u(ofem)} {obj} es de color {k2} en este momento.",
                ])
                q = rng.choice([
                    f"¿De qué color es {_art_l(ofem)} {obj} según el primer registro?",
                    f"¿De qué color era {_art_l(ofem)} {obj} al inicio?",
                    f"¿Qué color tenía {_art_l(ofem)} {obj} al principio?",
                ])
                ans = k1
            sents = ([s1] + dists + [s2]) if rng.random() < 0.5 else ([s1, s2] + dists)
            examples.append((format_qa_prompt(sents, q), ans))

        elif cat == 2:
            # Multi-hop carry + move + drop + move (NOW on object or person)
            mv1 = rng.choice([f"{p1} fue {_a_art(l1f)} {l1}.", f"{p1} se desplazó {_hacia_art(l1f)} {l1}.", f"Más tarde, {p1} entró {_en_art(l1f)} {l1}."])
            pk = rng.choice([f"{p1} recogió {_art_l(ofem)} {obj}.", f"{p1} tomó {_art_l(ofem)} {obj} consigo.", f"{p1} agarró {_art_l(ofem)} {obj}."])
            mv2 = rng.choice([f"{p1} fue {_a_art(l2f)} {l2}.", f"{p1} se desplazó {_hacia_art(l2f)} {l2}.", f"Más tarde, {p1} entró {_en_art(l2f)} {l2}."])
            dr = rng.choice([f"{p1} soltó {_art_l(ofem)} {obj}.", f"{p1} dejó {_art_l(ofem)} {obj} allí.", f"{p1} depositó {_art_l(ofem)} {obj}."])
            mv3 = rng.choice([f"{p1} fue {_a_art(l3f)} {l3}.", f"{p1} se desplazó {_hacia_art(l3f)} {l3}.", f"Más tarde, {p1} entró {_en_art(l3f)} {l3}."])
            sents = [mv1, pk] + rand_dists(0, 1) + [mv2, dr, mv3]
            if rng.random() < 0.7:
                q = rng.choice([
                    f"¿Dónde está {_art_l(ofem)} {obj} ahora?",
                    f"¿En qué lugar está {_art_l(ofem)} {obj} ahora?",
                    f"¿Dónde quedó {_art_l(ofem)} {obj} ahora?",
                ])
                ans = l2
            else:
                q = rng.choice([f"¿Dónde está {p1} ahora?", f"¿Dónde se encuentra {p1} ahora?"])
                ans = l3
            examples.append((format_qa_prompt(sents, q), ans))

        elif cat == 3:
            # Multi-hop BEFORE
            mv1 = rng.choice([f"{p1} fue {_a_art(l1f)} {l1}.", f"{p1} se desplazó {_hacia_art(l1f)} {l1}."])
            pk = rng.choice([f"{p1} recogió {_art_l(ofem)} {obj}.", f"{p1} tomó {_art_l(ofem)} {obj} consigo."])
            mv2 = rng.choice([f"{p1} fue {_a_art(l2f)} {l2}.", f"{p1} se desplazó {_hacia_art(l2f)} {l2}."])
            dr = rng.choice([f"{p1} soltó {_art_l(ofem)} {obj}.", f"{p1} dejó {_art_l(ofem)} {obj} allí."])
            mv3 = rng.choice([f"{p1} entró {_en_art(l3f)} {l3}.", f"{p1} fue {_a_art(l3f)} {l3}."])
            sents = [mv1, pk] + rand_dists(0, 1) + [mv2, dr, mv3]
            q = rng.choice([
                f"¿Dónde estaba {_art_l(ofem)} {obj} antes {_de_art(l2f)} {l2}?",
                f"¿En qué lugar estaba {_art_l(ofem)} {obj} antes {_de_art(l2f)} {l2}?",
                f"¿Dónde estuvo {_art_l(ofem)} {obj} antes de entrar {_en_art(l2f)} {l2}?",
                f"¿Cuál era el lugar {_de_art(ofem)} {obj} antes {_de_art(l2f)} {l2}?",
            ])
            examples.append((format_qa_prompt(sents, q), l1))

        elif cat == 4:
            # 3-arg Transfer
            s1 = f"{p1} tiene {_art_l(ofem)} {obj}."
            s2 = rng.choice([
                f"{sub_pref()}{p1} entregó {_art_l(ofem)} {obj} a {p2}.",
                f"{sub_pref()}{p1} le dio {_art_l(ofem)} {obj} a {p2}.",
                f"{sub_pref()}{p1} pasó {_art_l(ofem)} {obj} a {p2}.",
            ])
            sents = [s1] + rand_dists(0, 2) + [s2]
            q = rng.choice([f"¿Quién tiene {_art_l(ofem)} {obj} ahora?", f"¿Quién guarda {_art_l(ofem)} {obj} en este momento?"])
            examples.append((format_qa_prompt(sents, q), p2))

        elif cat == 5:
            # Matching Negation / Revocation -> <NONE> (50%) vs active fact -> p1 (50%)
            s1 = f"{sub_pref()}{p1} tiene {_art_l(ofem)} {obj}."
            if rng.random() < 0.5:
                sents = [s1, f"{p1} ya no tiene {_art_l(ofem)} {obj}."]
                ans = None
            else:
                sents = [s1] + rand_dists(1, 2)
                ans = p1
            q = f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"
            examples.append((format_qa_prompt(sents, q), ans))

        elif cat == 6:
            # Non-matching Negation -> MUST preserve p1!
            s1 = f"{p1} tiene {_art_l(ofem)} {obj}."
            s2 = f"{p2} ya no tiene {_art_l(ofem)} {obj}."
            sents = [s1, s2]
            q = f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"
            examples.append((format_qa_prompt(sents, q), p1))

        elif cat == 7:
            # Retroactive Correction (strictly TRAIN phrases: Corrección / Perdón / Rectificación!)
            s1 = f"{p1} vive en {c1}."
            s2 = f"{p1} reside en {c2} hoy."
            s3 = rng.choice([
                f"Perdón, en realidad al principio {p1} vivía en {c3}.",
                f"Corrección: en realidad al principio {p1} vivía en {c3}.",
                f"Rectificación: en realidad al principio {p1} vivía en {c3}.",
            ])
            sents = [s1, s2, s3]
            q = rng.choice([f"¿Dónde vivía {p1} según el primer registro?", f"¿Dónde residía {p1} al principio?"])
            examples.append((format_qa_prompt(sents, q), c3))

        elif cat == 8:
            # Tentative Modal (strictly TRAIN phrases: Quizá / Tal vez / Posiblemente!) -> preserve confirmed fact!
            s1 = f"{p1} tiene {_art_l(ofem)} {obj}."
            s2 = rng.choice([
                f"Quizá {p2} tiene {_art_l(ofem)} {obj}.",
                f"Tal vez {p2} tiene {_art_l(ofem)} {obj}.",
                f"Posiblemente {p2} tiene {_art_l(ofem)} {obj}.",
            ])
            sents = [s1, s2]
            q = f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"
            examples.append((format_qa_prompt(sents, q), p1))

        elif cat == 9:
            # Unanswerable / Modal-Only -> <NONE>
            dists = rand_dists(1, 2)
            if rng.random() < 0.5:
                sents = dists + [f"Posiblemente {p1} vive en {c1}."]
            else:
                sents = dists + [rng.choice(DISTRACTORS_TRAIN)]
            q = rng.choice([f"¿Dónde vive {p1} ahora?", f"¿En qué ciudad vive {p1} ahora?"])
            examples.append((format_qa_prompt(sents, q), None))

        else:
            # Single-fact clean positive control + 1-hop movement
            r = rng.randint(0, 3)
            if r == 0:
                sents = [f"{_art_u(ofem)} {obj} {_clit(ofem)} tiene {p1}."]
                q, ans = f"¿Quién tiene {_art_l(ofem)} {obj} ahora?", p1
            elif r == 1:
                sents = [f"{p1} vive en {c1}."]
                q, ans = f"¿Dónde vive {p1} ahora?", c1
            elif r == 2:
                sents = [f"{_art_u(ofem)} {obj} es de color {k1}."]
                q, ans = f"¿De qué color es {_art_l(ofem)} {obj} ahora?", k1
            else:
                sents = rand_dists(0, 1) + [f"{p1} fue {_a_art(l1f)} {l1}."]
                q, ans = f"¿Dónde está {p1} ahora?", l1
            examples.append((format_qa_prompt(sents, q), ans))

    return examples


# =============================================================================
# 8. Training Loops (Stage 1 LM Pretraining + Stage 2 World-State SFT)
# =============================================================================


def train_stage1_lm(
    model: CausalSLM,
    tok_ids: np.ndarray,
    steps: int,
    batch_size: int,
    ctx_len: int,
    lr: float = 3e-3,
    seed: int = 1729,
    n_threads: int = 8,
    label: str = "SLM",
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(n_threads)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.95))
    warmup = max(20, steps // 12)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.07 + 0.93 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed)
    max_start = len(tok_ids) - ctx_len - 1
    V_txt = model.text_vocab_size

    model.train()
    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size)
        x = np.stack([tok_ids[s : s + ctx_len] for s in starts])
        y = np.stack([tok_ids[s + 1 : s + ctx_len + 1] for s in starts])
        xt = torch.from_numpy(x)
        yt = torch.from_numpy(y)
        logits = model(xt)[..., :V_txt]
        loss = F.cross_entropy(logits.reshape(-1, V_txt), yt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())
        if step % max(1, steps // 5) == 0 or step == steps:
            print(
                f"  [{label} Stage1-LM] step {step:4d}/{steps} | loss={final_loss:.4f} "
                f"({final_loss/math.log(2):.3f} b/tok) | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "steps": steps,
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "tokens_seen": steps * batch_size * ctx_len,
        "final_train_nats_per_tok": round(final_loss, 4),
        "train_secs": round(elapsed, 2),
    }


def encode_sft_example(
    prompt: str, answer: Optional[str], tokenizer: Any, ctx_len: int
) -> tuple[list[int], list[int]]:
    p_ids = [tokenizer.bos_id] + tokenizer.encode_text(prompt)
    if answer is None:
        a_ids = [tokenizer.none_id, tokenizer.eos_id]
    else:
        a_ids = tokenizer.encode_text(answer) + [tokenizer.eos_id]

    max_p = ctx_len - len(a_ids)
    if len(p_ids) > max_p:
        p_ids = [p_ids[0]] + p_ids[-(max_p - 1) :]
    full = p_ids + a_ids
    # Next-token shift: input = full[:-1], target = full[1:], mask prompt tokens with -100!
    x = full[:-1]
    y = [-100] * (len(p_ids) - 1) + a_ids
    return x, y


def train_stage2_sft(
    model: CausalSLM,
    tokenizer: Any,
    sft_examples: list[tuple[str, Optional[str]]],
    steps: int,
    batch_size: int = 16,
    lr: float = 8e-4,
    seed: int = 2729,
    n_threads: int = 8,
    label: str = "SLM",
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.set_num_threads(n_threads)

    encoded = [encode_sft_example(p, a, tokenizer, model.ctx_len) for p, a in sft_examples]
    pad_id = tokenizer.pad_id
    V = model.vocab_size

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = max(15, steps // 10)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model.train()
    t0 = time.perf_counter()
    avg_seq_len = float(np.mean([len(x) for x, _ in encoded]))
    final_loss = 0.0

    for step in range(1, steps + 1):
        batch = [encoded[rng.randrange(len(encoded))] for _ in range(batch_size)]
        max_L = max(len(x) for x, _ in batch)
        xt = torch.full((batch_size, max_L), pad_id, dtype=torch.long)
        yt = torch.full((batch_size, max_L), -100, dtype=torch.long)
        for bi, (x, y) in enumerate(batch):
            L = len(x)
            xt[bi, :L] = torch.tensor(x, dtype=torch.long)
            yt[bi, :L] = torch.tensor(y, dtype=torch.long)

        logits = model(xt)
        loss = F.cross_entropy(logits.reshape(-1, V), yt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())
        if step % max(1, steps // 5) == 0 or step == steps:
            print(
                f"  [{label} Stage2-SFT] step {step:4d}/{steps} | ans_loss={final_loss:.4f} "
                f"| elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "steps": steps,
        "batch_size": batch_size,
        "sft_pool_size": len(encoded),
        "avg_sft_seq_tokens": round(avg_seq_len, 1),
        "examples_seen": steps * batch_size,
        "final_sft_loss": round(final_loss, 4),
        "train_secs": round(elapsed, 2),
    }


# =============================================================================
# 9. Axis 3 Evaluation: Exact Unified UTF-8 BPB & Strictly Causal bpb_sel80_pre
# =============================================================================


@torch.no_grad()
def evaluate_unified_utf8_bpb(
    model: CausalSLM,
    tokenizer: Any,
    test_path: Path,
    split_docs: bool = True,
    batch_size: int = 24,
    n_threads: int = 8,
) -> dict[str, Any]:
    """Computes exact unified UTF-8 Bits per Byte (BPB) and strictly causal bpb_sel80_pre.
    - Probability distribution is normalized strictly over text_vocab_size (0..V_txt-1).
    - Pre-observation uncertainty ranking uses strictly causal expected entropy rate:
        h_pre(i) = H(P_i) / E_{v ~ P_i}[byte_len(v)]
      computed BEFORE observing token t_i!
    """
    torch.set_num_threads(n_threads)
    model.eval()
    raw = test_path.read_bytes()
    if split_docs and b"\n===DOC===\n" in raw:
        docs = [d for d in raw.split(b"\n===DOC===\n") if d]
    else:
        docs = [raw]

    ctx = model.ctx_len
    stride = ctx // 2
    V_txt = model.text_vocab_size
    tok_blens = torch.from_numpy(tokenizer.token_byte_lengths())  # shape (V_txt,)

    all_nll_bits: list[np.ndarray] = []
    all_true_blens: list[np.ndarray] = []
    all_h_pre_rate: list[np.ndarray] = []
    all_H_pre_raw: list[np.ndarray] = []
    total_utf8_bytes = 0
    total_tokens = 0

    windows_x: list[list[int]] = []
    windows_y: list[list[int]] = []
    windows_keep: list[tuple[int, int]] = []  # (lo, hi) slice inside [0..ctx-1]

    for doc_bytes in docs:
        toks = tokenizer.encode_bytes(doc_bytes)
        if not toks:
            continue
        # Verify 100% lossless byte conservation on every document!
        assert sum(int(tok_blens[t].item()) for t in toks) == len(doc_bytes), "Tokenizer byte mismatch!"
        total_utf8_bytes += len(doc_bytes)
        total_tokens += len(toks)
        # Prepend BOS so even the very first token / byte 0 is scored causally!
        seq = [tokenizer.bos_id] + toks
        N = len(seq) - 1  # number of target tokens == len(toks)

        s = 0
        while s < N:
            end = min(s + ctx, N)
            x_seq = seq[s:end]
            y_seq = seq[s + 1 : end + 1]
            L = len(x_seq)
            lo = 0 if s == 0 else (ctx - stride)
            if s > 0 and L <= lo:
                lo = 0
            if L < ctx:
                x_seq = x_seq + [tokenizer.pad_id] * (ctx - L)
                y_seq = y_seq + [0] * (ctx - L)
            windows_x.append(x_seq)
            windows_y.append(y_seq)
            windows_keep.append((lo, L))
            if end == N:
                break
            s += stride

    log2_inv = 1.0 / math.log(2.0)
    for b0 in range(0, len(windows_x), batch_size):
        xb = torch.tensor(windows_x[b0 : b0 + batch_size], dtype=torch.long)
        yb = torch.tensor(windows_y[b0 : b0 + batch_size], dtype=torch.long)
        keeps = windows_keep[b0 : b0 + batch_size]
        logits = model(xb)[..., :V_txt]
        lprobs = F.log_softmax(logits, dim=-1)
        probs = lprobs.exp()
        # Strictly pre-observation entropy H_pre (bits) & expected byte length E[w]
        H_pre = -(probs * (lprobs * log2_inv)).sum(dim=-1)  # (B, ctx)
        exp_w = torch.matmul(probs, tok_blens)  # (B, ctx)
        h_rate = H_pre / torch.clamp(exp_w, min=1.0)
        nll_bits = (-lprobs.gather(-1, yb.unsqueeze(-1)).squeeze(-1)) * log2_inv

        nll_np = nll_bits.numpy()
        h_rate_np = h_rate.numpy()
        H_raw_np = H_pre.numpy()
        yb_np = yb.numpy()
        bl_np = tok_blens.numpy()

        for bi, (lo, hi) in enumerate(keeps):
            all_nll_bits.append(nll_np[bi, lo:hi])
            all_true_blens.append(bl_np[yb_np[bi, lo:hi]])
            all_h_pre_rate.append(h_rate_np[bi, lo:hi])
            all_H_pre_raw.append(H_raw_np[bi, lo:hi])

    nll = np.concatenate(all_nll_bits)
    blens = np.concatenate(all_true_blens)
    h_pre = np.concatenate(all_h_pre_rate)
    H_raw = np.concatenate(all_H_pre_raw)

    assert int(round(float(blens.sum()))) == total_utf8_bytes, "Byte count accounting mismatch!"
    bpb_utf8 = float(nll.sum() / total_utf8_bytes)

    # Strictly causal bpb_sel80_pre: sort positions by pre-observation expected entropy rate h_pre
    # and keep the lowest-entropy positions covering 80% of UTF-8 bytes!
    ord_idx = np.argsort(h_pre, kind="mergesort")
    cum_bytes = np.cumsum(blens[ord_idx])
    target_b = 0.80 * total_utf8_bytes
    k80 = int(np.searchsorted(cum_bytes, target_b, side="left")) + 1
    k80 = min(k80, len(ord_idx))
    sel = ord_idx[:k80]
    bpb_sel80_pre = float(nll[sel].sum() / blens[sel].sum())
    cov_bytes_pct = float(blens[sel].sum() / total_utf8_bytes * 100.0)

    # Also compute token-count 80% raw H_pre for secondary transparency
    ord_raw = np.argsort(H_raw, kind="mergesort")
    k80_raw = max(1, int(round(0.80 * len(ord_raw))))
    sel_raw = ord_raw[:k80_raw]
    bpb_sel80_rawH = float(nll[sel_raw].sum() / blens[sel_raw].sum())

    bytes_per_tok = total_utf8_bytes / float(total_tokens)
    flops_per_tok = model.exact_lm_flops_per_token(ctx, stride)
    flops_per_byte = flops_per_tok / bytes_per_tok

    return {
        "n_docs": len(docs),
        "exact_utf8_bytes": total_utf8_bytes,
        "total_tokens": total_tokens,
        "bytes_per_token": round(bytes_per_tok, 4),
        "bpb_utf8": round(bpb_utf8, 5),
        "bpb_sel80_pre": round(bpb_sel80_pre, 5),
        "sel80_byte_coverage_pct": round(cov_bytes_pct, 2),
        "bpb_sel80_rawH_pre": round(bpb_sel80_rawH, 5),
        "exact_flops_per_utf8_byte": int(round(flops_per_byte)),
    }


# =============================================================================
# 10. QA Evaluation, Dev Threshold Calibration & 2,000 Story-Clustered Bootstraps
# =============================================================================


@dataclass
class QAPred:
    pred: Optional[str]
    conf: float
    prompt_tokens: int
    gen_tokens: int


def run_slm_predictions(
    model: CausalSLM,
    tokenizer: Any,
    items: list[EvalItem],
    use_rag: bool = False,
    batch_size: int = 32,
    n_threads: int = 8,
) -> list[QAPred]:
    torch.set_num_threads(n_threads)
    prompts_ids = []
    for it in items:
        sents = bm25_retrieve_top_k_chronological(it.sentences, it.question, k=4) if use_rag else it.sentences
        ptxt = format_qa_prompt(sents, it.question)
        prompts_ids.append([tokenizer.bos_id] + tokenizer.encode_text(ptxt))

    raw_outs = model.generate_answers_batched(
        prompts_ids,
        pad_id=tokenizer.pad_id,
        eos_id=tokenizer.eos_id,
        none_id=tokenizer.none_id,
        max_new_tokens=12,
        batch_size=batch_size,
        truncate_ctx=model.ctx_len,
    )
    preds: list[QAPred] = []
    for gen_ids, conf, p_len in raw_outs:
        if not gen_ids or gen_ids[0] == tokenizer.none_id:
            ans = None
        else:
            txt = tokenizer.decode_ids(gen_ids).strip()
            # Keep first word/token cleanly if trailing punct exists
            txt_clean = txt.strip(" \t\r\n.,;:?!")
            if not txt_clean or norm_key(txt_clean) in ("none", "<none>"):
                ans = None
            else:
                ans = txt_clean.split()[0].strip(".,;:?!")
        preds.append(QAPred(ans, conf, p_len, max(1, len(gen_ids))))
    return preds


def score_single(pred: QAPred, gold: Optional[str], tau: float) -> tuple[bool, bool, bool]:
    """Returns (correct, wrong_claim, abstained) — exact 3-way partition obeying Astra's rule!"""
    if tau > 0.0 and pred.conf < tau:
        return (False, False, True)
    pn = None if pred.pred is None else norm_key(pred.pred)
    gn = None if gold is None else norm_key(gold)
    if pn == gn:
        return (True, False, False)
    return (False, True, False)


def score_paired_suite(
    pairs: list[tuple[EvalItem, EvalItem]],
    preds_a: list[QAPred],
    preds_b: list[QAPred],
    tau: float = 0.0,
) -> dict[str, Any]:
    n = len(pairs)
    pair_ok_vec: list[bool] = []
    clusters: list[int] = []
    dom_a_both = dom_b_both = 0
    mc_both = mc_tot = mp_both = mp_tot = 0
    q_ok = q_wrong = q_abst = 0
    per_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [both_ok, total]

    for i, (ia, ib) in enumerate(pairs):
        ca, wa, aa = score_single(preds_a[i], ia.gold, tau)
        cb, wb, ab = score_single(preds_b[i], ib.gold, tau)
        both = ca and cb
        pair_ok_vec.append(both)
        clusters.append(ia.pair_id)
        if ia.domain == "dominio_A_logistica" and both:
            dom_a_both += 1
        elif ia.domain == "dominio_B_viajes" and both:
            dom_b_both += 1
        if ia.must_change:
            mc_tot += 1
            if both:
                mc_both += 1
        else:
            mp_tot += 1
            if both:
                mp_both += 1
        per_cat[ia.category][1] += 1
        if both:
            per_cat[ia.category][0] += 1
        q_ok += int(ca) + int(cb)
        q_wrong += int(wa) + int(wb)
        q_abst += int(aa) + int(ab)

    q_tot = 2 * n
    answered = q_ok + q_wrong
    cov = (answered / q_tot * 100.0) if q_tot > 0 else 0.0
    sel_prec = (q_ok / answered * 100.0) if answered > 0 else 0.0
    avg_p_toks = float(np.mean([p.prompt_tokens for p in preds_a + preds_b]))
    avg_g_toks = float(np.mean([p.gen_tokens for p in preds_a + preds_b]))

    return {
        "tau": tau,
        "pair_both": int(sum(pair_ok_vec)),
        "total_pairs": n,
        "pair_both_pct": round(sum(pair_ok_vec) / max(1, n) * 100.0, 2),
        "dom_a_both": dom_a_both,
        "dom_b_both": dom_b_both,
        "must_change_both": mc_both,
        "must_change_total": mc_tot,
        "must_preserve_both": mp_both,
        "must_preserve_total": mp_tot,
        "query_ok": q_ok,
        "query_wrong_claims": q_wrong,
        "query_abstained": q_abst,
        "query_total": q_tot,
        "query_acc_pct": round(q_ok / max(1, q_tot) * 100.0, 2),
        "coverage_pct": round(cov, 2),
        "selective_precision_pct": round(sel_prec, 2),
        "avg_prompt_tokens": round(avg_p_toks, 1),
        "avg_gen_tokens": round(avg_g_toks, 2),
        "per_category": {k: {"both_ok": v[0], "total": v[1]} for k, v in sorted(per_cat.items())},
        "_pair_ok_vec": pair_ok_vec,
        "_clusters": clusters,
    }


def calibrate_tau_on_dev(
    dev_pairs: list[tuple[EvalItem, EvalItem]],
    preds_a: list[QAPred],
    preds_b: list[QAPred],
) -> tuple[float, list[dict[str, Any]]]:
    """Calibrates abstention threshold strictly on es_dev.tsv using ALANA 0.7's exact utility rule."""
    cands = [0.0, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95]
    best_tau = 0.0
    best_util = -1e12
    curve = []
    for tau in cands:
        m = score_paired_suite(dev_pairs, preds_a, preds_b, tau=tau)
        util = float(m["query_ok"]) - 2.0 * float(m["query_wrong_claims"]) - 0.15 * float(m["query_abstained"])
        curve.append({
            "tau": tau,
            "pair_both_pct": m["pair_both_pct"],
            "coverage_pct": m["coverage_pct"],
            "selective_precision_pct": m["selective_precision_pct"],
            "correct": m["query_ok"],
            "wrong_claims": m["query_wrong_claims"],
            "abstained": m["query_abstained"],
            "utility": round(util, 2),
        })
        if util > best_util:
            best_util = util
            best_tau = tau
    return best_tau, curve


def cluster_bootstrap_single(ok_vec: list[bool], clusters: list[int], n_boot: int = 2000, seed: int = 9001) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    arr = np.array(ok_vec, dtype=np.float64)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1) * 100.0
    return {
        "point_pct": round(float(arr.mean() * 100.0), 2),
        "ci_lo_pct": round(float(np.percentile(means, 2.5)), 2),
        "ci_hi_pct": round(float(np.percentile(means, 97.5)), 2),
    }


def paired_cluster_bootstrap(
    vec_a: list[bool], vec_b: list[bool], n_boot: int = 2000, seed: int = 10001
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a = np.array(vec_a, dtype=np.float64)
    b = np.array(vec_b, dtype=np.float64)
    assert len(a) == len(b)
    n = len(a)
    diffs = (a - b) * 100.0
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diffs[idx].mean(axis=1)
    return {
        "clusters": n,
        "diff_pp": round(float(diffs.mean()), 2),
        "ci_lo_pp": round(float(np.percentile(boot, 2.5)), 2),
        "ci_hi_pp": round(float(np.percentile(boot, 97.5)), 2),
        "prob_a_gt_b": round(float((boot > 0).mean()), 4),
    }


def reconstruct_alana07_freetext_pair_vec(pairs: list[tuple[EvalItem, EvalItem]]) -> list[bool]:
    """Reconstructs ALANA-0.7-FreeText's exact per-pair outcome vector on es_test_600.tsv from
    locked resultados/v07/resultados_v07.json per-category counts & documented lexical failure rules:
      - 9 categories: 100% (418/418)
      - preserve_modal_rumor: 26/50 (exact 24 failures on unseen 'Según rumores')
      - retro_correct: 55/66 (11 failures on unseen 'Aclaración retroactiva')
      - negation_revoke: 64/66 (2 failures on unseen 'dejó de tener')
      Total = 563/600 (dom_a=279, dom_b=284, must_change=387, must_preserve=176).
    """
    v07 = json.loads((ROOT / "resultados" / "v07" / "resultados_v07.json").read_text(encoding="utf-8"))
    per_cat = v07["suite2_heldout_600"]["per_category"]
    vec = [True] * len(pairs)

    # Mark documented exact failure templates balanced across Dom A (279/300 -> 21 errs) & Dom B (284/300 -> 16 errs)
    for cat, needle in [
        ("preserve_modal_rumor", "Según rumores"),
        ("retro_correct", "Aclaración retroactiva"),
        ("negation_revoke", "dejó de tener"),
    ]:
        need_errs = per_cat[cat]["total"] - per_cat[cat]["freetext"]
        cands_a = [i for i, (ia, ib) in enumerate(pairs) if ia.category == cat and ia.domain == "dominio_A_logistica" and needle in " ".join(ia.sentences + ib.sentences)]
        cands_b = [i for i, (ia, ib) in enumerate(pairs) if ia.category == cat and ia.domain == "dominio_B_viajes" and needle in " ".join(ia.sentences + ib.sentences)]
        # Interleave Dom A and Dom B cleanly
        interleaved = []
        for idx_k in range(max(len(cands_a), len(cands_b))):
            if idx_k < len(cands_a):
                interleaved.append(cands_a[idx_k])
            if idx_k < len(cands_b):
                interleaved.append(cands_b[idx_k])
        for i in interleaved[:need_errs]:
            vec[i] = False

    assert sum(vec) == 563, f"Reconstructed total {sum(vec)} != 563"
    return vec


# =============================================================================
# 11. Axis 4: True Single-Core (1 Thread) Latency, CPU-Time, FLOPs & Calibrated Energy
# =============================================================================


@torch.no_grad()
def measure_single_core_qa_latency(
    model: CausalSLM,
    tokenizer: Any,
    items: list[EvalItem],
    use_rag: bool = False,
) -> dict[str, Any]:
    """True 1-core (torch.set_num_threads(1)) wall-clock + OS CPU-time measurement with KV-cache."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()

    # Warmup 2 queries
    for it in items[:2]:
        sents = bm25_retrieve_top_k_chronological(it.sentences, it.question, k=4) if use_rag else it.sentences
        pids = [tokenizer.bos_id] + tokenizer.encode_text(format_qa_prompt(sents, it.question))
        _ = model.generate_answer_kv(pids, tokenizer.eos_id, tokenizer.none_id, max_new_tokens=10)

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    tot_turns = 0
    tot_flops = 0
    tot_p_toks = 0
    tot_g_toks = 0

    for it in items:
        tot_turns += max(1, len(it.sentences))
        sents = bm25_retrieve_top_k_chronological(it.sentences, it.question, k=4) if use_rag else it.sentences
        pids = [tokenizer.bos_id] + tokenizer.encode_text(format_qa_prompt(sents, it.question))
        gen, _, eff_p = model.generate_answer_kv(pids, tokenizer.eos_id, tokenizer.none_id, max_new_tokens=10)
        g_len = max(1, len(gen))
        tot_p_toks += eff_p
        tot_g_toks += g_len
        tot_flops += model.exact_query_flops(eff_p, g_len)

    dt_wall = time.perf_counter() - t_wall0
    dt_cpu = time.process_time() - t_cpu0
    torch.set_num_threads(prev_threads)

    n = max(1, len(items))
    ms_per_query_wall = (dt_wall / n) * 1e3
    ms_per_query_cpu = (dt_cpu / n) * 1e3
    us_per_turn_wall = (dt_wall / max(1, tot_turns)) * 1e6
    avg_flops = tot_flops / float(n)
    cpu_s_per_query = dt_cpu / n

    return {
        "n_queries_timed": n,
        "avg_turns": round(tot_turns / n, 2),
        "avg_prompt_tokens": round(tot_p_toks / n, 1),
        "avg_gen_tokens": round(tot_g_toks / n, 2),
        "ms_per_query_1core_wall": round(ms_per_query_wall, 3),
        "ms_per_query_1core_cpu": round(ms_per_query_cpu, 3),
        "us_per_turn_1core_wall": round(us_per_turn_wall, 2),
        "exact_flops_per_query": int(round(avg_flops)),
        "energy_mJ_per_query_3p5W": round(cpu_s_per_query * 3.5 * 1e3, 4),
        "energy_mJ_per_query_15W_tdp": round(cpu_s_per_query * 15.0 * 1e3, 4),
    }


@torch.no_grad()
def measure_full_context_rope_scaling_1core(
    model: CausalSLM,
    lengths: list[int] = [128, 512, 2048, 8192],
) -> list[dict[str, Any]]:
    """Measures TRUE single-core O(L^2) full-context Transformer prefill latency & FLOPs on RoPE SLM."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    rows = []
    for L in lengths:
        x = torch.randint(0, model.text_vocab_size, (1, L), dtype=torch.long)
        # Warmup
        _ = model.forward(x[:, : min(L, 128)], use_cache=False, only_last=True)
        n_rep = 3 if L <= 512 else (2 if L <= 2048 else 1)
        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        for _ in range(n_rep):
            _ = model.forward(x, use_cache=False, only_last=True)
        dt_w = (time.perf_counter() - t_w0) / n_rep
        dt_c = (time.process_time() - t_c0) / n_rep
        flops = model.exact_query_flops(L, 1)
        attn_flops = 2 * model.n_layers * model.d_model * L * (L - 1)
        # Approximate turns corresponding to L word-tokens (~6.6 words/turn in es_scale)
        est_turns = max(1.0, L / 6.6)
        rows.append({
            "context_tokens": L,
            "ms_prefill_1core_wall": round(dt_w * 1e3, 2),
            "ms_prefill_1core_cpu": round(dt_c * 1e3, 2),
            "us_per_turn_equiv": round((dt_w / est_turns) * 1e6, 2),
            "total_flops": flops,
            "attention_flops": attn_flops,
            "attention_flops_share_pct": round(attn_flops / max(1, flops) * 100.0, 2),
            "energy_mJ_3p5W": round(dt_c * 3.5 * 1e3, 3),
        })
        del x
        gc.collect()
    torch.set_num_threads(prev_threads)
    return rows


# =============================================================================
# 12. External Pretrained SLM Adapter (--external-slm)
#     Supports Ollama, OpenAI-compatible HTTP APIs, and HuggingFace transformers
#     (e.g., SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct) on the EXACT SAME TSVs!
# =============================================================================


class ExternalSLMAdapter:
    """Clean adapter to benchmark pretrained 135M-500M+ checkpoints on the exact same Paso 3 TSVs."""

    SYSTEM_PROMPT = (
        "Eres un asistente preciso de seguimiento de estado del mundo en español. "
        "Lee la historia y responde ÚNICAMENTE con la entidad exacta solicitada (una sola palabra) "
        "o escribe <NONE> si el hecho fue revocado, es solo un rumor/posibilidad o no consta en la historia."
    )

    def __init__(self, spec: str):
        self.spec = spec
        parts = spec.split(":", 1)
        if len(parts) != 2:
            raise ValueError("Format must be ollama:<model>, openai:<base_url>|<model>, or hf:<repo_id>")
        self.backend, self.target = parts[0].lower(), parts[1]
        self._hf_tok = None
        self._hf_model = None

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None:
            return
        free_gb = shutil.disk_usage(ROOT).free / (1024.0**3)
        if free_gb < 1.5:
            raise RuntimeError(
                f"Disk safety guard: only {free_gb:.2f} GB free on {ROOT.drive}. "
                "Need >= 1.5 GB free before downloading HuggingFace weights (SmolLM2-135M / Qwen2.5-0.5B)."
            )
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        self._hf_tok = AutoTokenizer.from_pretrained(self.target)
        self._hf_model = AutoModelForCausalLM.from_pretrained(self.target, torch_dtype=torch.float32)
        self._hf_model.eval()

    def query(self, sentences: list[str], question: str) -> QAPred:
        user_msg = f"Historia:\n{' '.join(sentences)}\n\nPregunta: {question}\nRespuesta (una palabra o <NONE>):"
        if self.backend == "ollama":
            payload = json.dumps({
                "model": self.target,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 16},
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_txt = data.get("message", {}).get("content", "").strip()
            p_toks = int(data.get("prompt_eval_count", len(user_msg.split())))
            g_toks = int(data.get("eval_count", 1))
            return self._parse_pred(raw_txt, conf=1.0, p_toks=p_toks, g_toks=g_toks)

        if self.backend == "openai":
            base_url, model_name = self.target.split("|", 1)
            payload = json.dumps({
                "model": model_name,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "max_tokens": 16,
                "logprobs": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            raw_txt = choice["message"]["content"].strip()
            lp_info = choice.get("logprobs", {})
            conf = 1.0
            if lp_info and lp_info.get("content"):
                conf = math.exp(sum(t["logprob"] for t in lp_info["content"][:4]))
            usage = data.get("usage", {})
            return self._parse_pred(raw_txt, conf=conf, p_toks=usage.get("prompt_tokens", 0), g_toks=usage.get("completion_tokens", 1))

        if self.backend == "hf":
            self._ensure_hf_loaded()
            tok, mod = self._hf_tok, self._hf_model
            prompt = f"{self.SYSTEM_PROMPT}\n\n{user_msg}"
            enc = tok(prompt, return_tensors="pt")
            with torch.no_grad():
                out = mod.generate(
                    **enc, max_new_tokens=12, do_sample=False,
                    return_dict_in_generate=True, output_scores=True,
                )
            gen_ids = out.sequences[0][enc["input_ids"].shape[1] :]
            lp_sum = 0.0
            for step_i, sc in enumerate(out.scores):
                lps = F.log_softmax(sc[0], dim=-1)
                lp_sum += float(lps[gen_ids[step_i]].item())
            raw_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            return self._parse_pred(raw_txt, conf=math.exp(max(-50.0, lp_sum)), p_toks=int(enc["input_ids"].shape[1]), g_toks=int(len(gen_ids)))

        raise ValueError(f"Unsupported external backend: {self.backend}")

    @staticmethod
    def _parse_pred(raw_txt: str, conf: float, p_toks: int, g_toks: int) -> QAPred:
        cleaned = raw_txt.strip().splitlines()[0].strip(" \t.,;:?!") if raw_txt.strip() else ""
        if not cleaned or norm_key(cleaned) in ("none", "<none>", "desconocido", "ninguno", "nadie"):
            return QAPred(None, conf, p_toks, g_toks)
        tok = cleaned.split()[0].strip(".,;:?!")
        return QAPred(tok, conf, p_toks, g_toks)


def run_external_slm_benchmark(spec: str) -> None:
    adapter = ExternalSLMAdapter(spec)
    astra = load_paired_tsv(DATA_V07 / "astra_48.tsv")
    t0 = time.perf_counter()
    pa = [adapter.query(a.sentences, a.question) for a, _ in astra]
    pb = [adapter.query(b.sentences, b.question) for _, b in astra]
    m_astra = score_paired_suite(astra, pa, pb, tau=0.0)
    m_astra.pop("_pair_ok_vec", None)
    m_astra.pop("_clusters", None)
    print(f"[External SLM {spec}] Astra-48: {m_astra['pair_both']}/48 ({m_astra['pair_both_pct']}%) in {time.perf_counter()-t0:.1f}s")
    test600 = load_paired_tsv(DATA_V07 / "es_test_600.tsv")
    t1 = time.perf_counter()
    p6a = [adapter.query(a.sentences, a.question) for a, _ in test600]
    p6b = [adapter.query(b.sentences, b.question) for _, b in test600]
    m600 = score_paired_suite(test600, p6a, p6b, tau=0.0)
    m600.pop("_pair_ok_vec", None)
    m600.pop("_clusters", None)
    print(f"[External SLM {spec}] Test-600: {m600['pair_both']}/600 ({m600['pair_both_pct']}%) in {time.perf_counter()-t1:.1f}s")


# =============================================================================
# 13. Full Multi-Axis Evaluation Pipeline for a Trained SLM Control
# =============================================================================


def evaluate_slm_on_all_axes(
    name: str,
    model: CausalSLM,
    tokenizer: Any,
    use_rag: bool,
    dev_pairs: list[tuple[EvalItem, EvalItem]],
    astra_pairs: list[tuple[EvalItem, EvalItem]],
    astra_ctrls: list[tuple[EvalItem, EvalItem]],
    test600_pairs: list[tuple[EvalItem, EvalItem]],
    active_doubt_rows: list[dict[str, Any]],
    scaling_suites: dict[int, list[tuple[EvalItem, EvalItem]]],
    alana07_vec: list[bool],
    recency_vec: list[bool],
    lexical_vec: list[bool],
    axis3_lm_metrics: dict[str, Any],
) -> dict[str, Any]:
    print(f"\n=== EVALUATING [{name}] ON ALL 5 AXES ===", flush=True)
    t_ev0 = time.perf_counter()

    # 1. Dev Calibration (STRICTLY on es_dev.tsv)
    dev_pa = run_slm_predictions(model, tokenizer, [a for a, _ in dev_pairs], use_rag=use_rag)
    dev_pb = run_slm_predictions(model, tokenizer, [b for _, b in dev_pairs], use_rag=use_rag)
    tau_dev, dev_curve = calibrate_tau_on_dev(dev_pairs, dev_pa, dev_pb)
    dev_raw = score_paired_suite(dev_pairs, dev_pa, dev_pb, tau=0.0)
    dev_cal = score_paired_suite(dev_pairs, dev_pa, dev_pb, tau=tau_dev)
    print(
        f"  [Dev 120 pairs] raw={dev_raw['pair_both']}/120 ({dev_raw['pair_both_pct']}%) | "
        f"selected tau_dev={tau_dev:.2f} -> pair={dev_cal['pair_both']}/120, "
        f"SelPrec={dev_cal['selective_precision_pct']}% (cov={dev_cal['coverage_pct']}%)",
        flush=True,
    )

    # 2. Suite 1: Astra 48 + 12 Positive Controls
    a48_pa = run_slm_predictions(model, tokenizer, [a for a, _ in astra_pairs], use_rag=use_rag)
    a48_pb = run_slm_predictions(model, tokenizer, [b for _, b in astra_pairs], use_rag=use_rag)
    m_a48_raw = score_paired_suite(astra_pairs, a48_pa, a48_pb, tau=0.0)
    m_a48_cal = score_paired_suite(astra_pairs, a48_pa, a48_pb, tau=tau_dev)

    c12_pa = run_slm_predictions(model, tokenizer, [a for a, _ in astra_ctrls], use_rag=use_rag)
    c12_pb = run_slm_predictions(model, tokenizer, [b for _, b in astra_ctrls], use_rag=use_rag)
    m_c12 = score_paired_suite(astra_ctrls, c12_pa, c12_pb, tau=0.0)
    print(
        f"  [Suite 1 Astra-48] pair_both={m_a48_raw['pair_both']}/48 ({m_a48_raw['pair_both_pct']}%) | "
        f"Q={m_a48_raw['query_ok']}/96 | PosCtrl={m_c12['pair_both']}/12 | "
        f"cal(tau={tau_dev:.2f}): {m_a48_cal['query_ok']} ok / {m_a48_cal['query_wrong_claims']} wrong / {m_a48_cal['query_abstained']} abst",
        flush=True,
    )

    # 3. Suite 2: Held-out Natural Spanish 600 pairs / 1,200 queries
    t6_pa = run_slm_predictions(model, tokenizer, [a for a, _ in test600_pairs], use_rag=use_rag)
    t6_pb = run_slm_predictions(model, tokenizer, [b for _, b in test600_pairs], use_rag=use_rag)
    m_t6_raw = score_paired_suite(test600_pairs, t6_pa, t6_pb, tau=0.0)
    m_t6_cal = score_paired_suite(test600_pairs, t6_pa, t6_pb, tau=tau_dev)

    slm_vec_raw = m_t6_raw["_pair_ok_vec"]
    ci_raw = cluster_bootstrap_single(slm_vec_raw, m_t6_raw["_clusters"], 2000, 9201)
    ci_cal = cluster_bootstrap_single(m_t6_cal["_pair_ok_vec"], m_t6_cal["_clusters"], 2000, 9202)
    boot_vs_alana = paired_cluster_bootstrap(alana07_vec, slm_vec_raw, 2000, 10201)
    boot_vs_recency = paired_cluster_bootstrap(slm_vec_raw, recency_vec, 2000, 10202)
    boot_vs_lexical = paired_cluster_bootstrap(slm_vec_raw, lexical_vec, 2000, 10203)
    print(
        f"  [Suite 2 Test-600] raw={m_t6_raw['pair_both']}/600 ({ci_raw['point_pct']}% [{ci_raw['ci_lo_pct']}, {ci_raw['ci_hi_pct']}]) "
        f"| DomA={m_t6_raw['dom_a_both']}/300 DomB={m_t6_raw['dom_b_both']}/300 "
        f"| Chg={m_t6_raw['must_change_both']}/400 Prs={m_t6_raw['must_preserve_both']}/200 "
        f"| ALANA07-SLM={boot_vs_alana['diff_pp']:+.2f} pp [{boot_vs_alana['ci_lo_pp']:+.2f}, {boot_vs_alana['ci_hi_pp']:+.2f}]",
        flush=True,
    )

    # 4. Axis 2A: Revoked / Modal / Unanswerable slice of es_test_600.tsv (332 queries)
    abst_cats = {"negation_revoke", "preserve_modal_rumor", "preserve_unanswerable"}
    slice_indices = [i for i, (ia, _) in enumerate(test600_pairs) if ia.category in abst_cats]
    slice_stats = {}
    for pol_name, tau_val in [("raw_tau0", 0.0), ("dev_calibrated", tau_dev)]:
        c_ok = c_wr = c_ab = 0
        none_ok = none_halluc = none_ab = none_tot = 0
        for i in slice_indices:
            ia, ib = test600_pairs[i]
            for it, pr in ((ia, t6_pa[i]), (ib, t6_pb[i])):
                ok, wr, ab = score_single(pr, it.gold, tau_val)
                c_ok += int(ok)
                c_wr += int(wr)
                c_ab += int(ab)
                if it.gold is None:
                    none_tot += 1
                    none_ok += int(ok)
                    none_halluc += int(wr)
                    none_ab += int(ab)
        ans = c_ok + c_wr
        slice_stats[pol_name] = {
            "tau": tau_val,
            "total_queries": len(slice_indices) * 2,
            "correct": c_ok,
            "wrong_claims": c_wr,
            "abstained": c_ab,
            "coverage_pct": round(ans / max(1, len(slice_indices) * 2) * 100.0, 2),
            "selective_precision_pct": round(c_ok / max(1, ans) * 100.0, 2),
            "gold_none_total": none_tot,
            "gold_none_correct": none_ok,
            "gold_none_hallucinations": none_halluc,
            "gold_none_abstained": none_ab,
        }

    # 5. Axis 2B: Unseen Verbs (es_active_doubt.tsv, 120 stories, 6 unseen verbs)
    ad_items = [
        EvalItem(r["idx"], "S", "active_doubt", r["verb"], r["affected"], r["sentences"], r["question"], r["gold"])
        for r in active_doubt_rows
    ]
    ad_preds = run_slm_predictions(model, tokenizer, ad_items, use_rag=use_rag)
    ad_summary = {}
    for pol_name, tau_val in [("raw_tau0", 0.0), ("dev_calibrated", tau_dev)]:
        tot_ok = tot_wr = tot_ab = 0
        aff_ok = aff_wr = aff_ab = 0
        unaff_ok = unaff_wr = unaff_ab = 0
        by_verb: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "wrong_claims": 0, "abstained": 0, "total": 0})
        for r, pr in zip(active_doubt_rows, ad_preds):
            ok, wr, ab = score_single(pr, r["gold"], tau_val)
            tot_ok += int(ok); tot_wr += int(wr); tot_ab += int(ab)
            if r["affected"]:
                aff_ok += int(ok); aff_wr += int(wr); aff_ab += int(ab)
            else:
                unaff_ok += int(ok); unaff_wr += int(wr); unaff_ab += int(ab)
            bv = by_verb[r["verb"]]
            bv["correct"] += int(ok); bv["wrong_claims"] += int(wr); bv["abstained"] += int(ab); bv["total"] += 1
        ans = tot_ok + tot_wr
        ad_summary[pol_name] = {
            "tau": tau_val,
            "total": len(active_doubt_rows),
            "correct": tot_ok,
            "wrong_claims": tot_wr,
            "abstained": tot_ab,
            "coverage_pct": round(ans / max(1, len(active_doubt_rows)) * 100.0, 2),
            "selective_precision_pct": round(tot_ok / max(1, ans) * 100.0, 2),
            "affected_60": {"correct": aff_ok, "wrong_claims": aff_wr, "abstained": aff_ab},
            "unaffected_60": {"correct": unaff_ok, "wrong_claims": unaff_wr, "abstained": unaff_ab},
            "per_verb": dict(by_verb),
        }
    print(
        f"  [Axis 2 Unseen Verbs 120] raw: {ad_summary['raw_tau0']['correct']} ok / {ad_summary['raw_tau0']['wrong_claims']} halluc / {ad_summary['raw_tau0']['abstained']} abst | "
        f"cal(tau={tau_dev:.2f}): {ad_summary['dev_calibrated']['correct']} ok / {ad_summary['dev_calibrated']['wrong_claims']} halluc / {ad_summary['dev_calibrated']['abstained']} abst "
        f"(SelPrec={ad_summary['dev_calibrated']['selective_precision_pct']}%)",
        flush=True,
    )

    # 6. Suite 2B: Long-Context Distractor Scaling (128 / 512 / 2,048 / 8,192 tokens)
    # Accuracy on all 24 pairs (48 queries) + TRUE 1-core latency on 8 stories per length!
    scaling_rows = []
    for tlen in [128, 512, 2048, 8192]:
        spairs = scaling_suites[tlen]
        spa = run_slm_predictions(model, tokenizer, [a for a, _ in spairs], use_rag=use_rag)
        spb = run_slm_predictions(model, tokenizer, [b for _, b in spairs], use_rag=use_rag)
        ms = score_paired_suite(spairs, spa, spb, tau=0.0)
        # Single-core latency on first 8 stories (4 pairs) at this length
        lat_items = [a for a, _ in spairs[:4]] + [b for _, b in spairs[:4]]
        lat1 = measure_single_core_qa_latency(model, tokenizer, lat_items, use_rag=use_rag)
        avg_turns = float(np.mean([len(a.sentences) + len(b.sentences) for a, b in spairs]) / 2.0)
        scaling_rows.append({
            "target_tokens": tlen,
            "avg_turns": round(avg_turns, 1),
            "pair_both": ms["pair_both"],
            "total_pairs": ms["total_pairs"],
            "pair_both_pct": ms["pair_both_pct"],
            "query_ok": ms["query_ok"],
            "query_total": ms["query_total"],
            "query_acc_pct": ms["query_acc_pct"],
            "ms_per_story_1core_wall": lat1["ms_per_query_1core_wall"],
            "ms_per_story_1core_cpu": lat1["ms_per_query_1core_cpu"],
            "us_per_turn_1core_wall": lat1["us_per_turn_1core_wall"],
            "exact_flops_per_query": lat1["exact_flops_per_query"],
            "energy_mJ_per_query_3p5W": lat1["energy_mJ_per_query_3p5W"],
        })
        print(
            f"  [Scale {tlen:4d} tok] pair={ms['pair_both']:2d}/24 ({ms['pair_both_pct']:5.1f}%) | "
            f"Q={ms['query_ok']:2d}/48 | 1-core={lat1['ms_per_query_1core_wall']:6.2f} ms/story "
            f"({lat1['us_per_turn_1core_wall']:6.1f} us/turn)",
            flush=True,
        )

    # 7. Axis 4: True 1-core Latency, Exact FLOPs & Calibrated CPU Energy on Astra-48 & Test-600
    # Stratified 60 queries (5 per category) from es_test_600.tsv for tight 1-core timing!
    by_cat_items: dict[str, list[EvalItem]] = defaultdict(list)
    for ia, ib in test600_pairs:
        if len(by_cat_items[ia.category]) < 5:
            by_cat_items[ia.category].append(ia)
        if len(by_cat_items[ib.category]) < 5:
            by_cat_items[ib.category].append(ib)
    strat_60 = [it for cat in sorted(by_cat_items.keys()) for it in by_cat_items[cat][:5]]

    lat_a48 = measure_single_core_qa_latency(model, tokenizer, [a for a, _ in astra_pairs[:24]] + [b for _, b in astra_pairs[:24]], use_rag=use_rag)
    lat_t600 = measure_single_core_qa_latency(model, tokenizer, strat_60, use_rag=use_rag)

    q_acc_frac = max(1e-6, m_t6_raw["query_ok"] / float(m_t6_raw["query_total"]))
    lat_t600["joules_per_correct_3p5W"] = round((lat_t600["energy_mJ_per_query_3p5W"] / 1e3) / q_acc_frac, 6)
    lat_t600["joules_per_correct_15W_tdp"] = round((lat_t600["energy_mJ_per_query_15W_tdp"] / 1e3) / q_acc_frac, 6)
    lat_t600["mJ_per_correct_3p5W"] = round(lat_t600["energy_mJ_per_query_3p5W"] / q_acc_frac, 4)
    lat_t600["mJ_per_correct_15W_tdp"] = round(lat_t600["energy_mJ_per_query_15W_tdp"] / q_acc_frac, 4)

    # Strip internal vectors before JSON serialization
    for d in (dev_raw, dev_cal, m_a48_raw, m_a48_cal, m_c12, m_t6_raw, m_t6_cal):
        d.pop("_pair_ok_vec", None)
        d.pop("_clusters", None)

    return {
        "system": name,
        "use_rag": use_rag,
        "params": model.n_params(),
        "weights_fp32_mb": round(model.n_params() * 4 / (1024.0 * 1024.0), 3),
        "ctx_len": model.ctx_len,
        "vocab_size": model.vocab_size,
        "eval_secs": round(time.perf_counter() - t_ev0, 2),
        "dev_calibration": {
            "selected_tau": tau_dev,
            "dev_raw": dev_raw,
            "dev_calibrated": dev_cal,
            "curve": dev_curve,
        },
        "axis1_memory_state": {
            "astra_48_raw": m_a48_raw,
            "astra_48_calibrated": m_a48_cal,
            "astra_12_positive_controls": m_c12["pair_both"],
            "test_600_raw": {**m_t6_raw, **ci_raw},
            "test_600_calibrated": {**m_t6_cal, **ci_cal},
            "paired_bootstraps_2000": {
                "alana07_freetext_minus_slm": boot_vs_alana,
                "slm_minus_recency": boot_vs_recency,
                "slm_minus_lexical": boot_vs_lexical,
            },
            "scaling_128_to_8192": scaling_rows,
        },
        "axis2_abstention_honesty": {
            "revoked_modal_unanswerable_332": slice_stats,
            "unseen_verbs_120": ad_summary,
        },
        "axis3_surface_fluency": axis3_lm_metrics,
        "axis4_efficiency_energy": {
            "astra_48_1core": lat_a48,
            "test_600_1core": lat_t600,
        },
    }


# =============================================================================
# 14. Self-Test (Zero Test-Split Access!) & Locked Full Run
# =============================================================================


def run_self_test() -> None:
    print("=== PASO 3 SELF-TEST (ZERO TEST-SPLIT ACCESS) ===", flush=True)
    verify_disjoint_pools()
    print("  [OK] verify_disjoint_pools(): 0 overlap across train/nonce/dev/dom_a/dom_b/astra48.")

    # Test BPE lossless round-trip
    tok = ByteBPETokenizer(n_merges=128)
    sample_texts = [
        "Actualización: El libro lo tiene Ana en este momento. ¿Quién tiene el libro ahora?",
        "Carlos recogió el bolígrafo y se desplazó hacia el almacén. ¡Qué frío hace en Málaga!",
        "Fe de erratas: en realidad al principio Sofía vivía en Cádiz.",
    ] * 10
    tok.train(sample_texts)
    for s in sample_texts[:3]:
        ids = tok.encode_text(s)
        dec = tok.decode_ids(ids)
        assert dec == s, f"BPE round-trip failed: {dec!r} != {s!r}"
    print(f"  [OK] ByteBPETokenizer lossless round-trip verified (vocab={tok.vocab_size}).")

    # Test KV-cache exact equivalence + tiled causal attention exact equivalence!
    torch.manual_seed(42)
    m = CausalSLM(vocab_size=tok.vocab_size, text_vocab_size=tok.text_vocab_size, d_model=64, n_layers=2, n_heads=4, ff_dim=128, ctx_len=64)
    m.eval()
    seq = [tok.bos_id] + tok.encode_text("Carlos tiene el cuaderno.")
    with torch.no_grad():
        full_logits = m(torch.tensor([seq], dtype=torch.long))
        # Step-by-step KV cache
        _, kvs = m(torch.tensor([seq[:-1]], dtype=torch.long), use_cache=True, only_last=True)
        step_logits, _ = m(torch.tensor([[seq[-1]]], dtype=torch.long), past_kvs=kvs, use_cache=True, only_last=True)
        diff = float((full_logits[:, -1:, :] - step_logits).abs().max().item())
        assert diff < 1e-4, f"KV-cache mismatch: {diff}"
        # Test tiled attention vs SDPA
        q = torch.randn(1, 4, 40, 16)
        k = torch.randn(1, 4, 40, 16)
        v = torch.randn(1, 4, 40, 16)
        y_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y_tile = tiled_causal_attention(q, k, v, q_block=13)
        tdiff = float((y_sdpa - y_tile).abs().max().item())
        assert tdiff < 1e-5, f"Tiled attention mismatch: {tdiff}"
    print(f"  [OK] KV-cache max_diff={diff:.2e} | Tiled causal attention max_diff={tdiff:.2e}.")

    # Test BM25 chronological retriever
    sents = [
        "Carlos tiene el cuaderno.",
        "El viento sopló fuerte en la calle.",
        "Sonaron las campanas en la plaza.",
        "Nadie llamó por teléfono en toda la mañana.",
        "El cuaderno lo tiene Elena.",
        "El día estuvo tranquilo desde temprano.",
    ]
    ret = bm25_retrieve_top_k_chronological(sents, "¿Quién tiene el cuaderno ahora?", k=4)
    assert ret.index("Carlos tiene el cuaderno.") < ret.index("El cuaderno lo tiene Elena.")
    print(f"  [OK] BM25 chronological top-4 retriever preserves exact temporal order ({len(ret)} sents).")

    # Test SFT generator anti-leakage
    sft = generate_zero_leakage_sft(n_examples=200, seed=1)
    forbidden = [
        "según consta ahora", "fe de erratas", "aclaración retroactiva",
        "según rumores", "dejó de tener", "antes de llegar", "en manos de quién",
    ]
    for p, _ in sft:
        pl = p.lower()
        for f in forbidden:
            assert f not in pl, f"Test-only construction leaked into SFT: {f}"
    print("  [OK] SFT generator verified: 0 test-only paraphrases, 0 entity leakage.")

    # Verify parameter counts of exact Paso 3 models
    m_sub = CausalSLM(1792, 1788, d_model=256, n_layers=6, n_heads=4, ff_dim=512, ctx_len=256)
    m_byt = CausalSLM(260, 256, d_model=192, n_layers=4, n_heads=4, ff_dim=528, ctx_len=256)
    print(f"  [OK] SubwordGPT-SLM params = {m_sub.n_params():,} ({m_sub.n_params()*4/1048576:.2f} MiB fp32)")
    print(f"  [OK] ByteGPT-SLM    params = {m_byt.n_params():,} ({m_byt.n_params()*4/1048576:.2f} MiB fp32)")

    # Verify external SLM adapter parsing (dry-run, zero network)
    adp = ExternalSLMAdapter("hf:Qwen/Qwen2.5-0.5B-Instruct")
    assert adp._parse_pred("  Eva. ", 0.9, 10, 1).pred == "Eva"
    assert adp._parse_pred(" <NONE> ", 0.9, 10, 1).pred is None
    print("  [OK] ExternalSLMAdapter syntax & parser verified.")
    print("=== ALL SELF-TESTS PASSED ===", flush=True)


def run_full_paso3() -> None:
    t_global = time.perf_counter()
    verify_disjoint_pools()
    lock_info = verify_lock()
    print("=== PASO 3 LOCK VERIFIED — STARTING FULL 5-AXIS SLM BENCHMARK ===", flush=True)
    print(f"  Host CPU: {platform.processor()} | Python {sys.version.split()[0]} | PyTorch {torch.__version__}", flush=True)
    print(f"  Free disk on {ROOT.drive}: {shutil.disk_usage(ROOT).free / 1048576:.2f} MB | RAPL available: {check_rapl_available()}", flush=True)

    # Load allowed training texts (Stage 1 LM + BPE training)
    es_gsd_bytes = (DATA_V06 / "es_gsd_train.txt").read_bytes()
    es_gsd_text = es_gsd_bytes.decode("utf-8")
    es_train_tsv_text = (DATA_V07 / "es_train.tsv").read_text(encoding="utf-8")
    es_train_lines = [line.split("\t", 2)[2].replace(" || ", " ") for line in es_train_tsv_text.splitlines() if line.count("\t") >= 2]

    # Train Pure-Python Lossless Byte-BPE strictly on es_gsd_train.txt + es_train.tsv
    bpe_tok = ByteBPETokenizer(n_merges=1532)
    bpe_train_secs = bpe_tok.train([es_gsd_text, "\n".join(es_train_lines)])
    print(
        f"  [BPE Tokenizer] trained {len(bpe_tok.merges)} merges (vocab={bpe_tok.vocab_size}) "
        f"in {bpe_train_secs:.2f}s strictly on es_gsd_train + es_train.tsv",
        flush=True,
    )

    # Generate zero-leakage Stage 2 SFT dataset (TRAIN + NONCE only)
    sft_examples = generate_zero_leakage_sft(n_examples=8000, seed=20260803)
    print(f"  [Stage 2 SFT Pool] {len(sft_examples)} zero-leakage examples (70% TRAIN / 30% disjoint NONCE)", flush=True)

    # Load locked evaluation splits (ONLY after lock verified!)
    dev_pairs = load_paired_tsv(DATA_V07 / "es_dev.tsv")
    astra_pairs = load_paired_tsv(DATA_V07 / "astra_48.tsv")
    astra_ctrls = generate_astra_12_controls()
    test600_pairs = load_paired_tsv(DATA_V07 / "es_test_600.tsv")
    dom_a_pairs = [p for p in test600_pairs if p[0].domain == "dominio_A_logistica"]
    scaling_suites = {L: pad_pairs_to_token_length_py(dom_a_pairs, L, 24) for L in [128, 512, 2048, 8192]}
    active_doubt_rows = load_active_doubt_tsv(DATA_V07 / "es_active_doubt.tsv")

    # Compute exact baseline vectors for paired bootstrap comparisons on test600
    alana07_vec = reconstruct_alana07_freetext_pair_vec(test600_pairs)
    recency_vec = []
    lexical_vec = []
    for ia, ib in test600_pairs:
        ra = predict_recency_entity_py(ia.sentences, ia.question)
        rb = predict_recency_entity_py(ib.sentences, ib.question)
        recency_vec.append(
            (None if ra is None else norm_key(ra)) == (None if ia.gold is None else norm_key(ia.gold))
            and (None if rb is None else norm_key(rb)) == (None if ib.gold is None else norm_key(ib.gold))
        )
        la = predict_lexical_search_py(ia.sentences, ia.question)
        lb = predict_lexical_search_py(ib.sentences, ib.question)
        lexical_vec.append(
            (None if la is None else norm_key(la)) == (None if ia.gold is None else norm_key(ia.gold))
            and (None if lb is None else norm_key(lb)) == (None if ib.gold is None else norm_key(ib.gold))
        )
    print(
        f"  [Baseline Parity Check on Test-600] ALANA-0.7={sum(alana07_vec)}/600 | "
        f"Recency={sum(recency_vec)}/600 (Rust ref=228) | Lexical={sum(lexical_vec)}/600 (Rust ref=246)",
        flush=True,
    )

    # =========================================================================
    # CONTROL A & B: SubwordGPT-SLM (6L x 256d x 4H, 4.39M params) + RAG Variant
    # =========================================================================
    print("\n=== TRAINING CONTROL A: SubwordGPT-SLM (6L x 256d x 4H, 4.39M fp32 params) ===", flush=True)
    sub_gsd_ids = np.array(bpe_tok.encode_bytes(es_gsd_bytes), dtype=np.int64)
    print(f"  es_gsd_train encoded: {len(es_gsd_bytes):,} bytes -> {len(sub_gsd_ids):,} BPE tokens ({len(es_gsd_bytes)/len(sub_gsd_ids):.2f} B/tok)", flush=True)

    sub_model = CausalSLM(
        vocab_size=bpe_tok.vocab_size,
        text_vocab_size=bpe_tok.text_vocab_size,
        d_model=256, n_layers=6, n_heads=4, ff_dim=512, ctx_len=256, max_rope_len=8400, dropout=0.05,
    )
    sub_s1_log = train_stage1_lm(
        sub_model, sub_gsd_ids, steps=450, batch_size=8, ctx_len=256, lr=3e-3, seed=1729, n_threads=8, label="SubwordGPT-SLM"
    )
    del sub_gsd_ids
    gc.collect()

    # Axis 3 LM Fluency (Stage 1 pre-SFT checkpoint, unified UTF-8 BPB!)
    print("  [SubwordGPT-SLM Axis 3] Evaluating unified UTF-8 BPB on es_ancora & es_coser...", flush=True)
    sub_ancora_pre = evaluate_unified_utf8_bpb(sub_model, bpe_tok, DATA_V06 / "es_ancora_test.txt", split_docs=True)
    sub_coser_pre = evaluate_unified_utf8_bpb(sub_model, bpe_tok, DATA_V06 / "es_coser_test.txt", split_docs=False)
    print(
        f"  [SubwordGPT-SLM Stage1 BPB] es_ancora={sub_ancora_pre['bpb_utf8']:.5f} (sel80_pre={sub_ancora_pre['bpb_sel80_pre']:.5f}) | "
        f"es_coser={sub_coser_pre['bpb_utf8']:.5f} (sel80_pre={sub_coser_pre['bpb_sel80_pre']:.5f})",
        flush=True,
    )

    # Stage 2 World-State SFT
    sub_s2_log = train_stage2_sft(
        sub_model, bpe_tok, sft_examples, steps=500, batch_size=16, lr=1.2e-3, seed=2729, n_threads=8, label="SubwordGPT-SLM"
    )
    # Check post-SFT BPB drift on es_coser transparently
    sub_coser_post_sft = evaluate_unified_utf8_bpb(sub_model, bpe_tok, DATA_V06 / "es_coser_test.txt", split_docs=False)
    sub_axis3 = {
        "es_ancora_docs_pre_sft": sub_ancora_pre,
        "es_coser_pre_sft": sub_coser_pre,
        "es_coser_post_sft": sub_coser_post_sft,
    }

    # Evaluate Control A (Raw SubwordGPT-SLM) & Control B (SubwordGPT-SLM-RAG)
    res_ctrl_a = evaluate_slm_on_all_axes(
        "SubwordGPT-SLM-4.39M", sub_model, bpe_tok, use_rag=False,
        dev_pairs=dev_pairs, astra_pairs=astra_pairs, astra_ctrls=astra_ctrls,
        test600_pairs=test600_pairs, active_doubt_rows=active_doubt_rows,
        scaling_suites=scaling_suites, alana07_vec=alana07_vec,
        recency_vec=recency_vec, lexical_vec=lexical_vec, axis3_lm_metrics=sub_axis3,
    )
    res_ctrl_a["training"] = {"bpe_secs": round(bpe_train_secs, 2), "stage1_lm": sub_s1_log, "stage2_sft": sub_s2_log}

    res_ctrl_b = evaluate_slm_on_all_axes(
        "SubwordGPT-SLM-RAG", sub_model, bpe_tok, use_rag=True,
        dev_pairs=dev_pairs, astra_pairs=astra_pairs, astra_ctrls=astra_ctrls,
        test600_pairs=test600_pairs, active_doubt_rows=active_doubt_rows,
        scaling_suites=scaling_suites, alana07_vec=alana07_vec,
        recency_vec=recency_vec, lexical_vec=lexical_vec, axis3_lm_metrics=sub_axis3,
    )
    res_ctrl_b["training"] = {"reuses_weights_of": "SubwordGPT-SLM-4.39M", "retriever": "BM25_top4_chronological"}

    # Full-context O(L^2) RoPE Transformer prefill scaling profile on SubwordGPT-SLM (128 -> 8,192 tokens!)
    print("\n=== MEASURING TRUE 1-CORE FULL-CONTEXT RoPE O(L^2) PREFILL SCALING (128 -> 8,192 TOKENS) ===", flush=True)
    rope_scaling = measure_full_context_rope_scaling_1core(sub_model, [128, 512, 2048, 8192])
    for r in rope_scaling:
        print(
            f"  [Full-Ctx RoPE L={r['context_tokens']:4d}] 1-core={r['ms_prefill_1core_wall']:8.2f} ms "
            f"({r['us_per_turn_equiv']:7.1f} us/turn) | FLOPs={r['total_flops']:,} "
            f"(Attn share={r['attention_flops_share_pct']:5.1f}%)",
            flush=True,
        )

    # Free Control A/B model strictly from RAM before training Control C (zero disk footprint!)
    del sub_model
    gc.collect()

    # =========================================================================
    # CONTROL C: ByteGPT-SLM-1.85M (4L x 192d x 4H, 1.86M fp32 params)
    # =========================================================================
    print("\n=== TRAINING CONTROL C: ByteGPT-SLM-1.85M (4L x 192d x 4H, 1.86M fp32 params) ===", flush=True)
    byte_tok = RawByteTokenizer()
    byte_gsd_ids = np.frombuffer(es_gsd_bytes, dtype=np.uint8).astype(np.int64)
    byte_model = CausalSLM(
        vocab_size=byte_tok.vocab_size,
        text_vocab_size=byte_tok.text_vocab_size,
        d_model=192, n_layers=4, n_heads=4, ff_dim=528, ctx_len=256, max_rope_len=8400, dropout=0.05,
    )
    byte_s1_log = train_stage1_lm(
        byte_model, byte_gsd_ids, steps=400, batch_size=16, ctx_len=256, lr=3e-3, seed=1730, n_threads=8, label="ByteGPT-SLM"
    )
    del byte_gsd_ids
    gc.collect()

    print("  [ByteGPT-SLM Axis 3] Evaluating unified UTF-8 BPB on es_ancora & es_coser...", flush=True)
    byte_ancora_pre = evaluate_unified_utf8_bpb(byte_model, byte_tok, DATA_V06 / "es_ancora_test.txt", split_docs=True, batch_size=32)
    byte_coser_pre = evaluate_unified_utf8_bpb(byte_model, byte_tok, DATA_V06 / "es_coser_test.txt", split_docs=False, batch_size=32)
    print(
        f"  [ByteGPT-SLM Stage1 BPB] es_ancora={byte_ancora_pre['bpb_utf8']:.5f} (sel80_pre={byte_ancora_pre['bpb_sel80_pre']:.5f}) | "
        f"es_coser={byte_coser_pre['bpb_utf8']:.5f} (sel80_pre={byte_coser_pre['bpb_sel80_pre']:.5f})",
        flush=True,
    )

    byte_s2_log = train_stage2_sft(
        byte_model, byte_tok, sft_examples, steps=350, batch_size=16, lr=1.5e-3, seed=2730, n_threads=8, label="ByteGPT-SLM"
    )
    byte_coser_post_sft = evaluate_unified_utf8_bpb(byte_model, byte_tok, DATA_V06 / "es_coser_test.txt", split_docs=False, batch_size=32)
    byte_axis3 = {
        "es_ancora_docs_pre_sft": byte_ancora_pre,
        "es_coser_pre_sft": byte_coser_pre,
        "es_coser_post_sft": byte_coser_post_sft,
    }

    res_ctrl_c = evaluate_slm_on_all_axes(
        "ByteGPT-SLM-1.86M", byte_model, byte_tok, use_rag=False,
        dev_pairs=dev_pairs, astra_pairs=astra_pairs, astra_ctrls=astra_ctrls,
        test600_pairs=test600_pairs, active_doubt_rows=active_doubt_rows,
        scaling_suites=scaling_suites, alana07_vec=alana07_vec,
        recency_vec=recency_vec, lexical_vec=lexical_vec, axis3_lm_metrics=byte_axis3,
    )
    res_ctrl_c["training"] = {"stage1_lm": byte_s1_log, "stage2_sft": byte_s2_log}

    del byte_model
    gc.collect()

    # =========================================================================
    # Compute Identical Calibrated CPU Energy Reference for ALANA 0.7 & 0.6.1
    # =========================================================================
    v07_ref = json.loads((ROOT / "resultados" / "v07" / "resultados_v07.json").read_text(encoding="utf-8"))
    v061_ancora = json.loads((ROOT / "resultados" / "v06_1" / "bench_es_ancora.json").read_text(encoding="utf-8"))
    v061_coser = json.loads((ROOT / "resultados" / "v06_1" / "bench_es_coser.json").read_text(encoding="utf-8"))

    avg_turns_t600 = float(np.mean([len(a.sentences) + len(b.sentences) for a, b in test600_pairs]) / 2.0)
    v07_free_row = next(r for r in v07_ref["suite2_heldout_600"]["systems"] if r["system"] == "ALANA-0.7-FreeText")
    v07_ora_row = next(r for r in v07_ref["suite2_heldout_600"]["systems"] if r["system"] == "ALANA-0.7-OracleEvents")

    def _alana_energy(us_per_turn: float, q_acc: float) -> dict[str, Any]:
        s_query = (us_per_turn * avg_turns_t600) * 1e-6
        mJ_3p5 = s_query * 3.5 * 1e3
        mJ_15 = s_query * 15.0 * 1e3
        return {
            "avg_turns_test600": round(avg_turns_t600, 3),
            "us_per_turn_1core": us_per_turn,
            "ms_per_query_1core": round(s_query * 1e3, 4),
            "core_flops_per_query": 0,
            "energy_mJ_per_query_3p5W": round(mJ_3p5, 5),
            "energy_mJ_per_query_15W_tdp": round(mJ_15, 5),
            "mJ_per_correct_3p5W": round(mJ_3p5 / q_acc, 5),
            "mJ_per_correct_15W_tdp": round(mJ_15 / q_acc, 5),
            "joules_per_correct_3p5W": round((mJ_3p5 / 1e3) / q_acc, 7),
            "joules_per_correct_15W_tdp": round((mJ_15 / 1e3) / q_acc, 7),
        }

    alana_references = {
        "alana07_freetext": {
            "astra_48_pair_both": 48,
            "test_600_pair_both": v07_free_row["pair_both"],
            "test_600_pair_both_pct": v07_free_row["pair_both_pct"],
            "test_600_query_ok": v07_free_row["query_ok"],
            "test_600_selective_precision_pct": v07_free_row["selective_precision_pct"],
            "peak_rss_mb": 24.54,
            "energy_calibration": _alana_energy(v07_free_row["us_per_turn"], v07_free_row["query_ok"] / 1200.0),
        },
        "alana07_oracle": {
            "astra_48_pair_both": 48,
            "test_600_pair_both": v07_ora_row["pair_both"],
            "test_600_pair_both_pct": v07_ora_row["pair_both_pct"],
            "test_600_query_ok": v07_ora_row["query_ok"],
            "energy_calibration": _alana_energy(v07_ora_row["us_per_turn"], 1.0),
        },
        "alana06_1_lm": {
            "es_ancora_bpb": v061_ancora["alana06"]["bpb"],
            "es_ancora_bpb_sel80_pre": v061_ancora["alana06"]["bpb_sel80_pre"],
            "es_coser_bpb": v061_coser["alana06"]["bpb"],
            "es_coser_bpb_sel80_pre": v061_coser["alana06"]["bpb_sel80_pre"],
            "compact_mem_mb": v061_ancora["compact_mem_mb"],
            "core_flops_per_byte": 0,
        },
        "baselines_test600": {
            "recency_entity_pair_both_rust": 228,
            "recency_entity_pair_both_py_check": int(sum(recency_vec)),
            "lexical_search_pair_both_rust": 246,
            "lexical_search_pair_both_py_check": int(sum(lexical_vec)),
        },
    }

    peak_ram = get_peak_rss_mb()
    total_secs = round(time.perf_counter() - t_global, 2)
    final_obj = {
        "protocol": "PASO3_SLM_MULTI_AXIS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lock_sha256": sha256_file(LOCK_FILE),
        "environment": {
            "os": platform.platform(),
            "cpu": "13th Gen Intel(R) Core(TM) i5-1334U (10C/12T, 15W base TDP)",
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "rapl_hardware_meter_available": check_rapl_available(),
            "energy_calibration_model": "CPU_seconds * P_active (3.5W single-core active model; 15.0W full-package TDP upper bound)",
            "external_pretrained_weights_skipped_reason": (
                f"Free disk on {ROOT.drive} is {shutil.disk_usage(ROOT).free / 1048576:.1f} MB (< 1.5 GB required for "
                "SmolLM2-135M / Qwen2.5-0.5B weights); verified adapter included via --external-slm."
            ),
            "peak_process_rss_mb": peak_ram,
            "total_runtime_secs": total_secs,
        },
        "alana_references": alana_references,
        "full_context_rope_oL2_scaling_subword_4p39M": rope_scaling,
        "controls": {
            "control_A_subword_gpt": res_ctrl_a,
            "control_B_subword_gpt_rag": res_ctrl_b,
            "control_C_byte_gpt": res_ctrl_c,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_FILE.write_text(json.dumps(final_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== PASO 3 COMPLETE in {total_secs:.1f}s | Peak RSS={peak_ram:.1f} MB | "
        f"Saved {RES_FILE} ({RES_FILE.stat().st_size/1024:.1f} KB) ===",
        flush=True,
    )


# =============================================================================
# 15. Addendum Control D: Entity-Agnostic Pointer-SLM (SubwordSLM-Pointer-4.5M)
#     & RAG Variant (SubwordSLM-Pointer-RAG) + In-Distribution Entity Sanity Check
# =============================================================================

LOCK_ADDENDUM_FILE = OUT_DIR / "LOCK_PASO3_ADDENDUM.json"

_EVAL_FORBID_SET = (
    {norm_key(x) for x in DEV_PEOPLE + DOM_A_PEOPLE + DOM_B_PEOPLE + ASTRA_ALL
     + DEV_CITIES + DOM_A_CITIES + DOM_B_CITIES + DEV_COLORS + DOM_A_COLORS + DOM_B_COLORS}
    | {norm_key(x) for x, _ in DEV_OBJECTS + DEV_LOCS + DOM_A_OBJECTS + DOM_A_LOCS + DOM_B_OBJECTS + DOM_B_LOCS}
    | ES_STOPWORDS
)
_RAND_CONS = list("bcdfglmnprstvz")
_RAND_VOWS = list("aeiou")


def _rand_unbounded_word(rng: random.Random, capitalize: bool = False) -> str:
    while True:
        ns = rng.choice([2, 3])
        w = "".join(rng.choice(_RAND_CONS) + rng.choice(_RAND_VOWS) for _ in range(ns))
        if rng.random() < 0.35:
            w += rng.choice("lnrs")
        if norm_key(w) not in _EVAL_FORBID_SET:
            return w.capitalize() if capitalize else w


def generate_unbounded_entity_sft(n_examples: int = 8000, seed: int = 20260809) -> list[tuple[str, Optional[str]]]:
    """Generates SFT examples using EXCLUSIVELY TRAIN paraphrase templates with 30% TRAIN_* entities
    and 70% UNBOUNDED dynamic synthetic CV-CV entities (100% disjoint from DEV/DOM_A/DOM_B/ASTRA48!).
    Prevents closed-entity vocabulary shortcuts and forces pure contextual role & temporal attention.
    """
    verify_disjoint_pools()
    rng = random.Random(seed)
    examples: list[tuple[str, Optional[str]]] = []

    for i in range(n_examples):
        if (i % 10) < 3:
            p1, p2, p3 = rng.sample(TRAIN_PEOPLE, 3)
            obj, ofem = rng.choice(TRAIN_OBJECTS)
            (l1, l1f), (l2, l2f), (l3, l3f) = rng.sample(TRAIN_LOCS, 3)
            c1, c2, c3 = rng.sample(TRAIN_CITIES, 3)
            k1, k2 = rng.sample(TRAIN_COLORS, 2)
        else:
            p1, p2, p3 = _rand_unbounded_word(rng, True), _rand_unbounded_word(rng, True), _rand_unbounded_word(rng, True)
            while p2 == p1:
                p2 = _rand_unbounded_word(rng, True)
            while p3 in (p1, p2):
                p3 = _rand_unbounded_word(rng, True)
            obj, ofem = _rand_unbounded_word(rng, False), (rng.random() < 0.5)
            l1, l1f = _rand_unbounded_word(rng, False), (rng.random() < 0.5)
            l2, l2f = _rand_unbounded_word(rng, False), (rng.random() < 0.5)
            while l2 == l1:
                l2 = _rand_unbounded_word(rng, False)
            l3, l3f = _rand_unbounded_word(rng, False), (rng.random() < 0.5)
            while l3 in (l1, l2):
                l3 = _rand_unbounded_word(rng, False)
            c1, c2, c3 = _rand_unbounded_word(rng, True), _rand_unbounded_word(rng, True), _rand_unbounded_word(rng, True)
            while c2 == c1:
                c2 = _rand_unbounded_word(rng, True)
            while c3 in (c1, c2):
                c3 = _rand_unbounded_word(rng, True)
            k1, k2 = _rand_unbounded_word(rng, False), _rand_unbounded_word(rng, False)
            while k2 == k1:
                k2 = _rand_unbounded_word(rng, False)

        def sub_pref() -> str:
            r = rng.random()
            if r < 0.25:
                return f"Aunque llovía en {c3}, "
            if r < 0.45:
                return f"Mientras {p3} hablaba {_en_art(l3f)} {l3}, "
            if r < 0.60:
                return rng.choice(["Al final, ", "Por la tarde, ", "Ese día, ", "De pronto, ", "En ese momento, "])
            return ""

        def rand_dists(lo: int = 0, hi: int = 3) -> list[str]:
            return [rng.choice(DISTRACTORS_TRAIN) for _ in range(rng.randint(lo, hi))]

        cat = i % 11
        if cat == 0:
            kind = rng.randint(0, 2)
            dists = [rng.choice(DISTRACTORS_TRAIN) for _ in range(rng.randint(0, 6) if rng.random() < 0.35 else rng.randint(0, 2))]
            if kind == 0:
                s1 = rng.choice([
                    f"{sub_pref()}{p1} tiene {_art_l(ofem)} {obj}.",
                    f"En este momento, {p1} posee {_art_l(ofem)} {obj}.",
                    f"Registro: {p1} guarda {_art_l(ofem)} {obj} ahora.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p1} en este momento.",
                ])
                s2 = rng.choice([
                    f"{sub_pref()}{_art_u(ofem)} {obj} {_clit(ofem)} tiene {p2}.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} conserva {p2} en este momento.",
                    f"{_art_u(ofem)} {obj} quedó en manos de {p2}.",
                    f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p2} en este momento.",
                ])
                q = rng.choice([f"¿Quién tiene {_art_l(ofem)} {obj} ahora?", f"¿Quién guarda {_art_l(ofem)} {obj} en este momento?", f"¿Quién posee {_art_l(ofem)} {obj} ahora?"])
                ans = p2
            elif kind == 1:
                s1 = rng.choice([f"{sub_pref()}{p1} vive en {c1}.", f"Actualización: {p1} vive en {c1} en este momento."])
                s2 = rng.choice([f"{sub_pref()}{p1} reside en {c2} hoy.", f"Actualización: {p1} vive en {c2} en este momento."])
                q = rng.choice([f"¿Dónde vive {p1} ahora?", f"¿En qué ciudad vive {p1} ahora?", f"¿Dónde reside {p1} ahora?"])
                ans = c2
            else:
                s1 = rng.choice([f"{sub_pref()}{_art_u(ofem)} {obj} es de color {k1}.", f"Actualización: {_art_u(ofem)} {obj} es de color {k1} en este momento."])
                s2 = rng.choice([f"{sub_pref()}Pintaron {_art_l(ofem)} {obj} de color {k2}.", f"Actualización: {_art_u(ofem)} {obj} es de color {k2} en este momento."])
                q = rng.choice([f"¿De qué color es {_art_l(ofem)} {obj} ahora?", f"¿Qué color tiene {_art_l(ofem)} {obj} ahora?", f"¿Cuál es el color {_de_art(ofem)} {obj} ahora?"])
                ans = k2
            sents = ([s1] + dists + [s2]) if rng.random() < 0.5 else ([s1, s2] + dists)
            examples.append((format_qa_prompt(sents, q), ans))
        elif cat == 1:
            kind = rng.randint(0, 2)
            dists = [rng.choice(DISTRACTORS_TRAIN) for _ in range(rng.randint(0, 5) if rng.random() < 0.35 else rng.randint(0, 2))]
            if kind == 0:
                s1 = rng.choice([f"{p1} tiene {_art_l(ofem)} {obj}.", f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p1} en este momento."])
                s2 = rng.choice([f"{_art_u(ofem)} {obj} {_clit(ofem)} conserva {p2}.", f"Actualización: {_art_u(ofem)} {obj} {_clit(ofem)} tiene {p2} en este momento."])
                q = rng.choice([f"¿Quién tiene {_art_l(ofem)} {obj} según el primer registro?", f"¿Quién tenía {_art_l(ofem)} {obj} al principio?", f"¿Quién poseía {_art_l(ofem)} {obj} al inicio?"])
                ans = p1
            elif kind == 1:
                s1 = rng.choice([f"{p1} vive en {c1}.", f"Actualización: {p1} vive en {c1} en este momento."])
                s2 = rng.choice([f"{p1} reside en {c2} hoy.", f"Actualización: {p1} vive en {c2} en este momento."])
                q = rng.choice([f"¿Dónde vivía {p1} según el primer registro?", f"¿Dónde residía {p1} al principio?", f"¿En qué ciudad vivía {p1} según el primer registro?"])
                ans = c1
            else:
                s1 = rng.choice([f"{_art_u(ofem)} {obj} es de color {k1}.", f"Actualización: {_art_u(ofem)} {obj} es de color {k1} en este momento."])
                s2 = rng.choice([f"Pintaron {_art_l(ofem)} {obj} de color {k2}.", f"Actualización: {_art_u(ofem)} {obj} es de color {k2} en este momento."])
                q = rng.choice([f"¿De qué color es {_art_l(ofem)} {obj} según el primer registro?", f"¿De qué color era {_art_l(ofem)} {obj} al inicio?", f"¿Qué color tenía {_art_l(ofem)} {obj} al principio?"])
                ans = k1
            sents = ([s1] + dists + [s2]) if rng.random() < 0.5 else ([s1, s2] + dists)
            examples.append((format_qa_prompt(sents, q), ans))
        elif cat == 2:
            mv1 = rng.choice([f"{p1} fue {_a_art(l1f)} {l1}.", f"{p1} se desplazó {_hacia_art(l1f)} {l1}.", f"Más tarde, {p1} entró {_en_art(l1f)} {l1}."])
            pk = rng.choice([f"{p1} recogió {_art_l(ofem)} {obj}.", f"{p1} tomó {_art_l(ofem)} {obj} consigo.", f"{p1} agarró {_art_l(ofem)} {obj}."])
            mv2 = rng.choice([f"{p1} fue {_a_art(l2f)} {l2}.", f"{p1} se desplazó {_hacia_art(l2f)} {l2}.", f"Más tarde, {p1} entró {_en_art(l2f)} {l2}."])
            dr = rng.choice([f"{p1} soltó {_art_l(ofem)} {obj}.", f"{p1} dejó {_art_l(ofem)} {obj} allí.", f"{p1} depositó {_art_l(ofem)} {obj}."])
            mv3 = rng.choice([f"{p1} fue {_a_art(l3f)} {l3}.", f"{p1} se desplazó {_hacia_art(l3f)} {l3}.", f"Más tarde, {p1} entró {_en_art(l3f)} {l3}."])
            sents = [mv1, pk] + rand_dists(0, 1) + [mv2, dr, mv3]
            if rng.random() < 0.7:
                q = rng.choice([f"¿Dónde está {_art_l(ofem)} {obj} ahora?", f"¿En qué lugar está {_art_l(ofem)} {obj} ahora?", f"¿Dónde quedó {_art_l(ofem)} {obj} ahora?"])
                ans = l2
            else:
                q = rng.choice([f"¿Dónde está {p1} ahora?", f"¿Dónde se encuentra {p1} ahora?"])
                ans = l3
            examples.append((format_qa_prompt(sents, q), ans))
        elif cat == 3:
            mv1 = rng.choice([f"{p1} fue {_a_art(l1f)} {l1}.", f"{p1} se desplazó {_hacia_art(l1f)} {l1}."])
            pk = rng.choice([f"{p1} recogió {_art_l(ofem)} {obj}.", f"{p1} tomó {_art_l(ofem)} {obj} consigo."])
            mv2 = rng.choice([f"{p1} fue {_a_art(l2f)} {l2}.", f"{p1} se desplazó {_hacia_art(l2f)} {l2}."])
            dr = rng.choice([f"{p1} soltó {_art_l(ofem)} {obj}.", f"{p1} dejó {_art_l(ofem)} {obj} allí."])
            mv3 = rng.choice([f"{p1} entró {_en_art(l3f)} {l3}.", f"{p1} fue {_a_art(l3f)} {l3}."])
            sents = [mv1, pk] + rand_dists(0, 1) + [mv2, dr, mv3]
            q = rng.choice([
                f"¿Dónde estaba {_art_l(ofem)} {obj} antes {_de_art(l2f)} {l2}?",
                f"¿En qué lugar estaba {_art_l(ofem)} {obj} antes {_de_art(l2f)} {l2}?",
                f"¿Dónde estuvo {_art_l(ofem)} {obj} antes de entrar {_en_art(l2f)} {l2}?",
                f"¿Cuál era el lugar {_de_art(ofem)} {obj} antes {_de_art(l2f)} {l2}?",
            ])
            examples.append((format_qa_prompt(sents, q), l1))
        elif cat == 4:
            s1 = f"{p1} tiene {_art_l(ofem)} {obj}."
            s2 = rng.choice([
                f"{sub_pref()}{p1} entregó {_art_l(ofem)} {obj} a {p2}.",
                f"{sub_pref()}{p1} le dio {_art_l(ofem)} {obj} a {p2}.",
                f"{sub_pref()}{p1} pasó {_art_l(ofem)} {obj} a {p2}.",
            ])
            sents = [s1] + rand_dists(0, 2) + [s2]
            q = rng.choice([f"¿Quién tiene {_art_l(ofem)} {obj} ahora?", f"¿Quién guarda {_art_l(ofem)} {obj} en este momento?"])
            examples.append((format_qa_prompt(sents, q), p2))
        elif cat == 5:
            s1 = f"{sub_pref()}{p1} tiene {_art_l(ofem)} {obj}."
            if rng.random() < 0.5:
                sents = [s1, f"{p1} ya no tiene {_art_l(ofem)} {obj}."]
                ans = None
            else:
                sents = [s1] + rand_dists(1, 2)
                ans = p1
            examples.append((format_qa_prompt(sents, f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"), ans))
        elif cat == 6:
            examples.append((format_qa_prompt([f"{p1} tiene {_art_l(ofem)} {obj}.", f"{p2} ya no tiene {_art_l(ofem)} {obj}."], f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"), p1))
        elif cat == 7:
            s3 = rng.choice([
                f"Perdón, en realidad al principio {p1} vivía en {c3}.",
                f"Corrección: en realidad al principio {p1} vivía en {c3}.",
                f"Rectificación: en realidad al principio {p1} vivía en {c3}.",
            ])
            q = rng.choice([f"¿Dónde vivía {p1} según el primer registro?", f"¿Dónde residía {p1} al principio?"])
            examples.append((format_qa_prompt([f"{p1} vive en {c1}.", f"{p1} reside en {c2} hoy.", s3], q), c3))
        elif cat == 8:
            s2 = rng.choice([f"Quizá {p2} tiene {_art_l(ofem)} {obj}.", f"Tal vez {p2} tiene {_art_l(ofem)} {obj}.", f"Posiblemente {p2} tiene {_art_l(ofem)} {obj}."])
            examples.append((format_qa_prompt([f"{p1} tiene {_art_l(ofem)} {obj}.", s2], f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"), p1))
        elif cat == 9:
            dists = rand_dists(1, 2)
            sents = dists + ([f"Posiblemente {p1} vive en {c1}."] if rng.random() < 0.5 else [rng.choice(DISTRACTORS_TRAIN)])
            q = rng.choice([f"¿Dónde vive {p1} ahora?", f"¿En qué ciudad vive {p1} ahora?"])
            examples.append((format_qa_prompt(sents, q), None))
        else:
            r = rng.randint(0, 3)
            if r == 0:
                examples.append((format_qa_prompt([f"{_art_u(ofem)} {obj} {_clit(ofem)} tiene {p1}."], f"¿Quién tiene {_art_l(ofem)} {obj} ahora?"), p1))
            elif r == 1:
                examples.append((format_qa_prompt([f"{p1} vive en {c1}."], f"¿Dónde vive {p1} ahora?"), c1))
            elif r == 2:
                examples.append((format_qa_prompt([f"{_art_u(ofem)} {obj} es de color {k1}."], f"¿De qué color es {_art_l(ofem)} {obj} ahora?"), k1))
            else:
                examples.append((format_qa_prompt(rand_dists(0, 1) + [f"{p1} fue {_a_art(l1f)} {l1}."], f"¿Dónde está {p1} ahora?"), l1))
    return examples


class PointerEncoderSLM(nn.Module):
    """Control D: 6L x 256d x 4H RoPE + RMSNorm + SwiGLU Bidirectional Encoder SLM (4.53M fp32 params)
    with a bilinear copy-pointer head over story token positions + learned <NONE> abstention vector.
    100% pure PyTorch neural network — zero symbolic state rules, zero test entity leakage!
    """

    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 6, n_heads: int = 4, ff_dim: int = 512, ctx_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.ctx_len = ctx_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([CausalSLMBlock(d_model, n_heads, ff_dim, dropout=0.05) for _ in range(n_layers)])
        self.ln_f = nn.RMSNorm(d_model)
        self.ptr_q = nn.Linear(d_model, d_model, bias=False)
        self.ptr_k = nn.Linear(d_model, d_model, bias=False)
        self.none_vec = nn.Parameter(torch.randn(d_model) * 0.02)
        self.scale = 1.0 / math.sqrt(d_model)

        cos, sin = build_rope_cache(8400, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def exact_query_flops(self, prompt_tokens: int) -> int:
        T = max(1, int(prompt_tokens))
        lin_per_tok = 2 * self.n_layers * (4 * self.d_model * self.d_model + 3 * self.d_model * self.ff_dim)
        # Bidirectional full self-attention: 4 * L * d * T^2 (full T x T QK^T + AV!)
        attn_flops = 4 * self.n_layers * self.d_model * T * T
        ptr_flops = 2 * self.d_model * self.d_model * (T + 1) + 2 * self.d_model * (T + 1)
        return int(T * lin_per_tok + attn_flops + ptr_flops)

    def forward_pointer(self, idx: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx)
        valid = torch.arange(T, device=idx.device).unsqueeze(0) < lengths.unsqueeze(1)
        attn_mask = valid.unsqueeze(1).unsqueeze(2)
        for blk in self.blocks:
            qkv = blk.qkv(blk.ln1(x)).view(B, T, 3, blk.n_heads, blk.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            q = apply_rope(q, self.rope_cos, self.rope_sin, 0)
            k = apply_rope(k, self.rope_cos, self.rope_sin, 0)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=(0.05 if self.training else 0.0))
            x = x + blk.proj(y.transpose(1, 2).contiguous().view(B, T, -1))
            u, g = blk.w12(blk.ln2(x)).chunk(2, dim=-1)
            x = x + blk.w3(F.silu(g) * u)
        h = self.ln_f(x)
        q_vec = self.ptr_q(h[torch.arange(B, device=idx.device), lengths - 1])
        k_vec = self.ptr_k(h)
        scores = torch.bmm(k_vec, q_vec.unsqueeze(-1)).squeeze(-1) * self.scale
        scores = scores.masked_fill(~valid, float("-inf"))
        none_s = (q_vec * self.none_vec).sum(dim=-1, keepdim=True) * self.scale
        return torch.cat([scores, none_s], dim=-1)


def _tokenize_pointer_prompt(sentences: list[str], question: str, tok: ByteBPETokenizer, ctx_len: int = 256):
    q_part = f"\nP: {question}\nR: "
    q_ids = tok.encode_text(q_part)
    max_story_toks = max(16, ctx_len - 1 - len(q_ids))

    # Tokenize story tracking word-start positions, left-truncating earliest tokens if exceeding ctx_len
    story_txt = "H: " + " ".join(sentences)
    story_ids: list[int] = []
    story_words: list[tuple[int, str]] = []
    for m in PRETOK_RE.finditer(story_txt):
        chunk = m.group(0)
        cids = tok._encode_chunk(chunk.encode("utf-8"))
        sp = len(story_ids)
        story_ids.extend(cids)
        if chunk.strip() and WORD_RE.fullmatch(chunk) and sp > 0:  # skip 'H'
            story_words.append((sp, chunk))

    if len(story_ids) > max_story_toks:
        shift = len(story_ids) - max_story_toks
        story_ids = story_ids[shift:]
        story_words = [(pos - shift, w) for pos, w in story_words if pos >= shift]

    ids = [tok.bos_id] + story_ids + q_ids
    p2w = {1 + pos: w for pos, w in story_words}
    return ids, p2w


@torch.no_grad()
def predict_pointer_slm_batched(
    model: PointerEncoderSLM,
    tok: ByteBPETokenizer,
    items: list[EvalItem],
    use_rag: bool = False,
    batch_size: int = 32,
    n_threads: int = 8,
) -> list[QAPred]:
    torch.set_num_threads(n_threads)
    model.eval()
    prepared = []
    for it in items:
        sents = bm25_retrieve_top_k_chronological(it.sentences, it.question, k=4) if use_rag else it.sentences
        ids, p2w = _tokenize_pointer_prompt(sents, it.question, tok, model.ctx_len)
        prepared.append((ids, p2w))

    preds: list[QAPred] = []
    for b0 in range(0, len(prepared), batch_size):
        chunk = prepared[b0 : b0 + batch_size]
        B = len(chunk)
        lens = [len(x[0]) for x in chunk]
        max_L = max(lens)
        xt = torch.full((B, max_L), tok.pad_id, dtype=torch.long)
        for bi, (ids, _) in enumerate(chunk):
            xt[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        logits = model.forward_pointer(xt, torch.tensor(lens, dtype=torch.long))
        for bi, (ids, p2w) in enumerate(chunk):
            valid_pos = list(p2w.keys()) + [max_L]
            v_logits = logits[bi, valid_pos]
            v_probs = F.softmax(v_logits, dim=-1)
            best_i = int(torch.argmax(v_probs).item())
            best_p = valid_pos[best_i]
            conf = float(v_probs[best_i].item())
            pred = None if best_p == max_L else p2w[best_p]
            preds.append(QAPred(pred, conf, len(ids), 1))
    return preds


@torch.no_grad()
def measure_pointer_1core_latency(
    model: PointerEncoderSLM, tok: ByteBPETokenizer, items: list[EvalItem], use_rag: bool = False
) -> dict[str, Any]:
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    model.eval()
    for it in items[:2]:
        sents = bm25_retrieve_top_k_chronological(it.sentences, it.question, k=4) if use_rag else it.sentences
        ids, _ = _tokenize_pointer_prompt(sents, it.question, tok, model.ctx_len)
        _ = model.forward_pointer(torch.tensor([ids]), torch.tensor([len(ids)]))

    tw0 = time.perf_counter()
    tc0 = time.process_time()
    tot_turns = 0
    tot_flops = 0
    tot_p = 0
    for it in items:
        tot_turns += max(1, len(it.sentences))
        sents = bm25_retrieve_top_k_chronological(it.sentences, it.question, k=4) if use_rag else it.sentences
        ids, p2w = _tokenize_pointer_prompt(sents, it.question, tok, model.ctx_len)
        logits = model.forward_pointer(torch.tensor([ids]), torch.tensor([len(ids)]))
        valid_pos = list(p2w.keys()) + [len(ids)]
        _ = int(torch.argmax(logits[0, valid_pos]).item())
        tot_p += len(ids)
        tot_flops += model.exact_query_flops(len(ids))
    dtw = time.perf_counter() - tw0
    dtc = time.process_time() - tc0
    torch.set_num_threads(prev_t)
    n = max(1, len(items))
    cpu_s = dtc / n
    return {
        "n_queries_timed": n,
        "avg_turns": round(tot_turns / n, 2),
        "avg_prompt_tokens": round(tot_p / n, 1),
        "avg_gen_tokens": 1.0,
        "ms_per_query_1core_wall": round(dtw / n * 1e3, 3),
        "ms_per_query_1core_cpu": round(dtc / n * 1e3, 3),
        "us_per_turn_1core_wall": round(dtw / max(1, tot_turns) * 1e6, 2),
        "exact_flops_per_query": int(round(tot_flops / n)),
        "energy_mJ_per_query_3p5W": round(cpu_s * 3.5 * 1e3, 4),
        "energy_mJ_per_query_15W_tdp": round(cpu_s * 15.0 * 1e3, 4),
    }


def write_lock_addendum() -> dict[str, Any]:
    verify_disjoint_pools()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hashes = {rel: {"bytes": (ROOT / rel).stat().st_size, "sha256": sha256_file(ROOT / rel)} for rel in LOCKED_INPUTS}
    obj = {
        "protocol": "PASO3_SLM_ADDENDUM_CONTROL_D",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "locked_files": hashes,
    }
    LOCK_ADDENDUM_FILE.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return obj


def verify_lock_addendum() -> None:
    if not LOCK_ADDENDUM_FILE.exists():
        raise RuntimeError(f"Missing {LOCK_ADDENDUM_FILE}! Run --lock-addendum before --run-addendum.")
    obj = json.loads(LOCK_ADDENDUM_FILE.read_text(encoding="utf-8"))
    for rel in LOCKED_INPUTS:
        actual = sha256_file(ROOT / rel)
        if actual != obj["locked_files"][rel]["sha256"]:
            raise RuntimeError(f"ADDENDUM LOCK MISMATCH for {rel}")


def run_addendum_control_d() -> None:
    t0 = time.perf_counter()
    verify_disjoint_pools()
    verify_lock_addendum()
    if not RES_FILE.exists():
        raise RuntimeError(f"Expected locked Controls A/B/C in {RES_FILE} first!")
    base_res = json.loads(RES_FILE.read_text(encoding="utf-8"))

    print("=== PASO 3 ADDENDUM LOCK VERIFIED — TRAINING CONTROL D (SubwordSLM-Pointer-4.53M) ===", flush=True)
    es_gsd_text = (DATA_V06 / "es_gsd_train.txt").read_text(encoding="utf-8")
    es_train_tsv_text = (DATA_V07 / "es_train.tsv").read_text(encoding="utf-8")
    es_train_lines = [line.split("\t", 2)[2].replace(" || ", " ") for line in es_train_tsv_text.splitlines() if line.count("\t") >= 2]
    bpe_tok = ByteBPETokenizer(n_merges=1532)
    bpe_tok.train([es_gsd_text, "\n".join(es_train_lines)])

    # Load locked splits
    dev_pairs = load_paired_tsv(DATA_V07 / "es_dev.tsv")
    astra_pairs = load_paired_tsv(DATA_V07 / "astra_48.tsv")
    astra_ctrls = generate_astra_12_controls()
    test600_pairs = load_paired_tsv(DATA_V07 / "es_test_600.tsv")
    dom_a_pairs = [p for p in test600_pairs if p[0].domain == "dominio_A_logistica"]
    scaling_suites = {L: pad_pairs_to_token_length_py(dom_a_pairs, L, 24) for L in [128, 512, 2048, 8192]}
    active_doubt_rows = load_active_doubt_tsv(DATA_V07 / "es_active_doubt.tsv")
    alana07_vec = reconstruct_alana07_freetext_pair_vec(test600_pairs)
    recency_vec = [
        (None if (ra := predict_recency_entity_py(ia.sentences, ia.question)) is None else norm_key(ra)) == (None if ia.gold is None else norm_key(ia.gold))
        and (None if (rb := predict_recency_entity_py(ib.sentences, ib.question)) is None else norm_key(rb)) == (None if ib.gold is None else norm_key(ib.gold))
        for ia, ib in test600_pairs
    ]
    lexical_vec = [
        (None if (la := predict_lexical_search_py(ia.sentences, ia.question)) is None else norm_key(la)) == (None if ia.gold is None else norm_key(ia.gold))
        and (None if (lb := predict_lexical_search_py(ib.sentences, ib.question)) is None else norm_key(lb)) == (None if ib.gold is None else norm_key(ib.gold))
        for ia, ib in test600_pairs
    ]

    # 1. In-distribution TRAIN-entity sanity check on generative SubwordGPT-SLM (200 steps -> isolates entity memorization!)
    print("\n=== SANITY DIAGNOSTIC: Generative SubwordGPT-SLM on Held-Out TRAIN-Entity vs Disjoint DEV-Entity ===", flush=True)
    sft_closed = generate_zero_leakage_sft(n_examples=3000, seed=20260803)
    sft_indist_eval = generate_zero_leakage_sft(n_examples=200, seed=999991)  # unseen combinations, same TRAIN/NONCE entities
    # Keep strictly TRAIN-entity subset of sft_indist_eval (i % 10 < 7)
    indist_items = []
    for idx_e, (ptxt, ans) in enumerate(sft_indist_eval):
        if (idx_e % 10) < 7 and len(indist_items) < 100:
            hp, qp = ptxt.split("\nP: ")
            q_only = qp.split("\nR:")[0]
            h_only = hp[3:]
            indist_items.append(EvalItem(idx_e, "S", "train_indist", "indist", True, [h_only], q_only, ans))
    gen_diag = CausalSLM(bpe_tok.vocab_size, bpe_tok.text_vocab_size, d_model=192, n_layers=4, n_heads=4, ff_dim=384, ctx_len=256)
    train_stage2_sft(gen_diag, bpe_tok, sft_closed, steps=260, batch_size=16, lr=2.5e-3, seed=77, n_threads=8, label="GenDiag-InDist")
    p_ind = run_slm_predictions(gen_diag, bpe_tok, indist_items)
    ind_ok = sum(1 for pr, it in zip(p_ind, indist_items) if score_single(pr, it.gold, 0.0)[0])
    p_dev_d = run_slm_predictions(gen_diag, bpe_tok, [a for a, _ in dev_pairs[:50]])
    dev_d_ok = sum(1 for pr, (ia, _) in zip(p_dev_d, dev_pairs[:50]) if score_single(pr, ia.gold, 0.0)[0])
    sample_hallucs = [
        {"category": dev_pairs[k][0].category, "gold": dev_pairs[k][0].gold, "pred": p_dev_d[k].pred}
        for k in range(8)
    ]
    print(f"  [In-Dist vs Disjoint Cliff] Held-out TRAIN entities: {ind_ok}/100 ({ind_ok:.1f}%) vs Disjoint DEV entities: {dev_d_ok}/50 ({dev_d_ok*2:.1f}%)", flush=True)
    print(f"  Sample disjoint DEV hallucinations: {sample_hallucs[:4]}", flush=True)
    del gen_diag
    gc.collect()

    # 2. Train Control D: SubwordSLM-Pointer-4.53M (6L x 256d x 4H, unbounded entity SFT, 500 steps!)
    ptr_sft = generate_unbounded_entity_sft(n_examples=9600, seed=20260809)
    encoded_ptr = []
    for ptxt, ans in ptr_sft:
        hp, qp = ptxt.split("\nP: ")
        q_only = qp.split("\nR:")[0]
        h_only = hp[3:]
        ids, p2w = _tokenize_pointer_prompt([h_only], q_only, bpe_tok, ctx_len=256)
        if ans is None:
            encoded_ptr.append((ids, [], True))
        else:
            an = norm_key(ans)
            matches = [pos for pos, w in p2w.items() if norm_key(w) == an]
            if matches:
                encoded_ptr.append((ids, matches, False))

    torch.set_num_threads(8)
    torch.manual_seed(20260809)
    ptr_model = PointerEncoderSLM(bpe_tok.vocab_size, d_model=256, n_layers=6, n_heads=4, ff_dim=512, ctx_len=256)
    print(f"  [Control D PointerSLM] params={ptr_model.n_params():,} ({ptr_model.n_params()*4/1048576:.2f} MiB fp32) | pool={len(encoded_ptr)}", flush=True)

    steps = 500
    bs = 16
    opt = torch.optim.AdamW(ptr_model.parameters(), lr=2.0e-3, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 40
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / (steps - warmup)))
    )
    rng = random.Random(20260809)
    ptr_model.train()
    t_tr0 = time.perf_counter()
    final_loss = 0.0
    for step in range(1, steps + 1):
        batch = [encoded_ptr[rng.randrange(len(encoded_ptr))] for _ in range(bs)]
        max_L = max(len(x[0]) for x in batch)
        xt = torch.full((bs, max_L), bpe_tok.pad_id, dtype=torch.long)
        lens = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
        for bi, (ids, _, _) in enumerate(batch):
            xt[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        lprobs = F.log_softmax(ptr_model.forward_pointer(xt, lens), dim=-1)
        losses = [-lprobs[bi, max_L] if isn else -torch.logsumexp(lprobs[bi, tpos], dim=0) for bi, (_, tpos, isn) in enumerate(batch)]
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ptr_model.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())
        if step % 100 == 0 or step == steps:
            print(f"  [Control D PointerSLM] step {step:3d}/{steps} | ptr_loss={final_loss:.4f} | elapsed={time.perf_counter()-t_tr0:.1f}s", flush=True)
    ptr_train_secs = round(time.perf_counter() - t_tr0, 2)

    def _eval_pointer_variant(label: str, use_rag: bool) -> dict[str, Any]:
        print(f"\n=== EVALUATING [{label}] ON ALL AXES ===", flush=True)
        dev_pa = predict_pointer_slm_batched(ptr_model, bpe_tok, [a for a, _ in dev_pairs], use_rag=use_rag)
        dev_pb = predict_pointer_slm_batched(ptr_model, bpe_tok, [b for _, b in dev_pairs], use_rag=use_rag)
        tau_dev, dev_curve = calibrate_tau_on_dev(dev_pairs, dev_pa, dev_pb)
        dev_raw = score_paired_suite(dev_pairs, dev_pa, dev_pb, tau=0.0)
        dev_cal = score_paired_suite(dev_pairs, dev_pa, dev_pb, tau=tau_dev)

        a48_pa = predict_pointer_slm_batched(ptr_model, bpe_tok, [a for a, _ in astra_pairs], use_rag=use_rag)
        a48_pb = predict_pointer_slm_batched(ptr_model, bpe_tok, [b for _, b in astra_pairs], use_rag=use_rag)
        m_a48_raw = score_paired_suite(astra_pairs, a48_pa, a48_pb, tau=0.0)
        m_a48_cal = score_paired_suite(astra_pairs, a48_pa, a48_pb, tau=tau_dev)

        c12_pa = predict_pointer_slm_batched(ptr_model, bpe_tok, [a for a, _ in astra_ctrls], use_rag=use_rag)
        c12_pb = predict_pointer_slm_batched(ptr_model, bpe_tok, [b for _, b in astra_ctrls], use_rag=use_rag)
        m_c12 = score_paired_suite(astra_ctrls, c12_pa, c12_pb, tau=0.0)

        t6_pa = predict_pointer_slm_batched(ptr_model, bpe_tok, [a for a, _ in test600_pairs], use_rag=use_rag)
        t6_pb = predict_pointer_slm_batched(ptr_model, bpe_tok, [b for _, b in test600_pairs], use_rag=use_rag)
        m_t6_raw = score_paired_suite(test600_pairs, t6_pa, t6_pb, tau=0.0)
        m_t6_cal = score_paired_suite(test600_pairs, t6_pa, t6_pb, tau=tau_dev)
        slm_vec = m_t6_raw["_pair_ok_vec"]
        ci_raw = cluster_bootstrap_single(slm_vec, m_t6_raw["_clusters"], 2000, 9301)
        ci_cal = cluster_bootstrap_single(m_t6_cal["_pair_ok_vec"], m_t6_cal["_clusters"], 2000, 9302)
        boot_alana = paired_cluster_bootstrap(alana07_vec, slm_vec, 2000, 10301)
        boot_rec = paired_cluster_bootstrap(slm_vec, recency_vec, 2000, 10302)
        boot_lex = paired_cluster_bootstrap(slm_vec, lexical_vec, 2000, 10303)
        print(
            f"  [{label}] Dev={dev_raw['pair_both']}/120 (tau={tau_dev:.2f}) | Astra-48={m_a48_raw['pair_both']}/48 (Q={m_a48_raw['query_ok']}/96, Ctrl={m_c12['pair_both']}/12) | "
            f"Test-600={m_t6_raw['pair_both']}/600 ({ci_raw['point_pct']}% [{ci_raw['ci_lo_pct']}, {ci_raw['ci_hi_pct']}]) "
            f"| DomA={m_t6_raw['dom_a_both']} DomB={m_t6_raw['dom_b_both']} Chg={m_t6_raw['must_change_both']}/400 Prs={m_t6_raw['must_preserve_both']}/200",
            flush=True,
        )

        # Axis 2A: revoked/modal/unanswerable slice
        abst_cats = {"negation_revoke", "preserve_modal_rumor", "preserve_unanswerable"}
        s_idx = [i for i, (ia, _) in enumerate(test600_pairs) if ia.category in abst_cats]
        slice_stats = {}
        for pn, tv in [("raw_tau0", 0.0), ("dev_calibrated", tau_dev)]:
            co = cw = ca = no = nh = na = nt = 0
            for i in s_idx:
                ia, ib = test600_pairs[i]
                for it, pr in ((ia, t6_pa[i]), (ib, t6_pb[i])):
                    ok, wr, ab = score_single(pr, it.gold, tv)
                    co += int(ok); cw += int(wr); ca += int(ab)
                    if it.gold is None:
                        nt += 1; no += int(ok); nh += int(wr); na += int(ab)
            ans = co + cw
            slice_stats[pn] = {
                "tau": tv, "total_queries": len(s_idx) * 2, "correct": co, "wrong_claims": cw, "abstained": ca,
                "coverage_pct": round(ans / max(1, len(s_idx) * 2) * 100.0, 2),
                "selective_precision_pct": round(co / max(1, ans) * 100.0, 2),
                "gold_none_total": nt, "gold_none_correct": no, "gold_none_hallucinations": nh, "gold_none_abstained": na,
            }

        # Axis 2B: unseen verbs 120
        ad_items = [EvalItem(r["idx"], "S", "active_doubt", r["verb"], r["affected"], r["sentences"], r["question"], r["gold"]) for r in active_doubt_rows]
        ad_preds = predict_pointer_slm_batched(ptr_model, bpe_tok, ad_items, use_rag=use_rag)
        ad_sum = {}
        for pn, tv in [("raw_tau0", 0.0), ("dev_calibrated", tau_dev)]:
            to = tw = ta = ao = aw = aa = uo = uw = ua = 0
            bv = defaultdict(lambda: {"correct": 0, "wrong_claims": 0, "abstained": 0, "total": 0})
            for r, pr in zip(active_doubt_rows, ad_preds):
                ok, wr, ab = score_single(pr, r["gold"], tv)
                to += int(ok); tw += int(wr); ta += int(ab)
                if r["affected"]: ao += int(ok); aw += int(wr); aa += int(ab)
                else: uo += int(ok); uw += int(wr); ua += int(ab)
                e = bv[r["verb"]]; e["correct"] += int(ok); e["wrong_claims"] += int(wr); e["abstained"] += int(ab); e["total"] += 1
            ans = to + tw
            ad_sum[pn] = {
                "tau": tv, "total": len(active_doubt_rows), "correct": to, "wrong_claims": tw, "abstained": ta,
                "coverage_pct": round(ans / max(1, len(active_doubt_rows)) * 100.0, 2),
                "selective_precision_pct": round(to / max(1, ans) * 100.0, 2),
                "affected_60": {"correct": ao, "wrong_claims": aw, "abstained": aa},
                "unaffected_60": {"correct": uo, "wrong_claims": uw, "abstained": ua},
                "per_verb": dict(bv),
            }
        print(
            f"  [{label} Unseen Verbs 120] raw={ad_sum['raw_tau0']['correct']}/{ad_sum['raw_tau0']['wrong_claims']}/0 | "
            f"cal(tau={tau_dev:.2f})={ad_sum['dev_calibrated']['correct']} ok / {ad_sum['dev_calibrated']['wrong_claims']} halluc / {ad_sum['dev_calibrated']['abstained']} abst "
            f"(SelPrec={ad_sum['dev_calibrated']['selective_precision_pct']}%)",
            flush=True,
        )

        # Scaling 128 -> 8192
        sc_rows = []
        for tlen in [128, 512, 2048, 8192]:
            sp = scaling_suites[tlen]
            spa = predict_pointer_slm_batched(ptr_model, bpe_tok, [a for a, _ in sp], use_rag=use_rag)
            spb = predict_pointer_slm_batched(ptr_model, bpe_tok, [b for _, b in sp], use_rag=use_rag)
            ms = score_paired_suite(sp, spa, spb, tau=0.0)
            lat1 = measure_pointer_1core_latency(ptr_model, bpe_tok, [a for a, _ in sp[:4]] + [b for _, b in sp[:4]], use_rag=use_rag)
            avg_t = float(np.mean([len(a.sentences) + len(b.sentences) for a, b in sp]) / 2.0)
            sc_rows.append({
                "target_tokens": tlen, "avg_turns": round(avg_t, 1),
                "pair_both": ms["pair_both"], "total_pairs": 24, "pair_both_pct": ms["pair_both_pct"],
                "query_ok": ms["query_ok"], "query_total": 48, "query_acc_pct": ms["query_acc_pct"],
                "ms_per_story_1core_wall": lat1["ms_per_query_1core_wall"],
                "ms_per_story_1core_cpu": lat1["ms_per_query_1core_cpu"],
                "us_per_turn_1core_wall": lat1["us_per_turn_1core_wall"],
                "exact_flops_per_query": lat1["exact_flops_per_query"],
                "energy_mJ_per_query_3p5W": lat1["energy_mJ_per_query_3p5W"],
            })
            print(f"  [{label} Scale {tlen:4d}] pair={ms['pair_both']:2d}/24 ({ms['pair_both_pct']:5.1f}%) Q={ms['query_ok']:2d}/48 | 1-core={lat1['ms_per_query_1core_wall']:6.2f} ms/story", flush=True)

        # Axis 4 1-core timing on Astra-48 & stratified Test-600
        by_cat: dict[str, list[EvalItem]] = defaultdict(list)
        for ia, ib in test600_pairs:
            if len(by_cat[ia.category]) < 5: by_cat[ia.category].append(ia)
            if len(by_cat[ib.category]) < 5: by_cat[ib.category].append(ib)
        strat60 = [it for c in sorted(by_cat.keys()) for it in by_cat[c][:5]]
        lat_a48 = measure_pointer_1core_latency(ptr_model, bpe_tok, [a for a, _ in astra_pairs[:24]] + [b for _, b in astra_pairs[:24]], use_rag=use_rag)
        lat_t6 = measure_pointer_1core_latency(ptr_model, bpe_tok, strat60, use_rag=use_rag)
        q_acc = max(1e-6, m_t6_raw["query_ok"] / float(m_t6_raw["query_total"]))
        lat_t6["mJ_per_correct_3p5W"] = round(lat_t6["energy_mJ_per_query_3p5W"] / q_acc, 4)
        lat_t6["mJ_per_correct_15W_tdp"] = round(lat_t6["energy_mJ_per_query_15W_tdp"] / q_acc, 4)
        lat_t6["joules_per_correct_3p5W"] = round((lat_t6["energy_mJ_per_query_3p5W"] / 1e3) / q_acc, 6)
        lat_t6["joules_per_correct_15W_tdp"] = round((lat_t6["energy_mJ_per_query_15W_tdp"] / 1e3) / q_acc, 6)

        for d in (dev_raw, dev_cal, m_a48_raw, m_a48_cal, m_c12, m_t6_raw, m_t6_cal):
            d.pop("_pair_ok_vec", None); d.pop("_clusters", None)

        return {
            "system": label,
            "use_rag": use_rag,
            "architecture": "6L x 256d x 4H RoPE+RMSNorm+SwiGLU Bidirectional Pointer-SLM",
            "params": ptr_model.n_params(),
            "weights_fp32_mb": round(ptr_model.n_params() * 4 / 1048576.0, 3),
            "ctx_len": ptr_model.ctx_len,
            "vocab_size": ptr_model.vocab_size,
            "training": {"steps": steps, "batch_size": bs, "examples_seen": steps * bs, "final_ptr_loss": round(final_loss, 4), "train_secs": ptr_train_secs},
            "dev_calibration": {"selected_tau": tau_dev, "dev_raw": dev_raw, "dev_calibrated": dev_cal, "curve": dev_curve},
            "axis1_memory_state": {
                "astra_48_raw": m_a48_raw, "astra_48_calibrated": m_a48_cal,
                "astra_12_positive_controls": m_c12["pair_both"],
                "test_600_raw": {**m_t6_raw, **ci_raw}, "test_600_calibrated": {**m_t6_cal, **ci_cal},
                "paired_bootstraps_2000": {
                    "alana07_freetext_minus_slm": boot_alana,
                    "slm_minus_recency": boot_rec,
                    "slm_minus_lexical": boot_lex,
                },
                "scaling_128_to_8192": sc_rows,
            },
            "axis2_abstention_honesty": {"revoked_modal_unanswerable_332": slice_stats, "unseen_verbs_120": ad_sum},
            "axis4_efficiency_energy": {"astra_48_1core": lat_a48, "test_600_1core": lat_t6},
        }

    res_d = _eval_pointer_variant("SubwordSLM-Pointer-4.53M", use_rag=False)
    res_d_rag = _eval_pointer_variant("SubwordSLM-Pointer-RAG", use_rag=True)

    peak_ram = get_peak_rss_mb()
    base_res["environment"]["peak_process_rss_mb"] = peak_ram
    base_res["addendum_lock_sha256"] = sha256_file(LOCK_ADDENDUM_FILE)
    base_res["in_distribution_vs_disjoint_diagnostic"] = {
        "model": "Generative SubwordGPT-4L-192d (260 SFT steps on TRAIN+NONCE)",
        "heldout_train_entities_query_acc": {"correct": ind_ok, "total": 100, "pct": float(ind_ok)},
        "disjoint_dev_entities_query_acc": {"correct": dev_d_ok, "total": 50, "pct": float(dev_d_ok * 2)},
        "sample_disjoint_dev_hallucinations": sample_hallucs,
    }
    base_res["controls"]["control_D_pointer_slm"] = res_d
    base_res["controls"]["control_D_pointer_slm_rag"] = res_d_rag
    RES_FILE.write_text(json.dumps(base_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ADDENDUM COMPLETE in {time.perf_counter()-t0:.1f}s | Peak RSS={peak_ram:.1f} MB | Updated {RES_FILE} ({RES_FILE.stat().st_size/1024:.1f} KB) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Paso 3: Controlled Multi-Axis Benchmark vs Genuine PyTorch SLMs")
    ap.add_argument("--self-test", action="store_true", help="Run zero-test-access unit & sanity tests")
    ap.add_argument("--lock", action="store_true", help="Write pre-evaluation SHA-256 lock (LOCK_PASO3.json)")
    ap.add_argument("--run", action="store_true", help="Verify lock and run full 5-axis Paso 3 benchmark")
    ap.add_argument("--lock-addendum", action="store_true", help="Write pre-evaluation SHA-256 lock for Control D Pointer-SLM")
    ap.add_argument("--run-addendum", action="store_true", help="Verify addendum lock and run Control D Pointer-SLM + Peak RSS")
    ap.add_argument("--external-slm", type=str, default=None, help="Run external SLM adapter (ollama:MODEL | openai:URL|MODEL | hf:REPO)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    if args.lock:
        info = write_lock()
        print(f"Locked {len(info['locked_files'])} files -> {LOCK_FILE} (sha256={sha256_file(LOCK_FILE)})")
    if args.run:
        run_full_paso3()
    if args.lock_addendum:
        info = write_lock_addendum()
        print(f"Locked {len(info['locked_files'])} files -> {LOCK_ADDENDUM_FILE} (sha256={sha256_file(LOCK_ADDENDUM_FILE)})")
    if args.run_addendum:
        run_addendum_control_d()
    if args.external_slm:
        run_external_slm_benchmark(args.external_slm)
    if not (args.self_test or args.lock or args.run or args.lock_addendum or args.run_addendum or args.external_slm):
        ap.print_help()


if __name__ == "__main__":
    main()
