"""ALANA 0.3. Autonomous discrete schema discovery, dynamic LOBO memories,
and weightless discrete trust circuits.
Inference uses ONLY Python's standard library (zero weights, zero floats,
O(1) bounded work per 3-token window).
"""
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from alana import ARTICLES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "v03"
UNIT = 1_000_000
MAX_SLOTS = 20
STATS = ("frecuencia", "apoyos", "bloques", "fracción", "género", "número", "ventaja", "unánime")
ZERO = (0,) * 8

POS_NAMES = ("izq", "pal", "der")


def char_class(w):
    if w == "<bos>":
        return "BOS"
    if w == "<eos>":
        return "EOS"
    if any(ch.isdigit() for ch in w):
        return "NUM"
    if w.isalpha():
        return "ALPHA"
    return "PUNCT"


def eval_atom(atom, x):
    op = atom[0]
    w = x[atom[1]]
    if op == "W":
        return w
    if op == "S":
        k = atom[2]
        return w[-k:] if len(w) >= k else None
    if op == "P":
        k = atom[2]
        return w[:k] if len(w) >= k else None
    if op == "K":
        return char_class(w)
    raise ValueError(f"Unknown atom op: {op}")


def eval_schema(schema, x):
    """Evaluate a discrete connection schema on a 3-token window x=(prev, word, nxt).
    Returns a hashable tagged key or None if undefined on this window.
    """
    kind = schema[0]
    if kind == "U":
        v = eval_atom(schema[1], x)
        return None if v is None else (schema, v)
    if kind == "B":
        va = eval_atom(schema[1], x)
        if va is None:
            return None
        vb = eval_atom(schema[2], x)
        if vb is None:
            return None
        return (schema, va, vb)
    raise ValueError(f"Unknown schema kind: {kind}")


def atom_name(atom):
    op, pos = atom[0], atom[1]
    p = POS_NAMES[pos]
    if op == "W":
        return f"{p}.pal"
    if op == "S":
        return f"{p}.suf{atom[2]}"
    if op == "P":
        return f"{p}.pref{atom[2]}"
    if op == "K":
        return f"{p}.clase"
    return str(atom)


def schema_name(schema):
    if schema[0] == "U":
        return atom_name(schema[1])
    if schema[0] == "B":
        return f"{atom_name(schema[1])}+{atom_name(schema[2])}"
    return str(schema)


def canonical_schema(obj):
    """Convert JSON nested lists back into canonical hashable tuples."""
    if isinstance(obj, list):
        return tuple(canonical_schema(v) for v in obj)
    return obj


def schema_to_json(schema):
    if isinstance(schema, tuple):
        return [schema_to_json(v) for v in schema]
    return schema


def legacy_v02_topology():
    """The 12 hand-crafted schemas used in ALANA 0.1 and 0.2."""
    return tuple(
        [("U", ("W", 1))]
        + [("U", ("S", 1, k)) for k in (5, 4, 3, 2, 1)]
        + [("B", ("W", 0), ("S", 1, k)) for k in (3, 2, 1)]
        + [("B", ("S", 1, k), ("S", 2, k)) for k in (3, 2, 1)]
    )


def candidate_universe():
    """Symmetric, task-agnostic finite universe of discrete local schemas over (0, 1, 2)."""
    seen = set()
    out = []

    def add(s):
        if s not in seen:
            seen.add(s)
            out.append(s)

    # 1. All 30 unary atomic projections across all 3 positions
    for p in (0, 1, 2):
        add(("U", ("W", p)))
        for k in (5, 4, 3, 2, 1):
            add(("U", ("S", p, k)))
        for k in (3, 2, 1):
            add(("U", ("P", p, k)))
        add(("U", ("K", p)))

    # 2. Pairwise cross-position compositions: pos 0 x pos 1
    add(("B", ("W", 0), ("W", 1)))
    for k in (3, 2, 1):
        add(("B", ("W", 0), ("S", 1, k)))
        add(("B", ("S", 0, k), ("S", 1, k)))
    add(("B", ("W", 0), ("P", 1, 1)))
    add(("B", ("W", 0), ("K", 1)))
    add(("B", ("S", 0, 2), ("W", 1)))

    # 3. Pairwise cross-position compositions: pos 1 x pos 2
    add(("B", ("W", 1), ("W", 2)))
    for k in (3, 2, 1):
        add(("B", ("W", 1), ("S", 2, k)))
        add(("B", ("S", 1, k), ("W", 2)))
        add(("B", ("K", 1), ("S", 2, k)))
    add(("B", ("W", 1), ("K", 2)))
    add(("B", ("K", 1), ("W", 2)))
    for k in (3, 2, 1):
        for m in (3, 2, 1):
            add(("B", ("S", 1, k), ("S", 2, m)))

    # 4. Pairwise cross-position compositions: pos 0 x pos 2
    add(("B", ("W", 0), ("W", 2)))
    for k in (3, 2, 1):
        add(("B", ("W", 0), ("S", 2, k)))
    add(("B", ("S", 0, 2), ("S", 2, 2)))
    add(("B", ("S", 0, 3), ("S", 2, 3)))

    # 5. Same-position circumfixes (prefix + suffix/class) on pos 1 & pos 2
    for k in (3, 2, 1):
        add(("B", ("P", 1, 1), ("S", 1, k)))
        add(("B", ("P", 1, 2), ("S", 1, k)))
    add(("B", ("P", 1, 1), ("K", 1)))
    for k in (2, 1):
        add(("B", ("P", 2, 1), ("S", 2, k)))

    return tuple(out)


def feature_names(topology):
    return ["artículo"] + [f"{schema_name(s)}.{f}" for s in topology for f in STATS]


def bucket(n):
    return n if n < 16 else min(255, 11 + n.bit_length())


class Memory03:
    """Dynamic-topology discrete count + distinct-block memory with exact LOBO omission."""

    def __init__(self, topology):
        self.topology = tuple(canonical_schema(s) for s in topology)
        if len(self.topology) > MAX_SLOTS:
            raise ValueError(f"Topology exceeds MAX_SLOTS={MAX_SLOTS}")
        self.table = {}
        self.parts = {}

    def learn(self, x, label, source):
        if self.parts is None:
            raise RuntimeError("Frozen inference snapshot")
        if source < 0 or label not in range(4):
            raise ValueError("unknown label or source")
        for s in self.topology:
            key = eval_schema(s, x)
            if key is None:
                continue
            t = self.table.setdefault(key, [0] * 8)
            d = self.parts.setdefault((key, source), [0] * 4)
            t[label] += 1
            t[4 + label] += int(d[label] == 0)
            d[label] += 1

    def read(self, x, omit=None):
        if omit is not None and self.parts is None:
            raise RuntimeError("The snapshot has no training blocks")
        for s in self.topology:
            key = eval_schema(s, x)
            if key is None:
                yield ZERO
                continue
            t = self.table.get(key, ZERO)
            d = self.parts.get((key, omit)) if omit is not None else None
            if d is not None:
                yield tuple(t[i] - d[i] for i in range(4)) + tuple(
                    t[i + 4] - int(d[i] > 0) for i in range(4)
                )
            else:
                yield tuple(t)

    def dump(self):
        return [
            [schema_to_json(k), v]
            for k, v in sorted(self.table.items(), key=lambda kv: repr(kv[0]))
        ]

    @classmethod
    def restore(cls, topology, data):
        m = cls(topology)
        m.table = {canonical_schema(k): v for k, v in data}
        m.parts = None
        return m


def evidence(records):
    """One pure-integer feature vector per candidate article (values in [0, 255])."""
    rows = [[i] for i in range(4)]
    for rec in records:
        counts = rec[:4]
        total = counts[0] + counts[1] + counts[2] + counts[3]
        if total == 0:
            for r in rows:
                r.extend(ZERO)
            continue
        freq = bucket(total)
        lead, second, *_ = sorted(counts, reverse=True)
        for i, hits in enumerate(counts):
            rival = second if hits == lead else lead
            rows[i].extend((
                freq,
                bucket(hits),
                bucket(rec[4 + i]),
                100 * hits // total,
                100 * (hits + counts[i ^ 2]) // total,
                100 * (hits + counts[i ^ 1]) // total,
                100 + (100 * (hits - rival)) // total,
                int(hits == total),
            ))
    return rows


def lookup_first(records):
    """Plain non-empty slot fallback without learned trust circuit."""
    for rec in records:
        counts = rec[:4]
        tot = counts[0] + counts[1] + counts[2] + counts[3]
        if tot:
            hi, second, *_ = sorted(counts, reverse=True)
            return counts.index(hi), UNIT * (hi - second) // (tot + 2)
    return 0, 0


def fire(tree, row, names=None, path=None):
    node = 0
    while True:
        feature, cut, left, right = tree[node]
        if feature == -1:
            return (left + 1) * UNIT // (right + 2)
        go = row[feature] <= cut
        if path is not None and names is not None:
            path.append([names[feature], row[feature], "<=" if go else ">", cut])
        node = left if go else right


@dataclass(frozen=True, slots=True)
class Decision03:
    label: int
    trust: int
    initial: int
    strength: int
    scores: tuple


class Alana03:
    def __init__(self, topology, memory, trees):
        self.topology = tuple(canonical_schema(s) for s in topology)
        if len(self.topology) > MAX_SLOTS:
            raise ValueError(f"Topology exceeds MAX_SLOTS={MAX_SLOTS}")
        self.memory = memory
        self.trees = trees
        self.names = feature_names(self.topology)

    def infer(self, x):
        records = list(self.memory.read(x))
        initial, strength = lookup_first(records)
        scores = tuple(
            sum(fire(t, row) for t in self.trees) // len(self.trees)
            for row in evidence(records)
        )
        best = max(scores)
        y = scores.index(best)
        second = max(s for i, s in enumerate(scores) if i != y)
        return Decision03(y, best - second, initial, strength, scores)

    def explain(self, x, label, tree_index=0):
        path = []
        row = evidence(self.memory.read(x))[label]
        fire(self.trees[tree_index], row, self.names, path)
        return path

    def save(self, path):
        data = {
            "version": "0.3",
            "topology": [schema_to_json(s) for s in self.topology],
            "fields": self.names,
            "ram": self.memory.dump(),
            "trees": self.trees,
        }
        raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf8")
        path.write_bytes(gzip.compress(raw, mtime=0))

    @classmethod
    def load(cls, path=OUT / "alana03.json.gz"):
        d = json.loads(gzip.decompress(path.read_bytes()))
        if d["version"] != "0.3":
            raise ValueError("Incompatible snapshot version")
        topo = tuple(canonical_schema(s) for s in d["topology"])
        if d["fields"] != feature_names(topo):
            raise ValueError("Incompatible snapshot fields")
        return cls(topo, Memory03.restore(topo, d["ram"]), d["trees"])


def keep(scores, k):
    """Exact stable top-k selection (ties broken by arrival order), label-blind."""
    if not 0 <= k <= len(scores):
        raise ValueError("invalid quota")
    if k == 0:
        return [False] * len(scores)
    freqs = Counter(scores)
    remaining = k
    for cut in sorted(freqs, reverse=True):
        if freqs[cut] >= remaining:
            break
        remaining -= freqs[cut]
    result = []
    for s in scores:
        take = s > cut or (s == cut and remaining > 0)
        result.append(take)
        if take and s == cut:
            remaining -= 1
    assert sum(result) == k
    return result
