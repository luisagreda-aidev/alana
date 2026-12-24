"""ALANA 0.2. Local categorical memories and learned discrete trust circuits.
The inference path needs only Python's standard library. Labels and document
identifiers never enter a query. The separate baseline lives in evaluar.py.
"""
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from alana import ARTICLES, branches

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "v02"
UNIT = 1_000_000
LAYOUT = (1, 5, 3, 3)
ADDR = ("palabra",) + tuple(f"{name}{i}" for name, n in
    (("sufijo",5),("izquierda",3),("derecha",3)) for i in range(n,0,-1))
STATS = ("frecuencia","apoyos","bloques","fracción","género","número","ventaja","unánime")
NAMES = ["artículo"] + [k+"."+f for k in ADDR for f in STATS]
ZERO = (0,)*8


def slots(x):
    for width, keys in zip(LAYOUT, branches(x), strict=True):
        yield from (None for _ in range(width-len(keys)))
        yield from keys


def bucket(n):
    # Keep small counts exact. Larger ones have a logarithmic code.
    return n if n < 16 else min(255, 11+n.bit_length())


class Memory:
    def __init__(self):
        self.table = {}
        self.parts = {}

    def learn(self, x, label, source):
        if self.parts is None:
            raise RuntimeError("Frozen inference snapshot")
        if source < 0 or label not in range(4):
            raise ValueError("unknown label or source")
        for key in slots(x):
            if key is None:
                continue
            t = self.table.setdefault(key, [0]*8)
            d = self.parts.setdefault((key,source), [0]*4)
            t[label] += 1
            t[4+label] += int(d[label] == 0)
            d[label] += 1

    def read(self, x, omit=None):
        if omit is not None and self.parts is None:
            raise RuntimeError("The snapshot has no training blocks")
        for key in slots(x):
            t = self.table.get(key, ZERO)
            d = self.parts.get((key,omit)) if omit is not None else None
            if d is not None:
                yield tuple(t[i]-d[i] for i in range(4)) + tuple(
                    t[i+4]-int(d[i]>0) for i in range(4))
            else:
                yield tuple(t)

    def dump(self):
        return [[list(k),v] for k,v in sorted(self.table.items())]

    @classmethod
    def restore(cls, data):
        m = cls()
        m.table = {tuple(k):v for k,v in data}
        m.parts = None
        return m


def evidence(records):
    """One integer feature vector per candidate, from the same 12 keys as 0.1."""
    rows = [[i] for i in range(4)]
    for rec in records:
        counts = rec[:4]
        total = sum(counts)
        if total == 0:
            for r in rows:
                r.extend(ZERO)
            continue
        freq = bucket(total)
        lead, second, *_ = sorted(counts,reverse=True)
        for i, hits in enumerate(counts):
            rival = second if hits == lead else lead
            rows[i].extend((freq, bucket(hits), bucket(rec[4+i]),
                            100*hits//total, 100*(hits+counts[i^2])//total,
                            100*(hits+counts[i^1])//total,
                            100+(100*(hits-rival))//total, int(hits==total)))
    return rows


def lookup(records):
    """A plain lexical/suffix association without learned correction."""
    for rec in records[:6]:
        counts = rec[:4]
        if sum(counts):
            hi, second, *_ = sorted(counts, reverse=True)
            return counts.index(hi), UNIT*(hi-second)//(sum(counts)+2)
    return 0, 0


def fire(tree, row, path=None):
    node = 0
    while True:
        feature, cut, left, right = tree[node]
        if feature == -1:
            # The leaf stores raw correct and total counts.
            return (left+1)*UNIT//(right+2)
        go = row[feature] <= cut
        if path is not None:
            path.append([NAMES[feature], row[feature], "<=" if go else ">", cut])
        node = left if go else right


@dataclass(frozen=True, slots=True)
class Decision:
    label: int
    trust: int
    initial: int
    strength: int
    scores: tuple


class Alana02:
    def __init__(self, memory, trees):
        self.memory = memory
        self.trees = trees

    def infer(self, x):
        records = list(self.memory.read(x))
        initial, strength = lookup(records)
        scores = tuple(sum(fire(t, row) for t in self.trees) // len(self.trees)
                       for row in evidence(records))
        best = max(scores)
        y = scores.index(best)
        second = max(s for i, s in enumerate(scores) if i != y)
        return Decision(y, best - second, initial, strength, scores)

    def explain(self, x, label):
        path = []
        row = evidence(self.memory.read(x))[label]
        fire(self.trees[0], row, path)
        return path

    def save(self, path):
        data = {"version":"0.2", "fields":NAMES, "ram":self.memory.dump(), "trees":self.trees}
        raw = json.dumps(data, separators=(",",":"),ensure_ascii=False).encode()
        path.write_bytes(gzip.compress(raw,mtime=0))

    @classmethod
    def load(cls, path=OUT/"alana02.json.gz"):
        d = json.loads(gzip.decompress(path.read_bytes()))
        if d["version"]!="0.2" or d["fields"]!=NAMES:
            raise ValueError("Incompatible snapshot")
        return cls(Memory.restore(d["ram"]),d["trees"])


def keep(scores, k):
    """Stable top k, counting ties at the threshold in arrival order.
    O(n + d log d) time, d distinct scores. No labels are available here.
    """
    if not 0 <= k <= len(scores):
        raise ValueError("invalid quota")
    if k == 0:
        return [False]*len(scores)
    freqs = Counter(scores)
    remaining = k
    for cut in sorted(freqs,reverse=True):
        if freqs[cut] >= remaining:
            break
        remaining -= freqs[cut]
    result = []
    for s in scores:
        take = s > cut or (s == cut and remaining > 0)
        result.append(take)
        if take and s == cut:
            remaining -= 1
    assert sum(result)==k
    return result
