"""Reproduce the locked article-restoration experiment on CPU."""
from collections import Counter, defaultdict
from time import perf_counter
import csv
import gzip
import json
import platform
import random
import statistics as st
from alana import Alana, ARTICLES, branches
from corpus import ROOT, load, FILES

OUT = ROOT / "resultados"


def features(x):
    return (("bias",),) + tuple(f for group in branches(x) for f in group)


class AveragePerceptron:
    """Control only. Average of post-update weights, via time-to-go."""
    def __init__(self, rows, epochs=5):
        self.w = defaultdict(lambda: [0] * 4)
        agg = defaultdict(lambda: [0] * 4)
        samples = [(features(x), y) for x, y, *_ in rows]
        rng = random.Random(1729)
        remaining = epochs * len(rows)
        for _ in range(epochs):
            rng.shuffle(samples)
            for keys, y in samples:
                z = self.read(keys)[0]
                if z != y:
                    for k in keys:
                        self.w[k][y] += 1
                        self.w[k][z] -= 1
                        agg[k][y] += remaining
                        agg[k][z] -= remaining
                remaining -= 1
        self.w = agg

    def read(self, keys):
        a = [0] * 4
        for k in keys:
            w = self.w.get(k)
            if w:
                for i in range(4):
                    a[i] += w[i]
        z = a.index(max(a))
        a.sort()
        return z, a[-1] - a[-2]


def train(rows, shuffled=False):
    m = Alana()
    labels = [row[1] for row in rows]
    if shuffled:
        random.Random(51).shuffle(labels)
    for (x, _, s, _), y in zip(rows, labels, strict=True):
        m.learn(x, y, s)
    return m


def summary(gold, values, ix):
    n = len(ix)
    answers = sum(values[i] is not None for i in ix)
    ok = sum(values[i] == gold[i] for i in ix)
    return dict(n=n, answered=answers, correct=ok, errors=answers-ok, silent=n-answers,
                coverage=answers/n if n else None, risk=1-ok/answers if answers else None)


def at_coverage(percept, fixed, ix):
    ranked = sorted(ix, key=lambda i: -percept[i][1])
    take = sum(fixed[i] is not None for i in ix)
    selected = set(ranked[:take])
    return [p[0] if i in selected else None for i, p in enumerate(percept)]


def group_sensitivity(gold, y, g):
    counts = defaultdict(lambda: [0, 0])
    for target, guess, source in zip(gold, y, g):
        counts[source][0] += int(guess is not None)
        counts[source][1] += int(guess is not None and guess != target)
    vals = list(counts.values())
    errors = sum(z[1] for z in vals)
    ans = sum(z[0] for z in vals)
    risks = [(errors-b)/(ans-a) for a, b in vals if ans > a]
    return dict(groups=len(vals), min=min(risks, default=None), max=max(risks, default=None))


def report_dataset(name, seen, words, majority, m, shuffled, perceptron):
    rows, _, ids, meta = load(name, seen)
    gold = [y for _, y, *_ in rows]
    groups = [s for _, _, s, _ in rows]
    start = perf_counter()
    pulses = [m.fire(x) for x, *_ in rows]
    elapsed = perf_counter() - start
    preds = [p.stable for p, _ in pulses]
    noisy = [shuffled.predict(x) for x, *_ in rows]
    percep = [perceptron.read(features(x)) for x, *_ in rows]
    control = [p[0] for p in percep]
    all_ix = list(range(len(rows)))
    new = [i for i in all_ix if rows[i][0][1] not in words]
    changed = [i for i, (p, _) in enumerate(pulses) if p.base is not None and p.delta]
    modes = dict(alana=preds, raw=[p.base for p, _ in pulses], branches=[b for _, b in pulses],
                 shuffled=noisy, perceptron=control, majority=[majority]*len(gold))
    sub = {}
    for split, ix in (("all", all_ix), ("unseen_next", new), ("sensitive_answers", changed)):
        modes["perceptron_matched"] = at_coverage(percep, preds, ix)
        sub[split] = {k: summary(gold, v, ix) for k, v in modes.items()}
    modes["perceptron_matched"] = at_coverage(percep, preds, all_ix)
    sub["perceptron_same_questions"] = summary(gold, control, [i for i in all_ix if preds[i] is not None])
    sub["sensitivity"] = {k: group_sensitivity(gold, modes[k], groups)
                          for k in ("alana", "raw", "perceptron_matched")}
    sub["meta"] = meta
    sub["seconds"] = elapsed
    sub["exception_count"] = dict(Counter(len(p.delta) for p, _ in pulses))
    sub["changes_to_other_article"] = sum(p.base is not None and any(v is not None for v in p.delta.values())
                                           for p, _ in pulses)
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["item", "target", "unseen_next", *modes, "changes_by_group"])
        for i, (x, y, s, ident) in enumerate(rows):
            w.writerow([ident, ARTICLES[y], int(x[1] not in words),
                        *(ARTICLES[v[i]] if v[i] is not None else "" for v in modes.values()),
                        json.dumps({s: (None if v is None else ARTICLES[v])
                                    for s, v in sorted(pulses[i][0].delta.items())})])
    print(name, meta, flush=True)
    for key, count in sub["all"].items():
        print(key, count, flush=True)
    return sub


def scale(rows, probes):
    records = []
    for n in (1000, 4000, 16000, len(rows)):
        rounds = []
        for _ in range(3):
            a = perf_counter()
            m = train(rows[:n])
            b = perf_counter()
            ys = [m.predict(x) for x in probes]
            c = perf_counter()
            rounds.append(((b-a)*1000, (c-b)*1e6/len(ys)))
        records.append(dict(samples=n, addresses=len(m.ram), logical_states=len(m.ram)*4,
                            train_ms=st.median(x[0] for x in rounds),
                            us_per_query=st.median(x[1] for x in rounds), rounds=rounds))
    return records


def main():
    OUT.mkdir(exist_ok=True)
    rows, seen, ids, meta = load("train")
    assert len(ids) == 29
    t = perf_counter()
    model = train(rows)
    t1 = perf_counter()
    p = AveragePerceptron(rows)
    t2 = perf_counter()
    corrupt = train(rows, shuffled=True)
    maj = Counter(y for _, y, *_ in rows).most_common()[0][0]
    words = {x[1] for x, *_ in rows}
    serial = json.dumps(dict(version="0.1", sources=ids, ram=model.dump()),
                        ensure_ascii=False, separators=(",", ":")).encode()
    packed = gzip.compress(serial, mtime=0)
    (OUT/"alana.json.gz").write_bytes(packed)
    model = Alana.restore(json.loads(gzip.decompress(packed))["ram"])
    stats = dict(python=platform.python_version(), platform=platform.platform(),
                 cpu=platform.processor(), train=meta, sha256=FILES, sources=ids,
                 alana_s=t1-t, perceptron_s=t2-t1, addresses=len(model.ram),
                 gz_bytes=len(packed), json_bytes=len(serial))
    for name in ("gsd", "ancora"):
        stats[name] = report_dataset(name, seen, words, maj, model, corrupt, p)
    stats["scale"] = scale(rows, [x for x, *_ in load("gsd", seen)[0][:512]])
    (OUT/"metricas.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
