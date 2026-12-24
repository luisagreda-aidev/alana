"""Independent reference. Rebuild a 4-class label-set table for every omission.
No Neuron, support compression, Pulse, gate or model calls in retrain/predict.
"""
from pathlib import Path
from time import perf_counter
import json
from corpus import ROOT, load
from alana import Alana

OUT = ROOT / "resultados"


def keys(window):
    left, w, r = window
    yield (w,)
    yield tuple((j, w[-j:]) for j in (5, 4, 3, 2, 1) if j <= len(w))
    yield tuple((j, left, w[-j:]) for j in (3, 2, 1) if j <= len(w))
    yield tuple((j, w[-j:], r[-j:]) for j in (3, 2, 1) if j <= len(w))


def retrain(rows, skip):
    tables = [{}, {}, {}, {}]
    for window, label, source, _ in rows:
        if source in skip:
            continue
        for table, addresses in zip(tables, keys(window)):
            for key in addresses:
                table[key] = table.get(key, 0) | (1 << label)
    return tables


def predict(tables, window):
    fields = tuple(keys(window))
    label = 0
    for i, ones in enumerate((0b1010, 0b1100)):
        votes = []
        for table, addresses in zip(tables, fields):
            choice = None
            for key in addresses:
                classes = table.get(key, 0)
                if classes and not (classes & ones):
                    choice = 0
                    break
                if classes and (classes | ones) == ones:
                    choice = 1
                    break
            votes.append(choice)
        val = votes[0]
        if val is None:
            score = sum(1 if b == 1 else -1 if b == 0 else 0 for b in votes[1:])
            if not score:
                return None
            val = int(score > 0)
        label += val * (2 ** i)
    return label


def main():
    train, seen, ids, meta = load("train")
    targets = {name: load(name, seen)[0] for name in ("gsd", "ancora")}
    t = perf_counter()
    model = Alana()
    for x, y, s, _ in train:
        model.learn(x, y, s)
    t1 = perf_counter()
    expected = {k: [model.fire(x)[0] for x, *_ in rows] for k, rows in targets.items()}
    t2 = perf_counter()
    log = []
    for group in [None] + list(ids):
        skip = set() if group is None else {ids[group]}
        a = perf_counter()
        base = retrain(train, skip)
        b = perf_counter()
        check = {}
        for name, rows in targets.items():
            changed = wrong = 0
            for (x, _, _, qid), p in zip(rows, expected[name], strict=True):
                y = predict(base, x)
                changed += int(y != p.base)
                if y != p.at(ids[group] if group else None):
                    wrong += 1
                    if wrong < 4:
                        print("Discrepancia", group, qid, p, y)
            check[name] = dict(n=len(rows), changed=changed, wrong=wrong)
        c = perf_counter()
        log.append(dict(omitted=group, train_s=b-a, test_s=c-b, check=check))
        print(group, check, flush=True)
    report = dict(train=meta, single_train_s=t1-t, single_test_s=t2-t1,
                  reference_total_s=sum(j["train_s"] + j["test_s"] for j in log),
                  checks=sum(z["n"] for item in log for z in item["check"].values()),
                  mismatches=sum(z["wrong"] for item in log for z in item["check"].values()),
                  detail=log)
    OUT.mkdir(exist_ok=True)
    (OUT / "oraculo.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["checks"], report["mismatches"])
    assert report["mismatches"] == 0


if __name__ == "__main__":
    main()
