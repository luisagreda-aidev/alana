"""Exploratory, after the main experiment. Change only the unit of omission."""
from corpus import load, ROOT
from evaluar import train, summary
import json
import random


def main():
    rows, seen, ids, _ = load("train")
    exams = {ds:load(ds,seen)[0] for ds in ("gsd","ancora")}
    base = train(rows)
    ref = {k:[base.fire(x)[0] for x,*_ in v] for k,v in exams.items()}
    results = {}
    by_sentence = {}
    for _, _, _, sid in rows:
        key = sid.rsplit(":", 1)[0]
        by_sentence.setdefault(key, len(by_sentence))
    assignments = list(by_sentence.values())
    perm = assignments.copy()
    random.Random(1729).shuffle(perm)
    for method in ("one", "blocks", "sentence", "random29"):
        def source(s, q):
            i = by_sentence[q.rsplit(":", 1)[0]]
            return {"one":0, "blocks":s, "sentence":i, "random29":perm[i]%29}[method]
        relabeled = [(x, y, source(s,q), q) for x,y,s,q in rows]
        m = train(relabeled)
        r = dict(sources=len({z[2] for z in relabeled}))
        for name, test in exams.items():
            outputs = [m.fire(x)[0] for x,*_ in test]
            assert all(a.base==b.base for a,b in zip(ref[name],outputs,strict=True))
            stable = [p.stable for p in outputs]
            ys = [z[1] for z in test]
            r[name] = summary(ys,stable,list(range(len(test))))
            r[name]["different_decisions"] = sum(a.stable!=b.stable for a,b in zip(ref[name],outputs))
        print(method,r,flush=True)
        results[method] = r
    (ROOT/"resultados/sensibilidad.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
