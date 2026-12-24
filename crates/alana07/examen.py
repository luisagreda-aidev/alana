"""Freeze reader before evaluating. Does not modify the trained model."""
import sys, csv, json, re
from entrenar import examples,PATH,sha,ROOT,BASE,RESULT,SHA
from lector import tokens,Reader,f1

LOCK=RESULT/"lector_bloqueado.json"
def freeze():
    paths=[PATH,BASE/"lector.py",BASE/"entrenar.py",BASE/"examen.py",ROOT/"alana02.py",ROOT/"entrenar02.py"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def evaluate():
    assert freeze()==json.loads(LOCK.read_text(encoding="utf8"))
    tr,prior,_=examples("train")
    dev,seen,_=examples("dev",prior)
    test,cases,removed=examples("test",prior|seen)
    assert not cases.intersection(prior|seen)
    reader=Reader()
    rows=[]
    negatives=[]
    for i,(text,q,gold,uid) in enumerate(test):
        obs=reader.score(text,q)
        assert text[obs["offset"]:obs["end"]]==obs["answer"]
        # Distractor from another passage, lacking every literal reference.
        for j in range(1,33):
            other=test[(i+61*j)%len(test)][0]
            if other!=text and not any(a['text'].casefold() in other.casefold() for a in gold):
                negatives.append(int(reader.score(other,q)["accept"]))
                break
        ans=obs["answer"]
        references=[a['text'] for a in gold]
        def em(x):return int(any(tokens(x)==tokens(r) for r in references))
        def match(x):return max(f1(x,r) for r in references)
        rows.append(dict(id=uid,confidence=obs["confidence"],accepted=int(obs["accept"]),
                         em=em(ans),f1=match(ans),base_em=em(obs["baseline"]),base_f1=match(obs["baseline"]),
                         start=obs['offset'],end=obs['end']))
    def stats(rr):
        return dict(n=len(rr),coverage=len(rr)/len(rows),
                    **{key:sum(r[key] for r in rr)/max(1,len(rr)) for key in ("em","f1","base_em","base_f1")})
    report=dict(removed=removed,distinct_contexts=len(cases),questions=len(test),sha256=SHA,
                all=stats(rows),top_half=stats(sorted(rows,key=lambda r:-r["confidence"])[:len(rows)//2]),
                deployed=stats([r for r in rows if r["accepted"]]),
                mismatched=dict(n=len(negatives),accepted=sum(negatives)))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    (RESULT/"sqac.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    with (RESULT/"sqac.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

if __name__=="__main__":
    if "--fijar" in sys.argv:
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(freeze(),f,indent=2)
    else:evaluate()
