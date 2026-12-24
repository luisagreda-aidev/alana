"""Order counterexamples, learned operators in bAbI, and bounded-state access."""
from pathlib import Path
import io, sys, time, statistics, json, hashlib, tarfile, urllib.request
import babi
from mundo import Event, View, OWNER, LOC, NOBODY, key
from sesion import Session

HERE=Path(__file__).resolve().parent

def order():
    frames={"tenencia":("El libro lo tiene","¿Quién tiene el libro"),
            "ciudad":("Leo vive en","¿Dónde vive Leo"),
            "color":("La puerta es de color","¿De qué color es la puerta")}
    records=[]
    for row in (HERE/"pares.tsv").read_text(encoding="utf8").splitlines():
        _,task,a,b,gap,when,u,v,delta,_=row.split("\t")
        assert float(delta)==0
        head,question=frames[task]
        pair=[]
        for x,y,correct in [(a,b,u),(b,a,v)]:
            s=Session()
            for name in (x,y):
                result=s.say(f"Actualización: {head} {name} en este momento.")
                assert result["estado"]=="registrado", result
            statuses=[]
            if gap=="true":
                for _ in range(5):
                    statuses.append(s.say("Hoy ha llovido en el parque.")["estado"])
            z=s.say(f"{question} {when}?")
            pair.append(dict(gold=correct,pred=z["respuesta"],recent=y,noise=statuses))
        records.append(pair)
    return dict(pairs=len(records),both=sum(all(v["gold"]==v["pred"] for v in p) for p in records),
                recency_both=sum(all(v["gold"]==v["recent"] for v in p) for p in records),detail=records)


def corpus(raw):
    if hashlib.sha256(raw).hexdigest()!=babi.SHA:raise ValueError("Corpus inesperado")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as archive:
        train=babi.read(archive,1,"train")+babi.read(archive,2,"train")
        rules,trace=babi.learn(train)
        exams={i:babi.read(archive,i,"test") for i in (1,2,3)}
    report=dict(sha256=babi.SHA,train=trace,rules=rules,tests={})
    for task,episodes in exams.items():
        scores=dict(correct=0,wrong=0,abstain=0,rejected=0)
        reference=[]
        babi.execute(episodes,rules,outputs=reference)
        outputs=[]
        for episode in episodes:
            w=View()
            for relation,x,y,gold in episode:
                if relation=="?":
                    q=w.ask(x,LOC,() if y is None else ("before",key(y)))
                    pred=q['respuesta'];outputs.append(pred)
                    scores['abstain' if pred is None else 'correct' if pred==gold else 'wrong']+=1
                else:
                    op=rules[relation]
                    if op=="skip":continue
                    if op=="set": e=Event("set",x,LOC,y)
                    elif op=="follow": e=Event("set",y,OWNER,x)
                    else:e=Event("drop",y,OWNER,NOBODY,x)
                    try:w.advance(e,f"{x} {relation} {y}")
                    except ValueError:scores["rejected"]+=1
        scores["mismatch_with_reference"]=sum(a!=b for a,b in zip(outputs,reference,strict=True))
        report["tests"][task]=scores
    return report


def scale():
    rounds=[]
    for n in (128,512,2048,8192,32768):
        w=View()
        w.advance(Event("set","Ana",LOC,"París"),"Ana vive en París.")
        w.advance(Event("set","caja",OWNER,"Ana"),"Ana recoge la caja.")
        start=time.perf_counter()
        for j in range(n):
            w.advance(Event("set","E"+str(j),LOC,"Jardín"),"Otro evento.")
        elapsed=time.perf_counter()-start
        def ask():
            return w.ask("caja",LOC)["respuesta"]
        readings=[]
        count=w.touched
        for _ in range(3):
            t=time.perf_counter()
            for _ in range(512):
                if ask()!="París":raise AssertionError()
            readings.append((time.perf_counter()-t)*1e6/512)
        rounds.append(dict(events=n,build_ms=elapsed*1000,reads_per_query=(w.touched-count)/(512*3),
                           median_us=statistics.median(readings),cells=len(w.cells),rounds_us=readings))
    return rounds


def transfer():
    counts=dict(episodes=0,before=0,after=0,unrelated=0,new_questions=0)
    for i in range(60):
        s=Session()
        action=f"zupa{i}"
        for t in ("Eva está en León.","Ana tiene el libro.",f"Eva {action} el libro."):
            s.say(t)
        counts["before"]+=int(s.say("¿Quién tiene el libro?")["estado"]=="aclaración")
        counts["unrelated"]+=int(s.say("¿Dónde está Eva?")["respuesta"]=="León")
        s.say("Eva tiene el libro." if i%2==0 else "Eva")
        s.say(f"Luis {action} el vaso.")
        counts["after"]+=int(s.say("¿Quién tiene el vaso?")["respuesta"]=="Luis")
        v=f"gestiona{i}"
        t=f"/enseñar Juan {v} el taller | ¿Quién {v} el taller? | Juan | Omar {v} el banco | ¿Quién {v} el banco? | Omar"
        s.say(t);s.say(f"Sara {v} el museo.")
        counts["new_questions"]+=int(s.say(f"¿Quién {v} el museo?")["respuesta"]=="Sara")
        counts["episodes"]+=1
    return counts

if __name__=="__main__":
    raw=Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urllib.request.urlopen(babi.URL,timeout=90).read()
    p=order()
    print(p['both'],p['recency_both'],transfer())
    b=corpus(raw)
    print(b["tests"])
    result=dict(order=p,babi=b,scale=scale(),transfer=transfer())
    (HERE/"resultados").mkdir(exist_ok=True)
    (HERE/"resultados/mundo.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")

