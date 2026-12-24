"""Train two discrete boundary detectors using ALANA's original tree builder."""
import random, hashlib, urllib.request, sys, json, gzip, re, time, os
from lector import ROOT, BASE, design, Reader, norm, tokens
from pathlib import Path

SHA={"train":"1d5c76176646e2ae7bdcd8b5ec6f18349102a9363aa25ad7d0e48262d7480d43",
     "dev":"ec748f222626e5081a34193ca469bcf8112092837678a6948a2d6ae7d6629d1a",
     "test":"af84d20d4afeba9a6936c3c7d8b5f577a15af5461c8f0e29f94286bb2205b18d"}
REV="f9928e8819596a601b8887cc5f8598b15d589a82"
PATH=BASE/'modelos/lector.json.gz'
RESULT=BASE/'resultados'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def examples(split,exclude=frozenset()):
    f=ROOT/"datos"/("sqac_"+split+".json")
    if not f.exists():
        raw=urllib.request.urlopen(f"https://huggingface.co/datasets/PlanTL-GOB-ES/SQAC/resolve/{REV}/{split}.json",timeout=120).read()
        if hashlib.sha256(raw).hexdigest()!=SHA[split]:raise ValueError("Cambio de datos")
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(raw)
    if sha(f)!=SHA[split]:raise ValueError("Corpus distinto del fijado")
    out=[];seen=set(); removed=0
    for doc in json.loads(f.read_bytes())['data']:
        for p in doc['paragraphs']:
            text=p['context']
            key=" ".join(norm(text).split())
            if key in exclude:
                removed+=len(p['qas']);continue
            seen.add(key)
            for q in p['qas']:
                if q['answers']:out.append((text,q['question'],q['answers'],q['id']))
    return out,seen,removed

def save(data):
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))

def calibrate(data,seen):
    dev,_,_=examples("dev",seen)
    reader=Reader()
    scores=[reader.score(t,q)['confidence'] for t,q,*_ in dev]
    data.update(cut=sorted(scores)[len(scores)//2],dev_n=len(dev))
    save(data)

def train():
    import numpy as np
    import entrenar02 as old
    from concurrent.futures import ThreadPoolExecutor
    begin=time.perf_counter()
    rng=random.Random(71507)
    data,seen,_=examples('train')
    x=[bytearray(),bytearray()]; y=[bytearray(),bytearray()]
    n=skips=0
    for i,(t,q,ans,_) in enumerate(data):
        mm,rr,_=design(t,q)
        start=ans[0]["answer_start"];end=start+len(ans[0]["text"])
        gold=[j for j,m in enumerate(mm) if m.end()>start and m.start()<end]
        if not gold or t[start:end]!=ans[0]["text"]:
            skips+=1;continue
        for side,k in enumerate((gold[0],gold[-1])):
            others=[j for j in range(len(rr)) if j!=k]
            for j in [k]+rng.sample(others,min(14,len(others))):
                x[side].extend(rr[j]);y[side].append(int(j==k))
        n+=len(rr)
        if i%2500==0:print("ejemplos",i,flush=True)
    forests=[]
    for side in range(2):
        labels=np.frombuffer(y[side],dtype=np.uint8)
        rows=np.frombuffer(x[side],dtype=np.uint8).reshape(len(labels),-1)
        old._init_worker(rows,labels)
        # Independent feature subsets, no gradient updates. Old builder expects groups
        # of four only in example-bagging mode, disabled here.
        forest=[]
        for k in range(12):
            forest.append(old._fit_one_tree((7070+side*100+k,11,18,15,"gini","all")))
            print("árbol",side,k,len(forest[-1]),flush=True)
        forests.append(forest)
    model=dict(trees=forests,training=len(data),skipped=skips,training_tokens_with_repetitions=n,cut=0)
    save(model);calibrate(model,seen)
    info={k:v for k,v in model.items() if k!='trees'}
    info.update(trees=list(map(len,forests)),bytes=PATH.stat().st_size,seconds=time.perf_counter()-begin)
    RESULT.mkdir(exist_ok=True)
    (RESULT/'entrenamiento.json').write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)

if __name__=='__main__':train()
