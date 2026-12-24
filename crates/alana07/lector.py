"""Extractive Spanish reading. Reuses the ALANA 0.2 integer tree evaluator."""
from pathlib import Path
from collections import Counter
import json, gzip, re, sys, unicodedata
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
sys.path.insert(0,str(ROOT))
from alana02 import fire

TOKEN=re.compile(r"\w+|[^\w\s]",re.UNICODE)
STOP=set("a ante bajo con contra de del desde en entre hacia hasta para por que quien el los la las lo al y o se un una unos unas su sus es fue son han ha fueron se ser esta estaba como cuando cual donde cuantos cuantas le hay les su sobre nos".split())
TYPES="quien quienes cuando donde cuanto cuantos cuantas como cual cuales que porque".split()
SPECIAL="el la los las un una en por para entre desde a de al del y o que con es son fue era se como su ha no sobre segun durante tras mas antes despues hasta anos , . : ; ( ) -".split()
CODES={k:i+1 for i,k in enumerate(SPECIAL)}


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD",s.casefold()) if not unicodedata.combining(c))


def tokens(text):
    return [norm(m[0]) for m in TOKEN.finditer(text) if m[0].isalnum() or m[0].isidentifier()]


def f1(a,b):
    x,y=tokens(a),tokens(b)
    return 2*sum((Counter(x)&Counter(y)).values())/max(1,len(x)+len(y))


def design(text,question):
    matches=list(TOKEN.finditer(text))
    if not matches: return [],[],[]
    q=tokens(question)[:64]
    qt=next((TYPES.index(w)+1 for w in q if w in TYPES),0)
    content=set(w for w in q if w not in STOP and len(w)>1)
    stems={w[:5] for w in content if len(w)>=5}
    ws=[norm(m[0]) for m in matches]
    n=len(ws)
    counts=Counter(ws)
    sent=[];groups=[]
    for i,w in enumerate(ws):
        if not sent or ws[i-1] in (".","!","?",";"):
            groups.append([i,i,set()])
        groups[-1][1]=i
        if w in content:groups[-1][2].add(w)
        sent.append(len(groups)-1)
    best=max(len(z[2]) for z in groups)
    features=[]
    for i,(w,m) in enumerate(zip(ws,matches)):
        t=m[0]
        exact=w in content
        prefix=len(w)>=5 and w[:5] in stems
        shape=1 if t.isdigit() else 2 if t.isupper() else 3 if t[0].isupper() else 4 if t.isalpha() else 5
        features.append((CODES.get(w,0),shape, min(len(w),24),int(exact),int(prefix),
                         int(w in q),int(w in STOP),min(counts[w],20),int(exact or prefix)))
    blank=(0,)*9
    ext=[blank]*8+features+[blank]*8
    rows=[];segs=[]
    for i,w in enumerate(ws):
        l,r,common=groups[sent[i]]
        segs.append((l,r))
        j=i+8
        row=[qt, min(len(q),64), min(len(content),60), min(80,len(common)),best,
             int(len(common)==best),100*len(common)//max(1,len(content)),min(100,sent[i]),
             min(i-l,40),min(r-i,40),min(i,100),min(n-1-i,100)]
        for k in (0,-1,1,-2,2,-3,3):
            row.extend(ext[j+k] if abs(k)<=1 else ext[j+k][:5])
        for direction in (-1,1):
            near=[ext[j+direction*k] for k in range(1,9)]
            for field in (3,8):
                row.extend((sum(a[field] for a in near),next((k for k,z in enumerate(near) if z[field]),9)))
            row.append(sum(z[1] in (2,3) for z in near))
        rows.append(row)
    return matches,rows,segs


class Reader:
    def __init__(self,path=BASE/'modelos/lector.json.gz'):
        d=json.loads(gzip.decompress(path.read_bytes()))
        self.trees=d['trees']
        self.cut=d.get('cut',0)

    def score(self,text,question):
        m,rows,segs=design(text,question)
        if not rows:return dict(answer="",sentence="",confidence=0,baseline="",accept=False)
        starts,ends=([sum(fire(tree,row) for tree in trees)//len(trees) for row in rows] for trees in self.trees)
        # Linear in tokens with a fixed 16-token span cap. No all-pairs matrix.
        best=(-1,0,0)
        for a in range(len(rows)):
            for b in range(a,min(a+16,len(rows),segs[a][1]+1)):
                value=starts[a]*ends[b]//(16+b-a)
                if value>best[0]:
                    best=(value,a,b)
        _,a,b=best
        l,r=segs[a]
        def literal(i,j):return text[m[i].start():m[j].end()]
        confidence=best[0]*16//1000000
        # Lexical baseline: first capitalized phrase or number outside the question
        # in the first sentence with maximum overlap.
        ll,rr=segs[next(i for i,row in enumerate(rows) if row[5])]
        q=set(tokens(question))
        idx=next((i for i in range(ll,rr+1) if norm(m[i][0]) not in q and
                  (m[i][0][0].isupper() or m[i][0].isdigit())),ll)
        end=idx
        while end<rr and end<idx+15 and m[end+1][0][0].isupper():
            end+=1
        return dict(answer=literal(a,b),sentence=literal(l,r),confidence=confidence,
                    accept=confidence>=self.cut and rows[a][3]>0,baseline=literal(idx,end),
                    offset=m[a].start(),end=m[b].end())

