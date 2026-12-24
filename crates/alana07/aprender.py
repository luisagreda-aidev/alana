"""Induct an address from two question/answer demonstrations and learn action effects."""
import re
from collections import defaultdict
from mundo import key,words,Event,NOBODY,OWNER,reply

ATOM=r"[^\W_]+(?:[-'][^\W_]+)*"
ARG=rf"(?:{ATOM})(?: {ATOM}){{0,3}}"
# Distinct labels for demonstrable effects, never decimal weights.
MODES=("take","drop","skip")
def consequence(op,actor,old):
    if op=="take":return key(actor)
    if op=="drop":return key(NOBODY)
    return key(old)


def consistent(live,actor,old,observed):
    return tuple(h for h in live if consequence(h,actor,old)==key(observed))


def simple(text):
    return [key(w) for w in words(text).split()]


def template(demos):
    """Induce a single-entity/single-value relation from two minimal pairs.
    Both the query and statement must bind all differing tokens exactly once.
    """
    if len(demos)!=2 or any(len(d)!=3 for d in demos):raise ValueError("Se necesitan dos ternas.")
    if len({key(d[2]) for d in demos})!=2:raise ValueError("Se necesitan dos respuestas distintas.")
    examples=[]
    for statement,question,answer in demos:
        assertive=words(statement).split()
        interrog=words(question).split()
        if not (2<=len(assertive)<=18 and 2<=len(interrog)<=18 and len(answer.split())==1):
            raise ValueError("Ejemplos de 2 a 18 palabras y un valor simple.")
        if any(w in simple(statement) for w in ("no","si","nunca","quizas","nadie","tampoco","sin")):
            raise ValueError("Usa una afirmación simple y positiva.")
        if not all(re.fullmatch(ATOM,w) for w in assertive+interrog):
            raise ValueError("Solo palabras en los ejemplos.")
        examples.append((simple(statement),simple(question),key(answer)))
    (a,q,x),(b,r,y)=examples
    if len(q)!=len(r) or len(a)!=len(b):raise ValueError("Conserva la construcción en ambos ejemplos.")
    positions=[i for i in range(len(q)) if q[i]!=r[i]]
    if len(positions)!=1:raise ValueError("Las preguntas deben diferir en una entidad.")
    j=positions[0]
    if q[j]==x or r[j]==y:raise ValueError("Separa la entidad del valor.")
    left=[i for i in range(len(a)) if a[i]==q[j] and b[i]==r[j]]
    right=[i for i in range(len(a)) if a[i]==x and b[i]==y]
    if len(left)!=1 or len(right)!=1 or set(left+right)!={i for i in range(len(a)) if a[i]!=b[i]}:
        raise ValueError("No hay una única correspondencia entre entidad y valor.")
    a[left[0]]="$";a[right[0]]="%";q[j]="$"
    if len(a)<3:raise ValueError("La relación necesita al menos una palabra fija.")
    return tuple(a),tuple(q)


class Lexicon:
    def __init__(self):
        self.actions={}
        self.facts=defaultdict(list)
        self.questions=defaultdict(list)
        self.demos=[]
        self.observations=[]

    def observe(self,verb,actor,old,after):
        k=key(verb)
        if not re.fullmatch(ATOM,k):raise ValueError("Se espera un verbo de una palabra.")
        surviving=consistent(self.actions.get(k,MODES),actor,old,after)
        if not surviving:raise ValueError("El ejemplo contradice las hipótesis. No se ha cambiado el aprendizaje.")
        self.actions[k]=surviving
        self.observations.append([verb,actor,old,after])
        return surviving

    def teach(self,examples):
        f,q=template(examples)
        attr=" ".join(q)
        if any(x[0]==q for x in self.questions[len(q)]) or any(x[0]==f for x in self.facts[len(f)]):
            raise ValueError("Esa construcción ya tiene una interpretación.")
        if max(len(self.facts[len(f)]),len(self.questions[len(q)]))>=64:
            raise ValueError("Presupuesto de reglas agotado.")
        self.facts[len(f)].append((f,attr))
        self.questions[len(q)].append((q,attr))
        self.demos.append(examples)
        return attr

    def match(self,text,question):
        raw=words(text).split()
        normalized=simple(text)
        if any(w in normalized for w in ("no","si","nunca","quizas","tampoco","nadie")):return None
        table=self.questions if question else self.facts
        hits=[]
        for pattern,attr in table.get(len(raw),()):
            if all(t in ("$","%") or t==w for t,w in zip(pattern,normalized)):
                s=raw[pattern.index("$")]
                if not re.fullmatch(ATOM,s):continue
                if question:hits.append((s,attr,()))
                else:
                    v=raw[pattern.index("%")]
                    if re.fullmatch(ATOM,v):hits.append(Event("set",s,attr,v))
        if len(hits)>1:raise ValueError("Dos reglas ofrecen lecturas incompatibles.")
        return hits[0] if hits else None


def base_lexicon():
    bank=Lexicon()
    # Effect samples: the preceding holder is the actor for drop demonstrations.
    for verb in ("recoge","recogió","agarra","agarró","toma","tomó","coge","cogió","lleva","tiene","porta","guarda"):
        bank.observe(verb,"Ana","Luis","Ana")
    for verb in ("deja","dejó","suelta","soltó","deposita","depositó"):
        bank.observe(verb,"Ana","Ana",NOBODY)
    for verb in ("observa","miró","mira","vio","ve"):
        bank.observe(verb,"Ana","Luis","Luis")
    return bank

