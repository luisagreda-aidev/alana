"""Bounded Spanish interface to the event learner. Document proposals are isolated."""
import json, re
from pathlib import Path
from aprender import ARG,ATOM,MODES,base_lexicon,consequence,consistent
from mundo import View,Event,LOC,NAME,OWNER,COLOR,NOBODY,UNKNOWN,key,words,reply

def match(pattern,text):
    return re.fullmatch(pattern,text,flags=re.I)


def parse_q(text,bank):
    q=words(text)
    custom=bank.match(q,True)
    if custom:return custom
    when=()
    if re.search(r" (?:al principio|al inicio|según el primer registro|inicialmente)$",q,re.I):
        when=("first",)
    elif re.search(" (?:antes|anteriormente)$",q,re.I):
        when=("previous",)
    before=match(r"(.+) antes de (?:ir a |llegar a |estar en )?("+ARG+r")",q)
    if before:q=before[1];when=("before",key(before[2]))
    q=re.sub(r" (?:ahora|actualmente|al principio|al inicio|según el primer registro|inicialmente|antes|anteriormente)$","",q,flags=re.I)
    if key(q) in ("como me llamo","cual es mi nombre","quien soy"):return "yo",NAME,when
    for fmt,a in (
        (r"(?:d[oó]nde (?:est[aá]|estaba|queda|vive|viv[ií]a|se encuentra)|en qu[eé] ciudad vive|en qu[eé] lugar est[aá]) (.+)",LOC),
        (r"(?:qui[eé]n (?:tiene|ten[ií]a|lleva|posee|guarda)|de qui[eé]n es|a qui[eé]n pertenece) (.+)",OWNER),
        (r"(?:de qu[eé] color (?:es|era)|qu[eé] color tiene) (.+)",COLOR)):
        m=match(fmt,q)
        if m and match(ARG,m[1]) and not any(key(x) in ("y","o","no","nunca","si") for x in m[1].split()):
            return m[1],a,when
    raise ValueError("No identifico la pregunta. Prueba una formulación directa o enseña la relación.")


def parse_event(text,bank):
    if "?" in text or "¿" in text:
        raise ValueError("Una pregunta no puede modificar los hechos.")
    t=words(text)
    mode="set"
    for pat,op in ((r"^(?:corrijo|correcci[oó]n|rectifico)[:,]? ","correct"),
                   (r"^(?:al mismo tiempo|simult[aá]neamente|otra fuente|tambi[eé]n)[:,]? ","parallel"),
                   (r"^(?:actualizaci[oó]n|ahora)[:,]? ","set")):
        if re.search(pat,t,re.I):
            t=re.sub(pat,"",t,flags=re.I);mode=op;break
    t=re.sub(" (?:en este momento|ahora)$","",t,flags=re.I)
    if re.search(r"\b(quiz[aá]s?|puede|si|podr[ií]a|ma[nñ]ana|ayer|supongo|tal vez|dice que|nunca|probablemente|tampoco|y|o)\b|[,;:!?]",t,re.I):
        raise ValueError("La frase tiene una condición, coordinación o duda. No modifiqué el estado.")
    learned=bank.match(t,False)
    if learned:return Event(mode,learned.entity,learned.attr,learned.value)
    m=match(r"(?:me llamo|mi nombre es|soy) ("+ARG+r")",t)
    if m:return Event(mode,"yo",NAME,m[1])
    m=match(r"((?:el |la )?"+ATOM+r") lo tiene ("+ATOM+r")",t)
    if m:return Event(mode,m[1],OWNER,m[2])
    m=match(r"((?:el |la )?"+ATOM+r") es de color ("+ATOM+r")",t)
    if m:
        return Event(mode,m[1],COLOR,m[2])
    m=match(r"((?:(?:el|la) )?"+ATOM+r") ((?:ya )?no )?(?:est[aá] en|se encuentra en|vive en|viaj[oó] a|viaja a|se fue a|fue a|va a|entr[oó] en|entra en|lleg[oó] a|llega a|se mud[oó] a|se muda a|se desplaza a|se traslad[oó] a|regresa a|se mueve a) ("+ARG+r")",t)
    if m:return Event("deny" if m[2] else mode,m[1],LOC,m[3])
    m=match(r"("+ATOM+r") (?:ya )?no (?:tiene|lleva|posee) ("+ARG+r")",t)
    if m:return Event("deny",m[2],OWNER,m[1])
    m=match(r"("+ATOM+r") (no )?(?:le )?(?:da|dio|entrega|entreg[oó]|pasa|pas[oó]|regala|regal[oó]|cede|cedi[oó]|presta|prest[oó]) ("+ARG+r") a ("+ATOM+r")",t)
    if m:return Event("skip" if m[2] else "transfer",m[3],OWNER,m[4],m[1])
    m=match(r"("+ATOM+r") (?:recibe|recibi[oó]) ("+ARG+r") de ("+ATOM+r")",t)
    if m:return Event("transfer",m[2],OWNER,m[1],m[3])
    m=match(r"("+ATOM+r") ("+ATOM+r") ("+ARG+r")",t)
    if m:
        actor,verb,obj=m.groups()
        if key(actor) in ("no","yo","se","esto","ella","el","me","que","como","hay","cuando","donde","quien","todos","alguien","nadie","aqui","es","") or key(verb) in ("no","es","era","se","ha","le","son","esta","vive","lo","sera","fue","cree","dijo","tendra"):
            raise ValueError("No pude interpretar una acción verificable.")
        ops=bank.actions.get(key(verb),MODES)
        if len(ops)!=1:
            if not match(r"(?:el|la|un|una) "+ARG,obj):raise ValueError("No identifico esa construcción.")
            return actor,verb,obj
        if ops[0]=="drop":return Event("drop",obj,OWNER,NOBODY,actor)
        if ops[0]=="skip":return Event("skip",obj,OWNER,actor)
        return Event(mode,obj,OWNER,actor)
    raise ValueError("No reconozco la afirmación. No la he registrado.")


class Session:
    def __init__(self):
        self.world=View()
        self.bank=base_lexicon()
        self.pending=None
        self.history=[]

    def dump(self):
        return dict(version="0.7",history=self.history.copy())

    @classmethod
    def load(cls,record):
        if record.get("version")!="0.7":raise ValueError("Versión no reconocida.")
        s=cls()
        for t in record["history"]:
            old=len(s.history)
            s.say(t)
            if len(s.history)!=old+1:raise ValueError("Sesión incompleta o incompatible.")
        return s

    def say(self,raw):
        raw=raw.strip()
        if not raw or len(raw)>500 or len(raw.split())>60:
            return reply("sin evidencia",reason="Admite una intervención de hasta 60 palabras y 500 caracteres.")
        try:
            ans,record=self._step(raw)
            if record:self.history.append(raw)
            return ans
        except ValueError as err:
            return reply("sin evidencia",reason=str(err))

    def read(self,q):
        parsed=parse_q(q,self.bank)
        if not self.pending:return self.world.ask(*parsed)
        outcomes=[]
        p=self.pending
        for op in p["ops"]:
            if op=="skip": view=self.world
            else:
                new=p["actor"] if op=="take" else NOBODY
                view,_=self.world.advance(Event("set",p["obj"],OWNER,new),p["line"],False)
            row=view.ask(*parsed)
            outcomes.append(row)
        if all(z["estado"]=="respuesta" and z["respuesta"]==outcomes[0]["respuesta"] for z in outcomes):
            r=outcomes[0]
            r["motivo"]="Las interpretaciones candidatas coinciden."
            r["evidencia"]=[z for z in r["evidencia"] if z["turno"]<=self.world.turn]
            return r
        return self.clarify()

    def clarify(self):
        p=self.pending
        return reply("aclaración",reason=p["question"],opciones=p["choices"],pendiente=p["line"])

    def _step(self,t):
        if t.casefold()=="/cancelar":
            self.pending=None
            return reply("cancelado",reason="Se descarta la acción pendiente."),True
        if self.pending:
            if "?" in t or "¿" in t:return self.read(t),False
            p=self.pending
            # A later observation about the same object also supplies supervision.
            # Use the actual before-state, never the artificial clarification scene.
            if len(t.split())>1:
                observed=parse_event(t,self.bank)
                old=self.world.ask(p["obj"],OWNER)["respuesta"]
                if old and isinstance(observed,Event) and observed.attr==OWNER and observed.mode=="set" and key(observed.entity)==key(p["obj"]):
                    candidates=consistent(p["ops"],p["actor"],old,observed.value)
                    if not candidates:
                        raise ValueError("Ningún efecto explica la observación. Descarta la hipótesis con /cancelar.")
                    self.bank.observe(p["verb"],p["actor"],old,observed.value)
                    self.world.advance(observed,p["line"]+" → "+t)
                    self.pending=None
                    return reply("aprendido" if len(candidates)==1 else "evidencia parcial",
                                 reason=f"Comparé el estado anterior y el observado. Quedan {len(candidates)} efectos compatibles."),True
                return self.clarify(),False
            option=key(t)
            if option not in map(key,p["choices"]):return self.clarify(),False
            idx=list(map(key,p["choices"])).index(option)
            op=p["ops"][idx]
            action=Event("skip" if op=="skip" else "set",p["obj"],OWNER,
                         p["actor"] if op=="take" else NOBODY)
            self.world.advance(action,p["line"]+" [aclarado como "+p["choices"][idx]+"]")
            self.bank.observe(p["verb"],p["actor"],p["control"],option)
            self.pending=None
            return reply("aprendido",reason=f"Aprendí el efecto de «{p['verb']}» en este contexto y apliqué la frase pendiente."),True
        if t.casefold().startswith("/enseñar "):
            parts=[a.strip() for a in t.split(" ",1)[1].split("|")]
            if len(parts)!=6:raise ValueError("Se requieren dos ejemplos separados por barras verticales.")
            attr=self.bank.teach([parts[:3],parts[3:]])
            return reply("aprendido",reason="Nueva relación inducida para «"+attr+"». Los ejemplos no se incorporan como hechos."),True
        m=match(r"(?:¿?qu[eé] pasar[ií]a )?si (.+?),\s*(¿?.+\?)",t)
        if m:
            e=parse_event(m[1],self.bank)
            if not isinstance(e,Event):raise ValueError("No conozco el efecto necesario para simularlo.")
            view,_=self.world.advance(e,"Hipótesis · "+m[1],False)
            ans=view.ask(*parse_q(m[2],self.bank))
            ans["hipótesis"]=True
            return ans,False
        if "?" in t or "¿" in t or re.match(r"^(?:d[oó]nde|qui[eé]n|c[oó]mo|en qu[eé]|de qu[eé]|cu[aá]l)\b",t,re.I):
            return self.read(t),False
        if t.casefold().startswith("si "):raise ValueError("Añade una pregunta después de la hipótesis.")
        event=parse_event(t,self.bank)
        if not isinstance(event,Event):
            actor,verb,obj=event
            control="Luz" if key(actor)!="luz" else "Sol"
            if key(actor) in (key(NOBODY),""):raise ValueError("Se requiere una persona identificable.")
            ops=self.bank.actions.get(key(verb),MODES)
            options=[actor if op=="take" else NOBODY if op=="drop" else control for op in ops]
            self.pending=dict(ops=ops,actor=actor,verb=verb,obj=obj,line=t,control=control,
                              choices=options,question=f"Para aprender «{verb}», imagina que {control} tiene {obj}. Si {actor} {verb} {obj}, ¿quién lo tendría después? Responde con un nombre, «nadie» o /cancelar.")
            return self.clarify(),True
        _,status=self.world.advance(event,t)
        answer=self.world.ask(event.entity,event.attr)
        if status=="conflicto":
            return answer,True
        return reply(status,reason="Hecho incorporado." if status=="registrado" else "Se conserva el estado previo.",
                     turno=self.world.turn),True

