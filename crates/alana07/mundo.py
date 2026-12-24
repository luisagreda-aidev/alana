"""ALANA 0.7: event store, live links, bounded hypothetical overlays."""
from dataclasses import dataclass
import re, unicodedata
from collections import defaultdict

LOC, OWNER, NAME, COLOR = "ubicación", "titular", "nombre", "color"
CAP=16
UNKNOWN="?"
NOBODY="nadie"


def key(s):
    s=" ".join(s.strip().strip("¿?¡!. ").casefold().split())
    s="".join(c for c in unicodedata.normalize("NFD",s) if not unicodedata.combining(c))
    return re.sub(r"^(?:el|la|los|las|un|una|al) ","",s)


def words(s):
    return " ".join(s.strip().strip("¿?¡!. ").split())


def distinct(values):
    return tuple({key(x):x for x in values}.values())


@dataclass(frozen=True)
class Fact:
    values:tuple
    evidence:tuple
    note:str="declarado"


@dataclass(frozen=True)
class Event:
    mode:str
    entity:str
    attr:str
    value:str
    sender:str=""


def merge(*groups):
    return tuple(dict.fromkeys(i for g in groups for i in g))[-6:]


class View:
    """Cells point to immutable facts. A transaction reads through to one parent."""
    def __init__(self,parent=None):
        self.parent=parent
        self.cells={}
        self.follow={}
        self.lines={}
        self.turn=parent.turn if parent else 0
        self.touched=0

    def fetch(self,k):
        self.touched+=1
        return self.cells.get(k) if k in self.cells else (self.parent.cells.get(k) if self.parent else None)

    def source(self,n):
        return self.lines.get(n) or (self.parent.lines.get(n) if self.parent else None)

    def carriers(self,person):
        k=key(person)
        if k in self.follow:return dict(self.follow[k])
        return dict(self.parent.follow.get(k,{})) if self.parent else {}

    def remember(self,subject,attr,fact):
        name=key(subject)
        slot=(name,attr)
        old=self.fetch(slot)
        if not self.fetch(slot+("first",)):
            self.cells[slot+("first",)]=fact
        if old and old.values!=fact.values:
            self.cells[slot+("previous",)]=old
            if len(fact.values)==1:
                self.cells[slot+("before",key(fact.values[0]))]=old
        self.cells[slot]=fact

    def follow_change(self,obj,old,new):
        for name in (old.values if old else ()):
            group=self.carriers(name)
            group.pop(key(obj),None)
            self.follow[key(name)]=group
        for name in new.values:
            if name in (NOBODY,UNKNOWN):continue
            group=self.carriers(name)
            if key(obj) not in group and len(group)>=CAP:
                raise ValueError("Capacidad de seguimiento agotada. No se aplicó la operación.")
            group[key(obj)]=obj
            self.follow[key(name)]=group

    def _change(self,e,source):
        self.turn+=1
        n=self.turn
        self.lines[n]=source
        s,a,v=e.entity,e.attr,e.value
        old=self.fetch((key(s),a))
        if e.mode=="skip":
            return "sin cambio"
        if e.mode=="deny":
            if not old or key(v) not in map(key,old.values):
                return "sin afirmación que retirar"
            vals=tuple(x for x in old.values if key(x)!=key(v)) or (UNKNOWN,)
            f=Fact(vals,merge(old.evidence,(n,)),"revocación")
        elif e.mode=="drop":
            if not old or len(old.values)!=1 or key(old.values[0])!=key(e.sender):
                raise ValueError("No consta que esa persona tenga el objeto. Falta aclararlo.")
            f=Fact((NOBODY,),merge(old.evidence,(n,)),"objeto depositado")
        elif e.mode=="transfer" and old and tuple(map(key,old.values))!=(key(e.sender),):
            if old.values!=(UNKNOWN,):
                raise ValueError("Conflicto de origen. La persona que entrega el objeto no es su titular confirmado.")
            f=Fact((v,),(n,),"traspaso declarado")
        elif old and (e.mode=="parallel" or (a==NAME and e.mode!="correct")) and old.values!=(UNKNOWN,):
            vals=distinct(old.values+(v,))
            if len(vals)>4:raise ValueError("Demasiadas versiones incompatibles. Aclara el dato.")
            f=Fact(vals,merge(old.evidence,(n,)),"afirmaciones simultáneas")
        else:
            refs=merge(old.evidence,(n,)) if old and e.mode=="transfer" else (n,)
            f=Fact((v,),refs,"corrección" if e.mode=="correct" else "declarado")
        self.remember(s,a,f)
        if a==OWNER:
            self.follow_change(s,old,f)
            if f.values==(NOBODY,):
                prior=self.fetch((key(s),LOC))
                if prior:self.remember(s,LOC,Fact(prior.values,merge(prior.evidence,(n,)),"último lugar al soltar"))
            else:
                dest=self.fetch((key(f.values[0]),LOC)) if len(f.values)==1 and f.values!=(UNKNOWN,) else None
                self.remember(s,LOC,Fact(dest.values if dest else (UNKNOWN,),
                        merge(f.evidence,dest.evidence if dest else ()),"lugar del titular"))
        if a==LOC:
            current=self.fetch((key(s),OWNER))
            if current and current.values not in ((NOBODY,),(UNKNOWN,)):
                raise ValueError("El objeto tiene un titular. Antes de ubicarlo por separado, aclara si lo soltó.")
            for obj in self.carriers(s).values():
                link=self.fetch((key(obj),OWNER))
                if link and len(link.values)==1:
                    self.remember(obj,LOC,Fact(f.values,merge(link.evidence,f.evidence),"sigue al titular"))
        return "conflicto" if len(f.values)>1 else "registrado"

    def advance(self,e,source,commit=True):
        if self.parent:raise ValueError("Una sola capa de escenario.")
        txn=View(self)
        status=txn._change(e,source)
        if not commit:return txn,status
        self.cells.update(txn.cells);self.follow.update(txn.follow)
        self.lines.update(txn.lines);self.turn=txn.turn
        return self,status

    def ask(self,subject,attr,when=()):
        fact=self.fetch((key(subject),attr)+when)
        if not fact:
            return reply("sin evidencia",None,reason="No hay un hecho que respalde esa consulta.")
        ev=[dict(turno=i,texto=self.source(i)) for i in fact.evidence]
        if len(fact.values)>1:
            return reply("conflicto",None,ev,"Hay datos incompatibles. ¿Cuál sigue vigente?",opciones=list(fact.values))
        if fact.values==(UNKNOWN,):
            return reply("sin evidencia",None,ev,"El dato falta o quedó revocado.")
        return reply("respuesta",fact.values[0],ev,fact.note)


def reply(status,answer=None,evidence=None,reason="",**extra):
    return dict(estado=status,respuesta=answer,evidencia=evidence or [],motivo=reason,**extra)

