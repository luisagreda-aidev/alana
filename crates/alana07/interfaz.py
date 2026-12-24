"""Document guard, evidence formatting, and a local ALANA console."""
import json, re
from pathlib import Path
from lector import Reader,norm
from sesion import Session,reply
from mundo import OWNER,LOC,NAME,COLOR
from functools import lru_cache

@lru_cache(maxsize=1)
def reader():
    return Reader()


def document(passage,question):
    if not passage.strip() or not question.strip() or len(passage)>16000 or len(question)>500:
        raise ValueError("Escribe un pasaje de hasta 16.000 caracteres y una pregunta de hasta 500.")
    obs=reader().score(passage,question)
    q=norm(question)
    when=re.search(r"\b(cuando|que dia|que fecha|que ano|que mes|que siglo|que hora)\b",q)
    time=re.search(r"\b(hoy|ayer|manana|[0-9]+|lunes|martes|miercoles|jueves|viernes|sabado|domingo|enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre|siglo|durante|tras|despues|antes|noche|tarde|alba|mediodia|horas?)\b",norm(obs["answer"]))
    ok=obs["accept"] and (not when or bool(time))
    msg=("Fragmento sugerido. Comprueba la cita antes de incorporarlo a tu memoria." if ok
         else "La propuesta no contiene una referencia temporal reconocible." if when and not time
         else "La evidencia del texto no alcanza el umbral del lector.")
    return reply("propuesta" if ok else "sin evidencia",obs['answer'] if ok else None,
                 [{"turno":"texto","texto":obs["sentence"]}] if ok else [],msg,
                 score=obs["confidence"],umbral=reader().cut)


def recent(s):
    keys=[]
    # Only a bounded suffix of the display index. Never enumerate the entire record.
    for cell in reversed(s.world.cells):
        if len(cell)==2:keys.append(cell)
        if len(keys)==10:break
    return [{"entidad":a,"relación":b,"valor":" / ".join(s.world.cells[(a,b)].values),
             "fuente":s.world.cells[(a,b)].evidence[-1]} for a,b in keys]


def console():
    s=Session()
    print("ALANA 0.7   ·   /salir   /guardar archivo.json   /abrir archivo.json   /hechos")
    while True:
        try:line=input("Tú > ").strip()
        except (EOFError,KeyboardInterrupt):break
        if line=="/salir":break
        try:
            if line.startswith("/guardar "):
                with Path(line[9:]).open("x",encoding="utf8") as f:
                    json.dump(s.dump(),f,ensure_ascii=False,indent=2)
                print("Guardado.");continue
            if line.startswith("/abrir "):
                s=Session.load(json.loads(Path(line[7:]).read_text(encoding="utf8")))
                print("Memoria cargada.");continue
            if line=="/hechos":
                print(json.dumps(recent(s),ensure_ascii=False,indent=2));continue
            if line.startswith("/texto "):
                p,q=line[7:].rsplit("|",1)
                r=document(p,q)
            else:r=s.say(line)
            print("ALANA ·",r["estado"],"·",r["respuesta"] or r["motivo"])
            if r.get("opciones"):print("   "," / ".join(r["opciones"]))
            for f in r["evidencia"]:print("   ",f["turno"],f["texto"])
        except (ValueError,OSError,KeyError) as e:print(str(e))

if __name__=="__main__":console()

