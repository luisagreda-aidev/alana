"""Build the standalone HTML explorer from the trained model and exam records."""
from alana import ARTICLES, branches, first, majority, decode
from consultar import model, parse
from corpus import ROOT
import json
import csv

CASES = [
    ("gsd", "es-test-001-s165:21", "que _ millones de", "Evita un error", "Al retirar el bloque 19, «las» cambia a «los». La regla de estabilidad evita aquí un error."),
    ("gsd", "es-dev-003-s414:18", "en _ plaza de", "Conserva un acierto", "Hay cambios en ramas internas. El circuito conserva «la» en las 29 retiradas."),
    ("ancora", "3LB-CAST-dc10-1-s10:4", "que _ virus necesitan", "Se equivoca con firmeza", "«Virus» admite ambos números. Tres ramas sugieren singular y la del contexto derecho no reconoce la pista plural de «necesitan». La estabilidad no garantiza verdad."),
    ("gsd", "es-dev-003-s450:18", "de _ califa le", "Pierde un acierto", "La predicción inicial coincide con el texto. Retirar el bloque 13 la cambia. Abstenerse también tiene un coste."),
]


def export():
    net,ids = model()
    examples = []
    for ds, item, phrase, title, note in CASES:
        with (ROOT/"resultados"/(ds+".csv")).open(encoding="utf8") as f:
            record = next(x for x in csv.DictReader(f) if x["item"]==item)
        x = parse(phrase)
        p = net.fire(x)[0]
        states = []
        for idx in [None]+list(range(29)):
            groups = []
            for group in branches(x):
                groups.append([first(*(net.ram[k][bit].read(idx) if k in net.ram else None for k in group))
                               for bit in range(2)])
            out = decode(*(first(c[0],majority(*c[1:])) for c in zip(*groups)))
            assert out == p.at(idx)
            states.append([groups,ARTICLES[out] if out is not None else "—"])
        examples.append(dict(title=title,phrase=phrase,reason=note,item=item,corpus=ds,target=record["target"],
                             states=states,choices=[i+1 for i in sorted(p.delta)]))
    return examples


if __name__=="__main__":
    html=(ROOT/"panel.template").read_text(encoding="utf8")
    (ROOT/"ALANA.html").write_text(html.replace("__CASES__",json.dumps(export(),ensure_ascii=False)),encoding="utf8")
