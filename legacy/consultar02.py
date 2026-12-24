"""Offline CLI for ALANA 0.2 (Python standard library only, no weights).
Example:
  python -B consultar02.py "en _ plaza de" "que _ millones de" "que _ virus necesitan"
"""
import argparse
from alana import ARTICLES
from alana02 import Alana02, UNIT
from consultar import parse


def main():
    parser = argparse.ArgumentParser(
        description="Restaurar un artículo definido en español con ALANA 0.2 (circuitos discretos de confianza)."
    )
    parser.add_argument(
        "frase",
        nargs="*",
        default=["en _ plaza de", "que _ millones de", "que _ virus necesitan"],
    )
    parser.add_argument(
        "--traza",
        action="store_true",
        help="Mostrar las compuertas discretas del primer circuito para el artículo elegido.",
    )
    args = parser.parse_args()
    net = Alana02.load()
    for sentence in args.frase:
        try:
            window = parse(sentence)
        except ValueError as err:
            parser.error(str(err))
        dec = net.infer(window)
        print(sentence)
        print(f"  Asociación léxica inicial → {ARTICLES[dec.initial]} (fuerza {dec.strength / UNIT:.3f})")
        ranked = ", ".join(f"{ARTICLES[i]}={dec.scores[i] / UNIT:.3f}" for i in range(4))
        print(f"  Confianza por candidato   → {ranked}")
        override = " [DESCONFÍA Y CORRIGE]" if dec.label != dec.initial else ""
        print(f"  Decisión ALANA 0.2        → {ARTICLES[dec.label]} (confianza {dec.trust / UNIT:.4f}){override}")
        if args.traza:
            path = net.explain(window, dec.label)
            print("  Compuertas (circuito 0):")
            for feat, val, op, cut in path:
                print(f"    {feat} = {val} {op} {cut}")


if __name__ == "__main__":
    main()
