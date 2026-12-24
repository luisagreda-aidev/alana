"""Offline CLI for ALANA 0.3 (Python standard library only, autonomous topology).
Example:
  python -B consultar03.py --traza "en _ plaza de" "que _ virus necesitan" "de _ 50 nombres"
"""
import argparse
from alana import ARTICLES
from alana03 import Alana03, UNIT, schema_name
from consultar import parse


def main():
    parser = argparse.ArgumentParser(
        description="Restaurar un artículo definido en español con ALANA 0.3 (topología descubierta sin pesos)."
    )
    parser.add_argument(
        "frase",
        nargs="*",
        default=["en _ plaza de", "que _ millones de", "que _ virus necesitan", "de _ 50 nombres"],
    )
    parser.add_argument(
        "--traza",
        action="store_true",
        help="Mostrar las compuertas discretas del primer circuito para el artículo elegido.",
    )
    parser.add_argument(
        "--topologia",
        action="store_true",
        help="Mostrar las conexiones descubiertas y podadas de forma autónoma.",
    )
    args = parser.parse_args()
    net = Alana03.load()
    if args.topologia:
        print(f"Topología descubierta ({len(net.topology)} ranuras):", ", ".join(schema_name(s) for s in net.topology))
        print()
    for sentence in args.frase:
        try:
            window = parse(sentence)
        except ValueError as err:
            parser.error(str(err))
        dec = net.infer(window)
        print(sentence)
        ranked = ", ".join(f"{ARTICLES[i]}={dec.scores[i] / UNIT:.3f}" for i in range(4))
        print(f"  Confianza por candidato → {ranked}")
        print(f"  Decisión ALANA 0.3      → {ARTICLES[dec.label]} (margen {dec.trust / UNIT:.4f})")
        if args.traza:
            path = net.explain(window, dec.label)
            print("  Compuertas (circuito 0):")
            for feat, val, op, cut in path:
                print(f"    {feat} = {val} {op} {cut}")


if __name__ == "__main__":
    main()
