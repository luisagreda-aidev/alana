"""Run an offline query, e.g. python consultar.py "que _ virus necesitan"."""
import argparse
import gzip
import json
from pathlib import Path
from alana import Alana, ARTICLES


def model():
    data = json.loads(gzip.decompress((Path(__file__).parent / "resultados/alana.json.gz").read_bytes()))
    if data["version"] != "0.1":
        raise ValueError("Versión de modelo desconocida")
    return Alana.restore(data["ram"]), {v:k for k,v in data["sources"].items()}


def value(y):
    return "indeterminada" if y is None else ARTICLES[y]


def parse(sentence):
    words = sentence.casefold().split()
    if words.count("_") != 1:
        raise ValueError("Se requiere exactamente un espacio en blanco marcado con _")
    i = words.index("_")
    padded = ["<bos>"] + words + ["<eos>", "<eos>"]
    return padded[i], padded[i+2], padded[i+3]


def main():
    p = argparse.ArgumentParser(description="Restaurar un artículo definido en español. Separa la puntuación con espacios.")
    p.add_argument("frase", nargs="*", default=["en _ plaza de", "que _ millones de", "que _ virus necesitan"])
    args = p.parse_args()
    m, groups = model()
    for sentence in args.frase:
        try:
            window = parse(sentence)
        except ValueError as e:
            p.error(str(e))
        pulse, _ = m.fire(window)
        print(sentence)
        print("  Predicción inicial →", value(pulse.base))
        for source, alt in sorted(pulse.delta.items()):
            print("  Sin", groups[source], "→", value(alt))
        print("  Decisión →", value(pulse.stable) if pulse.stable is not None else "abstención")


if __name__ == "__main__":
    main()
