"""Generate standalone interactive explorer ALANA_04_05.html from locked resultados/v04 JSON artifacts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V04 = ROOT / "resultados" / "v04"


def main():
    m04 = json.loads((V04 / "metricas04.json").read_text(encoding="utf-8"))
    m05 = json.loads((V04 / "metricas05_lm.json").read_text(encoding="utf-8"))
    oracle = json.loads((V04 / "oraculo04.json").read_text(encoding="utf-8"))
    gens = json.loads((V04 / "generaciones05.json").read_text(encoding="utf-8"))
    payload = {
        "m04": m04,
        "m05": m05,
        "oracle": oracle,
        "gens": gens,
    }
    tpl = (ROOT / "panel04.template").read_text(encoding="utf-8")
    html = tpl.replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    out = ROOT / "ALANA_04_05.html"
    out.write_text(html, encoding="utf-8")
    print(f"OK: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
