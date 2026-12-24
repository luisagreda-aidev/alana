"""Build the standalone interactive ALANA_02.html explorer from locked exam records."""
import csv
import json
from alana import ARTICLES
from alana02 import Alana02, OUT, ROOT, evidence, fire

SPLIT_LABELS = {
    "gsd": "GSD test (regresión)",
    "ancora": "AnCora test (regresión)",
    "pud": "PUD test (reservado)",
    "ancora_dev": "AnCora dev (reservado)",
}


def load_csv(name):
    with (OUT / f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def build_case(net, split_name, row, title, note):
    x = (row["prev"], row["word"], row["nxt"])
    phrase = f"{row['prev']} _ {row['word']} {row['nxt']}"
    y_idx = ARTICLES.index(row["alana02_pred"])
    ev = evidence(net.memory.read(x))[y_idx]
    paths = []
    for t in net.trees[:5]:
        p = []
        fire(t, ev, p)
        paths.append(p)
    return dict(
        title=title,
        split_label=SPLIT_LABELS[split_name],
        item=row["item"],
        phrase=phrase,
        target=row["target"],
        alana02_pred=row["alana02_pred"],
        initial_lookup=row["initial_lookup"],
        perceptron_pred=row["perceptron_pred"],
        alana01_pred=row["alana01_pred"],
        override=row["override"] == "1",
        trust=int(row["alana02_trust"]),
        scores=[int(row["score_el"]), int(row["score_la"]), int(row["score_los"]), int(row["score_las"])],
        note=note,
        paths=paths,
    )


def pick_cases(net):
    csvs = {s: load_csv(s) for s in ("gsd", "ancora", "pud", "ancora_dev")}
    picked = []

    # 1. Learned distrust fixing lexical gender-invariant adjective (GSD test, selected)
    r_marcas = next((r for r in csvs["gsd"] if r["item"] == "es-test-001-s208:4"), None)
    if r_marcas:
        picked.append(build_case(
            net, "gsd", r_marcas, "Desconfía de «principales»",
            "La asociación léxica inicial memoriza «principales» con «los». "
            "ALANA 0.2 detecta la pista femenina de «marcas» en la rama derecha, "
            "desconfía de la memoria léxica y corrige con acierto a «las»."
        ))

    # 2. Held-out PUD override fixing BOTH initial lookup AND Perceptron
    pud_beat = [
        r for r in csvs["pud"]
        if r["override"] == "1" and r["alana02_pred"] == r["target"]
        and r["perceptron_pred"] != r["target"]
    ]
    pud_beat.sort(key=lambda r: -int(r["alana02_trust"]))
    if pud_beat:
        r = pud_beat[0]
        picked.append(build_case(
            net, "pud", r, "Reservado PUD: supera al perceptrón",
            f"Corpus reservado PUD (nunca visto en desarrollo). La asociación inicial proponía «{r['initial_lookup']}» "
            f"y el perceptrón «{r['perceptron_pred']}» (ambos erróneos). ALANA 0.2 corrige hacia «{r['alana02_pred']}» "
            f"y además asigna un margen moderado ({int(r['alana02_trust'])/1e6:.3f}) ante la ambigüedad del numeral."
        ))

    # 3. Held-out AnCora dev: ALANA 0.2 abstains where Perceptron commits an error inside quota
    abst_win = [
        r for r in csvs["ancora_dev"]
        if r["alana02_selected"] == "0" and r["perceptron_selected"] == "1"
        and r["perceptron_pred"] != r["target"]
    ]
    abst_win.sort(key=lambda r: int(r["alana02_trust"]))
    if abst_win:
        r = abst_win[0]
        picked.append(build_case(
            net, "ancora_dev", r, "Abstención útil (AnCora dev)",
            f"Corpus reservado AnCora dev. El perceptrón emite «{r['perceptron_pred']}» (error) dentro de su cuota, "
            f"mientras ALANA 0.2 detecta empate casi exacto (margen {int(r['alana02_trust'])/1e6:.3f}) y se abstiene."
        ))

    # 4. ALANA 0.1's iconic stubborn error: "que _ virus necesitan"
    virus = next((r for r in csvs["ancora"] if r["item"] == "3LB-CAST-dc10-1-s10:4"), None)
    if virus:
        picked.append(build_case(
            net, "ancora", virus, "Límite heredado: «virus»",
            "Caso clásico de ALANA 0.1. Tanto ALANA 0.1, ALANA 0.2 como el perceptrón predicen «el» (texto real «los»). "
            "«virus» aparece en 3 bloques de GSD train siempre en singular y el par derecho («rus», «tan») nunca se observó: "
            "señala el límite de las claves fijas para ALANA 0.3."
        ))

    # 5. Honest high-trust error remaining in held-out PUD
    hard_err = [
        r for r in csvs["pud"]
        if r["alana02_selected"] == "1" and r["alana02_pred"] != r["target"]
    ]
    hard_err.sort(key=lambda r: -int(r["alana02_trust"]))
    if hard_err:
        r = hard_err[0]
        picked.append(build_case(
            net, "pud", r, "Error con confianza alta",
            f"Límite honesto en PUD: ALANA 0.2 confió con margen alto en «{r['alana02_pred']}», "
            f"pero el texto real llevaba «{r['target']}». La confianza discreta reduce el riesgo, no certifica verdad."
        ))

    return picked


def main():
    metrics = json.loads((OUT / "metricas02.json").read_text(encoding="utf8"))
    net = Alana02.load(OUT / "alana02.json.gz")
    reg = metrics["combined"]["regression_gsd_ancora"]
    conf = metrics["combined"]["confirmation_pud_ancora_dev"]

    hero = [
        dict(value=f"{reg['alana02_errors']} vs {reg['perceptron_errors']}",
             label=f"errores en regresión ({reg['answered']:,} resp.)".replace(",", ".")),
        dict(value=f"{conf['alana02_errors']} vs {conf['perceptron_errors']}",
             label=f"errores en reservados ({conf['answered']:,} resp.)".replace(",", ".")),
        dict(value=f"{metrics['lock']['artifacts']['alana02.json.gz']['bytes'] / 1024:.0f} KiB",
             label="modelo comprimido sin pesos ni floats"),
        dict(value="16 + 0",
             label="teoremas Lean 4 y discrepancias LOBO"),
    ]

    splits_ui = []
    table_rows = []
    for key in ("gsd", "ancora", "pud", "ancora_dev"):
        sp = metrics["splits"][key]
        bs = sp["bootstrap_sentences"]
        bd = sp["bootstrap_documents"]
        ci_note = (
            f"A cobertura objetivo ({sp['k_target']:,}/{sp['meta']['samples']:,}): "
            f"ventaja {sp['diff_pp_vs_perceptron']:+.2f} pp, "
            f"IC 95 % oraciones [{bs['diff_pp_ci95'][0]:+.2f}, {bs['diff_pp_ci95'][1]:+.2f}] pp"
        ).replace(",", ".")
        if bd:
            ci_note += f", IC 95 % documentos [{bd['diff_pp_ci95'][0]:+.2f}, {bd['diff_pp_ci95'][1]:+.2f}] pp."
        else:
            ci_note += "."
        splits_ui.append(dict(key=key, label=SPLIT_LABELS[key], curves=sp["curves"], ci_note=ci_note))
        table_rows.append(dict(
            corpus=SPLIT_LABELS[key],
            answered=f"{sp['k_target']:,} / {sp['meta']['samples']:,}".replace(",", "."),
            alana02=f"{sp['target']['alana02']['errors']} ({sp['target']['alana02']['risk']*100:.2f} %)",
            perceptron=f"{sp['target']['perceptron']['errors']} ({sp['target']['perceptron']['risk']*100:.2f} %)",
            nolobo=f"{sp['target']['alana02_nolobo']['errors']} ({sp['target']['alana02_nolobo']['risk']*100:.2f} %)",
            diff=f"{sp['diff_pp_vs_perceptron']:+.2f} pp",
            ci=f"[{bs['diff_pp_ci95'][0]:+.2f}, {bs['diff_pp_ci95'][1]:+.2f}]",
        ))

    for label, comb in [("Suma regresión (GSD + AnCora)", reg), ("Suma reservados (PUD + AnCora dev)", conf)]:
        bs = comb["bootstrap_sentences_pooled"]
        table_rows.append(dict(
            corpus=label,
            answered=f"{comb['answered']:,} / {comb['n']:,}".replace(",", "."),
            alana02=f"{comb['alana02_errors']} ({comb['alana02_risk']*100:.2f} %)",
            perceptron=f"{comb['perceptron_errors']} ({comb['perceptron_risk']*100:.2f} %)",
            nolobo="—",
            diff=f"{comb['diff_pp']:+.2f} pp",
            ci=f"[{bs['diff_pp_ci95'][0]:+.2f}, {bs['diff_pp_ci95'][1]:+.2f}]",
        ))

    payload = dict(hero=hero, cases=pick_cases(net), splits=splits_ui, table=table_rows)
    tpl = (ROOT / "panel02.template").read_text(encoding="utf8")
    (ROOT / "ALANA_02.html").write_text(
        tpl.replace("__DATA__", json.dumps(payload, ensure_ascii=False)),
        encoding="utf8",
    )
    print(f"Generated {ROOT / 'ALANA_02.html'}", flush=True)


if __name__ == "__main__":
    main()
