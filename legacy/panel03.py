"""Build standalone interactive ALANA_03.html explorer from locked ALANA 0.3 records."""
import csv
import json
from alana import ARTICLES
from alana03 import Alana03, OUT, ROOT, evidence, fire, legacy_v02_topology, schema_name

SPLIT_LABELS = {
    "gsd": "GSD test (regresión)",
    "ancora": "AnCora test (regresión)",
    "pud": "PUD test (regresión)",
    "ancora_dev": "AnCora dev (regresión)",
    "coser": "COSER hablado (ciego)",
    "ancora_train": "AnCora 250 docs (ciego)",
}


def load_csv(name):
    with (OUT / f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def build_case(net, split_name, row, title, note):
    x = (row["prev"], row["word"], row["nxt"])
    phrase = f"{row['prev']} _ {row['word']} {row['nxt']}"
    y_idx = ARTICLES.index(row["alana03_pred"])
    ev = evidence(list(net.memory.read(x)))[y_idx]
    paths = []
    for t in net.trees[:5]:
        p = []
        fire(t, ev, net.names, p)
        paths.append(p)
    return dict(
        title=title,
        split_label=SPLIT_LABELS[split_name],
        item=row["item"],
        phrase=phrase,
        target=row["target"],
        alana03_pred=row["alana03_pred"],
        alana02_pred=row["alana02_pred"],
        perc_matched_pred=row["perc_matched_pred"],
        trust=int(row["alana03_trust"]),
        scores=[int(row["score_el"]), int(row["score_la"]), int(row["score_los"]), int(row["score_las"])],
        note=note,
        paths=paths,
    )


def pick_cases(net):
    csvs = {s: load_csv(s) for s in ("gsd", "ancora", "pud", "ancora_dev", "coser", "ancora_train")}
    picked = []

    # 1. Iconic case from 0.1/0.2: "que _ virus necesitan"
    virus = next((r for r in csvs["ancora"] if r["item"] == "3LB-CAST-dc10-1-s10:4"), None)
    if virus:
        if virus["alana03_pred"] == virus["target"]:
            note = (
                "En ALANA 0.1 y 0.2 (y en el perceptrón de 12 claves) la red fallaba con «el». "
                "Gracias a las conexiones descubiertas de forma autónoma sobre la palabra derecha, "
                f"ALANA 0.3 corrige hacia «{virus['alana03_pred']}»."
            )
        elif virus["alana03_selected"] == "0":
            note = (
                "En 0.1 y 0.2 la red emitía «el» con alta confianza. Con las nuevas conexiones descubiertas, "
                f"ALANA 0.3 detecta contradicción (margen {int(virus['alana03_trust'])/1e6:.3f}) y se abstiene."
            )
        else:
            note = (
                f"Caso clásico heredado de 0.1: ALANA 0.3 predice «{virus['alana03_pred']}» "
                f"(margen {int(virus['alana03_trust'])/1e6:.3f}) frente al oro «{virus['target']}»."
            )
        picked.append(build_case(net, "ancora", virus, "Caso clásico: «virus»", note))

    # 2. Blind spoken COSER case (alphabetic word) where ALANA 0.3 beats ALANA 0.2 or Matched Perceptron
    coser_win = [
        r for r in csvs["coser"]
        if r["word"].isalpha() and r["alana03_pred"] == r["target"]
        and (r["alana02_pred"] != r["target"] or r["perc_matched_pred"] != r["target"])
    ]
    coser_win.sort(key=lambda r: (r["alana02_pred"] != r["target"] and r["perc_matched_pred"] != r["target"], int(r["alana03_trust"])), reverse=True)
    if coser_win:
        r = coser_win[0]
        picked.append(build_case(
            net, "coser", r, "COSER hablado (ciego)",
            f"Español rural hablado (corpus ciego). ALANA 0.3 acierta «{r['alana03_pred']}» "
            f"(ALANA 0.2: «{r['alana02_pred']}», Perceptrón igualado: «{r['perc_matched_pred']}»)."
        ))

    # 3. Blind AnCora train case where ALANA 0.3 fixes BOTH ALANA 0.2 AND Matched Perceptron
    at_win = [
        r for r in csvs["ancora_train"]
        if r["word"].isalpha() and r["alana03_pred"] == r["target"]
        and r["alana02_pred"] != r["target"] and r["perc_matched_pred"] != r["target"]
    ]
    at_win.sort(key=lambda r: (r["alana03_selected"] == "1", int(r["alana03_trust"])), reverse=True)
    if at_win:
        r = at_win[0]
        picked.append(build_case(
            net, "ancora_train", r, "Ciego: supera 0.2 y Perc.",
            f"Corpus ciego AnCora (250 docs). Tanto ALANA 0.2 («{r['alana02_pred']}») como el perceptrón "
            f"con las mismas claves («{r['perc_matched_pred']}») fallan; ALANA 0.3 acierta «{r['alana03_pred']}»."
        ))

    # 4. Unseen next word fixed by ALANA 0.3 on blind AnCora train
    unseen_win = [
        r for r in csvs["ancora_train"]
        if r["unseen_next"] == "1" and r["word"].isalpha() and r["alana03_pred"] == r["target"]
        and r["alana02_pred"] != r["target"]
    ]
    unseen_win.sort(key=lambda r: (r["alana03_selected"] == "1", int(r["alana03_trust"])), reverse=True)
    if unseen_win:
        r = unseen_win[0]
        picked.append(build_case(
            net, "ancora_train", r, "Palabra desconocida resuelta",
            f"«{r['word']}» nunca apareció en entrenamiento. Las conexiones descubiertas por ALANA 0.3 "
            f"resuelven «{r['alana03_pred']}» donde ALANA 0.2 proponía «{r['alana02_pred']}»."
        ))

    # 5. Honest high-trust error on blind corpus
    hard_err = [
        r for r in csvs["ancora_train"]
        if r["alana03_selected"] == "1" and r["alana03_pred"] != r["target"]
    ]
    hard_err.sort(key=lambda r: -int(r["alana03_trust"]))
    if hard_err:
        r = hard_err[0]
        picked.append(build_case(
            net, "ancora_train", r, "Error con confianza alta",
            f"Límite honesto en confirmación ciega: ALANA 0.3 confió en «{r['alana03_pred']}» "
            f"(margen {int(r['alana03_trust'])/1e6:.3f}), pero el texto real llevaba «{r['target']}»."
        ))

    return picked


def main():
    metrics = json.loads((OUT / "metricas03.json").read_text(encoding="utf8"))
    topo = json.loads((OUT / "topology.json").read_text(encoding="utf8"))
    net = Alana03.load(OUT / "alana03.json.gz")

    legacy_names = {schema_name(s) for s in legacy_v02_topology()}
    chosen_names = topo["chosen_names"]
    tabula_names = topo["tabula_names"]
    tabula_grown_names = topo["tabula_grown_names"]
    pruned_names = [n for n in tabula_grown_names if n not in tabula_names]

    pills = []
    novel_count = 0
    for nm in chosen_names:
        is_novel = nm not in legacy_names
        if is_novel:
            novel_count += 1
        pills.append(dict(
            label=("★ " if is_novel else "") + nm,
            kind="novel" if is_novel else "legacy",
            title="Conexión nueva descubierta por ALANA 0.3" if is_novel else "Conexión base conservada de 0.1–0.2",
        ))
    for nm in pruned_names:
        pills.append(dict(label="podada(TR): " + nm, kind="pruned", title="Conexión podada por redundancia en modo Tabula Rasa"))

    topo_summary = (
        f"Modo seleccionado en GSD dev: {topo['mode']}. Topología final de {len(chosen_names)} ranuras "
        f"({novel_count} conexiones nuevas ★ no presentes en 0.1/0.2). "
        f"En el modo desde cero (Tabula Rasa), la red creció a {len(tabula_grown_names)} ranuras y podó {len(pruned_names)} "
        f"hasta {len(tabula_names)} ranuras finales ({', '.join(tabula_names)})."
    )

    blind = metrics["combined"]["blind_03_coser_ancora_train"]
    reg1 = metrics["combined"]["regression_01_gsd_ancora"]
    reg2 = metrics["combined"]["regression_02_pud_ancora_dev"]
    all6 = metrics["combined"]["all_six"]

    hero = [
        dict(value=f"{blind['errors']['alana03']} vs {blind['errors']['perc_matched']}",
             label=f"errores en ciegos ({blind['answered']:,} resp.) vs Perc. ig.".replace(",", ".")),
        dict(value=f"{reg1['errors']['alana03']} vs {reg1['errors']['alana02']}",
             label="errores GSD+AnCora (0.3 vs 0.2)"),
        dict(value=f"{len(chosen_names)} ({novel_count} nuevas)",
             label="ranuras autónomas (≤ 20)"),
        dict(value="13 + 0",
             label="teoremas Lean 4 y discrepancias LOBO"),
    ]

    splits_ui = []
    table_rows = []
    for key in ("gsd", "ancora", "pud", "ancora_dev", "coser", "ancora_train"):
        sp = metrics["splits"][key]
        t = sp["target"]
        bpm = sp["bootstrap_sentences"]["perc_matched"]
        b02 = sp["bootstrap_sentences"]["alana02"]
        ci_note = (
            f"A cobertura objetivo ({sp['k_target']:,}/{sp['meta']['samples']:,}): "
            f"vs Perceptrón igualado {bpm['diff_pp_mean']:+.2f} pp IC 95 % [{bpm['diff_pp_ci95'][0]:+.2f}, {bpm['diff_pp_ci95'][1]:+.2f}], "
            f"vs ALANA 0.2 {b02['diff_pp_mean']:+.2f} pp IC 95 % [{b02['diff_pp_ci95'][0]:+.2f}, {b02['diff_pp_ci95'][1]:+.2f}]."
        ).replace(",", ".")
        splits_ui.append(dict(key=key, label=SPLIT_LABELS[key], curves=sp["curves"], ci_note=ci_note))
        table_rows.append(dict(
            corpus=SPLIT_LABELS[key],
            answered=f"{sp['k_target']:,} / {sp['meta']['samples']:,}".replace(",", "."),
            a03=f"{t['alana03']['errors']} ({t['alana03']['risk']*100:.2f} %)",
            a02=f"{t['alana02']['errors']} ({t['alana02']['risk']*100:.2f} %)",
            pm=f"{t['perc_matched']['errors']} ({t['perc_matched']['risk']*100:.2f} %)",
            pa=f"{t['perc_all76']['errors']} ({t['perc_all76']['risk']*100:.2f} %)",
            rand=f"{t['alana03_random']['errors']} ({t['alana03_random']['risk']*100:.2f} %)",
            ci=f"[{bpm['diff_pp_ci95'][0]:+.2f}, {bpm['diff_pp_ci95'][1]:+.2f}]",
        ))

    for lbl, comb in [
        ("Suma regresión 0.1 (GSD + AnCora)", reg1),
        ("Suma regresión 0.2 (PUD + AnCora dev)", reg2),
        ("Suma confirmación ciega (COSER + AnCora 250)", blind),
        ("Total 6 corpus", all6),
    ]:
        e = comb["errors"]
        r = comb["risks"]
        bpm = comb["bootstrap_sentences_pooled"]["perc_matched"]
        table_rows.append(dict(
            corpus=lbl,
            answered=f"{comb['answered']:,} / {comb['n']:,}".replace(",", "."),
            a03=f"{e['alana03']} ({r['alana03']*100:.2f} %)",
            a02=f"{e['alana02']} ({r['alana02']*100:.2f} %)",
            pm=f"{e['perc_matched']} ({r['perc_matched']*100:.2f} %)",
            pa=f"{e['perc_all76']} ({r['perc_all76']*100:.2f} %)",
            rand=f"{e['alana03_random']} ({r['alana03_random']*100:.2f} %)",
            ci=f"[{bpm['diff_pp_ci95'][0]:+.2f}, {bpm['diff_pp_ci95'][1]:+.2f}]",
        ))

    payload = dict(
        hero=hero, topology_summary=topo_summary, topology_pills=pills,
        cases=pick_cases(net), splits=splits_ui, table=table_rows,
    )
    tpl = (ROOT / "panel03.template").read_text(encoding="utf8")
    (ROOT / "ALANA_03.html").write_text(
        tpl.replace("__DATA__", json.dumps(payload, ensure_ascii=False)),
        encoding="utf8",
    )
    print(f"Generated {ROOT / 'ALANA_03.html'}", flush=True)


if __name__ == "__main__":
    main()
