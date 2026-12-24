"""Locked evaluation of ALANA 0.3 across 4 regression corpora + 2 brand-new blind corpora
(spoken COSER + 250 unseen AnCora train docs), with all fair controls per PROTOCOLO_03.md.
Verifies SHA-256 hashes in resultados/v03/LOCK.json BEFORE touching any exam set.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import platform
import statistics as st
from time import perf_counter
import numpy as np

from alana import ARTICLES
from alana02 import Alana02
from alana03 import Alana03, Memory03, OUT, ROOT, keep
from corpus03 import FILES03, load03
from entrenar03 import SchemaPerceptron

COVERAGES = (50, 70, 80, "target", 90, 95, 100)
TARGET_NUM = 6189
TARGET_DEN = 7175
BOOTSTRAP_B = 2000


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lock():
    lock_path = OUT / "LOCK.json"
    if not lock_path.exists():
        raise FileNotFoundError("Ejecuta primero entrenar03.py")
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    for name, expected in lock["code_sha256"].items():
        actual = sha256_file(ROOT / name)
        if actual != expected:
            raise RuntimeError(f"LOCK mismatch in code {name}: {actual} != {expected}")
    for name, meta in lock["artifacts"].items():
        actual = sha256_file(OUT / name)
        if actual != meta["sha256"]:
            raise RuntimeError(f"LOCK mismatch in artifact {name}: {actual} != {meta['sha256']}")
    return lock


def eval_at_k(gold, preds, scores, k):
    n = len(gold)
    mask = keep(scores, k)
    ans = sum(mask)
    assert ans == k
    ok = sum(mask[i] and preds[i] == gold[i] for i in range(n))
    err = ans - ok
    return dict(n=n, answered=ans, correct=ok, errors=err, silent=n - ans,
                coverage=ans / n if n else None, risk=err / ans if ans else None), mask


def quota_for(n, pct, fixed_target=None):
    if pct == "target":
        return fixed_target if fixed_target is not None else round(n * TARGET_NUM / TARGET_DEN)
    return round(n * pct / 100)


def paired_bootstrap(gold, p_a, s_a, p_b, s_b, clusters, k_ratio, B=BOOTSTRAP_B, seed=30302):
    t0 = perf_counter()
    by_c = defaultdict(list)
    for idx, cid in enumerate(clusters):
        by_c[cid].append(idx)
    clists = [np.array(ix, dtype=np.int32) for ix in by_c.values()]
    m = len(clists)
    err_a = np.array([int(p_a[i] != gold[i]) for i in range(len(gold))], dtype=np.int8)
    err_b = np.array([int(p_b[i] != gold[i]) for i in range(len(gold))], dtype=np.int8)
    sa = np.array(s_a, dtype=np.int64)
    sb = np.array(s_b, dtype=np.int64)

    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        chosen = rng.integers(0, m, size=m)
        ix = np.concatenate([clists[c] for c in chosen])
        nb = ix.size
        kb = max(1, min(nb, round(nb * k_ratio)))
        pos = np.arange(nb)
        sel_a = np.lexsort((pos, -sa[ix]))[:kb]
        sel_b = np.lexsort((pos, -sb[ix]))[:kb]
        ra = float(err_a[ix[sel_a]].mean())
        rb = float(err_b[ix[sel_b]].mean())
        diffs[b] = (rb - ra) * 100.0

    return dict(
        clusters=m,
        replicates=B,
        diff_pp_mean=float(diffs.mean()),
        diff_pp_ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        prob_a_better=float((diffs > 0).mean()),
        prob_a_ge=float((diffs >= 0).mean()),
        seconds=perf_counter() - t0,
    )


def evaluate_split(name, rows, audit, words, majority, models, fixed_target=None):
    (net03, net_tab, net_grown, net_rand, net_nl, net_sh, net_one, net02,
     perc_matched, perc_all76, perc_legacy) = models

    gold = [y for _, y, *_ in rows]
    docs = [s for _, _, s, _ in rows]
    sents = [qid.rsplit(":", 1)[0] for _, _, _, qid in rows]
    n = len(rows)
    k_target = fixed_target if fixed_target is not None else round(n * TARGET_NUM / TARGET_DEN)

    # Pure Python stdlib inference for ALANA 0.3 (timed separately)
    t_inf0 = perf_counter()
    d03 = [net03.infer(x) for x, *_ in rows]
    t_inf = perf_counter() - t_inf0

    d_tab = [net_tab.infer(x) for x, *_ in rows]
    d_grown = [net_grown.infer(x) for x, *_ in rows]
    d_rand = [net_rand.infer(x) for x, *_ in rows]
    d_nl = [net_nl.infer(x) for x, *_ in rows]
    d_sh = [net_sh.infer(x) for x, *_ in rows]
    d_one = [net_one.infer(x) for x, *_ in rows]
    d02 = [net02.infer(x) for x, *_ in rows]

    t_pm0 = perf_counter()
    pm = [perc_matched.read(x) for x, *_ in rows]
    t_pm = perf_counter() - t_pm0
    pa = [perc_all76.read(x) for x, *_ in rows]
    pl = [perc_legacy.read(x) for x, *_ in rows]

    systems = dict(
        alana03=([d.label for d in d03], [d.trust for d in d03]),
        alana03_best=([d.label for d in d03], [max(d.scores) for d in d03]),
        alana03_tabula=([d.label for d in d_tab], [d.trust for d in d_tab]),
        alana03_tabula_grown=([d.label for d in d_grown], [d.trust for d in d_grown]),
        alana03_random=([d.label for d in d_rand], [d.trust for d in d_rand]),
        alana03_nolobo=([d.label for d in d_nl], [d.trust for d in d_nl]),
        alana03_single_tree=([d.label for d in d_one], [d.trust for d in d_one]),
        alana03_shuffled=([d.label for d in d_sh], [d.trust for d in d_sh]),
        alana02=([d.label for d in d02], [d.trust for d in d02]),
        perc_matched=([p[0] for p in pm], [p[1] for p in pm]),
        perc_all76=([p[0] for p in pa], [p[1] for p in pa]),
        perc_legacy02=([p[0] for p in pl], [p[1] for p in pl]),
        majority=([majority] * n, [0] * n),
    )

    t_sel0 = perf_counter()
    target_res, target_masks = {}, {}
    for sname, (preds, scores) in systems.items():
        stat, mask = eval_at_k(gold, preds, scores, k_target)
        target_res[sname] = stat
        target_masks[sname] = mask
    t_keep = perf_counter() - t_sel0

    curves = {}
    for pct in COVERAGES:
        k = quota_for(n, pct, fixed_target=k_target)
        curves[str(pct)] = {
            sname: eval_at_k(gold, preds, scores, k)[0]
            for sname, (preds, scores) in systems.items()
        }

    # Unseen next word subset
    u_ix = [i for i in range(n) if rows[i][0][1] not in words]
    u_gold = [gold[i] for i in u_ix]
    u_k = round(len(u_ix) * TARGET_NUM / TARGET_DEN)
    unseen_matched, unseen_full = {}, {}
    for sname, (preds, scores) in systems.items():
        u_p = [preds[i] for i in u_ix]
        u_s = [scores[i] for i in u_ix]
        unseen_matched[sname] = eval_at_k(u_gold, u_p, u_s, u_k)[0]
        unseen_full[sname] = eval_at_k(u_gold, u_p, u_s, len(u_ix))[0]

    # Matched-topology perceptron on exact questions chosen by ALANA 0.3
    sel_a = target_masks["alana03"]
    same_ix = [i for i in range(n) if sel_a[i]]
    same_ok = sum(pm[i][0] == gold[i] for i in same_ix)
    pm_same = dict(
        n=len(same_ix), answered=len(same_ix), correct=same_ok,
        errors=len(same_ix) - same_ok, coverage=1.0,
        risk=(len(same_ix) - same_ok) / len(same_ix) if same_ix else None,
    )

    # Paired bootstraps vs key rivals
    k_ratio = k_target / n
    boots_sent = {}
    boots_doc = {}
    has_docs = len(set(docs)) >= 20
    for idx_r, rival in enumerate(("perc_matched", "perc_all76", "perc_legacy02", "alana02", "alana03_random")):
        boots_sent[rival] = paired_bootstrap(
            gold, systems["alana03"][0], systems["alana03"][1],
            systems[rival][0], systems[rival][1],
            sents, k_ratio=k_ratio, seed=30310 + idx_r,
        )
        if has_docs:
            boots_doc[rival] = paired_bootstrap(
                gold, systems["alana03"][0], systems["alana03"][1],
                systems[rival][0], systems[rival][1],
                docs, k_ratio=k_ratio, seed=30340 + idx_r,
            )

    # Export per-item CSV
    csv_path = OUT / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow([
            "item", "doc", "prev", "word", "nxt", "target", "unseen_next",
            "alana03_pred", "alana03_trust", "alana03_selected",
            "score_el", "score_la", "score_los", "score_las",
            "alana02_pred", "alana02_trust", "alana02_selected",
            "perc_matched_pred", "perc_matched_margin", "perc_matched_selected",
            "perc_all76_pred", "perc_legacy02_pred",
        ])
        for i, (x, y, s, qid) in enumerate(rows):
            d = d03[i]
            w.writerow([
                qid, s, x[0], x[1], x[2], ARTICLES[y], int(x[1] not in words),
                ARTICLES[d.label], d.trust, int(target_masks["alana03"][i]),
                d.scores[0], d.scores[1], d.scores[2], d.scores[3],
                ARTICLES[d02[i].label], d02[i].trust, int(target_masks["alana02"][i]),
                ARTICLES[pm[i][0]], pm[i][1], int(target_masks["perc_matched"][i]),
                ARTICLES[pa[i][0]], ARTICLES[pl[i][0]],
            ])

    e03 = target_res["alana03"]["errors"]
    e02 = target_res["alana02"]["errors"]
    epm = target_res["perc_matched"]["errors"]
    epa = target_res["perc_all76"]["errors"]
    epl = target_res["perc_legacy02"]["errors"]
    erand = target_res["alana03_random"]["errors"]
    ci_pm = boots_sent["perc_matched"]["diff_pp_ci95"]
    ci_02 = boots_sent["alana02"]["diff_pp_ci95"]
    print(
        f"[{name:12s}] k={k_target:4d}/{n:4d}: A03={e03:3d} ({e03/k_target*100:.2f}%) | "
        f"A02={e02:3d} (CI[{ci_02[0]:+.2f},{ci_02[1]:+.2f}]) | "
        f"P_match={epm:3d} (CI[{ci_pm[0]:+.2f},{ci_pm[1]:+.2f}]) | "
        f"P_all76={epa:3d} | P_02={epl:3d} | Rand={erand:3d} | "
        f"u100: A03={unseen_full['alana03']['errors']} vs Pm={unseen_full['perc_matched']['errors']} vs A02={unseen_full['alana02']['errors']}",
        flush=True,
    )

    return dict(
        meta=audit,
        k_target=k_target,
        target=target_res,
        curves=curves,
        unseen_next=dict(n=len(u_ix), k=u_k, matched=unseen_matched, full=unseen_full),
        perc_matched_same_questions=pm_same,
        bootstrap_sentences=boots_sent,
        bootstrap_documents=boots_doc if has_docs else None,
        timings=dict(
            alana03_infer_s=t_inf,
            alana03_us_per_query=t_inf * 1e6 / n,
            perc_matched_infer_s=t_pm,
            perc_matched_us_per_query=t_pm * 1e6 / n,
            keep_all_systems_ms=t_keep * 1000.0,
        ),
        _raw=dict(
            gold=gold, sents=sents, k_target=k_target,
            systems={k: systems[k] for k in ("alana03", "alana03_tabula", "alana02", "perc_matched", "perc_all76", "perc_legacy02", "alana03_random")},
        ),
    )


def combine_splits(split_dicts, names, seed):
    gold, sents = [], []
    sys_p = defaultdict(list)
    sys_s = defaultdict(list)
    k_sum = n_sum = 0
    errs = defaultdict(int)
    for nm in names:
        d = split_dicts[nm]
        r = d["_raw"]
        gold.extend(r["gold"])
        sents.extend([f"{nm}:{sid}" for sid in r["sents"]])
        k_sum += r["k_target"]
        n_sum += len(r["gold"])
        for sk, (p, s) in r["systems"].items():
            sys_p[sk].extend(p)
            sys_s[sk].extend(s)
            errs[sk] += d["target"][sk]["errors"]
    boots = {}
    for idx_r, rival in enumerate(("perc_matched", "perc_all76", "perc_legacy02", "alana02", "alana03_random")):
        boots[rival] = paired_bootstrap(
            gold, sys_p["alana03"], sys_s["alana03"],
            sys_p[rival], sys_s[rival], sents, k_ratio=k_sum / n_sum, seed=seed + idx_r,
        )
    return dict(
        splits=list(names),
        n=n_sum,
        answered=k_sum,
        errors=dict(errs),
        risks={k: v / k_sum for k, v in errs.items()},
        diff_pp_vs={k: (errs[k] - errs["alana03"]) / k_sum * 100.0 for k in errs if k != "alana03"},
        bootstrap_sentences_pooled=boots,
    )


def scale_benchmark(topology, train_rows, fixed_trees, probes):
    records = []
    for n in (1000, 4000, 16000, len(train_rows)):
        rounds = []
        for _ in range(3):
            t0 = perf_counter()
            m = Memory03(topology)
            for x, y, s, _ in train_rows[:n]:
                m.learn(x, y, s)
            t1 = perf_counter()
            net = Alana03(topology, Memory03.restore(topology, m.dump()), fixed_trees)
            t2 = perf_counter()
            _ = [net.infer(x) for x in probes]
            t3 = perf_counter()
            rounds.append(((t1 - t0) * 1000.0, (t3 - t2) * 1e6 / len(probes)))
        records.append(dict(
            samples=n,
            addresses=len(m.table),
            mem_train_ms=st.median(r[0] for r in rounds),
            us_per_query=st.median(r[1] for r in rounds),
            rounds=rounds,
        ))
    return records


def main():
    lock = verify_lock()
    print("LOCK.json verified: all code and artifact SHA-256 digests match.", flush=True)

    train_rows, seen_tr, _, _ = load03("train")
    _, seen_dev, _, _ = load03("gsd_dev", seen_tr)
    gsd_rows, seen_gsd, _, gsd_meta = load03("gsd", seen_tr)
    anc_rows, seen_anc, _, anc_meta = load03("ancora", seen_tr)
    seen_02 = seen_tr | seen_dev | seen_gsd | seen_anc
    pud_rows, seen_pud, _, pud_meta = load03("pud", seen_02)
    adev_rows, seen_adev, _, adev_meta = load03("ancora_dev", seen_02 | seen_pud)
    seen_03 = seen_02 | seen_pud | seen_adev
    coser_rows, seen_coser, _, coser_meta = load03("coser", seen_03)
    atrain_rows, _, _, atrain_meta = load03("ancora_train", seen_03 | seen_coser, max_docs=250)

    words = {x[1] for x, *_ in train_rows}
    majority = Counter(y for _, y, *_ in train_rows).most_common()[0][0]

    net03 = Alana03.load(OUT / "alana03.json.gz")
    net_tab = Alana03.load(OUT / "alana03_tabula.json.gz")
    net_grown = Alana03.load(OUT / "alana03_grown.json.gz")
    net_rand = Alana03.load(OUT / "alana03_random.json.gz")
    net_nl = Alana03.load(OUT / "alana03_nolobo.json.gz")
    net_sh = Alana03.load(OUT / "alana03_shuffled.json.gz")
    net_one = Alana03(net03.topology, net03.memory, net03.trees[:1])
    net02 = Alana02.load(ROOT / "resultados" / "v02" / "alana02.json.gz")
    perc_matched = SchemaPerceptron.load(OUT / "perceptron_matched.json.gz")
    perc_all76 = SchemaPerceptron.load(OUT / "perceptron_all76.json.gz")
    perc_legacy = SchemaPerceptron.load(OUT / "perceptron_legacy02.json.gz")

    models = (net03, net_tab, net_grown, net_rand, net_nl, net_sh, net_one, net02,
              perc_matched, perc_all76, perc_legacy)

    splits = {}
    splits["gsd"] = evaluate_split("gsd", gsd_rows, gsd_meta, words, majority, models, fixed_target=1079)
    splits["ancora"] = evaluate_split("ancora", anc_rows, anc_meta, words, majority, models, fixed_target=5110)
    splits["pud"] = evaluate_split("pud", pud_rows, pud_meta, words, majority, models)
    splits["ancora_dev"] = evaluate_split("ancora_dev", adev_rows, adev_meta, words, majority, models)
    splits["coser"] = evaluate_split("coser", coser_rows, coser_meta, words, majority, models)
    splits["ancora_train"] = evaluate_split("ancora_train", atrain_rows, atrain_meta, words, majority, models)

    combined = dict(
        regression_01_gsd_ancora=combine_splits(splits, ("gsd", "ancora"), seed=30400),
        regression_02_pud_ancora_dev=combine_splits(splits, ("pud", "ancora_dev"), seed=30410),
        blind_03_coser_ancora_train=combine_splits(splits, ("coser", "ancora_train"), seed=30420),
        all_six=combine_splits(splits, ("gsd", "ancora", "pud", "ancora_dev", "coser", "ancora_train"), seed=30430),
    )

    print("\n=== COMBINED SUMMARY ===", flush=True)
    for k, v in combined.items():
        e = v["errors"]
        b_pm = v["bootstrap_sentences_pooled"]["perc_matched"]
        b_02 = v["bootstrap_sentences_pooled"]["alana02"]
        print(
            f"  {k:30s} (k={v['answered']:5d}): A03={e['alana03']:3d} ({v['risks']['alana03']*100:.2f}%) | "
            f"A02={e['alana02']:3d} (CI[{b_02['diff_pp_ci95'][0]:+.2f},{b_02['diff_pp_ci95'][1]:+.2f}]) | "
            f"P_match={e['perc_matched']:3d} (CI[{b_pm['diff_pp_ci95'][0]:+.2f},{b_pm['diff_pp_ci95'][1]:+.2f}]) | "
            f"P_all76={e['perc_all76']:3d} | P_02={e['perc_legacy02']:3d}",
            flush=True,
        )

    scale = scale_benchmark(net03.topology, train_rows, net03.trees, [x for x, *_ in gsd_rows[:256]])

    for s in splits.values():
        s.pop("_raw", None)

    report = dict(
        version="0.3",
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        lock=lock,
        corpora_sha256=FILES03,
        splits=splits,
        combined=combined,
        scale=scale,
    )
    (OUT / "metricas03.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"\nSaved {OUT / 'metricas03.json'}", flush=True)


if __name__ == "__main__":
    main()
