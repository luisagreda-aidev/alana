"""Locked evaluation of ALANA 0.2 per PROTOCOLO_02.md.
Verifies SHA-256 hashes in resultados/v02/LOCK.json BEFORE touching any exam.
Evaluates:
  - Regression exams: GSD test (k=1079/1215) & AnCora test (k=5110/5960), sum k=6189/7175
  - Held-out confirmation exams: PUD test (k=round(n*6189/7175)) & AnCora dev (k=round(n*6189/7175))
  - Coverage curve (50, 70, 80, target, 90, 95, 100%), unseen_next, perceptron_same_questions
  - Full ablations, paired sentence & document bootstraps, scaling, and CSV exports.
"""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import platform
import statistics as st
from time import perf_counter
import numpy as np

from alana import Alana, ARTICLES
from alana02 import Alana02, Memory, OUT, ROOT, UNIT, keep, lookup
from corpus02 import FILES02, load02
from evaluar import AveragePerceptron, features, train as train01

COVERAGES = (50, 70, 80, "target", 90, 95, 100)
TARGET_NUM = 6189
TARGET_DEN = 7175
BOOTSTRAP_B = 2000


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lock():
    lock_path = OUT / "LOCK.json"
    if not lock_path.exists():
        raise FileNotFoundError("Ejecuta primero entrenar02.py para generar LOCK.json")
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    for name, expected in lock["code_sha256"].items():
        actual = sha256_file(ROOT / name)
        if actual != expected:
            raise RuntimeError(f"LOCK mismatch in code file {name}: {actual} != {expected}")
    for name, meta in lock["artifacts"].items():
        actual = sha256_file(OUT / name)
        if actual != meta["sha256"]:
            raise RuntimeError(f"LOCK mismatch in artifact {name}: {actual} != {meta['sha256']}")
    return lock


def verify_perceptron_vs_v01(rows, perc_preds, split_name):
    """Ensure AveragePerceptron matches ALANA 0.1's locked CSV bit-for-bit."""
    csv_path = ROOT / "resultados" / f"{split_name}.csv"
    with csv_path.open(encoding="utf8") as f:
        old = list(csv.DictReader(f))
    assert len(old) == len(rows), f"Length mismatch vs 0.1 on {split_name}"
    mismatches = 0
    for rec, (p_label, _) in zip(old, perc_preds, strict=True):
        if rec["perceptron"] != ARTICLES[p_label]:
            mismatches += 1
    assert mismatches == 0, f"Perceptron mismatch vs 0.1 on {split_name}: {mismatches}"
    return len(old)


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


def paired_bootstrap(gold, p_a, s_a, p_b, s_b, clusters, k_ratio, fixed_k=None, B=BOOTSTRAP_B, seed=202602):
    """Paired cluster bootstrap (sentences or documents) recalculating coverage cutoffs
    on each resample. Returns risk difference (risk_b - risk_a) in percentage points
    so POSITIVE means system A (ALANA 0.2) has FEWER errors than system B (Perceptron).
    """
    t0 = perf_counter()
    by_cluster = defaultdict(list)
    for idx, cid in enumerate(clusters):
        by_cluster[cid].append(idx)
    cluster_lists = [np.array(ix, dtype=np.int32) for ix in by_cluster.values()]
    m = len(cluster_lists)
    err_a = np.array([int(p_a[i] != gold[i]) for i in range(len(gold))], dtype=np.int8)
    err_b = np.array([int(p_b[i] != gold[i]) for i in range(len(gold))], dtype=np.int8)
    sa = np.array(s_a, dtype=np.int64)
    sb = np.array(s_b, dtype=np.int64)

    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)
    risks_a = np.empty(B, dtype=np.float64)
    risks_b = np.empty(B, dtype=np.float64)
    for b in range(B):
        chosen = rng.integers(0, m, size=m)
        ix = np.concatenate([cluster_lists[c] for c in chosen])
        nb = ix.size
        kb = min(nb, fixed_k) if (fixed_k is not None and nb == len(gold)) else round(nb * k_ratio)
        kb = max(1, min(nb, kb))
        pos = np.arange(nb)
        # Stable top-kb by (-score, arrival_pos): exact match to alana02.keep (Lean theorem keepUnique)
        sel_a = np.lexsort((pos, -sa[ix]))[:kb]
        sel_b = np.lexsort((pos, -sb[ix]))[:kb]
        ra = float(err_a[ix[sel_a]].mean())
        rb = float(err_b[ix[sel_b]].mean())
        risks_a[b] = ra
        risks_b[b] = rb
        diffs[b] = (rb - ra) * 100.0

    elapsed = perf_counter() - t0
    return dict(
        clusters=m,
        replicates=B,
        diff_pp_mean=float(diffs.mean()),
        diff_pp_median=float(np.median(diffs)),
        diff_pp_ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        prob_alana_better=float((diffs > 0).mean()),
        prob_alana_le_eq=float((diffs >= 0).mean()),
        alana_risk_ci95_pct=[float(np.percentile(risks_a, 2.5) * 100), float(np.percentile(risks_a, 97.5) * 100)],
        perc_risk_ci95_pct=[float(np.percentile(risks_b, 2.5) * 100), float(np.percentile(risks_b, 97.5) * 100)],
        seconds=elapsed,
    )


def leave_one_group_out_range(gold, mask_a, p_a, mask_b, p_b, groups):
    by_g = defaultdict(lambda: [0, 0, 0, 0])
    for i, g in enumerate(groups):
        if mask_a[i]:
            by_g[g][0] += 1
            by_g[g][1] += int(p_a[i] != gold[i])
        if mask_b[i]:
            by_g[g][2] += 1
            by_g[g][3] += int(p_b[i] != gold[i])
    ta = sum(v[0] for v in by_g.values())
    ea = sum(v[1] for v in by_g.values())
    tb = sum(v[2] for v in by_g.values())
    eb = sum(v[3] for v in by_g.values())
    ra_list, rb_list, diff_list = [], [], []
    for a, ae, b, be in by_g.values():
        if ta > a and tb > b:
            ra = (ea - ae) / (ta - a)
            rb = (eb - be) / (tb - b)
            ra_list.append(ra)
            rb_list.append(rb)
            diff_list.append((rb - ra) * 100.0)
    return dict(
        groups=len(by_g),
        alana_risk_min=min(ra_list, default=None),
        alana_risk_max=max(ra_list, default=None),
        perc_risk_min=min(rb_list, default=None),
        perc_risk_max=max(rb_list, default=None),
        diff_pp_min=min(diff_list, default=None),
        diff_pp_max=max(diff_list, default=None),
    )


def evaluate_split(name, rows, audit, words, majority, models, fixed_target=None):
    net, net_nl, net_sh, net_one, net01, perc = models
    gold = [y for _, y, *_ in rows]
    docs = [s for _, _, s, _ in rows]
    sents = [qid.rsplit(":", 1)[0] for _, _, _, qid in rows]
    n = len(rows)
    k_target = fixed_target if fixed_target is not None else round(n * TARGET_NUM / TARGET_DEN)

    # Pure Python stdlib inference for ALANA 0.2 (timed separately!)
    t_inf0 = perf_counter()
    decs = [net.infer(x) for x, *_ in rows]
    t_inf = perf_counter() - t_inf0

    decs_nl = [net_nl.infer(x) for x, *_ in rows]
    decs_sh = [net_sh.infer(x) for x, *_ in rows]
    decs_one = [net_one.infer(x) for x, *_ in rows]

    t_p0 = perf_counter()
    pp = [perc.read(features(x)) for x, *_ in rows]
    t_perc_inf = perf_counter() - t_p0

    p01 = [net01.fire(x)[0] for x, *_ in rows]
    pred01 = [p.stable for p in p01]

    if name in ("gsd", "ancora"):
        verify_perceptron_vs_v01(rows, pp, name)

    # Systems: (preds, ranking_scores)
    systems = dict(
        alana02=([d.label for d in decs], [d.trust for d in decs]),
        alana02_best=([d.label for d in decs], [max(d.scores) for d in decs]),
        alana02_nolobo=([d.label for d in decs_nl], [d.trust for d in decs_nl]),
        alana02_single_tree=([d.label for d in decs_one], [d.trust for d in decs_one]),
        alana02_lookup=([d.initial for d in decs], [d.strength for d in decs]),
        alana02_pred_lookup_rank=([d.label for d in decs], [d.strength for d in decs]),
        lookup_pred_alana02_rank=([d.initial for d in decs], [d.trust for d in decs]),
        alana02_shuffled=([d.label for d in decs_sh], [d.trust for d in decs_sh]),
        perceptron=([p[0] for p in pp], [p[1] for p in pp]),
        majority=([majority] * n, [0] * n),
    )

    # Time batch `keep` selection separately
    t_sel0 = perf_counter()
    target_res = {}
    target_masks = {}
    for sname, (preds, scores) in systems.items():
        stat, mask = eval_at_k(gold, preds, scores, k_target)
        target_res[sname] = stat
        target_masks[sname] = mask
    t_keep = perf_counter() - t_sel0

    # ALANA 0.1 natural coverage summary
    ans01 = sum(v is not None for v in pred01)
    ok01 = sum(v is not None and v == g for v, g in zip(pred01, gold))
    target_res["alana01_natural"] = dict(
        n=n, answered=ans01, correct=ok01, errors=ans01 - ok01, silent=n - ans01,
        coverage=ans01 / n, risk=(ans01 - ok01) / ans01 if ans01 else None,
    )

    # Full coverage curve
    curves = {}
    for pct in COVERAGES:
        k = quota_for(n, pct, fixed_target=k_target)
        key = str(pct)
        curves[key] = {
            sname: eval_at_k(gold, preds, scores, k)[0]
            for sname, (preds, scores) in systems.items()
        }

    # Unseen next word subset
    u_ix = [i for i in range(n) if rows[i][0][1] not in words]
    u_gold = [gold[i] for i in u_ix]
    u_k = round(len(u_ix) * TARGET_NUM / TARGET_DEN)
    unseen_matched = {}
    unseen_full = {}
    for sname, (preds, scores) in systems.items():
        u_p = [preds[i] for i in u_ix]
        u_s = [scores[i] for i in u_ix]
        unseen_matched[sname] = eval_at_k(u_gold, u_p, u_s, u_k)[0]
        unseen_full[sname] = eval_at_k(u_gold, u_p, u_s, len(u_ix))[0]

    # Perceptron on the exact questions chosen by ALANA 0.2
    sel_a = target_masks["alana02"]
    same_ix = [i for i in range(n) if sel_a[i]]
    same_ok = sum(pp[i][0] == gold[i] for i in same_ix)
    perc_same = dict(
        n=len(same_ix), answered=len(same_ix), correct=same_ok,
        errors=len(same_ix) - same_ok, silent=0, coverage=1.0,
        risk=(len(same_ix) - same_ok) / len(same_ix) if same_ix else None,
    )

    # Override analysis (where ALANA 0.2 distrusts raw lexical/suffix association)
    overrides = sum(d.label != d.initial for d in decs)
    fixed = sum(d.label != d.initial and d.label == g and d.initial != g for d, g in zip(decs, gold))
    broken = sum(d.label != d.initial and d.label != g and d.initial == g for d, g in zip(decs, gold))
    both_wrong = overrides - fixed - broken

    # Paired bootstrap over sentences (recalculating coverage cutoffs)
    k_ratio = k_target / n
    boot_sent = paired_bootstrap(
        gold, systems["alana02"][0], systems["alana02"][1],
        systems["perceptron"][0], systems["perceptron"][1],
        sents, k_ratio=k_ratio, seed=202602,
    )
    boot_doc = None
    if len(set(docs)) >= 20:
        boot_doc = paired_bootstrap(
            gold, systems["alana02"][0], systems["alana02"][1],
            systems["perceptron"][0], systems["perceptron"][1],
            docs, k_ratio=k_ratio, seed=202603,
        )
    logo = leave_one_group_out_range(
        gold, target_masks["alana02"], systems["alana02"][0],
        target_masks["perceptron"], systems["perceptron"][0], docs,
    )

    # Export per-item CSV
    csv_path = OUT / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow([
            "item", "doc", "prev", "word", "nxt", "target", "unseen_next",
            "alana02_pred", "alana02_trust", "alana02_selected",
            "initial_lookup", "lookup_strength", "override",
            "score_el", "score_la", "score_los", "score_las",
            "perceptron_pred", "perceptron_margin", "perceptron_selected",
            "alana01_pred",
        ])
        for i, (x, y, s, qid) in enumerate(rows):
            d = decs[i]
            w.writerow([
                qid, s, x[0], x[1], x[2], ARTICLES[y], int(x[1] not in words),
                ARTICLES[d.label], d.trust, int(target_masks["alana02"][i]),
                ARTICLES[d.initial], d.strength, int(d.label != d.initial),
                d.scores[0], d.scores[1], d.scores[2], d.scores[3],
                ARTICLES[pp[i][0]], pp[i][1], int(target_masks["perceptron"][i]),
                "" if pred01[i] is None else ARTICLES[pred01[i]],
            ])

    diff_pp = (target_res["perceptron"]["risk"] - target_res["alana02"]["risk"]) * 100.0
    print(
        f"[{name}] n={n} k={k_target}: ALANA02={target_res['alana02']['errors']} err "
        f"({target_res['alana02']['risk']*100:.2f}%) vs PERC={target_res['perceptron']['errors']} err "
        f"({target_res['perceptron']['risk']*100:.2f}%), diff={diff_pp:+.2f} pp, "
        f"sent_CI95=[{boot_sent['diff_pp_ci95'][0]:+.2f}, {boot_sent['diff_pp_ci95'][1]:+.2f}]",
        flush=True,
    )

    return dict(
        meta=audit,
        k_target=k_target,
        target=target_res,
        diff_pp_vs_perceptron=diff_pp,
        curves=curves,
        unseen_next=dict(n=len(u_ix), k=u_k, matched=unseen_matched, full=unseen_full),
        perceptron_same_questions=perc_same,
        overrides=dict(total=overrides, fixed=fixed, broken=broken, both_wrong=both_wrong),
        bootstrap_sentences=boot_sent,
        bootstrap_documents=boot_doc,
        leave_one_group_out=logo,
        timings=dict(
            alana02_infer_s=t_inf,
            alana02_us_per_query=t_inf * 1e6 / n,
            perceptron_infer_s=t_perc_inf,
            perceptron_us_per_query=t_perc_inf * 1e6 / n,
            keep_all_systems_ms=t_keep * 1000.0,
            bootstrap_total_s=boot_sent["seconds"] + (boot_doc["seconds"] if boot_doc else 0.0),
        ),
        _raw=dict(
            gold=gold, sents=sents, docs=docs,
            p_a=systems["alana02"][0], s_a=systems["alana02"][1],
            p_b=systems["perceptron"][0], s_b=systems["perceptron"][1],
            k_target=k_target,
        ),
    )


def combine_splits(split_dicts, names, seed):
    """Exact combined metrics (sum of per-split quotas) and paired sentence bootstrap."""
    gold, sents = [], []
    p_a, s_a, p_b, s_b = [], [], [], []
    k_sum = 0
    err_a_sum = err_b_sum = ans_sum = n_sum = 0
    for nm in names:
        d = split_dicts[nm]
        r = d["_raw"]
        gold.extend(r["gold"])
        sents.extend([f"{nm}:{sid}" for sid in r["sents"]])
        p_a.extend(r["p_a"])
        s_a.extend(r["s_a"])
        p_b.extend(r["p_b"])
        s_b.extend(r["s_b"])
        k_sum += r["k_target"]
        err_a_sum += d["target"]["alana02"]["errors"]
        err_b_sum += d["target"]["perceptron"]["errors"]
        ans_sum += d["target"]["alana02"]["answered"]
        n_sum += d["target"]["alana02"]["n"]
    # Also pooled top-k_sum bootstrap over sentences
    boot_sent = paired_bootstrap(gold, p_a, s_a, p_b, s_b, sents, k_ratio=k_sum / n_sum, seed=seed)
    ra = err_a_sum / ans_sum
    rb = err_b_sum / ans_sum
    return dict(
        splits=list(names),
        n=n_sum,
        answered=ans_sum,
        alana02_errors=err_a_sum,
        alana02_risk=ra,
        perceptron_errors=err_b_sum,
        perceptron_risk=rb,
        diff_pp=(rb - ra) * 100.0,
        bootstrap_sentences_pooled=boot_sent,
    )


def scale_benchmark(train_rows, fixed_trees, probes):
    """Measure local memory build time and pure-Python stdlib inference latency across scales."""
    records = []
    for n in (1000, 4000, 16000, len(train_rows)):
        rounds = []
        for _ in range(3):
            t0 = perf_counter()
            m = Memory()
            for x, y, s, _ in train_rows[:n]:
                m.learn(x, y, s)
            t1 = perf_counter()
            net = Alana02(Memory.restore(m.dump()), fixed_trees)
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

    train_rows, seen_tr, train_ids, train_meta = load02("train")
    _, seen_dev, _, _ = load02("gsd_dev", seen_tr)
    gsd_rows, seen_gsd, _, gsd_meta = load02("gsd", seen_tr)
    anc_rows, seen_anc, _, anc_meta = load02("ancora", seen_tr)
    seen_prior = seen_tr | seen_dev | seen_gsd | seen_anc
    pud_rows, seen_pud, _, pud_meta = load02("pud", seen_prior)
    adev_rows, _, _, adev_meta = load02("ancora_dev", seen_prior | seen_pud)

    words = {x[1] for x, *_ in train_rows}
    majority = Counter(y for _, y, *_ in train_rows).most_common()[0][0]

    # Load frozen ALANA 0.2 models (pure stdlib loader)
    net = Alana02.load(OUT / "alana02.json.gz")
    net_nl = Alana02.load(OUT / "alana02_nolobo.json.gz")
    net_sh = Alana02.load(OUT / "alana02_shuffled.json.gz")
    net_one = Alana02(net.memory, net.trees[:1])
    net01 = train01(train_rows)

    # Recompute exact AveragePerceptron and verify against locked perceptron_ref.json.gz
    perc = AveragePerceptron(train_rows)
    ref_p = json.loads(gzip.decompress((OUT / "perceptron_ref.json.gz").read_bytes()))
    ref_w = {tuple(k): v for k, v in ref_p["w"]}
    assert dict(perc.w) == ref_w, "Recomputed perceptron differs from LOCKed perceptron_ref.json.gz"

    models = (net, net_nl, net_sh, net_one, net01, perc)

    splits = {}
    splits["gsd"] = evaluate_split("gsd", gsd_rows, gsd_meta, words, majority, models, fixed_target=1079)
    splits["ancora"] = evaluate_split("ancora", anc_rows, anc_meta, words, majority, models, fixed_target=5110)
    splits["pud"] = evaluate_split("pud", pud_rows, pud_meta, words, majority, models)
    splits["ancora_dev"] = evaluate_split("ancora_dev", adev_rows, adev_meta, words, majority, models)

    combined = dict(
        regression_gsd_ancora=combine_splits(splits, ("gsd", "ancora"), seed=202604),
        confirmation_pud_ancora_dev=combine_splits(splits, ("pud", "ancora_dev"), seed=202605),
        all_four=combine_splits(splits, ("gsd", "ancora", "pud", "ancora_dev"), seed=202606),
    )
    print("\n=== COMBINED SUMMARY ===", flush=True)
    for k, v in combined.items():
        b = v["bootstrap_sentences_pooled"]
        print(f"  {k}: ALANA02={v['alana02_errors']} vs PERC={v['perceptron_errors']} / {v['answered']} "
              f"(diff={v['diff_pp']:+.2f} pp, CI95=[{b['diff_pp_ci95'][0]:+.2f}, {b['diff_pp_ci95'][1]:+.2f}], "
              f"P(ALANA02 better)={b['prob_alana_better']:.4f})", flush=True)

    # Scaling benchmark on 256 GSD test probes (fixed 96-tree circuit, varying memory size)
    scale = scale_benchmark(train_rows, net.trees, [x for x, *_ in gsd_rows[:256]])

    # Strip internal _raw before serializing
    for s in splits.values():
        s.pop("_raw", None)

    report = dict(
        version="0.2",
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        lock=lock,
        corpora_sha256=FILES02,
        splits=splits,
        combined=combined,
        scale=scale,
    )
    (OUT / "metricas02.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"\nSaved {OUT / 'metricas02.json'}", flush=True)


if __name__ == "__main__":
    main()
