"""Autonomous error-driven neurogenesis and synaptic pruning for ALANA 0.3.
Operates STRICTLY on GSD train (exact LOBO) and GSD dev (validation gate).
Uses Net Error-Resolution scoring (rewarding multi-block precision on stubborn
high-confidence errors, penalizing wrong predictions so prior-echoing schemas
cannot dominate) and a single persistent 8-core worker pool.
ZERO exam sets are ever loaded or touched by this module.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import random
from time import perf_counter
import numpy as np

from alana03 import (
    MAX_SLOTS,
    Memory03,
    OUT,
    UNIT,
    candidate_universe,
    eval_schema,
    evidence,
    keep,
    legacy_v02_topology,
    schema_name,
    schema_to_json,
)
from corpus03 import load03

SCREEN_TREES = 16
SCREEN_DEPTH = 10
VERIFY_TREES = 32
VERIFY_DEPTH = 12
PROBE_MIN_LEAF = 20
PROBE_SEED = 303000

_W_ART = None
_W_BLOCKS = None
_W_Y = None


def _init_pool(art_tr, tr_blocks, y_tr):
    global _W_ART, _W_BLOCKS, _W_Y
    _W_ART = art_tr
    _W_BLOCKS = tr_blocks
    _W_Y = y_tr


def _fit_probe_batch(args):
    sel_indices, seeds, max_depth, min_leaf, max_features, return_oob = args
    X = np.hstack([_W_ART] + [_W_BLOCKS[j] for j in sel_indices])
    y = _W_Y
    n_rows, n_features = X.shape
    n_ex = n_rows // 4
    results = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        ex = rng.integers(0, n_ex, size=n_ex)
        idx = (ex[:, None] * 4 + np.arange(4)[None, :]).ravel()
        nodes = []

        def build(cur_idx, depth):
            node_id = len(nodes)
            nodes.append(None)
            tot = int(cur_idx.size)
            y_cur = y[cur_idx]
            pos = int(y_cur.sum())
            if depth >= max_depth or tot < 2 * min_leaf or pos == 0 or pos == tot:
                nodes[node_id] = [-1, 0, pos, tot]
                return node_id

            p0 = pos / tot
            parent_imp = -(p0 * math.log2(p0) + (1.0 - p0) * math.log2(1.0 - p0))
            best_gain = 1e-9
            best_feat = -1
            best_cut = 0

            pos_mask = y_cur == 1
            feats = rng.choice(n_features, size=min(max_features, n_features), replace=False)
            for f in feats:
                col = X[cur_idx, f]
                cmin = int(col.min())
                cmax = int(col.max())
                if cmin == cmax:
                    continue
                shifted = col - cmin
                size = cmax - cmin + 1
                cnt = np.bincount(shifted, minlength=size)
                pos_cnt = np.bincount(shifted[pos_mask], minlength=size)
                left_tot = np.cumsum(cnt)[:-1]
                left_pos = np.cumsum(pos_cnt)[:-1]
                right_tot = tot - left_tot
                right_pos = pos - left_pos

                valid = (left_tot >= min_leaf) & (right_tot >= min_leaf) & (cnt[:-1] > 0)
                if not np.any(valid):
                    continue

                cuts = np.flatnonzero(valid)
                lt = left_tot[cuts].astype(np.float64)
                lp = left_pos[cuts].astype(np.float64)
                rt = right_tot[cuts].astype(np.float64)
                rp = right_pos[cuts].astype(np.float64)

                pl = np.clip(lp / lt, 1e-12, 1.0 - 1e-12)
                pr = np.clip(rp / rt, 1e-12, 1.0 - 1e-12)
                hl = np.where((lp == 0) | (lp == lt), 0.0, -(pl * np.log2(pl) + (1.0 - pl) * np.log2(1.0 - pl)))
                hr = np.where((rp == 0) | (rp == rt), 0.0, -(pr * np.log2(pr) + (1.0 - pr) * np.log2(1.0 - pr)))
                weighted = (lt * hl + rt * hr) / tot

                gains = parent_imp - weighted
                j = int(np.argmax(gains))
                if gains[j] > best_gain:
                    best_gain = float(gains[j])
                    best_feat = int(f)
                    best_cut = int(cuts[j]) + cmin

            if best_feat == -1:
                nodes[node_id] = [-1, 0, pos, tot]
                return node_id

            mask = X[cur_idx, best_feat] <= best_cut
            left_id = build(cur_idx[mask], depth + 1)
            right_id = build(cur_idx[~mask], depth + 1)
            nodes[node_id] = [best_feat, best_cut, left_id, right_id]
            return node_id

        build(idx, 0)
        if return_oob:
            in_bag = np.zeros(n_ex, dtype=bool)
            in_bag[ex] = True
            results.append((nodes, np.flatnonzero(~in_bag).astype(np.int32)))
        else:
            results.append(nodes)
    return results


def eval_trees_vec(trees, X):
    n4 = X.shape[0]
    acc = np.zeros(n4, dtype=np.int64)
    for tree in trees:
        arr = np.array(tree, dtype=np.int32)
        node = np.zeros(n4, dtype=np.int32)
        while True:
            feat = arr[node, 0]
            active = feat != -1
            if not np.any(active):
                break
            act = np.flatnonzero(active)
            go = X[act, feat[act]] <= arr[node[act], 1]
            node[act] = np.where(go, arr[node[act], 2], arr[node[act], 3])
        acc += (arr[node, 2].astype(np.int64) + 1) * UNIT // (arr[node, 3].astype(np.int64) + 2)
    return (acc // len(trees)).reshape(n4 // 4, 4)


def eval_oob_on_train(trees_oob, X_tr, gold_tr):
    n = len(gold_tr)
    sums = np.zeros((n, 4), dtype=np.int64)
    cnts = np.zeros(n, dtype=np.int32)
    for tree, oob_ex in trees_oob:
        if oob_ex.size == 0:
            continue
        rows = (oob_ex[:, None] * 4 + np.arange(4)[None, :]).ravel()
        arr = np.array(tree, dtype=np.int32)
        node = np.zeros(rows.size, dtype=np.int32)
        while True:
            feat = arr[node, 0]
            active = feat != -1
            if not np.any(active):
                break
            act = np.flatnonzero(active)
            go = X_tr[rows[act], feat[act]] <= arr[node[act], 1]
            node[act] = np.where(go, arr[node[act], 2], arr[node[act], 3])
        vals = ((arr[node, 2].astype(np.int64) + 1) * UNIT // (arr[node, 3].astype(np.int64) + 2)).reshape(oob_ex.size, 4)
        sums[oob_ex] += vals
        cnts[oob_ex] += 1
    valid = cnts > 0
    scores = np.zeros((n, 4), dtype=np.int64)
    scores[valid] = sums[valid] // cnts[valid, None]
    preds = np.argmax(scores, axis=1)
    sorted_s = np.sort(scores, axis=1)
    margin = sorted_s[:, 3] - sorted_s[:, 2]
    is_err = valid & (preds != gold_tr)
    err_margins = margin[is_err]
    hi_cut = int(np.median(err_margins)) if err_margins.size else 0
    weights = np.zeros(n, dtype=np.int32)
    weights[is_err] = 1
    weights[is_err & (margin >= hi_cut)] = 4
    return weights, preds, int(is_err.sum()), int((is_err & (margin >= hi_cut)).sum())


def precompute_universe(train_rows, dev_rows, universe):
    """Build exact LOBO (train) and dev feature blocks plus calibrated net-resolution signals."""
    t0 = perf_counter()
    n_tr = len(train_rows)
    n_dev = len(dev_rows)
    art_tr = np.tile(np.arange(4, dtype=np.uint8), n_tr)[:, None]
    art_dev = np.tile(np.arange(4, dtype=np.uint8), n_dev)[:, None]
    y_tr = np.zeros(4 * n_tr, dtype=np.uint8)
    gold_tr = np.array([y for _, y, *_ in train_rows], dtype=np.int32)
    for i, y in enumerate(gold_tr):
        y_tr[4 * i + y] = 1

    tr_blocks, dev_blocks, addr_counts = [], [], []
    # Net discrete precision signals per schema on train LOBO:
    # sig_net[j][i] in {-4..+6}: rewards high-confidence correct class/gender/number, penalizes wrong!
    sig_net = []
    sig_win = []

    for s in universe:
        mem = Memory03((s,))
        for x, y, src, _ in train_rows:
            mem.learn(x, y, src)
        addr_counts.append(len(mem.table))

        bt = np.empty((4 * n_tr, 8), dtype=np.uint8)
        net = np.zeros(n_tr, dtype=np.int8)
        win = np.zeros(n_tr, dtype=np.uint8)
        for i, (x, y, src, _) in enumerate(train_rows):
            recs = list(mem.read(x, omit=src))
            ev = evidence(recs)
            for c in range(4):
                bt[4 * i + c] = ev[c][1:]
            rec = recs[0]
            counts = rec[:4]
            tot = counts[0] + counts[1] + counts[2] + counts[3]
            if tot == 0:
                continue
            row_y = ev[y][1:]  # (freq, apoyos, bloques, fraccion, genero, numero, ventaja, unanime)
            # Determine schema's strict multi-block top prediction (if any)
            hi = max(counts)
            pred_c = counts.index(hi)
            blks_pred = rec[4 + pred_c]
            sc = 0
            if blks_pred >= 2 and ev[pred_c][1 + 6] > 110:
                if pred_c == y:
                    sc += 4
                    win[i] = 1
                else:
                    sc -= 3
            # Strong gender & number signals (only when >= 65% or <= 35% to ignore prior echo)
            if row_y[4] >= 65:
                sc += 1
            elif row_y[4] <= 35:
                sc -= 1
            if row_y[5] >= 65:
                sc += 1
            elif row_y[5] <= 35:
                sc -= 1
            net[i] = sc
        tr_blocks.append(bt)
        sig_net.append(net)
        sig_win.append(win)

        bd = np.empty((4 * n_dev, 8), dtype=np.uint8)
        for i, (x, *_rest) in enumerate(dev_rows):
            ev = evidence(list(mem.read(x)))
            for c in range(4):
                bd[4 * i + c] = ev[c][1:]
        dev_blocks.append(bd)

    print(f"Precomputed {len(universe)} schemas in {perf_counter()-t0:.1f}s", flush=True)
    return dict(
        art_tr=art_tr, art_dev=art_dev, y_tr=y_tr, gold_tr=gold_tr,
        tr_blocks=tr_blocks, dev_blocks=dev_blocks, addr_counts=addr_counts,
        sig_net=sig_net, sig_win=sig_win,
    )


def evaluate_topology(pool, sel_indices, cache, gold_dev, unseen_ix, k_target, u_k,
                      n_trees=VERIFY_TREES, max_depth=VERIFY_DEPTH, return_oob=False):
    n_feat = 1 + 8 * len(sel_indices)
    max_f = max(4, min(24, round(2.0 * math.sqrt(n_feat))))
    all_seeds = [PROBE_SEED + t for t in range(n_trees)]
    chunks = [all_seeds[i::8] for i in range(8)]
    tasks = [(sel_indices, ch, max_depth, PROBE_MIN_LEAF, max_f, return_oob) for ch in chunks if ch]
    flat = [item for batch in pool.map(_fit_probe_batch, tasks) for item in batch]
    trees = [r[0] for r in flat] if return_oob else flat

    X_dev = np.hstack([cache["art_dev"]] + [cache["dev_blocks"][j] for j in sel_indices])
    scores = eval_trees_vec(trees, X_dev)
    preds = np.argmax(scores, axis=1)
    sorted_s = np.sort(scores, axis=1)
    margin = sorted_s[:, 3] - sorted_s[:, 2]

    sel = keep(margin.tolist(), k_target)
    err_k = sum(sel[i] and int(preds[i]) != gold_dev[i] for i in range(len(gold_dev)))
    err_full = sum(int(preds[i]) != gold_dev[i] for i in range(len(gold_dev)))
    u_sel = keep([int(margin[i]) for i in unseen_ix], u_k)
    u_err_k = sum(u_sel[j] and int(preds[unseen_ix[j]]) != gold_dev[unseen_ix[j]] for j in range(len(unseen_ix)))
    u_err_full = sum(int(preds[i]) != gold_dev[i] for i in unseen_ix)
    total_addr = sum(cache["addr_counts"][j] for j in sel_indices)
    obj = err_k + 0.25 * err_full + 0.15 * u_err_full + 0.005 * math.log2(1 + total_addr)
    metrics = dict(
        obj=round(obj, 4), err_k=err_k, err_full=err_full,
        u_err_k=u_err_k, u_err_full=u_err_full,
        slots=len(sel_indices), total_addr=total_addr,
    )
    if return_oob:
        X_tr = np.hstack([cache["art_tr"]] + [cache["tr_blocks"][j] for j in sel_indices])
        oob_w, _, n_err, n_stub = eval_oob_on_train(flat, X_tr, cache["gold_tr"])
        metrics["train_oob_err"] = n_err
        metrics["train_stubborn_err"] = n_stub
        return metrics, oob_w
    return metrics


def propose_candidates(sel_indices, oob_weights, cache, universe, top_k=8):
    """Calibrated Net Error-Resolution neurogenesis over unused schemas."""
    used = set(sel_indices)
    already_won = np.zeros_like(oob_weights, dtype=np.uint8)
    for j in sel_indices:
        already_won |= cache["sig_win"][j]

    scored = []
    for j in range(len(universe)):
        if j in used:
            continue
        # Net precision on stubborn errors + bonus for resolving errors NOT already won by T
        novel_bonus = (cache["sig_win"][j] & (1 - already_won)).astype(np.int32) * 3
        gain = float(np.dot(oob_weights, cache["sig_net"][j].astype(np.int32) + novel_bonus))
        mem_pen = 1.0 + 0.02 * math.log2(1.0 + cache["addr_counts"][j])
        scored.append((gain / mem_pen, j))
    scored.sort(reverse=True)
    return [j for _, j in scored[:top_k]], [(schema_name(universe[j]), round(sc, 1)) for sc, j in scored[:top_k]]


def run_discovery(pool, mode_name, init_indices, universe, cache, gold_dev, unseen_ix, k_target, u_k, max_slots=16):
    print(f"\n================ DISCOVERY MODE: {mode_name} (init={len(init_indices)}, max={max_slots}) ================", flush=True)
    cur = list(init_indices)
    history = []

    if cur:
        cur_m, oob_w = evaluate_topology(pool, cur, cache, gold_dev, unseen_ix, k_target, u_k, return_oob=True)
        print(f"  INIT ({len(cur)} slots): {cur_m}", flush=True)
    else:
        cur_m = dict(obj=1e9, err_k=9999, err_full=9999, u_err_k=9999, u_err_full=9999, slots=0, total_addr=0)
        oob_w = np.ones(len(cache["gold_tr"]), dtype=np.int32)

    best_cur = list(cur)
    best_m = dict(cur_m)
    no_improve = 0

    for rnd in range(1, max_slots + 1):
        if len(cur) >= max_slots:
            break
        cands, cand_info = propose_candidates(cur, oob_w, cache, universe, top_k=8)
        if not cands:
            break
        # Fast 16-tree screening of the 8 error-proposed schemas
        screened = []
        for cj in cands:
            ms = evaluate_topology(
                pool, cur + [cj], cache, gold_dev, unseen_ix, k_target, u_k,
                n_trees=SCREEN_TREES, max_depth=SCREEN_DEPTH, return_oob=False,
            )
            screened.append((ms["obj"], cj))
        screened.sort()
        # Verify top-2 screened candidates with full 32-tree depth-12 probe
        best_step = None
        for _, cj in screened[:2]:
            mv = evaluate_topology(pool, cur + [cj], cache, gold_dev, unseen_ix, k_target, u_k, return_oob=False)
            if best_step is None or mv["obj"] < best_step[0]["obj"]:
                best_step = (mv, cj)
        _, chosen = best_step
        cur.append(chosen)
        cur_m, oob_w = evaluate_topology(pool, cur, cache, gold_dev, unseen_ix, k_target, u_k, return_oob=True)
        improved = cur_m["obj"] < best_m["obj"] - 0.05
        if improved:
            best_cur = list(cur)
            best_m = dict(cur_m)
            no_improve = 0
        else:
            no_improve += 1
        history.append(dict(
            phase="grow", round=rnd, added=schema_name(universe[chosen]),
            added_addr=cache["addr_counts"][chosen], proposed=cand_info[:5],
            metrics=cur_m, improved=improved,
        ))
        print(f"  GROW r={rnd:2d} +{schema_name(universe[chosen]):22s} (addr={cache['addr_counts'][chosen]:5d}): "
              f"err@k={cur_m['err_k']:2d} full={cur_m['err_full']:3d} u_full={cur_m['u_err_full']:2d} "
              f"obj={cur_m['obj']:.2f} {'*' if improved else ''}  [top3={cand_info[:3]}]", flush=True)
        if no_improve >= 2 and len(cur) >= 10:
            break

    grown = list(best_cur)
    grown_m = dict(best_m)
    print(f"  GROWN PEAK ({len(grown)} slots): {[schema_name(universe[j]) for j in grown]} -> {grown_m}", flush=True)

    # Stage C: Synaptic pruning (backward elimination)
    pruned = list(grown)
    pruned_m = dict(grown_m)
    prune_rnd = 0
    while len(pruned) > 2:
        prune_rnd += 1
        # Screen all single-slot removals fast, then verify top-2 with 32-tree probe
        screen_drops = []
        for pos, sj in enumerate(pruned):
            trial = pruned[:pos] + pruned[pos + 1:]
            ms = evaluate_topology(
                pool, trial, cache, gold_dev, unseen_ix, k_target, u_k,
                n_trees=SCREEN_TREES, max_depth=SCREEN_DEPTH, return_oob=False,
            )
            screen_drops.append((ms["obj"], -cache["addr_counts"][sj], pos, sj))
        screen_drops.sort()
        best_drop = None
        for _, _, pos, sj in screen_drops[:3]:
            trial = pruned[:pos] + pruned[pos + 1:]
            mv = evaluate_topology(pool, trial, cache, gold_dev, unseen_ix, k_target, u_k, return_oob=False)
            if mv["obj"] <= pruned_m["obj"] + 0.05:
                key = (mv["obj"], -cache["addr_counts"][sj])
                if best_drop is None or key < best_drop[0]:
                    best_drop = (key, pos, sj, mv)
        if best_drop is None:
            break
        _, pos, sj, new_m = best_drop
        pruned.pop(pos)
        pruned_m = new_m
        history.append(dict(
            phase="prune", round=prune_rnd, removed=schema_name(universe[sj]),
            removed_addr=cache["addr_counts"][sj], metrics=new_m,
        ))
        print(f"  PRUNE r={prune_rnd:2d} -{schema_name(universe[sj]):22s} (addr={cache['addr_counts'][sj]:5d}): "
              f"err@k={new_m['err_k']:2d} full={new_m['err_full']:3d} u_full={new_m['u_err_full']:2d} "
              f"obj={new_m['obj']:.2f}", flush=True)

    print(f"  FINAL {mode_name} ({len(pruned)} slots): {[schema_name(universe[j]) for j in pruned]} -> {pruned_m}", flush=True)
    return dict(
        mode=mode_name,
        grown_indices=grown,
        grown_schemas=[schema_to_json(universe[j]) for j in grown],
        grown_names=[schema_name(universe[j]) for j in grown],
        grown_metrics=grown_m,
        final_indices=pruned,
        final_schemas=[schema_to_json(universe[j]) for j in pruned],
        final_names=[schema_name(universe[j]) for j in pruned],
        final_metrics=pruned_m,
        history=history,
    )


def eval_perceptron_on_schemas(train_rows, dev_rows, schemas, gold_dev, unseen_ix, k_target, u_k):
    def feats(x):
        out = [("bias",)]
        for s in schemas:
            k = eval_schema(s, x)
            if k is not None:
                out.append(k)
        return tuple(out)

    w = defaultdict(lambda: [0] * 4)
    agg = defaultdict(lambda: [0] * 4)
    samples = [(feats(x), y) for x, y, *_ in train_rows]
    rng = random.Random(1729)
    remaining = 5 * len(samples)
    for _ in range(5):
        rng.shuffle(samples)
        for keys, y in samples:
            a = [0, 0, 0, 0]
            for k in keys:
                wk = w.get(k)
                if wk:
                    a[0] += wk[0]; a[1] += wk[1]; a[2] += wk[2]; a[3] += wk[3]
            z = a.index(max(a))
            if z != y:
                for k in keys:
                    w[k][y] += 1; w[k][z] -= 1
                    agg[k][y] += remaining; agg[k][z] -= remaining
            remaining -= 1
    pp = []
    for x, *_ in dev_rows:
        a = [0, 0, 0, 0]
        for k in feats(x):
            wk = agg.get(k)
            if wk:
                a[0] += wk[0]; a[1] += wk[1]; a[2] += wk[2]; a[3] += wk[3]
        z = a.index(max(a))
        a.sort()
        pp.append((z, a[-1] - a[-2]))
    sel = keep([p[1] for p in pp], k_target)
    err_k = sum(sel[i] and pp[i][0] != gold_dev[i] for i in range(len(gold_dev)))
    err_full = sum(pp[i][0] != gold_dev[i] for i in range(len(gold_dev)))
    u_sel = keep([pp[i][1] for i in unseen_ix], u_k)
    u_err_k = sum(u_sel[j] and pp[unseen_ix[j]][0] != gold_dev[unseen_ix[j]] for j in range(len(unseen_ix)))
    u_err_full = sum(pp[i][0] != gold_dev[i] for i in unseen_ix)
    return dict(err_k=err_k, err_full=err_full, u_err_k=u_err_k, u_err_full=u_err_full, keys=len(agg))


def main():
    t0 = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows, train_seen, _, _ = load03("train")
    dev_rows, _, _, _ = load03("gsd_dev", train_seen)
    gold_dev = [y for _, y, *_ in dev_rows]
    words = {x[1] for x, *_ in train_rows}
    unseen_ix = [i for i in range(len(dev_rows)) if dev_rows[i][0][1] not in words]
    k_target = round(len(dev_rows) * 6189 / 7175)
    u_k = round(len(unseen_ix) * 6189 / 7175)

    universe = candidate_universe()
    u_idx = {s: i for i, s in enumerate(universe)}
    legacy_idx = [u_idx[s] for s in legacy_v02_topology()]
    print(f"Candidate universe: {len(universe)} schemas. Legacy 0.2 slots all in U: {len(legacy_idx)==12}", flush=True)

    cache = precompute_universe(train_rows, dev_rows, universe)

    with ProcessPoolExecutor(
        max_workers=8,
        initializer=_init_pool,
        initargs=(cache["art_tr"], cache["tr_blocks"], cache["y_tr"]),
    ) as pool:
        base_m = evaluate_topology(pool, legacy_idx, cache, gold_dev, unseen_ix, k_target, u_k, return_oob=False)
        print(f"\nBASELINE 0.2 (12 legacy slots, 32-tree probe): {base_m}", flush=True)

        res_tabula = run_discovery(pool, "tabula_rasa", [], universe, cache, gold_dev, unseen_ix, k_target, u_k, max_slots=16)
        res_seeded = run_discovery(pool, "seeded_v02", legacy_idx, universe, cache, gold_dev, unseen_ix, k_target, u_k, max_slots=18)

    for label, res in [("tabula_rasa", res_tabula), ("seeded_v02", res_seeded)]:
        schemas = tuple(universe[j] for j in res["final_indices"])
        pm = eval_perceptron_on_schemas(train_rows, dev_rows, schemas, gold_dev, unseen_ix, k_target, u_k)
        res["dev_matched_perceptron"] = pm
        print(f"\nGSD dev Matched-Topology Perceptron ({label}, {len(schemas)} slots): {pm}", flush=True)

    p_all = eval_perceptron_on_schemas(train_rows, dev_rows, universe, gold_dev, unseen_ix, k_target, u_k)
    p_02 = eval_perceptron_on_schemas(train_rows, dev_rows, legacy_v02_topology(), gold_dev, unseen_ix, k_target, u_k)
    print(f"GSD dev Legacy-0.2 Perceptron (12 slots): {p_02}", flush=True)
    print(f"GSD dev All-76-Candidates Perceptron: {p_all}", flush=True)

    if res_tabula["final_metrics"]["obj"] <= res_seeded["final_metrics"]["obj"] + 1.0:
        chosen_mode = "tabula_rasa"
        winner = res_tabula
    else:
        chosen_mode = "seeded_v02"
        winner = res_seeded

    out_data = dict(
        chosen_mode=chosen_mode,
        chosen_topology=winner["final_schemas"],
        chosen_names=winner["final_names"],
        grown_topology=winner["grown_schemas"],
        grown_names=winner["grown_names"],
        universe_size=len(universe),
        discovery_seconds=perf_counter() - t0,
        baseline_02_dev=base_m,
        perceptron_02_dev=p_02,
        perceptron_all76_dev=p_all,
        tabula_rasa=res_tabula,
        seeded_v02=res_seeded,
    )
    (OUT / "discovery_dev.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"\nCHOSEN TOPOLOGY ({chosen_mode}, {len(winner['final_names'])} slots, {out_data['discovery_seconds']:.1f}s): {winner['final_names']}", flush=True)
    print(f"Saved {OUT / 'discovery_dev.json'}", flush=True)


if __name__ == "__main__":
    main()
