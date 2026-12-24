"""Train and lock ALANA 0.2 artifacts exclusively on Spanish GSD train (UD r2.15).
Touches ONLY GSD train (zero dev/exam leakage). Writes frozen models and
resultados/v02/LOCK.json with SHA-256 digests of code and artifacts BEFORE
any exam evaluation is allowed to run.
"""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import platform
import random
from time import perf_counter
import numpy as np

from alana02 import Alana02, Memory, NAMES, OUT, ROOT, evidence
from corpus02 import FILES02, load02
from evaluar import AveragePerceptron

CONFIG = dict(
    n_trees=96,
    max_depth=12,
    min_leaf=20,
    max_features=20,
    criterion="entropy",
    seed_base=202600,
    bag="example",
)

CODE_FILES = (
    "alana.py",
    "alana02.py",
    "corpus.py",
    "corpus02.py",
    "evaluar.py",
    "entrenar02.py",
    "evaluar02.py",
    "Alana02.lean",
)

_G_X = None
_G_Y = None


def _init_worker(X, y):
    global _G_X, _G_Y
    _G_X = X
    _G_Y = y


def _fit_one_tree(args):
    seed, max_depth, min_leaf, max_features, criterion, bag = args
    X = _G_X
    y = _G_Y
    rng = np.random.default_rng(seed)
    n_rows, n_features = X.shape
    n_ex = n_rows // 4
    if bag == "example":
        ex = rng.integers(0, n_ex, size=n_ex)
        idx = (ex[:, None] * 4 + np.arange(4)[None, :]).ravel()
    else:
        idx = np.arange(n_rows, dtype=np.int32)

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
        if criterion == "gini":
            parent_imp = 2.0 * p0 * (1.0 - p0)
        else:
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

            if criterion == "gini":
                gl = 2.0 * (lp / lt) * (1.0 - lp / lt)
                gr = 2.0 * (rp / rt) * (1.0 - rp / rt)
                weighted = (lt * gl + rt * gr) / tot
            else:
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
    return nodes


def build_features(mem, rows, use_omit=True):
    X_list = []
    y_list = []
    for x, y, s, _ in rows:
        recs = list(mem.read(x, omit=s if use_omit else None))
        X_list.extend(evidence(recs))
        for i in range(4):
            y_list.append(1 if i == y else 0)
    return np.array(X_list, dtype=np.uint8), np.array(y_list, dtype=np.uint8)


def fit_forest(X, y, cfg=CONFIG, workers=8):
    tasks = [
        (cfg["seed_base"] + t, cfg["max_depth"], cfg["min_leaf"],
         cfg["max_features"], cfg["criterion"], cfg["bag"])
        for t in range(cfg["n_trees"])
    ]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(X, y)) as ex:
        return list(ex.map(_fit_one_tree, tasks))


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_perceptron(perc, path):
    rows = [[list(k), v] for k, v in sorted(perc.w.items(), key=lambda kv: repr(kv[0]))]
    raw = json.dumps({"model": "AveragePerceptron", "epochs": 5, "seed": 1729, "w": rows},
                     separators=(",", ":"), ensure_ascii=False).encode("utf8")
    path.write_bytes(gzip.compress(raw, mtime=0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows, _, train_ids, train_meta = load02("train")
    assert len(train_ids) == 29 and len(train_rows) == 38347

    # 1. Train ALANA 0.2 (LOBO)
    t0 = perf_counter()
    mem = Memory()
    for x, y, s, _ in train_rows:
        mem.learn(x, y, s)
    t_mem = perf_counter() - t0

    t1 = perf_counter()
    X_lobo, y_lobo = build_features(mem, train_rows, use_omit=True)
    t_lobo = perf_counter() - t1

    t2 = perf_counter()
    trees = fit_forest(X_lobo, y_lobo, CONFIG)
    t_forest = perf_counter() - t2

    model = Alana02(mem, trees)
    main_path = OUT / "alana02.json.gz"
    model.save(main_path)
    print(f"ALANA 0.2 saved: {main_path.stat().st_size} bytes "
          f"(mem={t_mem:.2f}s, lobo={t_lobo:.2f}s, forest={t_forest:.2f}s)", flush=True)

    # 2. Ablation: no-LOBO (omit=None)
    t3 = perf_counter()
    X_nl, y_nl = build_features(mem, train_rows, use_omit=False)
    trees_nl = fit_forest(X_nl, y_nl, CONFIG)
    nolobo_path = OUT / "alana02_nolobo.json.gz"
    Alana02(mem, trees_nl).save(nolobo_path)
    t_nolobo = perf_counter() - t3
    print(f"ALANA 0.2 no-LOBO saved: {nolobo_path.stat().st_size} bytes ({t_nolobo:.2f}s)", flush=True)

    # 3. Negative control: shuffled labels (seed 51)
    t4 = perf_counter()
    labels_shuf = [y for _, y, *_ in train_rows]
    random.Random(51).shuffle(labels_shuf)
    shuf_rows = [(x, ys, s, qid) for (x, _, s, qid), ys in zip(train_rows, labels_shuf, strict=True)]
    mem_shuf = Memory()
    for x, y, s, _ in shuf_rows:
        mem_shuf.learn(x, y, s)
    X_sh, y_sh = build_features(mem_shuf, shuf_rows, use_omit=True)
    trees_sh = fit_forest(X_sh, y_sh, CONFIG)
    shuf_path = OUT / "alana02_shuffled.json.gz"
    Alana02(mem_shuf, trees_sh).save(shuf_path)
    t_shuf = perf_counter() - t4
    print(f"ALANA 0.2 shuffled saved: {shuf_path.stat().st_size} bytes ({t_shuf:.2f}s)", flush=True)

    # 4. Control baseline: exact AveragePerceptron (5 epochs, seed 1729)
    t5 = perf_counter()
    perc = AveragePerceptron(train_rows)
    t_perc = perf_counter() - t5
    perc_path = OUT / "perceptron_ref.json.gz"
    dump_perceptron(perc, perc_path)
    print(f"Perceptron reference saved: {perc_path.stat().st_size} bytes ({t_perc:.2f}s)", flush=True)

    # 5. Lock SHA-256 hashes of all code and trained artifacts before any exam evaluation
    code_hashes = {name: sha256_file(ROOT / name) for name in CODE_FILES}
    artifact_hashes = {
        p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p))
        for p in (main_path, nolobo_path, shuf_path, perc_path)
    }
    lock = dict(
        version="0.2",
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        config=CONFIG,
        fields_count=len(NAMES),
        train_meta=train_meta,
        train_sha256=FILES02["train"][2],
        addresses=len(mem.table),
        total_nodes=sum(len(t) for t in trees),
        avg_nodes_per_tree=sum(len(t) for t in trees) / len(trees),
        timings=dict(
            memory_s=t_mem,
            lobo_features_s=t_lobo,
            forest_s=t_forest,
            alana02_total_s=t_mem + t_lobo + t_forest,
            nolobo_s=t_nolobo,
            shuffled_s=t_shuf,
            perceptron_s=t_perc,
        ),
        code_sha256=code_hashes,
        artifacts=artifact_hashes,
    )
    lock_path = OUT / "LOCK.json"
    lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"LOCK.json written with {len(code_hashes)} code hashes and {len(artifact_hashes)} artifact hashes.", flush=True)


if __name__ == "__main__":
    main()
