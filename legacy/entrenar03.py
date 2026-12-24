"""Train and hash-lock ALANA 0.3 and all fair control models exclusively on GSD train.
Reads discovered topology from resultados/v03/discovery_dev.json, trains ONLY on
GSD train (zero dev/exam leakage), and writes resultados/v03/LOCK.json BEFORE
any exam evaluation can execute.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import platform
import random
from time import perf_counter
import numpy as np

from alana03 import (
    Alana03,
    Memory03,
    OUT,
    ROOT,
    candidate_universe,
    canonical_schema,
    eval_schema,
    evidence,
    feature_names,
    legacy_v02_topology,
    schema_name,
    schema_to_json,
)
from corpus03 import FILES03, load03

FOREST_CFG = dict(
    n_trees=96,
    max_depth=12,
    min_leaf=20,
    criterion="entropy",
    seed_base=303600,
    bag="example",
)

CODE_FILES = (
    "alana.py",
    "alana03.py",
    "corpus03.py",
    "descubrir03.py",
    "entrenar03.py",
    "evaluar03.py",
    "Alana03.lean",
)

_G_X = None
_G_Y = None


def _init_worker(X, y):
    global _G_X, _G_Y
    _G_X = X
    _G_Y = y


def _fit_tree(args):
    seed, max_depth, min_leaf, max_features = args
    X = _G_X
    y = _G_Y
    rng = np.random.default_rng(seed)
    n_rows, n_features = X.shape
    n_ex = n_rows // 4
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
    return nodes


def train_alana03(topology, rows, use_omit=True, cfg=FOREST_CFG):
    t0 = perf_counter()
    mem = Memory03(topology)
    for x, y, s, _ in rows:
        mem.learn(x, y, s)
    t_mem = perf_counter() - t0

    t1 = perf_counter()
    X_list, y_list = [], []
    for x, y, s, _ in rows:
        recs = list(mem.read(x, omit=s if use_omit else None))
        X_list.extend(evidence(recs))
        for c in range(4):
            y_list.append(1 if c == y else 0)
    X = np.array(X_list, dtype=np.uint8)
    y_arr = np.array(y_list, dtype=np.uint8)
    t_feat = perf_counter() - t1

    t2 = perf_counter()
    max_f = max(4, min(24, round(2.0 * math.sqrt(X.shape[1]))))
    tasks = [
        (cfg["seed_base"] + t, cfg["max_depth"], cfg["min_leaf"], max_f)
        for t in range(cfg["n_trees"])
    ]
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(X, y_arr)) as ex:
        trees = list(ex.map(_fit_tree, tasks))
    t_forest = perf_counter() - t2
    return Alana03(topology, mem, trees), dict(
        memory_s=t_mem, lobo_features_s=t_feat, forest_s=t_forest,
        total_s=t_mem + t_feat + t_forest, max_features=max_f,
        addresses=len(mem.table), total_nodes=sum(len(t) for t in trees),
    )


class SchemaPerceptron:
    """Exact 5-epoch Averaged Perceptron (seed 1729) parameterized by any discrete schema topology."""

    def __init__(self, topology, rows, epochs=5):
        self.topology = tuple(canonical_schema(s) for s in topology)
        w = defaultdict(lambda: [0, 0, 0, 0])
        agg = defaultdict(lambda: [0, 0, 0, 0])
        samples = [(self.keys(x), y) for x, y, *_ in rows]
        rng = random.Random(1729)
        remaining = epochs * len(samples)
        for _ in range(epochs):
            rng.shuffle(samples)
            for ks, y in samples:
                a = [0, 0, 0, 0]
                for k in ks:
                    wk = w.get(k)
                    if wk:
                        a[0] += wk[0]; a[1] += wk[1]; a[2] += wk[2]; a[3] += wk[3]
                z = a.index(max(a))
                if z != y:
                    for k in ks:
                        w[k][y] += 1; w[k][z] -= 1
                        agg[k][y] += remaining; agg[k][z] -= remaining
                remaining -= 1
        self.w = dict(agg)

    def keys(self, x):
        out = [("bias",)]
        for s in self.topology:
            k = eval_schema(s, x)
            if k is not None:
                out.append(k)
        return tuple(out)

    def read(self, x):
        a = [0, 0, 0, 0]
        for k in self.keys(x):
            wk = self.w.get(k)
            if wk:
                a[0] += wk[0]; a[1] += wk[1]; a[2] += wk[2]; a[3] += wk[3]
        z = a.index(max(a))
        a.sort()
        return z, a[-1] - a[-2]

    def save(self, path):
        data = {
            "model": "SchemaPerceptron",
            "epochs": 5,
            "seed": 1729,
            "topology": [schema_to_json(s) for s in self.topology],
            "w": [[schema_to_json(k), v] for k, v in sorted(self.w.items(), key=lambda kv: repr(kv[0]))],
        }
        raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf8")
        path.write_bytes(gzip.compress(raw, mtime=0))

    @classmethod
    def load(cls, path):
        d = json.loads(gzip.decompress(path.read_bytes()))
        obj = cls.__new__(cls)
        obj.topology = tuple(canonical_schema(s) for s in d["topology"])
        obj.w = {canonical_schema(k): v for k, v in d["w"]}
        return obj


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    disc_path = OUT / "discovery_dev.json"
    if not disc_path.exists():
        raise FileNotFoundError("Ejecuta primero descubrir03.py")
    disc = json.loads(disc_path.read_text(encoding="utf8"))

    chosen_topo = tuple(canonical_schema(s) for s in disc["chosen_topology"])
    tabula_topo = tuple(canonical_schema(s) for s in disc["tabula_rasa"]["final_schemas"])
    tabula_grown_topo = tuple(canonical_schema(s) for s in disc["tabula_rasa"]["grown_schemas"])
    universe = candidate_universe()
    rng_rand = random.Random(30307)
    random_topo = tuple(rng_rand.sample(universe, len(chosen_topo)))
    legacy_topo = legacy_v02_topology()

    train_rows, _, train_ids, train_meta = load03("train")
    assert len(train_ids) == 29 and len(train_rows) == 38347

    print(f"Training ALANA 0.3 on {len(chosen_topo)} discovered slots: {[schema_name(s) for s in chosen_topo]}", flush=True)
    net_main, t_main = train_alana03(chosen_topo, train_rows, use_omit=True)
    p_main = OUT / "alana03.json.gz"
    net_main.save(p_main)
    print(f"  alana03.json.gz: {p_main.stat().st_size} bytes, timings={t_main}", flush=True)

    # Ablation: Tabula Rasa (10 pruned slots invented from ZERO human slots!)
    net_tab, t_tab = train_alana03(tabula_topo, train_rows, use_omit=True)
    p_tab = OUT / "alana03_tabula.json.gz"
    net_tab.save(p_tab)
    print(f"  alana03_tabula.json.gz: {p_tab.stat().st_size} bytes (slots={len(tabula_topo)})", flush=True)

    # Ablation: Tabula Rasa BEFORE synaptic pruning (12 grown slots)
    net_grown, t_grown = train_alana03(tabula_grown_topo, train_rows, use_omit=True)
    p_grown = OUT / "alana03_grown.json.gz"
    net_grown.save(p_grown)
    print(f"  alana03_grown.json.gz: {p_grown.stat().st_size} bytes (slots={len(tabula_grown_topo)})", flush=True)

    # Ablation: random topology of equal size
    net_rand, t_rand = train_alana03(random_topo, train_rows, use_omit=True)
    p_rand = OUT / "alana03_random.json.gz"
    net_rand.save(p_rand)
    print(f"  alana03_random.json.gz: {p_rand.stat().st_size} bytes, slots={[schema_name(s) for s in random_topo]}", flush=True)

    # Ablation: no-LOBO
    net_nl, t_nl = train_alana03(chosen_topo, train_rows, use_omit=False)
    p_nl = OUT / "alana03_nolobo.json.gz"
    net_nl.save(p_nl)
    print(f"  alana03_nolobo.json.gz: {p_nl.stat().st_size} bytes", flush=True)

    # Negative control: shuffled labels (seed 51)
    shuf_labels = [y for _, y, *_ in train_rows]
    random.Random(51).shuffle(shuf_labels)
    shuf_rows = [(x, ys, s, qid) for (x, _, s, qid), ys in zip(train_rows, shuf_labels, strict=True)]
    net_sh, t_sh = train_alana03(chosen_topo, shuf_rows, use_omit=True)
    p_sh = OUT / "alana03_shuffled.json.gz"
    net_sh.save(p_sh)
    print(f"  alana03_shuffled.json.gz: {p_sh.stat().st_size} bytes", flush=True)

    # Control B: Matched-Topology Perceptron (same discovered keys!)
    tb0 = perf_counter()
    perc_matched = SchemaPerceptron(chosen_topo, train_rows)
    tb = perf_counter() - tb0
    p_pm = OUT / "perceptron_matched.json.gz"
    perc_matched.save(p_pm)
    print(f"  perceptron_matched.json.gz: {p_pm.stat().st_size} bytes ({tb:.2f}s, {len(perc_matched.w)} keys)", flush=True)

    # Control C: All-76-Candidates Perceptron (no pruning)
    tc0 = perf_counter()
    perc_all76 = SchemaPerceptron(universe, train_rows)
    tc = perf_counter() - tc0
    p_pa = OUT / "perceptron_all76.json.gz"
    perc_all76.save(p_pa)
    print(f"  perceptron_all76.json.gz: {p_pa.stat().st_size} bytes ({tc:.2f}s, {len(perc_all76.w)} keys)", flush=True)

    # Control A: Legacy-0.2 Perceptron (12 keys)
    ta0 = perf_counter()
    perc_legacy = SchemaPerceptron(legacy_topo, train_rows)
    ta = perf_counter() - ta0
    p_pl = OUT / "perceptron_legacy02.json.gz"
    perc_legacy.save(p_pl)
    print(f"  perceptron_legacy02.json.gz: {p_pl.stat().st_size} bytes ({ta:.2f}s)", flush=True)

    # Save standalone topology.json
    topo_path = OUT / "topology.json"
    topo_doc = dict(
        mode=disc["chosen_mode"],
        chosen_schemas=[schema_to_json(s) for s in chosen_topo],
        chosen_names=[schema_name(s) for s in chosen_topo],
        tabula_schemas=[schema_to_json(s) for s in tabula_topo],
        tabula_names=[schema_name(s) for s in tabula_topo],
        tabula_grown_schemas=[schema_to_json(s) for s in tabula_grown_topo],
        tabula_grown_names=[schema_name(s) for s in tabula_grown_topo],
        random_schemas=[schema_to_json(s) for s in random_topo],
        random_names=[schema_name(s) for s in random_topo],
    )
    topo_path.write_text(json.dumps(topo_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # Lock SHA-256 digests of ALL code and artifacts before ANY exam evaluation!
    code_hashes = {name: sha256_file(ROOT / name) for name in CODE_FILES}
    artifact_paths = (p_main, p_tab, p_grown, p_rand, p_nl, p_sh, p_pm, p_pa, p_pl, topo_path, disc_path)
    artifact_hashes = {
        p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p))
        for p in artifact_paths
    }
    lock = dict(
        version="0.3",
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        forest_cfg=FOREST_CFG,
        discovery_mode=disc["chosen_mode"],
        topology_names=[schema_name(s) for s in chosen_topo],
        tabula_names=[schema_name(s) for s in tabula_topo],
        tabula_grown_names=[schema_name(s) for s in tabula_grown_topo],
        random_names=[schema_name(s) for s in random_topo],
        fields_count=len(feature_names(chosen_topo)),
        train_meta=train_meta,
        train_sha256=FILES03["train"][2],
        timings=dict(
            alana03=t_main,
            alana03_tabula=t_tab,
            alana03_tabula_grown=t_grown,
            alana03_random=t_rand,
            alana03_nolobo=t_nl,
            alana03_shuffled=t_sh,
            perc_matched_s=tb,
            perc_all76_s=tc,
            perc_legacy_s=ta,
        ),
        code_sha256=code_hashes,
        artifacts=artifact_hashes,
    )
    (OUT / "LOCK.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"LOCK.json written with {len(code_hashes)} code hashes and {len(artifact_hashes)} artifact hashes.", flush=True)


if __name__ == "__main__":
    main()
