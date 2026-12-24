"""Independent LOBO reference oracle for ALANA 0.3 dynamic topology.
Rebuilds raw hit counts and explicit distinct-source sets from scratch for every
omitted training block over the discovered topology (without using Memory03 or
incremental subtraction) and asserts zero discrepancies.
"""
from collections import defaultdict
import json
from time import perf_counter
from alana03 import Alana03, Memory03, OUT, ZERO, eval_schema, schema_name
from corpus03 import load03


def rebuild_tables(topology, rows, skip_source):
    counts = defaultdict(lambda: [0, 0, 0, 0])
    sources = defaultdict(lambda: (set(), set(), set(), set()))
    for x, y, s, _ in rows:
        if s == skip_source:
            continue
        for schema in topology:
            key = eval_schema(schema, x)
            if key is None:
                continue
            counts[key][y] += 1
            sources[key][y].add(s)
    return counts, sources


def ref_read(topology, tables, x):
    counts, sources = tables
    out = []
    for schema in topology:
        key = eval_schema(schema, x)
        if key is None or key not in counts:
            out.append(ZERO)
        else:
            c = counts[key]
            s = sources[key]
            out.append((c[0], c[1], c[2], c[3], len(s[0]), len(s[1]), len(s[2]), len(s[3])))
    return out


def main():
    net = Alana03.load(OUT / "alana03.json.gz")
    topology = net.topology
    train, seen_tr, ids, meta = load03("train")
    targets = {name: load03(name, seen_tr)[0] for name in ("gsd", "ancora")}

    t0 = perf_counter()
    mem = Memory03(topology)
    for x, y, s, _ in train:
        mem.learn(x, y, s)
    t1 = perf_counter()

    mismatches = checks = slot_checks = 0
    detail = []

    for group_name in [None] + list(ids):
        omit_id = None if group_name is None else ids[group_name]
        a = perf_counter()
        tables = rebuild_tables(topology, train, omit_id)
        b = perf_counter()
        per_split = {}
        for name, rows in targets.items():
            wrong = changed = 0
            for x, _, _, qid in rows:
                got = list(mem.read(x, omit=omit_id))
                ref = ref_read(topology, tables, x)
                checks += 1
                slot_checks += len(got)
                if got != ref:
                    wrong += 1
                    mismatches += 1
                    if mismatches <= 5:
                        print("Discrepancia LOBO 0.3", group_name, qid, flush=True)
                if omit_id is not None and got != list(mem.read(x, omit=None)):
                    changed += 1
            per_split[name] = dict(n=len(rows), changed=changed, wrong=wrong)
        c = perf_counter()
        detail.append(dict(omitted=group_name, ref_train_s=b - a, ref_check_s=c - b, check=per_split))
        print(f"LOBO oracle 0.3 omit={group_name}: {per_split}", flush=True)

    train_by_block = defaultdict(list)
    for row in train:
        train_by_block[row[2]].append(row)
    train_checks = train_mismatches = 0
    for group_name, gid in ids.items():
        tables = rebuild_tables(topology, train, gid)
        for x, _, s, qid in train_by_block[gid]:
            got = list(mem.read(x, omit=s))
            ref = ref_read(topology, tables, x)
            train_checks += 1
            if got != ref:
                train_mismatches += 1
                if train_mismatches <= 5:
                    print("Discrepancia train LOBO 0.3", group_name, qid, flush=True)

    report = dict(
        train=meta,
        topology_names=[schema_name(s) for s in topology],
        slots=len(topology),
        mem_train_s=t1 - t0,
        exam_checks=checks,
        exam_slot_checks=slot_checks,
        exam_mismatches=mismatches,
        train_lobo_checks=train_checks,
        train_lobo_mismatches=train_mismatches,
        total_mismatches=mismatches + train_mismatches,
        detail=detail,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oraculo03.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(
        f"Oracle 0.3 DONE: slots={len(topology)}, exam_checks={checks} ({slot_checks} slots), "
        f"train_lobo={train_checks}, mismatches={report['total_mismatches']}",
        flush=True,
    )
    assert report["total_mismatches"] == 0


if __name__ == "__main__":
    main()
