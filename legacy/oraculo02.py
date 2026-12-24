"""Independent reference oracle for ALANA 0.2 Memory LOBO exactness.
Rebuilds raw hit counts and distinct-source sets from scratch for every omitted
block (without using Memory, parts, or incremental subtraction) and verifies
zero discrepancies across every slot and every query.
"""
from collections import defaultdict
from time import perf_counter
import json
from alana import branches
from alana02 import Memory, LAYOUT, OUT, ZERO
from corpus02 import load02


def raw_slots(x):
    for width, keys in zip(LAYOUT, branches(x), strict=True):
        yield from (None for _ in range(width - len(keys)))
        yield from keys


def rebuild_tables(rows, skip_source):
    """Independent reference: raw counts and explicit sets of source IDs."""
    counts = defaultdict(lambda: [0, 0, 0, 0])
    sources = defaultdict(lambda: (set(), set(), set(), set()))
    for x, y, s, _ in rows:
        if s == skip_source:
            continue
        for key in raw_slots(x):
            if key is None:
                continue
            counts[key][y] += 1
            sources[key][y].add(s)
    return counts, sources


def ref_read(tables, x):
    counts, sources = tables
    out = []
    for key in raw_slots(x):
        if key is None or key not in counts:
            out.append(ZERO)
        else:
            c = counts[key]
            s = sources[key]
            out.append((c[0], c[1], c[2], c[3], len(s[0]), len(s[1]), len(s[2]), len(s[3])))
    return out


def verify_splits(split_names=("gsd", "ancora")):
    train, seen_tr, ids, meta = load02("train")
    targets = {name: load02(name, seen_tr)[0] for name in split_names}
    t0 = perf_counter()
    mem = Memory()
    for x, y, s, _ in train:
        mem.learn(x, y, s)
    t1 = perf_counter()

    mismatches = 0
    checks = 0
    slot_checks = 0
    detail = []

    for group_name in [None] + list(ids):
        omit_id = None if group_name is None else ids[group_name]
        a = perf_counter()
        tables = rebuild_tables(train, omit_id)
        b = perf_counter()
        per_split = {}
        for name, rows in targets.items():
            wrong = changed = 0
            for x, _, _, qid in rows:
                got = list(mem.read(x, omit=omit_id))
                ref = ref_read(tables, x)
                checks += 1
                slot_checks += len(got)
                if got != ref:
                    wrong += 1
                    mismatches += 1
                    if mismatches <= 5:
                        print("Discrepancia LOBO", group_name, qid, got, ref, flush=True)
                if omit_id is not None and got != list(mem.read(x, omit=None)):
                    changed += 1
            per_split[name] = dict(n=len(rows), changed=changed, wrong=wrong)
        c = perf_counter()
        detail.append(dict(omitted=group_name, ref_train_s=b - a, ref_check_s=c - b, check=per_split))
        print(f"LOBO oracle omit={group_name}: {per_split}", flush=True)

    # Also verify exact LOBO on all 38,347 training examples themselves (one pass per block)
    train_by_block = defaultdict(list)
    for row in train:
        train_by_block[row[2]].append(row)
    train_checks = 0
    train_mismatches = 0
    for group_name, gid in ids.items():
        tables = rebuild_tables(train, gid)
        for x, _, s, qid in train_by_block[gid]:
            got = list(mem.read(x, omit=s))
            ref = ref_read(tables, x)
            train_checks += 1
            if got != ref:
                train_mismatches += 1
                if train_mismatches <= 5:
                    print("Discrepancia train LOBO", group_name, qid, flush=True)

    report = dict(
        train=meta,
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
    (OUT / "oraculo02.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(f"Oracle 0.2 DONE: exam_checks={checks} ({slot_checks} slots), train_lobo={train_checks}, mismatches={report['total_mismatches']}", flush=True)
    assert report["total_mismatches"] == 0
    return report


if __name__ == "__main__":
    verify_splits()
