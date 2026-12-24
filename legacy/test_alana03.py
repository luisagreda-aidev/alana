"""Automated verification suite for ALANA 0.3 (stdlib only)."""
import csv
import hashlib
import itertools
import json
import random
import unittest

from alana import ARTICLES
from alana03 import (
    Alana03,
    MAX_SLOTS,
    Memory03,
    OUT,
    ROOT,
    UNIT,
    candidate_universe,
    eval_schema,
    fire,
    keep,
    legacy_v02_topology,
)
from consultar import parse
from oraculo03 import rebuild_tables, ref_read


class TestAlana03(unittest.TestCase):
    def test_universe_contains_legacy_and_no_collisions(self):
        u = candidate_universe()
        self.assertEqual(len(u), len(set(u)))
        for s in legacy_v02_topology():
            self.assertIn(s, u)
        # Distinct schemas producing identical strings ("a") must produce distinct tagged keys
        x = ("a", "a", "a")
        k_pref = eval_schema(("U", ("P", 1, 1)), x)
        k_suf = eval_schema(("U", ("S", 1, 1)), x)
        k_word = eval_schema(("U", ("W", 1)), x)
        self.assertEqual(len({k_pref, k_suf, k_word}), 3)

    def test_dynamic_memory_lobo_exhaustive_small(self):
        topo = (
            ("U", ("W", 1)),
            ("U", ("S", 2, 2)),
            ("B", ("P", 1, 1), ("S", 1, 1)),
            ("B", ("K", 1), ("W", 2)),
        )
        x = ("de", "agua", "necesitan")
        events = [(y, s) for y in range(2) for s in range(3)]
        for n in range(5):
            for hist in itertools.product(events, repeat=n):
                mem = Memory03(topo)
                rows = [(x, y, s, str(i)) for i, (y, s) in enumerate(hist)]
                for _, y, s, _ in rows:
                    mem.learn(x, y, s)
                for omit in (None, 0, 1, 2, 9):
                    got = list(mem.read(x, omit=omit))
                    ref = ref_read(topo, rebuild_tables(topo, rows, omit), x)
                    self.assertEqual(got, ref)
                    for rec in got:
                        for c in range(4):
                            self.assertLessEqual(rec[4 + c], rec[c])

    def test_max_slots_enforced_and_frozen_snapshot(self):
        u = candidate_universe()
        with self.assertRaises(ValueError):
            Memory03(u[: MAX_SLOTS + 1])
        topo = u[:4]
        rows = [(("en", "plaza", "de"), 1, 2), (("que", "virus", "necesitan"), 2, 5)]
        m1, m2 = Memory03(topo), Memory03(topo)
        for r in rows:
            m1.learn(*r)
        for r in reversed(rows):
            m2.learn(*r)
        self.assertEqual(m1.dump(), m2.dump())
        frozen = Memory03.restore(topo, m1.dump())
        with self.assertRaises(RuntimeError):
            list(frozen.read(rows[0][0], omit=2))
        with self.assertRaises(RuntimeError):
            frozen.learn(*rows[0])

    def test_keep_and_tie_margin(self):
        rng = random.Random(303)
        for _ in range(100):
            n = rng.randint(1, 35)
            scores = [rng.randint(0, 8) for _ in range(n)]
            k = rng.randint(0, n)
            got = keep(scores, k)
            order = sorted(range(n), key=lambda i: (-scores[i], i))
            ref = [i in set(order[:k]) for i in range(n)]
            self.assertEqual(got, ref)
        topo = (("U", ("W", 1)),)
        net = Alana03(topo, Memory03(topo), [[[-1, 0, 5, 10]]])
        dec = net.infer(("en", "plaza", "de"))
        self.assertEqual(dec.trust, 0)

    def test_model_load_infer_and_explain(self):
        net = Alana03.load(OUT / "alana03.json.gz")
        self.assertLessEqual(len(net.topology), MAX_SLOTS)
        self.assertEqual(len(net.trees), 96)
        for tree in net.trees:
            for node in tree:
                if node[0] == -1:
                    self.assertLessEqual(node[2], node[3])
                    self.assertGreaterEqual(node[2], 0)
        dec = net.infer(parse("en _ plaza de"))
        self.assertEqual(dec.label, 1)
        self.assertGreater(dec.trust, 0)
        self.assertLess(dec.trust, UNIT)
        path = net.explain(parse("en _ plaza de"), dec.label)
        self.assertGreater(len(path), 0)
        self.assertLessEqual(len(path), 12)

    def test_locked_records_and_oracle(self):
        lock = json.loads((OUT / "LOCK.json").read_text(encoding="utf8"))
        for fname, expected in lock["code_sha256"].items():
            actual = hashlib.sha256((ROOT / fname).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"Code hash mismatch: {fname}")
        for aname, meta in lock["artifacts"].items():
            actual = hashlib.sha256((OUT / aname).read_bytes()).hexdigest()
            self.assertEqual(actual, meta["sha256"], f"Artifact hash mismatch: {aname}")

        oracle = json.loads((OUT / "oraculo03.json").read_text(encoding="utf8"))
        self.assertEqual(oracle["total_mismatches"], 0)
        self.assertEqual(oracle["exam_checks"], 215250)
        self.assertEqual(oracle["train_lobo_checks"], 38347)

        metrics = json.loads((OUT / "metricas03.json").read_text(encoding="utf8"))
        self.assertEqual(metrics["splits"]["gsd"]["target"]["alana03"]["answered"], 1079)
        self.assertEqual(metrics["splits"]["ancora"]["target"]["alana03"]["answered"], 5110)
        for sname in ("gsd", "ancora", "pud", "ancora_dev", "coser", "ancora_train"):
            sp = metrics["splits"][sname]
            k_t = sp["target"]["alana03"]["answered"]
            for rival in ("alana02", "perc_matched", "perc_all76", "perc_legacy02", "alana03_random"):
                self.assertEqual(sp["target"][rival]["answered"], k_t)
            with (OUT / f"{sname}.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), sp["target"]["alana03"]["n"])
            sel_a3 = [r for r in rows if r["alana03_selected"] == "1"]
            sel_pm = [r for r in rows if r["perc_matched_selected"] == "1"]
            self.assertEqual(len(sel_a3), k_t)
            self.assertEqual(len(sel_pm), k_t)
            self.assertEqual(sum(r["alana03_pred"] != r["target"] for r in sel_a3), sp["target"]["alana03"]["errors"])
            self.assertEqual(sum(r["perc_matched_pred"] != r["target"] for r in sel_pm), sp["target"]["perc_matched"]["errors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
