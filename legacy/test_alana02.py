"""Automated verification suite for ALANA 0.2 (stdlib only)."""
import csv
import hashlib
import itertools
import json
import random
import unittest
from pathlib import Path

from alana import ARTICLES
from alana02 import Alana02, Memory, NAMES, OUT, ROOT, UNIT, evidence, fire, keep, lookup
from consultar import parse
from oraculo02 import raw_slots, ref_read, rebuild_tables


def brute_keep(scores, k):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    chosen = set(order[:k])
    return [i in chosen for i in range(len(scores))]


class TestAlana02(unittest.TestCase):
    def test_memory_lobo_exhaustive_small(self):
        """Every small history of (label, source) must match exact from-scratch LOBO."""
        x = ("de", "casa", "grande")
        events = [(y, s) for y in range(2) for s in range(3)]
        for n in range(5):
            for hist in itertools.product(events, repeat=n):
                mem = Memory()
                rows = [(x, y, s, str(i)) for i, (y, s) in enumerate(hist)]
                for _, y, s, _ in rows:
                    mem.learn(x, y, s)
                for omit in (None, 0, 1, 2, 9):
                    got = list(mem.read(x, omit=omit))
                    ref = ref_read(rebuild_tables(rows, omit), x)
                    self.assertEqual(got, ref)
                    for rec in got:
                        for c in range(4):
                            self.assertLessEqual(rec[4 + c], rec[c])

    def test_memory_single_and_multi_block_resilience(self):
        x = ("en", "plaza", "de")
        mem = Memory()
        for _ in range(5):
            mem.learn(x, 1, 7)
        rec_full = next(mem.read(x))
        self.assertEqual(rec_full[1], 5)
        self.assertEqual(rec_full[5], 1)
        rec_omit7 = next(mem.read(x, omit=7))
        self.assertEqual(rec_omit7[1], 0)
        self.assertEqual(rec_omit7[5], 0)

        mem.learn(x, 1, 9)
        self.assertEqual(next(mem.read(x))[5], 2)
        for g in (0, 7, 9, 42):
            r = next(mem.read(x, omit=g))
            self.assertGreaterEqual(r[5], 1)
            self.assertGreaterEqual(r[1], 1)

    def test_memory_order_invariance_and_frozen_snapshot(self):
        rows = [
            (("en", "plaza", "de"), 1, 2),
            (("en", "plaza", "de"), 1, 5),
            (("que", "virus", "necesitan"), 0, 1),
            (("que", "virus", "necesitan"), 2, 3),
        ]
        m1, m2 = Memory(), Memory()
        for r in rows:
            m1.learn(*r)
        for r in reversed(rows):
            m2.learn(*r)
        self.assertEqual(m1.dump(), m2.dump())
        frozen = Memory.restore(m1.dump())
        self.assertEqual(frozen.dump(), m1.dump())
        with self.assertRaises(RuntimeError):
            list(frozen.read(rows[0][0], omit=2))
        with self.assertRaises(RuntimeError):
            frozen.learn(*rows[0])

    def test_keep_matches_reference(self):
        rng = random.Random(2026)
        for _ in range(200):
            n = rng.randint(1, 40)
            scores = [rng.randint(0, 10) for _ in range(n)]
            for k in (0, 1, n // 2, n - 1, n):
                got = keep(scores, k)
                ref = brute_keep(scores, k)
                self.assertEqual(got, ref)
                self.assertEqual(sum(got), k)
                for i in range(n):
                    for j in range(n):
                        if got[i] and not got[j]:
                            self.assertGreaterEqual(scores[i], scores[j])
                        if i < j and scores[i] == scores[j] and got[j]:
                            self.assertTrue(got[i])
        with self.assertRaises(ValueError):
            keep([1, 2], 3)

    def test_tree_bounds_and_tie_margin(self):
        tree = [[0, 1, 1, 2], [-1, 0, 4, 10], [-1, 0, 9, 10]]
        for a in range(4):
            row = [a] + [0] * (len(NAMES) - 1)
            val = fire(tree, row)
            self.assertGreater(val, 0)
            self.assertLess(val, UNIT)
        # Identical tree outputs for all 4 candidates produce 0 margin
        const_tree = [[-1, 0, 5, 10]]
        net = Alana02(Memory(), [const_tree])
        dec = net.infer(("en", "plaza", "de"))
        self.assertEqual(dec.trust, 0)
        self.assertEqual(dec.scores[0], dec.scores[1])

    def test_model_load_infer_and_explain(self):
        net = Alana02.load(OUT / "alana02.json.gz")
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
        for s in dec.scores:
            self.assertGreater(s, 0)
            self.assertLess(s, UNIT)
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

        oracle = json.loads((OUT / "oraculo02.json").read_text(encoding="utf8"))
        self.assertEqual(oracle["total_mismatches"], 0)
        self.assertEqual(oracle["exam_checks"], 215250)
        self.assertEqual(oracle["train_lobo_checks"], 38347)

        metrics = json.loads((OUT / "metricas02.json").read_text(encoding="utf8"))
        self.assertEqual(metrics["splits"]["gsd"]["target"]["alana02"]["answered"], 1079)
        self.assertEqual(metrics["splits"]["ancora"]["target"]["alana02"]["answered"], 5110)
        for sname in ("gsd", "ancora", "pud", "ancora_dev"):
            sp = metrics["splits"][sname]
            self.assertEqual(
                sp["target"]["alana02"]["answered"],
                sp["target"]["perceptron"]["answered"],
            )
            with (OUT / f"{sname}.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), sp["target"]["alana02"]["n"])
            sel_a = [r for r in rows if r["alana02_selected"] == "1"]
            sel_p = [r for r in rows if r["perceptron_selected"] == "1"]
            self.assertEqual(len(sel_a), sp["target"]["alana02"]["answered"])
            self.assertEqual(len(sel_p), sp["target"]["perceptron"]["answered"])
            self.assertEqual(
                sum(r["alana02_pred"] != r["target"] for r in sel_a),
                sp["target"]["alana02"]["errors"],
            )
            self.assertEqual(
                sum(r["perceptron_pred"] != r["target"] for r in sel_p),
                sp["target"]["perceptron"]["errors"],
            )
            if sname in ("gsd", "ancora"):
                with (ROOT / "resultados" / f"{sname}.csv").open(encoding="utf8") as f01:
                    old = list(csv.DictReader(f01))
                self.assertEqual(len(old), len(rows))
                for r01, r02 in zip(old, rows, strict=True):
                    self.assertEqual(r01["perceptron"], r02["perceptron_pred"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
