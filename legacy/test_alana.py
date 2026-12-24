import csv
import itertools
import json
import random
import unittest
from alana import Alana, Neuron, Pulse, gate, first, ARTICLES
from consultar import parse, model
from oraculo import predict, retrain
from corpus import ROOT


class Tests(unittest.TestCase):
    def test_all_small_histories(self):
        for n in range(6):
            for history in itertools.product(list(itertools.product(range(3),range(2))), repeat=n):
                a = Neuron()
                for g, bit in history:
                    a.learn(g, bit)
                p = a.fire()
                for omit in [None,0,1,2,3]:
                    ys = {y for s,y in history if s!=omit}
                    self.assertEqual(p.at(omit), next(iter(ys)) if len(ys)==1 else None)
                    self.assertEqual(omit in p.delta, p.at(omit)!=p.base)

    def test_not_two(self):
        a = Neuron()
        for g in [1,1,1,2]:
            a.learn(g,1)
        self.assertEqual(a.fire().stable,1)
        self.assertIsNone(Neuron().fire().stable)  # removing both leaves nothing
        with self.assertRaises(ValueError):
            a.learn(-1,1)

    def test_reconvergence(self):
        x, y = Pulse(1,{7:0}), Pulse(1,{7:0})
        xor = lambda a,b: a^b
        self.assertEqual(gate(xor,x,y),Pulse(0,{}))
        self.assertEqual(gate(xor,x,Pulse(1,{9:0})),Pulse(0,{7:1,9:1}))
        self.assertEqual(gate(first,Pulse(None,{4:1}),Pulse(1,{})),Pulse(1,{}))

    def test_order_and_duplicates(self):
        rows = [(("a","b","c"),1,3),(("a","b","c"),2,4),(("z","b","c"),1,5)]
        a, b = Alana(), Alana()
        for r in rows:
            a.learn(*r)
        for r in reversed(rows*10):
            b.learn(*r)
        self.assertEqual(a.dump(),b.dump())
        self.assertEqual(a.dump(),Alana.restore(a.dump()).dump())

    def test_randomized_reference(self):
        rng = random.Random(983)
        alphabet = ["de","ellos","hoy","en","brisa","isa","misa","cabañita","casa","niñas","dos"]
        def window():
            return tuple(rng.choices(alphabet,k=3))
        for _ in range(10):
            rows = [(window(),rng.randrange(4),rng.randrange(5),str(i)) for i in range(100)]
            network = Alana()
            for x,y,s,_ in rows:
                network.learn(x,y,s)
            queries = [window() for _ in range(100)]
            pulses = [network.fire(x)[0] for x in queries]
            for g in (None,0,1,2,3,4,99):
                tables = retrain(rows,{g})
                for x,p in zip(queries,pulses):
                    self.assertEqual(p.at(g),predict(tables,x))

    def test_cli(self):
        self.assertEqual(parse("_ Aire"),("<bos>","aire","<eos>"))
        with self.assertRaises(ValueError):
            parse("sin hueco")
        with self.assertRaises(ValueError):
            parse("hay _ y _")
        m, ids = model()
        self.assertEqual(m.predict(parse("en _ plaza de")),1)
        p = m.fire(parse("que _ millones de"))[0]
        self.assertEqual(p.base,3)
        self.assertEqual({ids[g]:y for g,y in p.delta.items()},{"es-train-019":2})
        self.assertIsNone(p.stable)
        self.assertEqual(m.predict(parse("que _ virus necesitan")),0)  # stable error

    def test_records(self):
        result = ROOT / "resultados"
        r = json.loads((result/"metricas.json").read_text(encoding="utf8"))
        oracle = json.loads((result/"oraculo.json").read_text(encoding="utf8"))
        self.assertEqual(oracle["mismatches"],0)
        self.assertEqual(oracle["checks"],215250)
        self.assertEqual(len(oracle["detail"]),30)
        for name in ("gsd","ancora"):
            with (result/(name+".csv")).open(encoding="utf8") as f:
                cases=list(csv.DictReader(f))
            for mode, stat in r[name]["all"].items():
                self.assertEqual(len(cases),stat["n"])
                self.assertEqual(sum(bool(c[mode]) for c in cases),stat["answered"])
                self.assertEqual(sum(c[mode]==c["target"] for c in cases),stat["correct"])
            self.assertEqual(r[name]["all"]["alana"]["answered"],r[name]["all"]["perceptron_matched"]["answered"])
            for row in oracle["detail"]:
                name_group = row["omitted"]
                ix = str(r["sources"].get(name_group))
                self.assertEqual(sum(ix in json.loads(c["changes_by_group"]) for c in cases),
                                 row["check"][name]["changed"])
            for c in cases:
                self.assertEqual(c["alana"],c["raw"] if not json.loads(c["changes_by_group"]) else "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
