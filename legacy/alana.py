"""ALANA 0.1. Discrete RAM neurons with exact single-source counterfactuals.
Only Python's standard library is required. Nothing is trained on import.
"""
from dataclasses import dataclass
from collections.abc import Callable

EMPTY, MANY = -1, -2  # ordinary source IDs are non-negative integers


def add(state: int, source: int) -> int:
    if source < 0:
        raise ValueError("source must be non-negative")
    return source if state in (EMPTY, source) else MANY


def present(state: int, removed: int | None = None) -> bool:
    return state != EMPTY and state != removed


@dataclass(frozen=True, slots=True)
class Pulse:
    """base value and sparse differences keyed by the SAME removed group."""
    base: int | None
    delta: dict[int, int | None]

    def at(self, source):
        return self.delta.get(source, self.base)

    @property
    def stable(self):
        return self.base if not self.delta else None


def gate(fn: Callable, *inputs: Pulse) -> Pulse:
    base = fn(*(x.base for x in inputs))
    changes = {}
    for source in set().union(*(x.delta.keys() for x in inputs)):
        y = fn(*(x.at(source) for x in inputs))
        if y != base:
            changes[source] = y
    return Pulse(base, changes)


def first(*bits):
    return next((v for v in bits if v is not None), None)


def majority(*bits):
    a, b = bits.count(0), bits.count(1)
    return None if a == b else int(b > a)


def decode(low, high):
    return None if low is None or high is None else low | (high << 1)


class Neuron:
    """For one binary output, store the two polarity support states."""
    __slots__ = ("states",)

    def __init__(self):
        self.states = [EMPTY, EMPTY]

    def learn(self, source, bit):
        if bit not in (0, 1):
            raise ValueError("binary label required")
        self.states[bit] = add(self.states[bit], source)

    def read(self, removed=None):
        a, b = (present(s, removed) for s in self.states)
        return None if a == b else int(b)

    def fire(self):
        base = self.read()
        changes = {}
        for source in self.states:
            if source >= 0:
                y = self.read(source)
                if y != base:
                    changes[source] = y
        return Pulse(base, changes)


ARTICLES = ("el", "la", "los", "las")
SILENT = Pulse(None, {})


def branches(window):
    """Fixed receptive fields. No label, POS tag, lemma or document ID."""
    prev, word, nxt = window
    return (
        (("word", word),),
        tuple(("suffix", i, word[-i:]) for i in range(min(5, len(word)), 0, -1)),
        tuple(("left", i, prev, word[-i:]) for i in range(min(3, len(word)), 0, -1)),
        tuple(("right", i, word[-i:], nxt[-i:]) for i in range(min(3, len(word)), 0, -1)),
    )


def scalar(values):
    """Plain readout, used only as an auxiliary comparison."""
    return first(values[0], majority(*values[1:]))


class Alana:
    def __init__(self):
        self.ram = {}

    def learn(self, window, label, source):
        if label not in range(4) or source < 0:
            raise ValueError("invalid label or source")
        for group in branches(window):
            for key in group:
                pair = self.ram.get(key)
                if pair is None:
                    pair = self.ram[key] = (Neuron(), Neuron())
                for i in range(2):
                    pair[i].learn(source, (label >> i) & 1)

    def fire(self, window):
        """The second return value is the conservative branch-level ablation."""
        heads = []
        fragile = False
        for group in branches(window):
            pairs = [self.ram.get(key) for key in group]
            heads.append(tuple(
                gate(first, *(pair[i].fire() if pair else SILENT for pair in pairs))
                for i in range(2)
            ))
            fragile |= any(bool(p.delta) for p in heads[-1])
        bits = [gate(first, column[0], gate(majority, *column[1:])) for column in zip(*heads)]
        result = gate(decode, *bits)
        return result, None if fragile else result.base

    def predict(self, window):
        return self.fire(window)[0].stable

    def dump(self):
        return [[list(k), x.states, y.states] for k, (x, y) in sorted(self.ram.items())]

    @classmethod
    def restore(cls, rows):
        obj = cls()
        for k, a, b in rows:
            x, y = Neuron(), Neuron()
            x.states, y.states = list(a), list(b)
            obj.ram[tuple(k)] = x, y
        return obj


def demo():
    # The same source affects both branches. Untying IDs gives an impossible world.
    a, b = Neuron(), Neuron()
    a.learn(7, 1)
    b.learn(7, 1)
    backup = Pulse(0, {})
    p = gate(first, a.fire(), backup)
    q = gate(first, b.fire(), backup)
    equal = gate(lambda x, y: int(x == y), p, q)
    print("Señales internas", p, q)
    print("Coincidencia final", equal, "→", equal.stable)
    # Two independent sources suffice for a single deletion, never for both.
    a.learn(9, 1)
    print("Dos apoyos independientes", a.fire())


if __name__ == "__main__":
    demo()
