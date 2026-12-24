"""Fixed public corpora. Run this module once to download the three files."""
import hashlib
import urllib.request
from pathlib import Path
from alana import ARTICLES

ROOT = Path(__file__).resolve().parent
FILES = {
    "train": ("GSD", "train", "81af0ef69a5ec0f9a8b37352057d06fd27a66f1e13f7d926562ea1ff5c335fdb"),
    "gsd": ("GSD", "test", "37612cb7cc13eab62e6f95b06504a31f252ecc56acb52a06d142bf872318b872"),
    "ancora": ("AnCora", "test", "2a24316503a56e171f07b38cf2ec13c22e3b62a337c6dbf2d9d1a54ada2b012b"),
}


def data(name, download=False):
    corpus, split, digest = FILES[name]
    filename = f"es_{corpus.lower()}-ud-{split}.conllu"
    path = ROOT / "datos" / filename
    if not path.exists() and not download:
        raise FileNotFoundError("Primero ejecuta python corpus.py")
    if path.exists():
        raw = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_Spanish-{corpus}/r2.15/{filename}"
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Contenido inesperado en " + filename)
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    return raw.decode("utf-8")


def load(name, exclude=frozenset()):
    samples, seen, ids = [], set(), {}
    audit = dict(tokens=0, used_tokens=0, sentences=0, repeated=0, train_overlap=0)
    for sentence in data(name).replace("\r\n", "\n").strip().split("\n\n"):
        sid, words, tags = None, [], []
        for row in sentence.splitlines():
            if row.startswith("# sent_id = "):
                sid = row[12:]
            if row and row[0].isdigit():
                fields = row.split("\t")
                if fields[0].isdecimal():
                    words.append(fields[1].casefold())
                    tags.append(fields[3])
        if not words:
            continue
        assert sid
        audit["sentences"] += 1
        audit["tokens"] += len(words)
        canonical = " ".join(" ".join(words).split())
        if canonical in exclude:
            audit["train_overlap"] += 1
            continue
        if canonical in seen:
            audit["repeated"] += 1
            continue
        seen.add(canonical)
        audit["used_tokens"] += len(words)
        source = ids.setdefault(sid.rsplit("-s", 1)[0], len(ids))
        w = ["<bos>"] + words + ["<eos>", "<eos>"]
        for i, (word, tag) in enumerate(zip(words, tags), 1):
            if tag == "DET" and word in ARTICLES:
                samples.append(((w[i-1], w[i+1], w[i+2]), ARTICLES.index(word), source, f"{sid}:{i}"))
    audit.update(groups=len(ids), samples=len(samples))
    return samples, seen, ids, audit


if __name__ == "__main__":
    for name in FILES:
        data(name, download=True)
        print(name, load(name)[3])
