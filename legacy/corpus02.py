"""Public UD r2.15 corpora for ALANA 0.2 (preserves 0.1 corpus.py untouched).
Supports GSD train/dev/test, AnCora dev/test, and PUD test with exact SHA-256
verification, explicit document IDs (# newdoc id or sent_id prefix), and
strict cross-split deduplication per PROTOCOLO_02.md.
"""
import hashlib
import urllib.request
from pathlib import Path
from alana import ARTICLES

ROOT = Path(__file__).resolve().parent

FILES02 = {
    "train": ("GSD", "train", "81af0ef69a5ec0f9a8b37352057d06fd27a66f1e13f7d926562ea1ff5c335fdb"),
    "gsd_dev": ("GSD", "dev", "d5018974cb6a4adb03435f76ac4914a388f4fc763b35b6c4a6a2dc27874b0dff"),
    "gsd": ("GSD", "test", "37612cb7cc13eab62e6f95b06504a31f252ecc56acb52a06d142bf872318b872"),
    "ancora": ("AnCora", "test", "2a24316503a56e171f07b38cf2ec13c22e3b62a337c6dbf2d9d1a54ada2b012b"),
    "pud": ("PUD", "test", "4c143cbf4ea9debebc94659a1fcee516e0de2ceba342ac943df3582f333f56de"),
    "ancora_dev": ("AnCora", "dev", "e257745f4c339be53d5158867a28a2bfbcb98d890db86faa324e5f45f0284afc"),
}


def data02(name, download=False):
    corpus, split, digest = FILES02[name]
    filename = f"es_{corpus.lower()}-ud-{split}.conllu"
    path = ROOT / "datos" / filename
    if not path.exists() and not download:
        raise FileNotFoundError(f"Falta {filename}. Ejecuta python corpus02.py")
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


def load02(name, exclude=frozenset()):
    """Load split returning (samples, seen_sentences, doc_ids, audit).
    Each sample is ((prev, word, nxt), label_idx, doc_idx, f"{sid}:{token_pos}").
    """
    samples, seen, ids = [], set(), {}
    audit = dict(tokens=0, used_tokens=0, sentences=0, repeated=0, excluded_overlap=0)
    current_doc = None
    for sentence in data02(name).replace("\r\n", "\n").strip().split("\n\n"):
        sid, words, tags = None, [], []
        for row in sentence.splitlines():
            if row.startswith("# newdoc id = "):
                current_doc = row[14:].strip()
            elif row.startswith("# sent_id = "):
                sid = row[12:].strip()
            elif row and row[0].isdigit():
                fields = row.split("\t")
                if fields[0].isdecimal():
                    words.append(fields[1].casefold())
                    tags.append(fields[3])
        if not words:
            continue
        assert sid, f"Missing sent_id in {name}"
        audit["sentences"] += 1
        audit["tokens"] += len(words)
        canonical = " ".join(" ".join(words).split())
        if canonical in exclude:
            audit["excluded_overlap"] += 1
            continue
        if canonical in seen:
            audit["repeated"] += 1
            continue
        seen.add(canonical)
        audit["used_tokens"] += len(words)
        doc_key = current_doc if current_doc is not None else sid.rsplit("-s", 1)[0]
        source = ids.setdefault(doc_key, len(ids))
        w = ["<bos>"] + words + ["<eos>", "<eos>"]
        for i, (word, tag) in enumerate(zip(words, tags), 1):
            if tag == "DET" and word in ARTICLES:
                samples.append(((w[i - 1], w[i + 1], w[i + 2]), ARTICLES.index(word), source, f"{sid}:{i}"))
    audit.update(groups=len(ids), samples=len(samples))
    return samples, seen, ids, audit


if __name__ == "__main__":
    for name in FILES02:
        data02(name, download=True)
    _, seen_tr, _, a_tr = load02("train")
    _, seen_dev, _, a_dev = load02("gsd_dev", seen_tr)
    _, seen_gsd, _, a_gsd = load02("gsd", seen_tr)
    _, seen_anc, _, a_anc = load02("ancora", seen_tr)
    seen_prior = seen_tr | seen_dev | seen_gsd | seen_anc
    _, seen_pud, _, a_pud = load02("pud", seen_prior)
    _, seen_adev, _, a_adev = load02("ancora_dev", seen_prior | seen_pud)
    for k, a in [("train", a_tr), ("gsd_dev", a_dev), ("gsd", a_gsd),
                 ("ancora", a_anc), ("pud", a_pud), ("ancora_dev", a_adev)]:
        print(k, a)
