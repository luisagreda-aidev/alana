"""Public UD r2.15 corpora for ALANA 0.3 (preserves corpus.py and corpus02.py untouched).
Adds two brand-new blind confirmation corpora never used in 0.1 or 0.2:
  - Spanish COSER test (spoken rural Spanish, CC BY-SA 4.0)
  - Spanish AnCora train (unseen news split, deterministic blind slice of first 250 docs
    or full deduplicated corpus, CC BY 4.0)
"""
import hashlib
import urllib.request
from pathlib import Path
from alana import ARTICLES
from corpus02 import FILES02, ROOT

FILES03 = dict(
    FILES02,
    coser=("COSER", "test", "4287b55a96b6f7366aa69d8f903d60137b55486dc5c50222eb37a1c01cf327c3"),
    ancora_train=("AnCora", "train", "e0d6b9d48da565000f774ce013ddd93db59a615e96a281853248f009f111a01e"),
)


def data03(name, download=False):
    corpus, split, digest = FILES03[name]
    filename = f"es_{corpus.lower()}-ud-{split}.conllu"
    path = ROOT / "datos" / filename
    if not path.exists() and not download:
        raise FileNotFoundError(f"Falta {filename}. Ejecuta python corpus03.py")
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


def load03(name, exclude=frozenset(), max_docs=None):
    """Load split returning (samples, seen_sentences, doc_ids, audit).
    If max_docs is set, stops after collecting that many distinct documents (deterministic).
    """
    samples, seen, ids = [], set(), {}
    audit = dict(tokens=0, used_tokens=0, sentences=0, repeated=0, excluded_overlap=0)
    current_doc = None
    for sentence in data03(name).replace("\r\n", "\n").strip().split("\n\n"):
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
        if current_doc is not None:
            doc_key = current_doc
        elif "-s" in sid:
            doc_key = sid.rsplit("-s", 1)[0]
        else:
            doc_key = sid.split("-", 1)[0]
        if max_docs is not None and doc_key not in ids and len(ids) >= max_docs:
            break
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
        source = ids.setdefault(doc_key, len(ids))
        w = ["<bos>"] + words + ["<eos>", "<eos>"]
        for i, (word, tag) in enumerate(zip(words, tags), 1):
            if tag == "DET" and word in ARTICLES:
                samples.append(((w[i - 1], w[i + 1], w[i + 2]), ARTICLES.index(word), source, f"{sid}:{i}"))
    audit.update(groups=len(ids), samples=len(samples))
    return samples, seen, ids, audit


if __name__ == "__main__":
    for name in FILES03:
        data03(name, download=True)
    _, seen_tr, _, a_tr = load03("train")
    _, seen_dev, _, a_dev = load03("gsd_dev", seen_tr)
    _, seen_gsd, _, a_gsd = load03("gsd", seen_tr)
    _, seen_anc, _, a_anc = load03("ancora", seen_tr)
    seen_02 = seen_tr | seen_dev | seen_gsd | seen_anc
    _, seen_pud, _, a_pud = load03("pud", seen_02)
    _, seen_adev, _, a_adev = load03("ancora_dev", seen_02 | seen_pud)
    seen_03_prior = seen_02 | seen_pud | seen_adev
    _, seen_coser, _, a_coser = load03("coser", seen_03_prior)
    _, seen_atrain, _, a_atrain = load03("ancora_train", seen_03_prior | seen_coser, max_docs=250)
    for k, a in [
        ("train", a_tr), ("gsd_dev", a_dev), ("gsd", a_gsd), ("ancora", a_anc),
        ("pud", a_pud), ("ancora_dev", a_adev),
        ("coser (NEW spoken)", a_coser), ("ancora_train_250docs (NEW news)", a_atrain),
    ]:
        print(k, a)
