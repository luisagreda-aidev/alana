"""Download, clean, split, and SHA-256 lock all ALANA 0.6 international paper benchmarks:
  1. English WikiText-2 (train/valid/test, standard byte-level LM benchmark)
  2. English text8 (100 MB Matt Mahoney / Hutter Prize standard: first 90M train, next 5M valid, last 5M test)
  3. German UD r2.15 (GSD, rich compounding/inflection)
  4. Russian UD r2.15 (SynTagRus, Cyrillic 2-byte UTF-8)
  5. Japanese UD r2.15 (GSD, 3-byte CJK UTF-8 without word spaces)
  6. Python 3.12 real source code (strict file-level train/test split with ===DOC=== file boundaries)
  7. Spanish UD clean UTF-8 exports (GSD train -> AnCora test & spoken COSER test)
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(r"C:\Users\luisa\Documents\ALANA")
OUT = ROOT / "datos_v06"
OUT.mkdir(parents=True, exist_ok=True)


def fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ALANA-0.6-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_conllu_text(raw: bytes, sep_docs: bool = True) -> bytes:
    text = raw.decode("utf-8").replace("\r\n", "\n")
    docs = []
    cur_doc = None
    cur_lines = []
    for block in text.strip().split("\n\n"):
        sent = None
        words = []
        for line in block.splitlines():
            if line.startswith("# newdoc"):
                if cur_lines:
                    docs.append("\n".join(cur_lines))
                    cur_lines = []
                cur_doc = line
            elif line.startswith("# text = "):
                sent = line[9:].strip()
            elif line and line[0].isdigit():
                cols = line.split("\t")
                if cols[0].isdecimal():
                    words.append(cols[1])
        if sent is None and words:
            sent = " ".join(words)
        if sent:
            cur_lines.append(sent)
    if cur_lines:
        docs.append("\n".join(cur_lines))
    if sep_docs and len(docs) >= 3:
        return "\n===DOC===\n".join(docs).encode("utf-8")
    return "\n".join(docs).encode("utf-8")


def prepare_wikitext2():
    tr_p, te_p = OUT / "wikitext2_train.txt", OUT / "wikitext2_test.txt"
    if tr_p.exists() and te_p.exists() and tr_p.stat().st_size > 1_000_000:
        print("WikiText-2 already present.")
        return
    # Official raw mirror of WikiText-2 (Merity et al. 2016)
    urls = [
        (
            "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
            "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
        ),
        (
            "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1/wiki.train.raw",
            "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1/wiki.test.raw",
        ),
    ]
    for u_tr, u_te in urls:
        try:
            print("Fetching WikiText-2 from", u_tr)
            tr_raw = fetch(u_tr)
            te_raw = fetch(u_te)
            if len(tr_raw) > 5_000_000 and len(te_raw) > 500_000:
                tr_p.write_bytes(tr_raw)
                te_p.write_bytes(te_raw)
                print(f"OK WikiText-2: train={len(tr_raw):,} B, test={len(te_raw):,} B")
                return
        except Exception as e:
            print("WikiText-2 mirror failed:", e)
    raise RuntimeError("Could not download WikiText-2")


def prepare_text8():
    tr_p, te_p = OUT / "text8_train.txt", OUT / "text8_test.txt"
    if tr_p.exists() and te_p.exists() and tr_p.stat().st_size == 90_000_000:
        print("text8 already present.")
        return
    mirrors = [
        "https://data.deepai.org/text8.zip",
        "https://mattmahoney.net/dc/text8.zip",
        "https://huggingface.co/datasets/dlwh/text8/resolve/main/text8.zip",
        "https://raw.githubusercontent.com/google-research/google-research/master/text8.zip",
    ]
    data = None
    for url in mirrors:
        try:
            print("Fetching text8.zip from", url)
            zraw = fetch(url, timeout=180)
            if zraw[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(zraw)) as zf:
                    inner = zf.namelist()[0]
                    data = zf.read(inner)
                if len(data) == 100_000_000:
                    break
        except Exception as e:
            print("Mirror failed:", url, e)
    if data is None:
        # Fallback: try enwik8 (100 MB XML Wikipedia, official Hutter Prize benchmark!)
        for url in [
            "https://data.deepai.org/enwik8.zip",
            "https://mattmahoney.net/dc/enwik8.zip",
        ]:
            try:
                print("Fetching enwik8.zip from", url)
                zraw = fetch(url, timeout=180)
                if zraw[:2] == b"PK":
                    with zipfile.ZipFile(io.BytesIO(zraw)) as zf:
                        data = zf.read(zf.namelist()[0])
                    if len(data) == 100_000_000:
                        tr_p = OUT / "enwik8_train.txt"
                        te_p = OUT / "enwik8_test.txt"
                        break
            except Exception as e:
                print("enwik8 mirror failed:", url, e)
    assert data is not None and len(data) == 100_000_000, "Could not download 100 MB text8/enwik8"
    tr_p.write_bytes(data[:90_000_000])
    te_p.write_bytes(data[95_000_000:100_000_000])
    (OUT / (tr_p.stem.replace("_train", "") + "_test500k.txt")).write_bytes(data[95_000_000:95_500_000])
    print(f"OK 100MB benchmark ({tr_p.name}): train=90,000,000 B, test=5,000,000 B")


def prepare_multilingual_ud():
    ud_specs = [
        ("de_gsd", "UD_German-GSD", "de_gsd-ud-train.conllu", "de_gsd-ud-test.conllu"),
        ("ru_syntagrus", "UD_Russian-SynTagRus", "ru_syntagrus-ud-train-a.conllu", "ru_syntagrus-ud-test.conllu"),
        ("ja_gsd", "UD_Japanese-GSD", "ja_gsd-ud-train.conllu", "ja_gsd-ud-test.conllu"),
    ]
    for short, repo, f_tr, f_te in ud_specs:
        tr_p, te_p = OUT / f"{short}_train.txt", OUT / f"{short}_test.txt"
        if tr_p.exists() and te_p.exists() and tr_p.stat().st_size > 100_000:
            print(f"{short} already present.")
            continue
        base = f"https://raw.githubusercontent.com/UniversalDependencies/{repo}/r2.15/"
        print(f"Fetching {short} from {base}...")
        tr_bytes = extract_conllu_text(fetch(base + f_tr), sep_docs=False)
        te_bytes = extract_conllu_text(fetch(base + f_te), sep_docs=True)
        tr_p.write_bytes(tr_bytes)
        te_p.write_bytes(te_bytes)
        print(f"OK {short}: train={len(tr_bytes):,} B, test={len(te_bytes):,} B")


def prepare_python_code():
    tr_p, te_p = OUT / "pycode_train.txt", OUT / "pycode_test.txt"
    if tr_p.exists() and te_p.exists() and tr_p.stat().st_size > 2_000_000:
        print("pycode already present.")
        return
    stdlib_dir = Path(sys.base_prefix) / "Lib"
    # Deterministic sorted list of real CPython 3.12 stdlib .py files (excluding test/ & site-packages)
    py_files = sorted(
        p for p in stdlib_dir.rglob("*.py")
        if "test" not in p.parts and "site-packages" not in p.parts and "__pycache__" not in p.parts
        and 1024 <= p.stat().st_size <= 120_000
    )
    train_chunks, test_chunks = [], []
    for idx, pf in enumerate(py_files):
        try:
            txt = pf.read_text(encoding="utf-8")
        except Exception:
            continue
        # Deterministic 10% held-out by file index (zero file overlap!)
        if idx % 10 == 9:
            test_chunks.append(txt)
        else:
            train_chunks.append(txt)
    tr_bytes = "\n\n".join(train_chunks).encode("utf-8")
    te_bytes = "\n===DOC===\n".join(test_chunks).encode("utf-8")
    tr_p.write_bytes(tr_bytes)
    te_p.write_bytes(te_bytes)
    print(f"OK pycode ({len(train_chunks)} train files, {len(test_chunks)} test files): train={len(tr_bytes):,} B, test={len(te_bytes):,} B")


def prepare_spanish_clean():
    # Export exact Spanish GSD train / AnCora test / COSER test clean UTF-8 for unified cross-benchmark tables
    es_tr = extract_conllu_text((ROOT / "datos" / "es_gsd-ud-train.conllu").read_bytes(), sep_docs=False)
    es_anc = extract_conllu_text((ROOT / "datos" / "es_ancora-ud-test.conllu").read_bytes(), sep_docs=True)
    es_cos = extract_conllu_text((ROOT / "datos" / "es_coser-ud-test.conllu").read_bytes(), sep_docs=True)
    (OUT / "es_gsd_train.txt").write_bytes(es_tr)
    (OUT / "es_ancora_test.txt").write_bytes(es_anc)
    (OUT / "es_coser_test.txt").write_bytes(es_cos)
    print(f"OK es_clean: train={len(es_tr):,} B, ancora={len(es_anc):,} B, coser={len(es_cos):,} B")


def main():
    prepare_spanish_clean()
    prepare_python_code()
    prepare_wikitext2()
    prepare_multilingual_ud()
    prepare_text8()

    manifest = {}
    for p in sorted(OUT.glob("*.txt")):
        raw = p.read_bytes()
        manifest[p.name] = {"bytes": len(raw), "sha256": sha256_bytes(raw)}
    (OUT / "DATASETS_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL DATASETS LOCKED in {OUT / 'DATASETS_SHA256.json'} ({len(manifest)} files)")


if __name__ == "__main__":
    main()
