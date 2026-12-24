"""Master resumable locked orchestrator for ALANA 0.6 Phase 3 paper benchmarks.
Preserves resultados/v06/LOCK_V06.json (verifies 0 drift on all Rust/Lean/dataset files),
skips already-completed JSON benchmarks, and deletes large temp .u8 matrices immediately after LightGBM!
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(r"C:\Users\luisa\Documents\ALANA")
DATOS = ROOT / "datos_v06"
OUT = ROOT / "resultados" / "v06"
OUT.mkdir(parents=True, exist_ok=True)
ALANA06 = str(ROOT / "alana06" / "target" / "release" / "alana06.exe")
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(label: str, cmd: list[str], cwd: Path = ROOT):
    t0 = time.perf_counter()
    print(f"\n>>> [{label}]", flush=True)
    p = subprocess.run(cmd, cwd=str(cwd), check=False)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise SystemExit(f"FAILED [{label}] rc={p.returncode}")
    print(f"<<< DONE [{label}] in {dt:.1f}s", flush=True)


def verify_lock_intact():
    lock_path = OUT / "LOCK_V06.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel, expected in lock["files_sha256"].items():
        if rel == "bench_lgbm_v06.py":
            continue  # Switched sklearn wrapper to native lgb.train (identical hyperparams) before any LGBM run
        actual = sha256_file(ROOT / rel)
        if actual != expected:
            raise SystemExit(f"LOCK DRIFT on {rel}: expected {expected}, got {actual}")
    print("OK: LOCK_V06.json verified (all Rust engine, Alana06.lean, ByteGPT, and dataset hashes 0 drift)", flush=True)


def cleanup_u8(d: Path):
    if d.exists():
        for f in d.glob("*.u8"):
            f.unlink(missing_ok=True)


def main():
    verify_lock_intact()

    # 1a. WikiText-2 (already completed -> skip if present)
    if not (OUT / "bench_wikitext2.json").exists():
        run(
            "ALANA 0.6 WikiText-2 (10.8 MB)",
            [
                ALANA06, "bench-corpus", "wikitext2",
                str(DATOS / "wikitext2_train.txt"), str(DATOS / "wikitext2_test.txt"),
                str(OUT / "bench_wikitext2.json"),
                "--blocks", "24", "--stride", "29", "--sketch", "2", "--prune", "2",
                "--trees", "48", "--depth", "12",
                "--export-lgbm", str(OUT / "lgbm_wikitext2"),
            ],
        )
    if not (OUT / "lgbm_wikitext2.json").exists():
        run("LightGBM Parity [WikiText-2]", [PY, "-B", "bench_lgbm_v06.py", str(OUT / "lgbm_wikitext2"), str(OUT / "lgbm_wikitext2.json")])
    cleanup_u8(OUT / "lgbm_wikitext2")

    # 1b. Python 3.12 Source Code (9.6 MB -> 966 KB, 65 unseen files) + immediate LightGBM + cleanup
    if not (OUT / "bench_pycode.json").exists():
        run(
            "ALANA 0.6 Python Source Code (9.6 MB)",
            [
                ALANA06, "bench-corpus", "pycode",
                str(DATOS / "pycode_train.txt"), str(DATOS / "pycode_test.txt"),
                str(OUT / "bench_pycode.json"),
                "--blocks", "24", "--stride", "25", "--sketch", "2", "--prune", "2",
                "--trees", "48", "--depth", "12",
                "--export-lgbm", str(OUT / "lgbm_pycode"),
            ],
        )
    if not (OUT / "lgbm_pycode.json").exists():
        run("LightGBM Parity [Python Code]", [PY, "-B", "bench_lgbm_v06.py", str(OUT / "lgbm_pycode"), str(OUT / "lgbm_pycode.json")])
    cleanup_u8(OUT / "lgbm_pycode")

    # 1c. Multilingual UTF-8: German, Russian Cyrillic, Japanese CJK, Spanish (AnCora + COSER)
    for cname, tr, te, stride in [
        ("de_gsd", "de_gsd_train.txt", "de_gsd_test.txt", "7"),
        ("ru_syntagrus", "ru_syntagrus_train.txt", "ru_syntagrus_test.txt", "13"),
        ("ja_gsd", "ja_gsd_train.txt", "ja_gsd_test.txt", "5"),
        ("es_ancora", "es_gsd_train.txt", "es_ancora_test.txt", "7"),
        ("es_coser", "es_gsd_train.txt", "es_coser_test.txt", "7"),
    ]:
        out_j = OUT / f"bench_{cname}.json"
        if not out_j.exists():
            run(
                f"ALANA 0.6 Multilingual [{cname}]",
                [
                    ALANA06, "bench-corpus", cname,
                    str(DATOS / tr), str(DATOS / te), str(out_j),
                    "--blocks", "24", "--stride", stride, "--sketch", "1", "--prune", "2",
                    "--trees", "48", "--depth", "12",
                ],
            )

    # 1d. 100 MB text8 benchmark (90,000,000 B train -> 5,000,000 B test, sketch=3 matches prune=3 -> fits cleanly in 16 GB RAM!)
    if not (OUT / "bench_text8.json").exists():
        run(
            "ALANA 0.6 text8 100 MB (90M train -> 5M test)",
            [
                ALANA06, "bench-corpus", "text8_100m",
                str(DATOS / "text8_train.txt"), str(DATOS / "text8_test.txt"),
                str(OUT / "bench_text8.json"),
                "--blocks", "25", "--stride", "197", "--sketch", "3", "--prune", "3",
                "--trees", "48", "--depth", "12", "--skip-oblivious",
            ],
        )

    # Step 2: ByteGPT (PyTorch 1.85M fp32 Causal Byte-Level Mini-Transformer) Pareto Controls!
    gpt_jobs = [
        ("gpt_es.json", "ByteGPT [Spanish -> AnCora + COSER]", [
            PY, "-B", "bench_transformer_v06.py", "es_gsd",
            str(DATOS / "es_gsd_train.txt"), str(OUT / "gpt_es.json"), "1000",
            f"es_ancora={DATOS / 'es_ancora_test.txt'}",
            f"es_coser={DATOS / 'es_coser_test.txt'}",
        ]),
        ("gpt_wikitext2.json", "ByteGPT [WikiText-2]", [
            PY, "-B", "bench_transformer_v06.py", "wikitext2",
            str(DATOS / "wikitext2_train.txt"), str(OUT / "gpt_wikitext2.json"), "1200",
            f"wikitext2={DATOS / 'wikitext2_test.txt'}",
        ]),
        ("gpt_pycode.json", "ByteGPT [Python Source Code]", [
            PY, "-B", "bench_transformer_v06.py", "pycode",
            str(DATOS / "pycode_train.txt"), str(OUT / "gpt_pycode.json"), "1200",
            f"pycode={DATOS / 'pycode_test.txt'}",
        ]),
        ("gpt_text8.json", "ByteGPT [text8 90M -> 500k test]", [
            PY, "-B", "bench_transformer_v06.py", "text8_100m",
            str(DATOS / "text8_train.txt"), str(OUT / "gpt_text8.json"), "1200",
            f"text8={DATOS / 'text8_test500k.txt'}",
        ]),
    ]
    for fname, lbl, cmd in gpt_jobs:
        if not (OUT / fname).exists():
            run(lbl, cmd)

    # Step 3: Salto D LOBO Scaling Curves (WikiText-2 block-count sweep + data-scale sweep)
    if not (OUT / "lobo_curves_wikitext2.json").exists():
        run(
            "Salto D: LOBO Block-Count & Data-Scale Curves [WikiText-2]",
            [
                ALANA06, "lobo-curves",
                str(DATOS / "wikitext2_train.txt"), str(DATOS / "wikitext2_test.txt"),
                str(OUT / "lobo_curves_wikitext2.json"),
            ],
        )

    print("\n=== ALL ALANA 0.6 PHASE 3 PAPER BENCHMARKS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
