"""Independent Lean 4 verifier for Alana06.lean (v0.6.1: 11 theorems) + 3 mandatory negative controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v06_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana06.packUnpackExact",
    "Alana06.pack32FitsU32",
    "Alana06.halvePreservesPos",
    "Alana06.halveStrictDecrease",
    "Alana06.scaleCountsPreservesPos0",
    "Alana06.scaleCountsPreservesPos1",
    "Alana06.singletonLoboZero",
    "Alana06.singleBlockLoboZero",
    "Alana06.twoBitSketchZeroFalseNegatives",
    "Alana06.ancestralIntPathProbExact",
    "Alana06.preMarginTargetInvariant",
]

NEGATIVE_CONTROLS = [
    ("neg_pack_overflow", "theorem bad_pack : Alana06.unpack32 (Alana06.pack32 5000 0 0 0) = (5000, 0, 0, 0) := by decide\n"),
    ("neg_singleton_nonempty", "theorem bad_sing : Alana06.loboKeep [(true, 4)] 4 = [(true, 4)] := by decide\n"),
    ("neg_sketch_false_neg", "theorem bad_sk : Alana06.sketchRun (fun x => x % 8) [2, 2] 2 = 1 := by decide\n"),
]


def main():
    lean_file = ROOT / "Alana06.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean06.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana06.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana06.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

    base_src = lean_file.read_text(encoding="utf-8")
    neg_logs = []
    for name, snippet in NEGATIVE_CONTROLS:
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write(base_src + "\n" + snippet)
            tpath = Path(tf.name)
        try:
            pneg = subprocess.run(["lean", str(tpath)], capture_output=True, text=True, cwd=str(ROOT), check=False)
            if pneg.returncode == 0:
                print(f"FAIL: Negative control {name} unexpectedly compiled!")
                raise SystemExit(1)
            neg_logs.append(f"=== {name} (EXPECTED REJECTION, rc={pneg.returncode}) ===\n{pneg.stdout}\n{pneg.stderr}\n")
        finally:
            tpath.unlink(missing_ok=True)
    (OUT_DIR / "negativo06.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4!")


if __name__ == "__main__":
    main()
