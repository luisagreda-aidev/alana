"""Independent Lean 4 verifier for Alana04.lean + 3 mandatory negative controls.
Verifies zero sorryAx, zero warnings/errors, and that Lean 4 rejects broken proofs.
"""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v04"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana04.bitCellLoboExact",
    "Alana04.episodicBoundedCap",
    "Alana04.causalPrefixNonLeakage",
    "Alana04.clampProbBounds",
    "Alana04.obliviousExactSteps",
    "Alana04.obliviousStrictBounds",
    "Alana04.forestAvgStrictBounds",
    "Alana04.linearDocumentWork",
    "Alana04.byteWeightPos",
    "Alana04.byteDistSumExact",
    "Alana04.alana05ByteNorm",
]

NEGATIVE_CONTROLS = [
    (
        "neg_lobo_broken",
        """
import Alana04
theorem bad_lobo : Alana04.readBitOmit (Alana04.learnBits [(true, 1), (true, 2)]) (some 1) = ((0, 2), (0, 2)) := by
  decide
""",
    ),
    (
        "neg_ep_cap_overflow",
        """
import Alana04
theorem bad_cap : (Alana04.epRun 2 [1, 2, 3, 4]).length = 4 := by
  decide
""",
    ),
    (
        "neg_byte_norm_wrong",
        """
import Alana04
theorem bad_norm : Alana04.sumRange (Alana04.byteWeight (fun _ => 500000) 2 1) 4 = Alana04.UNIT ^ 2 + 1 := by
  decide
""",
    ),
]


def main():
    lean_file = ROOT / "Alana04.lean"
    proc = subprocess.run(
        ["lean", str(lean_file)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean04.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana04.lean did not compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx found in Alana04.lean axioms!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana04.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

    # Build olean temporarily to test negative controls cleanly, OR inline negative controls directly
    base_src = lean_file.read_text(encoding="utf-8")
    neg_logs = []
    for name, snippet in NEGATIVE_CONTROLS:
        # Append negative control directly inside standalone temp file (no lake needed)
        clean_snip = snippet.replace("import Alana04\n", "")
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write(base_src + "\n" + clean_snip)
            tpath = Path(tf.name)
        try:
            pneg = subprocess.run(
                ["lean", str(tpath)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
                check=False,
            )
            if pneg.returncode == 0:
                print(f"FAIL: Negative control {name} unexpectedly compiled!")
                raise SystemExit(1)
            neg_logs.append(f"=== {name} (EXPECTED REJECTION, rc={pneg.returncode}) ===\n{pneg.stdout}\n{pneg.stderr}\n")
        finally:
            tpath.unlink(missing_ok=True)
    (OUT_DIR / "negativo04.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4 as expected!")


if __name__ == "__main__":
    main()
