"""Independent Lean 4.36.0 verifier for Alana08.lean + 3 mandatory negative broken-proof controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v08"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana08.entityGatePreservesTracked",
    "Alana08.copyGateExactEmission",
    "Alana08.revokedNeverAsserted",
    "Alana08.anyNonValidBlocksCopyCite",
    "Alana08.incompleteBlocksAssertion",
    "Alana08.segmentChannelCausalNonLeakage",
    "Alana08.coupledPipelineLinearWork",
]

NEGATIVE_CONTROLS = [
    (
        "neg_revoked_copy_cite",
        "theorem bad_revoked : Alana08.controllerDecide false [Alana08.EpistemicStatus.revoked 2] = "
        "Alana08.ControllerMode.groundedCopyCite [65] 2 := by decide\n",
    ),
    (
        "neg_incomplete_copy_cite",
        "theorem bad_incomplete : Alana08.controllerDecide true [Alana08.EpistemicStatus.valid [65] 1] = "
        "Alana08.ControllerMode.groundedCopyCite [65] 1 := by decide\n",
    ),
    (
        "neg_copy_gate_mutated",
        "theorem bad_copy : Alana08.sliceBytes (Alana08.emitCopyCite [1] [65, 66] [91] [46]) 1 2 = [65, 67] := by decide\n",
    ),
]


def main():
    lean_file = ROOT / "Alana08.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean08.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana08.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana08.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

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
    (OUT_DIR / "negativo08.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4!")


if __name__ == "__main__":
    main()
