"""Independent Lean 4.36.0 verifier for Alana11.lean + 3 mandatory negative broken-proof controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v11"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana11.lowEvidenceForcesAbstain",
    "Alana11.copyRealizerZeroFabrication",
    "Alana11.controllerZeroFabrication",
    "Alana11.planLengthBounded",
    "Alana11.creativeOutsideKbDeclined",
    "Alana11.encyclopedicRetrievalBoundedO1",
]

NEGATIVE_CONTROLS = [
    (
        "neg_low_evidence_grounds",
        "def kbNeg1 : List Alana11.KbDoc := [{ docId := 1, sentences := [\"El cielo es azul.\"] }]\n"
        "def cNeg1 : Alana11.CitedClause := { docId := 1, sectionIdx := 0, span := \"El cielo es azul.\" }\n"
        "def evNeg1 : Alana11.Evidence := { topScore := 10, minThreshold := 50, entityMatched := true, predicateSupported := true }\n"
        "theorem bad_low_ev : Alana11.planController Alana11.QueryIntent.explainWhy evNeg1 kbNeg1 [cNeg1] = "
        "Alana11.PlanOutcome.grounded [cNeg1] := by decide\n",
    ),
    (
        "neg_fabricated_span_passes_copy_gate",
        "def kbNeg2 : List Alana11.KbDoc := [{ docId := 1, sentences := [\"Marte es un planeta.\"] }]\n"
        "def cFab : Alana11.CitedClause := { docId := 1, sectionIdx := 0, span := \"Marte ganó el Mundial en 1998.\" }\n"
        "theorem bad_fab : Alana11.copyGateOk kbNeg2 cFab = true := by decide\n",
    ),
    (
        "neg_creative_returns_grounded",
        "def kbNeg3 : List Alana11.KbDoc := [{ docId := 1, sentences := [\"Pirata histórico.\"] }]\n"
        "def cCre : Alana11.CitedClause := { docId := 1, sectionIdx := 0, span := \"Pirata histórico.\" }\n"
        "def evCre : Alana11.Evidence := { topScore := 999, minThreshold := 10, entityMatched := true, predicateSupported := true }\n"
        "theorem bad_creative : Alana11.planController Alana11.QueryIntent.outOfScopeCreative evCre kbNeg3 [cCre] = "
        "Alana11.PlanOutcome.grounded [cCre] := by decide\n",
    ),
]


def main():
    lean_file = ROOT / "Alana11.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean11.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana11.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana11.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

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
    (OUT_DIR / "negativo11.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4!")


if __name__ == "__main__":
    main()
