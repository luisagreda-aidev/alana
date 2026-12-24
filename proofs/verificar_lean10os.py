"""Independent Lean 4.36.0 verifier for Alana10OS.lean + 3 mandatory negative broken-proof controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v10_os"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana10OS.verifierBlocksHallucinatedDraft",
    "Alana10OS.verifierEnforcesAbstention",
    "Alana10OS.hybridContextCompressionLinear",
    "Alana10OS.epistemicModeDisjoint",
]

NEGATIVE_CONTROLS = [
    (
        "neg_hallucinated_draft_passes",
        'def pktNeg1 : Alana10OS.FactPacket := { status := .groundedFact, answer := "Eva", citeTag := "[fuente: turno #2]", fallbackText := "Actualmente lo tiene Eva [fuente: turno #2]." }\n'
        'def badAudit1 : Alana10OS.DraftAudit := { factExact := true, citeExact := false, noCompetingEntity := true, noSpuriousNumber := true, boundedUtf8 := true }\n'
        'theorem bad_draft_emitted : Alana10OS.verifyOrFallback pktNeg1 "Lo tiene Eva sin cita." badAudit1 = "Lo tiene Eva sin cita." := by decide\n',
    ),
    (
        "neg_abstention_overridden_by_slm",
        'def pktNeg2 : Alana10OS.FactPacket := { status := .revoked, answer := "", citeTag := "[fuente: turno #2]", fallbackText := "No puedo confirmar: hecho revocado en turno #2." }\n'
        'def okAudit2 : Alana10OS.DraftAudit := { factExact := true, citeExact := true, noCompetingEntity := true, noSpuriousNumber := true, boundedUtf8 := true }\n'
        'theorem bad_abstain_override : (Alana10OS.hybridRespond .stateFactual pktNeg2 "Bruno tiene el proyector." okAudit2).text = "Bruno tiene el proyector." := by decide\n',
    ),
    (
        "neg_open_creative_claims_grounded",
        'def pktNeg3 : Alana10OS.FactPacket := { status := .groundedFact, answer := "", citeTag := "", fallbackText := "" }\n'
        'def okAudit3 : Alana10OS.DraftAudit := { factExact := true, citeExact := true, noCompetingEntity := true, noSpuriousNumber := true, boundedUtf8 := true }\n'
        'theorem bad_creative_tag : (Alana10OS.hybridRespond .openCreativeChat pktNeg3 "Había una vez un pirata." okAudit3).tag = Alana10OS.EpistemicTag.formallyGrounded := by decide\n',
    ),
]


def main() -> None:
    lean_file = ROOT / "Alana10OS.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean10os.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana10OS.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana10OS.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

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
    (OUT_DIR / "negativo10os.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)}/3 negative controls rejected by Lean 4.36.0!")


if __name__ == "__main__":
    main()
