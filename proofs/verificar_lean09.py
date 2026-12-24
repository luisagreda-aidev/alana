"""Independent Lean 4.36.0 verifier for Alana09.lean + 3 mandatory negative broken-proof controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v09"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana09.epistemicFrameGateBlocksOov",
    "Alana09.epistemicFrame1TurnCollapse",
    "Alana09.mphBijectionFullOccupancy",
    "Alana09.pack4ByteExact",
    "Alana09.infoGainPruneBoundedShift",
    "Alana09.infoGainThresholdImpliesDelta",
    "Alana09.frameGateBoundedO1Work",
]

NEGATIVE_CONTROLS = [
    (
        "neg_oov_frame_silent_confirmed",
        "theorem bad_oov : Alana09.frameGateStep none true = "
        "Alana09.FrameGateStepResult.deterministicMode Alana09.EpistemicMode.confirmed := by decide\n",
    ),
    (
        "neg_pack4byte_overflow_corrupt",
        "theorem bad_pack : Alana09.unpack4Byte (Alana09.pack4Byte 100 65 0 0 0) = (100, 65, 0, 0, 0) := by decide\n",
    ),
    (
        "neg_ig_prune_exceeds_delta",
        "theorem bad_ig : Alana09.igPrunedLogit 100 150 2 200 10 = 150 := by decide\n",
    ),
]


def main():
    lean_file = ROOT / "Alana09.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean09.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana09.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana09.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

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
    (OUT_DIR / "negativo09.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4!")


if __name__ == "__main__":
    main()
