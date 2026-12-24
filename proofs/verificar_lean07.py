"""Independent Lean 4.36.0 verifier for Alana07.lean + 3 mandatory negative controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v07"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana07.stateDistinguishesOrderSwapNow",
    "Alana07.stateDistinguishesOrderSwapFirst",
    "Alana07.strictO1TurnWork",
    "Alana07.carryFollowPropagates",
    "Alana07.dropFreezeDetaches",
    "Alana07.negationPreservesHistory",
    "Alana07.committeeConditionalSoundness",
    "Alana07.committeeReviseSoundness",
    "Alana07.incompleteSearchGuard",
]

NEGATIVE_CONTROLS = [
    (
        "neg_order_swap_equal",
        "theorem bad_swap : (Alana07.setFact (Alana07.setFact Alana07.emptyWorld 1 10) 1 20).histNow 1 = "
        "(Alana07.setFact (Alana07.setFact Alana07.emptyWorld 1 20) 1 10).histNow 1 := by decide\n",
    ),
    (
        "neg_incomplete_answers",
        "theorem bad_inc : Alana07.safeDecide ({ live := [1], searchIncomplete := true } : Alana07.Committee Nat) "
        "(fun _ => some true) = some true := by decide\n",
    ),
    (
        "neg_drop_still_moves",
        "theorem bad_drop : (Alana07.moveFollow (Alana07.dropFreeze (Alana07.pickUp (Alana07.moveFollow Alana07.emptyWorld 1 5) 1 2) 1 2) 1 9).pos 2 = some 9 := by decide\n",
    ),
]


def main():
    lean_file = ROOT / "Alana07.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean07.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana07.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana07.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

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
    (OUT_DIR / "negativo07.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4!")


if __name__ == "__main__":
    main()
