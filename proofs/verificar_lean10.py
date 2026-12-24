"""Independent Lean 4.36.0 verifier for Alana10.lean + 3 mandatory negative broken-proof controls."""
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "resultados" / "v10"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEOREMS = [
    "Alana10.purchaseConservesTotalMoney",
    "Alana10.guardedPurchaseConservesTotalMoney",
    "Alana10.guardedPurchaseNonNegative",
    "Alana10.atomicSwapInvolution",
    "Alana10.simulatorNonMutating",
    "Alana10.contradictionGuardPreservesState",
    "Alana10.programCommitteeSoundness",
    "Alana10.microOpEngineLinearWork",
]

NEGATIVE_CONTROLS = [
    (
        "neg_insufficient_funds_commits",
        "def wNeg : Alana10.World := { owner := fun i => if i == 1 then some 2 else none, "
        "holder := fun _ => none, money := fun p => if p == 1 then 10 else 20, stock := fun _ => 0 }\n"
        "theorem bad_buy : (Alana10.execPurchaseGuarded wNeg 1 2 1 15).state.money 1 = -5 := by decide\n",
    ),
    (
        "neg_swap_clobbers_owner",
        "def wSwap : Alana10.World := { owner := fun i => if i == 1 then some 10 else if i == 2 then some 20 else none, "
        "holder := fun _ => none, money := fun _ => 0, stock := fun _ => 0 }\n"
        "theorem bad_swap : (Alana10.atomicSwap wSwap 1 2).owner 2 = some 20 := by decide\n",
    ),
    (
        "neg_disagreeing_committee_answers",
        "theorem bad_committee : Alana10.decideCommittee false [10, 20] = "
        "Alana10.ProgramDecision.answer 10 := by decide\n",
    ),
]


def main():
    lean_file = ROOT / "Alana10.lean"
    proc = subprocess.run(["lean", str(lean_file)], capture_output=True, text=True, cwd=str(ROOT), check=False)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "lean10.log").write_text(log_text, encoding="utf-8")
    if proc.returncode != 0:
        print("FAIL: Alana10.lean failed to compile!")
        print(log_text)
        raise SystemExit(1)
    if "sorryAx" in log_text:
        print("FAIL: sorryAx detected!")
        raise SystemExit(1)
    for thm in THEOREMS:
        if f"'{thm}'" not in log_text:
            print(f"FAIL: Missing axiom print for {thm}")
            raise SystemExit(1)
    print(f"OK: Alana10.lean verified ({len(THEOREMS)} theorems, 0 sorryAx, 0 errors)")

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
    (OUT_DIR / "negativo10.log").write_text("\n".join(neg_logs), encoding="utf-8")
    print(f"OK: All {len(NEGATIVE_CONTROLS)} negative controls rejected by Lean 4!")


if __name__ == "__main__":
    main()
