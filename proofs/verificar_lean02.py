"""Verify Alana02.lean proofs and ensure Lean 4 rejects false strengthenings."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
results = root / "resultados" / "v02"

REQUIRED_THEOREMS = [
    "Alana02.exactLoboTotal",
    "Alana02.exactLoboBlocks",
    "Alana02.blocks_le_total",
    "Alana02.singleBlockVulnerability",
    "Alana02.multiBlockResilience",
    "Alana02.boundedWork",
    "Alana02.trustLtUnit",
    "Alana02.featureLocality",
    "Alana02.forestRange",
    "Alana02.marginLtUnit",
    "Alana02.marginZeroOnTie",
    "Alana02.keepLength",
    "Alana02.keepExactQuota",
    "Alana02.keepOptimalThreshold",
    "Alana02.keepStableTieBreak",
    "Alana02.keepUnique",
]

NEGATIVE_CHECKS = [
    (
        "neg_single_block_survives",
        "\nopen Alana02\nexample : (readOmit (learnAll [7, 7, 7]) (some 7)).2 = 1 := by decide\n",
    ),
    (
        "neg_keep_inverts_score",
        "\nopen Alana02\nexample : keepMask [50, 90, 50, 80] 2 = [true, false, true, false] := by decide\n",
    ),
]


def check():
    def run(path):
        return subprocess.run(
            ["lean", str(path)],
            capture_output=True,
            encoding="utf8",
            cwd=root,
            timeout=120,
        )

    src = root / "Alana02.lean"
    p = run(src)
    log = p.stdout + p.stderr
    if p.returncode or "sorryAx" in log or "warning:" in log:
        raise RuntimeError(log)
    for thm in REQUIRED_THEOREMS:
        if thm not in log:
            raise RuntimeError(f"Missing axiom print for {thm}\n{log}")
    results.mkdir(parents=True, exist_ok=True)
    (results / "lean02.log").write_text(log, encoding="utf8")

    neg_logs = []
    with tempfile.TemporaryDirectory() as folder:
        base_text = src.read_text(encoding="utf8")
        for label, snippet in NEGATIVE_CHECKS:
            q = Path(folder) / f"{label}.lean"
            q.write_text(base_text + snippet, encoding="utf8")
            negative = run(q)
            err = negative.stdout + negative.stderr
            if not negative.returncode or "is false" not in err or "sorryAx" in err:
                raise RuntimeError(f"Negative control {label} was not properly rejected:\n{err}")
            cleaned = err.replace(str(q), f"{label}.lean").replace(q.as_posix(), f"{label}.lean")
            neg_logs.append(f"=== {label} ===\n{cleaned}")
    (results / "negativo02.log").write_text("\n".join(neg_logs), encoding="utf8")
    print(f"Lean 4 OK ({len(REQUIRED_THEOREMS)} teoremas sin sorryAx). {len(NEGATIVE_CHECKS)} controles negativos rechazados.")


if __name__ == "__main__":
    check()
