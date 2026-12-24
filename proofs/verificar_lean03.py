"""Verify Alana03.lean formal proofs and ensure Lean 4 rejects 3 negative controls."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
results = root / "resultados" / "v03"

REQUIRED_THEOREMS = [
    "Alana03.exactCellLobo",
    "Alana03.dynSlotLoboExact",
    "Alana03.dynTopologyLoboExact",
    "Alana03.schemaLocality",
    "Alana03.tabulaRasaValid",
    "Alana03.growStep_valid",
    "Alana03.growLoop_valid",
    "Alana03.pruneStep_valid",
    "Alana03.pruneLoop_valid",
    "Alana03.neurogenesisEndToEndBound",
    "Alana03.treeBoundedWork",
    "Alana03.boundedQueryWork03",
    "Alana03.trustLtUnit",
]

NEGATIVE_CHECKS = [
    (
        "neg_exceed_max_slots",
        "\nopen Alana03\nexample : (growStep (List.range MAX_SLOTS) (some 99)).length = MAX_SLOTS + 1 := by decide\n",
    ),
    (
        "neg_duplicate_schema",
        "\nopen Alana03\nexample : (growStep [3, 5] (some 3)).length = 3 := by decide\n",
    ),
    (
        "neg_single_block_survives",
        "\nopen Alana03\nexample : (readOmit (learnAll [4, 4, 4]) (some 4)).2 = 1 := by decide\n",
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

    src = root / "Alana03.lean"
    p = run(src)
    log = p.stdout + p.stderr
    if p.returncode or "sorryAx" in log or "warning:" in log:
        raise RuntimeError(log)
    for thm in REQUIRED_THEOREMS:
        if thm not in log:
            raise RuntimeError(f"Missing axiom print for {thm}\n{log}")
    results.mkdir(parents=True, exist_ok=True)
    (results / "lean03.log").write_text(log, encoding="utf8")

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
    (results / "negativo03.log").write_text("\n".join(neg_logs), encoding="utf8")
    print(f"Lean 4 OK ({len(REQUIRED_THEOREMS)} teoremas sin sorryAx). {len(NEGATIVE_CHECKS)} controles negativos rechazados.")


if __name__ == "__main__":
    check()
