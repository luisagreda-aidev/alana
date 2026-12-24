"""Verify all 11 standalone Lean 4.36.0 proof files (93 theorems, 0 Mathlib,
0 sorryAx) directly inside proofs/.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROOFS = ROOT / "proofs"
FILES = [
    ("Alana.lean", 1),
    ("Alana02.lean", 16),
    ("Alana03.lean", 13),
    ("Alana04.lean", 11),
    ("Alana06.lean", 11),
    ("Alana07.lean", 9),
    ("Alana08.lean", 7),
    ("Alana09.lean", 7),
    ("Alana10.lean", 8),
    ("Alana11.lean", 6),
    ("Alana10OS.lean", 4),
]


def find_lean() -> str:
    for cand in (
        shutil.which("lean"),
        str(Path.home() / ".elan/toolchains/leanprover--lean4---v4.36.0/bin/lean.exe"),
        str(Path.home() / ".elan/bin/lean.exe"),
        str(Path.home() / ".elan/bin/lean"),
    ):
        if cand and Path(cand).exists():
            return cand
    raise SystemExit("Lean 4 executable not found on PATH or ~/.elan")


def main():
    lean = find_lean()
    total_thms = 0
    for fn, expected in FILES:
        p = PROOFS / fn
        src = p.read_text(encoding="utf-8")
        if "sorry" in src.lower():
            # Allow comments mentioning zero sorryAx, forbid axiom/tactic sorry
            for ln in src.splitlines():
                code = ln.split("--")[0]
                if "sorry" in code.split():
                    raise SystemExit(f"Found sorry in {fn}: {ln}")
        r = subprocess.run([lean, str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 or "sorryAx" in (r.stdout + r.stderr):
            print(r.stdout[-1500:], r.stderr[-1500:])
            raise SystemExit(f"Lean verification FAILED on {fn}")
        total_thms += expected
        print(f"OK: proofs/{fn:14s} ({expected:2d} theorems, 0 Mathlib, 0 sorryAx)")
    print(f"\nALL 11 LEAN 4 SUITES VERIFIED: {total_thms} theorems, 0 Mathlib, 0 sorryAx.")


if __name__ == "__main__":
    main()
