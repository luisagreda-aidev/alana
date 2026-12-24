"""Check the proof and ensure Lean rejects a false strengthening."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
results = root / 'resultados'


def check():
    def run(path):
        return subprocess.run(["lean",str(path)],capture_output=True,encoding="utf8",cwd=root,timeout=100)
    src = root/"Alana.lean"
    p = run(src)
    log = p.stdout + p.stderr
    if p.returncode or 'sorryAx' in log or 'warning:' in log or 'Alana.stable' not in log:
        raise RuntimeError(log)
    results.mkdir(exist_ok=True)
    (results/"lean.log").write_text(log,encoding="utf8")
    with tempfile.TemporaryDirectory() as folder:
        q = Path(folder)/"Negative.lean"
        q.write_text(src.read_text(encoding="utf8") + "\nopen Alana\nexample : live (compress [7,7]) (some 7) = true := by decide\n",encoding="utf8")
        negative = run(q)
        err = negative.stdout+negative.stderr
        if not negative.returncode or "is false" not in err or "sorryAx" in err:
            raise RuntimeError(err)
        (results/"negativo.log").write_text(err.replace(str(q),"Negative.lean").replace(q.as_posix(),"Negative.lean"),encoding="utf8")
    print("Lean 4 OK. Control negativo rechazado.")


if __name__ == "__main__":
    check()
