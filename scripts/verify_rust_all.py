"""Build and run unit tests (`cargo test --release`) across all 7 zero-dependency
ALANA Rust crates plus check release compilation of the ALANA 1.0 OS native bridges.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATES = ["alana04_05", "alana06", "alana07", "alana08", "alana09", "alana10", "alana11"]


def main():
    for c in CRATES:
        cwd = ROOT / "crates" / c
        print(f"=== Testing crates/{c} (cargo test --release) ===", flush=True)
        r = subprocess.run(["cargo", "test", "--release"], cwd=str(cwd))
        if r.returncode != 0:
            raise SystemExit(f"FAILED: crates/{c}")
    bridge = ROOT / "crates" / "alana_os" / "bridge"
    print("=== Checking crates/alana_os/bridge (cargo check --release) ===", flush=True)
    r = subprocess.run(["cargo", "check", "--release"], cwd=str(bridge))
    if r.returncode != 0:
        raise SystemExit("FAILED: crates/alana_os/bridge")
    print("\nALL 7 RUST CRATES + HYBRID OS BRIDGES PASSED 100%.")


if __name__ == "__main__":
    main()
