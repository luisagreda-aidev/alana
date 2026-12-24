//! ALANA 0.9 Unified Native CLI (zero external crates, `std`-only, `0 FLOPs`):
//!   alana09 lock <root>            -- Pre-evaluation SHA-256 lock -> resultados/v09/LOCK_V09.json
//!   alana09 dev-check <root>       -- Dev-only diagnostic for Frame Gate & MPH-4B (never opens held-out test!)
//!   alana09 run-frame-gate <root>  -- Verify lock & run Epistemic Frame Gate Benchmark
//!   alana09 run-mph <root>         -- Verify lock & run MPH-4B + IG Pruning + ShardedColdStore Benchmark
//!   alana09 run-all <root>         -- Verify lock & run BOTH benchmarks end-to-end

mod circuits;
mod corpus09;
mod extractor09;
mod frame_bench;
mod frame_gate;
mod hash_sha;
mod mph_bench;
mod mph_table;
mod state09;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use hash_sha::sha256_file;

const LOCKED_PATHS_09: &[&str] = &[
    "alana09/Cargo.toml",
    "alana09/src/main.rs",
    "alana09/src/hash_sha.rs",
    "alana09/src/circuits.rs",
    "alana09/src/state09.rs",
    "alana09/src/extractor09.rs",
    "alana09/src/frame_gate.rs",
    "alana09/src/corpus09.rs",
    "alana09/src/frame_bench.rs",
    "alana09/src/mph_table.rs",
    "alana09/src/mph_bench.rs",
    "PROTOCOLO_09.md",
    "Alana09.lean",
    "verificar_lean09.py",
    "datos_v07/DATASETS_SHA256.json",
    "datos_v06/DATASETS_SHA256.json",
];

fn write_lock_v09(root: &Path) -> Result<(), String> {
    let out_dir = root.join("resultados").join("v09");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut json = String::from(
        "{\n  \"version\": \"ALANA 0.9\",\n  \"zero_flops_core\": true,\n  \"zero_external_crates\": true,\n  \"locked_files\": {\n",
    );
    for (i, rel) in LOCKED_PATHS_09.iter().enumerate() {
        let p = root.join(rel);
        let sha = sha256_file(&p)?;
        let comma = if i + 1 < LOCKED_PATHS_09.len() { "," } else { "" };
        json.push_str(&format!("    \"{}\": \"{}\"{}\n", rel, sha, comma));
    }
    json.push_str("  }\n}\n");
    fs::write(out_dir.join("LOCK_V09.json"), &json).map_err(|e| e.to_string())?;
    Ok(())
}

fn verify_lock_v09(root: &Path) -> Result<(), String> {
    let lock_path = root.join("resultados").join("v09").join("LOCK_V09.json");
    let content = fs::read_to_string(&lock_path)
        .map_err(|_| "Missing resultados/v09/LOCK_V09.json — run `alana09 lock` before evaluation!".to_string())?;
    for rel in LOCKED_PATHS_09 {
        let actual = sha256_file(&root.join(rel))?;
        let needle = format!("\"{}\": \"{}\"", rel, actual);
        if !content.contains(&needle) {
            return Err(format!("LOCK MISMATCH for {} (actual {}) — re-lock before evaluation!", rel, actual));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: alana09 <lock|dev-check|run-frame-gate|run-mph|run-all> [repo_root]");
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    let root = if args.len() >= 3 {
        PathBuf::from(&args[2])
    } else {
        PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
    };

    let res = match cmd {
        "lock" => write_lock_v09(&root).map(|_| {
            println!("OK lock: resultados/v09/LOCK_V09.json written ({} files locked)", LOCKED_PATHS_09.len());
        }),
        "dev-check" => frame_bench::run_frame_dev_diagnostic(&root)
            .and_then(|_| mph_bench::run_mph_dev_diagnostic(&root)),
        "run-frame-gate" => verify_lock_v09(&root).and_then(|_| frame_bench::run_frame_gate_benchmark(&root)),
        "run-mph" => verify_lock_v09(&root).and_then(|_| mph_bench::run_mph_compression_benchmark(&root)),
        "run-all" => verify_lock_v09(&root)
            .and_then(|_| frame_bench::run_frame_gate_benchmark(&root))
            .and_then(|_| mph_bench::run_mph_compression_benchmark(&root)),
        other => Err(format!("Unknown subcommand '{}'", other)),
    };

    if let Err(e) = res {
        eprintln!("ERROR: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn test_disjoint_pools_09() {
        corpus09::verify_disjoint_pools();
    }
}
