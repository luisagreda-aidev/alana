//! ALANA 0.8 Unified Native CLI (zero external crates, `0 FLOPs` core + pure-int sampler):
//!   alana08 lock <root>          -- Pre-evaluation SHA-256 lock -> resultados/v08/LOCK_V08.json
//!   alana08 dev-check <root>     -- Train + Dev-only diagnostic (never opens held-out test!)
//!   alana08 run-dialogue <root>  -- Verify lock & run Coupled End-to-End Spanish Dialogue Benchmark
//!   alana08 run-ablation <root>  -- Verify lock & run Controlled Segment/Subword Ablation
//!   alana08 run-all <root>       -- Verify lock & run BOTH benchmarks end-to-end

mod circuits;
mod compact_table;
mod corpus08;
mod coupled_gen;
mod extractor08;
mod hash_sha;
mod lm_reader;
mod state08;
mod subword_ablation;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use hash_sha::sha256_file;

const LOCKED_PATHS_08: &[&str] = &[
    "alana08/Cargo.toml",
    "alana08/src/main.rs",
    "alana08/src/hash_sha.rs",
    "alana08/src/circuits.rs",
    "alana08/src/compact_table.rs",
    "alana08/src/lm_reader.rs",
    "alana08/src/state08.rs",
    "alana08/src/extractor08.rs",
    "alana08/src/corpus08.rs",
    "alana08/src/coupled_gen.rs",
    "alana08/src/subword_ablation.rs",
    "PROTOCOLO_08.md",
    "Alana08.lean",
    "verificar_lean08.py",
    "demo/alana_es_demo.alana",
    "datos_v07/DATASETS_SHA256.json",
    "datos_v06/DATASETS_SHA256.json",
];

fn write_lock_v08(root: &Path) -> Result<(), String> {
    let out_dir = root.join("resultados").join("v08");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut json = String::from(
        "{\n  \"version\": \"ALANA 0.8\",\n  \"zero_flops_core\": true,\n  \"zero_flops_sampler\": true,\n  \"locked_files\": {\n",
    );
    for (i, rel) in LOCKED_PATHS_08.iter().enumerate() {
        let p = root.join(rel);
        let sha = sha256_file(&p)?;
        let comma = if i + 1 < LOCKED_PATHS_08.len() { "," } else { "" };
        json.push_str(&format!("    \"{}\": \"{}\"{}\n", rel, sha, comma));
    }
    json.push_str("  }\n}\n");
    fs::write(out_dir.join("LOCK_V08.json"), &json).map_err(|e| e.to_string())?;
    Ok(())
}

fn verify_lock_v08(root: &Path) -> Result<(), String> {
    let lock_path = root.join("resultados").join("v08").join("LOCK_V08.json");
    let content = fs::read_to_string(&lock_path)
        .map_err(|_| "Missing resultados/v08/LOCK_V08.json — run `alana08 lock` before evaluation!".to_string())?;
    for rel in LOCKED_PATHS_08 {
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
        eprintln!("Usage: alana08 <lock|dev-check|run-dialogue|run-ablation|run-all> [repo_root]");
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    let root = if args.len() >= 3 {
        PathBuf::from(&args[2])
    } else {
        PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
    };

    let res = match cmd {
        "lock" => write_lock_v08(&root).map(|_| {
            println!("OK lock: resultados/v08/LOCK_V08.json written ({} files locked)", LOCKED_PATHS_08.len());
        }),
        "dev-check" => coupled_gen::run_dev_diagnostic(&root),
        "run-dialogue" => verify_lock_v08(&root).and_then(|_| coupled_gen::run_coupled_dialogue_benchmark(&root)),
        "run-ablation" => verify_lock_v08(&root).and_then(|_| subword_ablation::run_subword_ablation(&root)),
        "run-all" => verify_lock_v08(&root)
            .and_then(|_| coupled_gen::run_coupled_dialogue_benchmark(&root))
            .and_then(|_| subword_ablation::run_subword_ablation(&root)),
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
    fn test_disjoint_pools_08() {
        corpus08::verify_disjoint_pools();
    }
}
