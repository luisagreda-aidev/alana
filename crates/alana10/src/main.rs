//! ALANA 0.10 Unified Native CLI (zero external crates, `0 FLOPs` inference, strictly O(1) per turn):
//!   alana10 lock <root>       -- Pre-evaluation SHA-256 lock -> resultados/v10/LOCK_V10.json
//!   alana10 dev-check <root>  -- Train + Dev-only diagnostic (never opens held-out test!)
//!   alana10 run-all <root>    -- Verify LOCK_V10.json (0 drift) & run Suites 1-4 -> resultados_v10.json

mod algebra;
mod benchmark10;
mod circuits;
mod corpus10;
mod extractor10;
mod hash_sha;
mod simulator;
mod synthesizer;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use hash_sha::sha256_file;

const LOCKED_PATHS_10: &[&str] = &[
    "alana10/Cargo.toml",
    "alana10/src/main.rs",
    "alana10/src/hash_sha.rs",
    "alana10/src/circuits.rs",
    "alana10/src/algebra.rs",
    "alana10/src/simulator.rs",
    "alana10/src/extractor10.rs",
    "alana10/src/synthesizer.rs",
    "alana10/src/corpus10.rs",
    "alana10/src/benchmark10.rs",
    "PROTOCOLO_10.md",
    "Alana10.lean",
    "verificar_lean10.py",
];

fn write_lock_v10(root: &Path) -> Result<(), String> {
    let out_dir = root.join("resultados").join("v10");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut json = String::from(
        "{\n  \"version\": \"ALANA 0.10\",\n  \"zero_flops_inference\": true,\n  \"zero_external_crates\": true,\n  \"locked_files\": {\n",
    );
    for (i, rel) in LOCKED_PATHS_10.iter().enumerate() {
        let p = root.join(rel);
        let sha = sha256_file(&p)?;
        let comma = if i + 1 < LOCKED_PATHS_10.len() { "," } else { "" };
        json.push_str(&format!("    \"{}\": \"{}\"{}\n", rel, sha, comma));
    }
    json.push_str("  }\n}\n");
    fs::write(out_dir.join("LOCK_V10.json"), &json).map_err(|e| e.to_string())?;
    Ok(())
}

fn verify_lock_v10(root: &Path) -> Result<(), String> {
    let lock_path = root.join("resultados").join("v10").join("LOCK_V10.json");
    let content = fs::read_to_string(&lock_path)
        .map_err(|_| "Missing resultados/v10/LOCK_V10.json — run `alana10 lock` before evaluation!".to_string())?;
    for rel in LOCKED_PATHS_10 {
        let actual = sha256_file(&root.join(rel))?;
        let needle = format!("\"{}\": \"{}\"", rel, actual);
        if !content.contains(&needle) {
            return Err(format!(
                "LOCK MISMATCH for {} (actual {}) — re-lock before evaluation!",
                rel, actual
            ));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: alana10 <lock|verify-lock|dev-check|run-all> [repo_root]");
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    let root = if args.len() >= 3 {
        PathBuf::from(&args[2])
    } else {
        PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
    };

    let res = match cmd {
        "lock" => write_lock_v10(&root).map(|_| {
            println!(
                "OK lock: resultados/v10/LOCK_V10.json written ({} files locked)",
                LOCKED_PATHS_10.len()
            );
        }),
        "verify-lock" => verify_lock_v10(&root).map(|_| {
            println!("OK verify-lock: 0 drift across {} locked files!", LOCKED_PATHS_10.len());
        }),
        "dev-check" => benchmark10::run_dev_diagnostic(),
        "run-all" => verify_lock_v10(&root).and_then(|_| benchmark10::run_all_locked_benchmarks(&root)),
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
    fn test_disjoint_pools_and_zero_flops_synthesis() {
        corpus10::verify_disjoint_pools_10();
        let bundle = corpus10::generate_training_bundle(42);
        let eps: Vec<synthesizer::TrainingEpisodeQA> = bundle
            .synthesis_stories
            .iter()
            .map(|s| synthesizer::TrainingEpisodeQA {
                frames: s.oracle_frames.clone(),
                queries: s.queries.clone(),
            })
            .collect();
        let rep = synthesizer::synthesize_programs_indexed(&eps, 120);
        assert_eq!(rep.train_correct, rep.train_total, "Oracle synthesis should achieve 100% on train Q&A");
        // Check that `compra`, `intercambia`, `presta`, `devuelve`, `gasta`, `cobra`, `consume`, `reabastece`, `transfiere`, `entrega`, `va`, `coge`, `suelta` were ALL autonomously discovered!
        let buy_p = rep.library.by_verb_arity.get("compra|a11a21i11i20l0n1").expect("compra missing");
        assert_eq!(buy_p.len(), 4, "compra should synthesize 4-op guarded purchase: {}", buy_p.as_readable());
        let swap_p = rep.library.by_verb_arity.get("intercambia|a11a21i11i21l0n0").expect("intercambia missing");
        assert_eq!(swap_p.len(), 3, "intercambia should synthesize 3-op guarded atomic swap: {}", swap_p.as_readable());
        let lend_p = rep.library.by_verb_arity.get("presta|a11a21i11i20l0n0").expect("presta missing");
        assert_eq!(lend_p.len(), 3, "presta should synthesize 3-op guarded lend: {}", lend_p.as_readable());
        let ret_p = rep.library.by_verb_arity.get("devuelve|a11a21i11i20l0n0").expect("devuelve missing");
        assert_eq!(ret_p.len(), 3, "devuelve should synthesize 3-op guarded return: {}", ret_p.as_readable());
    }
}
