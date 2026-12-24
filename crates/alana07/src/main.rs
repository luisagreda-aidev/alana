//! ALANA 0.7 CLI:
//!   alana07 prepare <root>  -- Materialize anti-leakage datasets into datos_v07/ & hash manifest
//!   alana07 lock <root>     -- Pre-evaluation SHA-256 lock into resultados/v07/LOCK_V07.json
//!   alana07 run <root>      -- Verify lock, train strictly on Train, calibrate on Dev, run all 4 suites

mod babi;
mod baselines;
mod bench;
mod circuits;
mod corpus_gen;
mod extractor;
mod hash_sha;
mod state;

use std::env;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: alana07 <prepare|lock|run> [repo_root]");
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    let root = if args.len() >= 3 {
        PathBuf::from(&args[2])
    } else {
        PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
    };

    let res = match cmd {
        "prepare" => {
            let data_dir = root.join("datos_v07");
            corpus_gen::materialize_and_hash_datasets(&data_dir).map(|sha| {
                println!("OK prepare: datos_v07/DATASETS_SHA256.json sha256={}", sha);
            })
        }
        "lock" => bench::write_lock_v07(&root).map(|_| {
            println!("OK lock: resultados/v07/LOCK_V07.json written");
        }),
        "dev-check" => {
            bench::run_dev_diagnostic();
            Ok(())
        }
        "run" => bench::run_all_benchmarks(&root),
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
    fn test_disjoint_entity_pools() {
        corpus_gen::verify_disjoint_pools();
    }

    #[test]
    fn test_lobo_exact_subtraction() {
        use extractor::LoboMem;
        let mut mem = LoboMem::<3>::new(2);
        let k1 = Some(hash_sha::hash_key_128(1, b"alpha", b""));
        let k2 = Some(hash_sha::hash_key_128(2, b"beta", b""));
        mem.learn_keys(&[k1, k2], 1, 0);
        mem.learn_keys(&[k1, k2], 1, 0);
        mem.learn_keys(&[k1, k2], 2, 1);

        let mut rec = [([0u32; 3], [0u32; 3]); 2];
        mem.read_records(&[k1, k2], Some(0), &mut rec);
        assert_eq!(rec[0].0, [0, 0, 1]);
        assert_eq!(rec[0].1, [0, 0, 1]);
        mem.read_records(&[k1, k2], Some(1), &mut rec);
        assert_eq!(rec[0].0, [0, 2, 0]);
        assert_eq!(rec[0].1, [0, 1, 0]);
    }
}
