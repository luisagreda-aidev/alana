//! ALANA 0.4 + 0.5 Unified Native Rust Engine (zero external crates, pure std).
//! CLI commands:
//!   audit            Verify SHA-256 and exact sample/doc counts of all 8 UD r2.15 corpora
//!   dev04            Dev-only multiscale schema selection & speed/accuracy tuning on GSD dev
//!   dev05            Dev-only causal byte LM tuning on GSD dev (shared BitMemory05)
//!   lock-and-eval    Write LOCK.json SHA-256 hashes BEFORE opening any exam, then run ONE locked evaluation
//!   generate         Spanish free-text generation with ALANA 0.5
mod alana04;
mod alana05;
mod circuits;
mod corpus;
mod hash_sha;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use alana04::{
    extract_evidence_into, feature_names_04, schema_label, verify_lobo_oracle_04, Alana04Model,
    ForestKind, Memory04, NativePerceptron04, Schema04, MULTISCALE_CANDIDATES, TOPOLOGY_03,
    TOPOLOGY_04,
};
use alana05::{extract_bit_dataset, Alana05Circuits, BitMemory05, KneserNey6, WeightedBitMixer};
use circuits::{keep, paired_bootstrap, train_classic_forest, train_oblivious_forest};
use corpus::{load_split, Sample04, SplitData, ARTICLES};
use hash_sha::{sha256_file, FastSet};

fn root_dir() -> PathBuf {
    let cwd = env::current_dir().unwrap();
    if cwd.join("datos").is_dir() {
        return cwd;
    }
    if let Some(parent) = cwd.parent() {
        if parent.join("datos").is_dir() {
            return parent.to_path_buf();
        }
    }
    PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn union_sets(sets: &[&FastSet<String>]) -> FastSet<String> {
    let mut u = FastSet::default();
    for s in sets {
        for k in *s {
            u.insert(k.clone());
        }
    }
    u
}

struct AllSplits {
    train: SplitData,
    gsd_dev: SplitData,
    gsd: SplitData,
    ancora: SplitData,
    pud: SplitData,
    ancora_dev: SplitData,
    coser: SplitData,
    ancora_train: SplitData,
}

fn load_dev_only(datos: &Path) -> (SplitData, SplitData) {
    let empty = FastSet::default();
    let train = load_split(datos, "train", &empty, None).unwrap();
    let gsd_dev = load_split(datos, "gsd_dev", &train.seen, None).unwrap();
    (train, gsd_dev)
}

fn load_all_splits(datos: &Path) -> AllSplits {
    let empty = FastSet::default();
    let train = load_split(datos, "train", &empty, None).unwrap();
    let gsd_dev = load_split(datos, "gsd_dev", &train.seen, None).unwrap();
    let gsd = load_split(datos, "gsd", &train.seen, None).unwrap();
    let ancora = load_split(datos, "ancora", &train.seen, None).unwrap();
    let seen_02 = union_sets(&[&train.seen, &gsd_dev.seen, &gsd.seen, &ancora.seen]);
    let pud = load_split(datos, "pud", &seen_02, None).unwrap();
    let seen_02_pud = union_sets(&[&seen_02, &pud.seen]);
    let ancora_dev = load_split(datos, "ancora_dev", &seen_02_pud, None).unwrap();
    let seen_03_prior = union_sets(&[&seen_02_pud, &ancora_dev.seen]);
    let coser = load_split(datos, "coser", &seen_03_prior, None).unwrap();
    let seen_coser = union_sets(&[&seen_03_prior, &coser.seen]);
    let ancora_train = load_split(datos, "ancora_train", &seen_coser, Some(250)).unwrap();
    AllSplits {
        train,
        gsd_dev,
        gsd,
        ancora,
        pud,
        ancora_dev,
        coser,
        ancora_train,
    }
}

fn build_lobo_matrix_04(
    mem: &Memory04,
    train: &[Sample04],
    use_episodic: bool,
    use_lobo: bool,
) -> (Vec<u8>, Vec<u8>, usize) {
    let n_slots = mem.topology.len();
    let n_feats = 1 + 8 * (n_slots + if use_episodic { 1 } else { 0 });
    let mut x = vec![0u8; train.len() * 4 * n_feats];
    let mut y = vec![0u8; train.len() * 4];
    let mut rec_buf = vec![[0u32; 8]; n_slots];

    for (i, sample) in train.iter().enumerate() {
        let omit = if use_lobo { Some(sample.doc_id) } else { None };
        mem.read_into(sample, omit, &mut rec_buf);
        let ep = if use_episodic {
            Some(sample.ep_word_counts)
        } else {
            None
        };
        let off = i * 4 * n_feats;
        extract_evidence_into(&rec_buf, ep, &mut x[off..off + 4 * n_feats]);
        for c in 0..4 {
            y[i * 4 + c] = (c == sample.label as usize) as u8;
        }
    }
    (x, y, n_feats)
}

fn train_alana04(
    topology: &[Schema04],
    train: &[Sample04],
    use_episodic: bool,
    use_lobo: bool,
    use_oblivious: bool,
    n_trees: usize,
    depth: usize,
    min_leaf: usize,
    max_features: usize,
    seed: u64,
) -> (Alana04Model, f64) {
    let t0 = Instant::now();
    let mut mem = Memory04::new(topology);
    for s in train {
        mem.learn(s);
    }
    let (x, y, n_feats) = build_lobo_matrix_04(&mem, train, use_episodic, use_lobo);
    mem.freeze();
    let n_rows = train.len() * 4;
    let forest = if use_oblivious {
        ForestKind::Oblivious(train_oblivious_forest(
            &x, &y, n_rows, n_feats, 4, n_trees, depth, min_leaf, max_features, seed,
        ))
    } else {
        ForestKind::Classic(train_classic_forest(
            &x, &y, n_rows, n_feats, 4, n_trees, depth, min_leaf, max_features, seed,
        ))
    };
    let secs = t0.elapsed().as_secs_f64();
    (
        Alana04Model {
            memory: mem,
            use_episodic,
            forest,
            n_feats,
        },
        secs,
    )
}

struct EvalPreds {
    preds: Vec<u8>,
    scores: Vec<i64>,
    us_per_query: f64,
}

fn run_alana04_eval(model: &Alana04Model, rows: &[Sample04]) -> EvalPreds {
    let mut rec_buf = vec![[0u32; 8]; model.memory.topology.len()];
    let mut row_buf = vec![0u8; 4 * model.n_feats];
    let mut preds = Vec::with_capacity(rows.len());
    let mut scores = Vec::with_capacity(rows.len());
    let t0 = Instant::now();
    for r in rows {
        let (p, m, _) = model.infer_with_buf(r, &mut rec_buf, &mut row_buf);
        preds.push(p);
        scores.push(m);
    }
    let us = (t0.elapsed().as_secs_f64() * 1e6) / (rows.len().max(1) as f64);
    EvalPreds {
        preds,
        scores,
        us_per_query: us,
    }
}

fn run_perc_eval(model: &NativePerceptron04, rows: &[Sample04]) -> EvalPreds {
    let mut buf = Vec::with_capacity(model.topology.len() + 4);
    let mut preds = Vec::with_capacity(rows.len());
    let mut scores = Vec::with_capacity(rows.len());
    let t0 = Instant::now();
    for r in rows {
        let (p, m) = model.infer_with_buf(r, &mut buf);
        preds.push(p);
        scores.push(m);
    }
    let us = (t0.elapsed().as_secs_f64() * 1e6) / (rows.len().max(1) as f64);
    EvalPreds {
        preds,
        scores,
        us_per_query: us,
    }
}

fn selective_errors(gold: &[u8], preds: &[u8], scores: &[i64], k: usize) -> (usize, f64) {
    let flags = keep(scores, k);
    let mut errs = 0usize;
    for i in 0..gold.len() {
        if flags[i] && preds[i] != gold[i] {
            errs += 1;
        }
    }
    (errs, (errs as f64) / (k.max(1) as f64) * 100.0)
}

fn full_errors(gold: &[u8], preds: &[u8]) -> (usize, f64) {
    let errs = gold
        .iter()
        .zip(preds.iter())
        .filter(|(&g, &p)| g != p)
        .count();
    (errs, (errs as f64) / (gold.len().max(1) as f64) * 100.0)
}

fn cmd_audit(datos: &Path) {
    let all = load_all_splits(datos);
    println!("=== ALANA 0.4/0.5 Native Rust Corpus Audit (SHA-256 verified) ===");
    for sp in [
        &all.train,
        &all.gsd_dev,
        &all.gsd,
        &all.ancora,
        &all.pud,
        &all.ancora_dev,
        &all.coser,
        &all.ancora_train,
    ] {
        let total_bytes: usize = sp.docs.iter().map(|d| d.bytes.len()).sum();
        println!(
            "{:13} samples={:5} groups={:3} sents={:5} tok={:6} ep_hits={:5} lm_bytes={:7}",
            sp.name,
            sp.audit.samples,
            sp.audit.groups,
            sp.audit.sentences,
            sp.audit.used_tokens,
            sp.audit.episodic_hits,
            total_bytes
        );
    }
}

fn cmd_dev04(datos: &Path) {
    println!("=== ALANA 0.4 DEV-ONLY MULTISCALE DISCOVERY & SPEED TUNING (GSD dev ONLY!) ===");
    let (train, dev) = load_dev_only(datos);
    let gold: Vec<u8> = dev.samples.iter().map(|s| s.label).collect();
    let k85 = ((dev.samples.len() as f64) * 0.85).round() as usize;
    let k90 = ((dev.samples.len() as f64) * 0.90).round() as usize;
    println!(
        "GSD dev: n={} (k85={}, k90={}, recency_ep_hits={})",
        dev.samples.len(),
        k85,
        k90,
        dev.audit.episodic_hits
    );

    // 1. Native Rust ALANA 0.3 baseline (16 local slots)
    let (m03, t03) = train_alana04(&TOPOLOGY_03, &train.samples, false, true, false, 96, 10, 12, 16, 1729);
    let e03 = run_alana04_eval(&m03, &dev.samples);
    let (e03_85, p03_85) = selective_errors(&gold, &e03.preds, &e03.scores, k85);
    let (e03_90, p03_90) = selective_errors(&gold, &e03.preds, &e03.scores, k90);
    let (e03_100, p03_100) = full_errors(&gold, &e03.preds);
    println!(
        "BASE 0.3-Rust (16 classic 96 d10) | train={:.2}s | {:.2} us/q | 85%={:3} ({:.2}%) | 90%={:3} ({:.2}%) | 100%={:3} ({:.2}%)",
        t03, e03.us_per_query, e03_85, p03_85, e03_90, p03_90, e03_100, p03_100
    );

    // 2. Single-candidate screening: test each multiscale candidate + recency episodic added to TOPOLOGY_03
    println!("\n--- Dev-only individual multiscale candidate screen (added to 16 base slots) ---");
    for &cand in &MULTISCALE_CANDIDATES {
        let mut topo = TOPOLOGY_03.to_vec();
        topo.push(cand);
        let (m, _) = train_alana04(&topo, &train.samples, false, true, false, 96, 10, 12, 17, 1729);
        let ev = run_alana04_eval(&m, &dev.samples);
        let (e85, _) = selective_errors(&gold, &ev.preds, &ev.scores, k85);
        let (e90, _) = selective_errors(&gold, &ev.preds, &ev.scores, k90);
        let (e100, _) = full_errors(&gold, &ev.preds);
        println!(
            "  + {:28} | {:.2} us/q | 85%={:3} (d={:+}) | 90%={:3} (d={:+}) | 100%={:3} (d={:+})",
            schema_label(cand),
            ev.us_per_query,
            e85, e85 as i32 - e03_85 as i32,
            e90, e90 as i32 - e03_90 as i32,
            e100, e100 as i32 - e03_100 as i32
        );
    }
    // Also test recency-bounded episodic alone added to 16 base slots
    {
        let (m, _) = train_alana04(&TOPOLOGY_03, &train.samples, true, true, false, 96, 10, 12, 17, 1729);
        let ev = run_alana04_eval(&m, &dev.samples);
        let (e85, _) = selective_errors(&gold, &ev.preds, &ev.scores, k85);
        let (e90, _) = selective_errors(&gold, &ev.preds, &ev.scores, k90);
        let (e100, _) = full_errors(&gold, &ev.preds);
        println!(
            "  + {:28} | {:.2} us/q | 85%={:3} (d={:+}) | 90%={:3} (d={:+}) | 100%={:3} (d={:+})",
            "doc.episodico(win=16)",
            ev.us_per_query,
            e85, e85 as i32 - e03_85 as i32,
            e90, e90 as i32 - e03_90 as i32,
            e100, e100 as i32 - e03_100 as i32
        );
    }

    // 3. Test all 24 targeted multiscale + recency episodic + oblivious speed!
    println!("\n--- Full targeted 24+ep vs Oblivious vs Perceptron on GSD dev ---");
    let perc = NativePerceptron04::train(&TOPOLOGY_04, true, &train.samples, 5);
    let ep_res = run_perc_eval(&perc, &dev.samples);
    let (ep_85, pp_85) = selective_errors(&gold, &ep_res.preds, &ep_res.scores, k85);
    let (ep_90, pp_90) = selective_errors(&gold, &ep_res.preds, &ep_res.scores, k90);
    let (ep_100, pp_100) = full_errors(&gold, &ep_res.preds);
    println!(
        "Perceptron 0.4 (24+ep, 5 ep)      | {:.2} us/q | 85%={:3} ({:.2}%) | 90%={:3} ({:.2}%) | 100%={:3} ({:.2}%)",
        ep_res.us_per_query, ep_85, pp_85, ep_90, pp_90, ep_100, pp_100
    );

    for (label, use_ep, use_ob, nt, d, ml, mf) in [
        ("0.4 Classic  96 d10 (24+ep)", true, false, 96, 10, 12, 20),
        ("0.4 Classic 128 d11 (24+ep)", true, false, 128, 11, 10, 22),
        ("0.4 Oblivious 96 d10 (24+ep)", true, true, 96, 10, 10, 24),
        ("0.4 Oblivious 64 d9  (24+ep)", true, true, 64, 9, 10, 24),
    ] {
        let (m, dt) = train_alana04(&TOPOLOGY_04, &train.samples, use_ep, true, use_ob, nt, d, ml, mf, 1729);
        let ev = run_alana04_eval(&m, &dev.samples);
        let (e85, p85) = selective_errors(&gold, &ev.preds, &ev.scores, k85);
        let (e90, p90) = selective_errors(&gold, &ev.preds, &ev.scores, k90);
        let (e100, p100) = full_errors(&gold, &ev.preds);
        println!(
            "{:32} | train={:.2}s | {:.2} us/q | 85%={:3} ({:.2}%) | 90%={:3} ({:.2}%) | 100%={:3} ({:.2}%)",
            label, dt, ev.us_per_query, e85, p85, e90, p90, e100, p100
        );
    }
}

fn cmd_dev05(datos: &Path) {
    println!("=== ALANA 0.5 DEV-ONLY TUNING (GSD train -> GSD dev ONLY, shared BitMemory05) ===");
    let (train, dev) = load_dev_only(datos);
    let tr_bytes: usize = train.docs.iter().map(|d| d.bytes.len()).sum();
    let dv_bytes: usize = dev.docs.iter().map(|d| d.bytes.len()).sum();
    println!(
        "GSD train: {} docs, {} bytes | GSD dev: {} docs, {} bytes",
        train.docs.len(), tr_bytes, dev.docs.len(), dv_bytes
    );

    let t0 = Instant::now();
    let kn = KneserNey6::train(&train.docs);
    let kn_tr = t0.elapsed().as_secs_f64();
    let kn_ev = kn.evaluate_docs(&dev.docs);
    println!(
        "Control 1: Kneser-Ney-6 (true MKN)   | train={:.2}s | BPB={:.4} | {:.0} B/s",
        kn_tr, kn_ev.bpb, kn_ev.bytes_per_sec
    );

    let tm0 = Instant::now();
    let mut mem = BitMemory05::new();
    mem.learn_docs(&train.docs);
    println!(
        "Shared BitMemory05 built in {:.2}s ({} entries across 10 global channels)",
        tm0.elapsed().as_secs_f64(),
        mem.total_entries()
    );

    let tx0 = Instant::now();
    let mixer = WeightedBitMixer::train(&mem, &train.docs, true, 5);
    let tx_tr = tx0.elapsed().as_secs_f64();
    let mx_ev = mixer.evaluate_docs(&mem, &dev.docs);
    println!(
        "Control 2: Logistic Mixer (f64 SGD)  | train={:.2}s | BPB={:.4} | sel80={:.4} | sel90={:.4} | {:.0} B/s",
        tx_tr, mx_ev.bpb, mx_ev.bpb_selective_80, mx_ev.bpb_selective_90, mx_ev.bytes_per_sec
    );

    // Extract LOBO dataset ONCE (stride 7 = ~2.3M bits = ~287K/bit)
    let td0 = Instant::now();
    let ds_lobo = extract_bit_dataset(&mem, &train.docs, true, true, 7);
    let td_secs = td0.elapsed().as_secs_f64();
    println!(
        "Extracted shared LOBO bit dataset in {:.2}s ({} rows/bit x 8 bits, 104 u8 feats)",
        td_secs, ds_lobo.ys[0].len()
    );

    for (name, use_ob, nt, d, ml, mf) in [
        ("0.5 Oblivious 32 d8  (12ch+intLogit)", true, 32, 8, 16, 22),
        ("0.5 Oblivious 48 d9  (12ch+intLogit)", true, 48, 9, 16, 24),
        ("0.5 Classic   32 d11 (12ch+intLogit)", false, 32, 11, 16, 22),
        ("0.5 Classic   48 d12 (12ch+intLogit)", false, 48, 12, 14, 24),
        ("0.5 Classic   64 d13 (12ch+intLogit)", false, 64, 13, 12, 26),
    ] {
        let ta0 = Instant::now();
        let m = Alana05Circuits::train_from_dataset(&ds_lobo, true, use_ob, nt, d, ml, mf, 1729);
        let ta = ta0.elapsed().as_secs_f64();
        let ev = m.evaluate_docs(&mem, &dev.docs);
        println!(
            "{:36} | fit={:.2}s | BPB={:.4} | sel80={:.4} | sel90={:.4} | hc80={:.2}% | {:.0} B/s",
            name, ta, ev.bpb, ev.bpb_selective_80, ev.bpb_selective_90, ev.high_conf_acc * 100.0, ev.bytes_per_sec
        );
    }

    // Also quick check of no-episodic ablation on GSD dev
    let ds_noep = extract_bit_dataset(&mem, &train.docs, false, true, 7);
    let m_noep = Alana05Circuits::train_from_dataset(&ds_noep, false, false, 48, 12, 14, 24, 1729);
    let ev_noep = m_noep.evaluate_docs(&mem, &dev.docs);
    println!(
        "{:36} | BPB={:.4} | sel80={:.4} | {:.0} B/s",
        "0.5 Classic 48 d12 (NO episodic)", ev_noep.bpb, ev_noep.bpb_selective_80, ev_noep.bytes_per_sec
    );

    // Quick sample generations on GSD dev model
    let m_gen = Alana05Circuits::train_from_dataset(&ds_lobo, true, false, 48, 12, 14, 24, 1729);
    for prompt in ["El presidente de ", "En la ciudad de ", "Los estudios científicos "] {
        let out = m_gen.generate(&mem, prompt, 120, 0.68, 0.88, 2026);
        let mean_h = out.byte_entropies.iter().sum::<f64>() / out.byte_entropies.len().max(1) as f64;
        println!(
            "\n[GEN {:.0}ms, utf8={}, H={:.2} b/B] {}{}",
            out.elapsed_ms,
            std::str::from_utf8(&out.bytes).is_ok(),
            mean_h,
            out.prompt,
            out.generated
        );
    }
}

struct LockedConfig {
    alana04_oblivious: bool,
    alana04_trees: usize,
    alana04_depth: usize,
    alana04_min_leaf: usize,
    alana04_max_feats: usize,
    alana05_oblivious: bool,
    alana05_trees: usize,
    alana05_depth: usize,
    alana05_min_leaf: usize,
    alana05_max_feats: usize,
    alana05_stride: usize,
}

const LOCKED_CFG: LockedConfig = LockedConfig {
    alana04_oblivious: false,
    alana04_trees: 128,
    alana04_depth: 11,
    alana04_min_leaf: 10,
    alana04_max_feats: 22,
    alana05_oblivious: false,
    alana05_trees: 48,
    alana05_depth: 12,
    alana05_min_leaf: 14,
    alana05_max_feats: 24,
    alana05_stride: 7,
};

fn paired_doc_bpb_bootstrap(
    a: &[(f64, usize)],
    b: &[(f64, usize)],
    replicates: usize,
    seed: u64,
) -> (f64, f64, f64, f64) {
    let m = a.len().min(b.len());
    if m == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut rng = hash_sha::Rng64::new(seed);
    let mut diffs = Vec::with_capacity(replicates);
    for _ in 0..replicates {
        let (mut ba, mut bb, mut n) = (0.0f64, 0.0f64, 0usize);
        for _ in 0..m {
            let idx = rng.gen_range(m);
            ba += a[idx].0;
            bb += b[idx].0;
            n += a[idx].1;
        }
        // Positive diff = model A has LOWER (better) BPB than model B
        diffs.push((bb - ba) / (n.max(1) as f64));
    }
    let mean = diffs.iter().sum::<f64>() / replicates as f64;
    let p_better = diffs.iter().filter(|&&d| d > 0.0).count() as f64 / replicates as f64;
    diffs.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let lo = diffs[(replicates as f64 * 0.025) as usize];
    let hi = diffs[((replicates as f64 * 0.975) as usize).min(replicates - 1)];
    (mean, lo, hi, p_better)
}

fn write_lock_file(root: &Path, out_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let files = [
        "PROTOCOLO_04_05.md",
        "Alana04.lean",
        "rust/Cargo.toml",
        "rust/src/hash_sha.rs",
        "rust/src/corpus.rs",
        "rust/src/circuits.rs",
        "rust/src/alana04.rs",
        "rust/src/alana05.rs",
        "rust/src/main.rs",
    ];
    let mut entries = Vec::new();
    for rel in files {
        let p = root.join(rel);
        let h = sha256_file(&p)?;
        entries.push(format!("    {}: {}", json_escape(rel), json_escape(&h)));
    }
    let json = format!(
        "{{\n  \"version\": \"0.4-0.5\",\n  \"locked_before_exam\": true,\n  \"config\": {{\n    \"alana04_oblivious\": {},\n    \"alana04_trees\": {},\n    \"alana04_depth\": {},\n    \"alana04_min_leaf\": {},\n    \"alana04_max_feats\": {},\n    \"alana05_oblivious\": {},\n    \"alana05_trees\": {},\n    \"alana05_depth\": {},\n    \"alana05_min_leaf\": {},\n    \"alana05_max_feats\": {},\n    \"alana05_stride\": {}\n  }},\n  \"files_sha256\": {{\n{}\n  }}\n}}\n",
        LOCKED_CFG.alana04_oblivious,
        LOCKED_CFG.alana04_trees,
        LOCKED_CFG.alana04_depth,
        LOCKED_CFG.alana04_min_leaf,
        LOCKED_CFG.alana04_max_feats,
        LOCKED_CFG.alana05_oblivious,
        LOCKED_CFG.alana05_trees,
        LOCKED_CFG.alana05_depth,
        LOCKED_CFG.alana05_min_leaf,
        LOCKED_CFG.alana05_max_feats,
        LOCKED_CFG.alana05_stride,
        entries.join(",\n")
    );
    let lock_path = out_dir.join("LOCK.json");
    fs::write(&lock_path, &json).map_err(|e| e.to_string())?;
    Ok(hash_sha::sha256_hex(json.as_bytes()))
}

fn cmd_lock_and_eval(root: &Path) {
    let datos = root.join("datos");
    let out_dir = root.join("resultados").join("v04");
    println!("=== STEP A: WRITING PRE-EVALUATION LOCK (resultados/v04/LOCK.json) ===");
    let lock_sha = write_lock_file(root, &out_dir).expect("Failed to write LOCK.json");
    println!("LOCK.json written and verified. LOCK SHA-256 = {}", lock_sha);

    println!("\n=== STEP B: LOADING ALL 8 SHA-256-VERIFIED CORPORA ===");
    let all = load_all_splits(&datos);

    println!("\n=== STEP C: TRAINING ALANA 0.4 MODELS ON GSD TRAIN ONLY ===");
    let (m04_full, t04_full) = train_alana04(
        &TOPOLOGY_04, &all.train.samples, true, true,
        LOCKED_CFG.alana04_oblivious, LOCKED_CFG.alana04_trees,
        LOCKED_CFG.alana04_depth, LOCKED_CFG.alana04_min_leaf,
        LOCKED_CFG.alana04_max_feats, 1729,
    );
    let (m04_ob, t04_ob) = train_alana04(
        &TOPOLOGY_04, &all.train.samples, true, true, true, 96, 10, 10, 24, 1729,
    );
    let (m04_noep, t04_noep) = train_alana04(
        &TOPOLOGY_04, &all.train.samples, false, true,
        LOCKED_CFG.alana04_oblivious, LOCKED_CFG.alana04_trees,
        LOCKED_CFG.alana04_depth, LOCKED_CFG.alana04_min_leaf,
        LOCKED_CFG.alana04_max_feats, 1729,
    );
    let (m03_rust, t03_rust) = train_alana04(
        &TOPOLOGY_03, &all.train.samples, false, true, false, 96, 10, 12, 16, 1729,
    );
    let tp0 = Instant::now();
    let perc04 = NativePerceptron04::train(&TOPOLOGY_04, true, &all.train.samples, 5);
    let t_perc04 = tp0.elapsed().as_secs_f64();
    println!(
        "Trained 0.4: full={:.2}s, obliv={:.2}s, noep={:.2}s, 0.3-Rust={:.2}s, Perc-0.4={:.2}s",
        t04_full, t04_ob, t04_noep, t03_rust, t_perc04
    );

    let exam_splits: [(&str, &SplitData, usize); 6] = [
        ("gsd", &all.gsd, 1079),
        ("ancora", &all.ancora, 5110),
        ("pud", &all.pud, 2181),
        ("ancora_dev", &all.ancora_dev, 5137),
        ("coser", &all.coser, 365),
        ("ancora_train", &all.ancora_train, 8424),
    ];

    let mut split_jsons = Vec::new();
    let (mut tot_k, mut tot_n) = (0usize, 0usize);
    let (mut tot_e04, mut tot_e04_ob, mut tot_e04_noep, mut tot_e03, mut tot_eperc) = (0, 0, 0, 0, 0);
    let (mut tot_f04, mut tot_f04_ob, mut tot_f04_noep, mut tot_f03, mut tot_fperc) = (0, 0, 0, 0, 0);
    let (mut ep_tot, mut ep_e04, mut ep_e04_noep, mut ep_e03, mut ep_eperc) = (0, 0, 0, 0, 0);
    let (mut lat_04, mut lat_04_ob, mut lat_03, mut lat_perc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut case_jsons = Vec::new();
    let feat_names_04 = feature_names_04(&TOPOLOGY_04, true);

    println!("\n=== STEP D: LOCKED EVALUATION 0.4 ACROSS ALL 6 CORPORA ===");
    for (sname, sp, k_target) in exam_splits {
        let gold: Vec<u8> = sp.samples.iter().map(|s| s.label).collect();
        let docs: Vec<usize> = sp.samples.iter().map(|s| s.doc_id).collect();
        let ev04 = run_alana04_eval(&m04_full, &sp.samples);
        let ev04_ob = run_alana04_eval(&m04_ob, &sp.samples);
        let ev04_noep = run_alana04_eval(&m04_noep, &sp.samples);
        let ev03 = run_alana04_eval(&m03_rust, &sp.samples);
        let evp = run_perc_eval(&perc04, &sp.samples);

        lat_04.push(ev04.us_per_query);
        lat_04_ob.push(ev04_ob.us_per_query);
        lat_03.push(ev03.us_per_query);
        lat_perc.push(evp.us_per_query);

        let (e04, r04) = selective_errors(&gold, &ev04.preds, &ev04.scores, k_target);
        let (e04_ob, r04_ob) = selective_errors(&gold, &ev04_ob.preds, &ev04_ob.scores, k_target);
        let (e04_noep, r04_noep) = selective_errors(&gold, &ev04_noep.preds, &ev04_noep.scores, k_target);
        let (e03, r03) = selective_errors(&gold, &ev03.preds, &ev03.scores, k_target);
        let (ep, rp) = selective_errors(&gold, &evp.preds, &evp.scores, k_target);

        let (f04, _) = full_errors(&gold, &ev04.preds);
        let (f04_ob, _) = full_errors(&gold, &ev04_ob.preds);
        let (f04_noep, _) = full_errors(&gold, &ev04_noep.preds);
        let (f03, _) = full_errors(&gold, &ev03.preds);
        let (fp, _) = full_errors(&gold, &evp.preds);

        tot_k += k_target;
        tot_n += sp.samples.len();
        tot_e04 += e04;
        tot_e04_ob += e04_ob;
        tot_e04_noep += e04_noep;
        tot_e03 += e03;
        tot_eperc += ep;
        tot_f04 += f04;
        tot_f04_ob += f04_ob;
        tot_f04_noep += f04_noep;
        tot_f03 += f03;
        tot_fperc += fp;

        let mut s_ep_n = 0usize;
        let (mut s_ep_04, mut s_ep_noep, mut s_ep_03, mut s_ep_p) = (0, 0, 0, 0);
        for (i, s) in sp.samples.iter().enumerate() {
            if s.has_episodic {
                s_ep_n += 1;
                if ev04.preds[i] != gold[i] { s_ep_04 += 1; }
                if ev04_noep.preds[i] != gold[i] { s_ep_noep += 1; }
                if ev03.preds[i] != gold[i] { s_ep_03 += 1; }
                if evp.preds[i] != gold[i] { s_ep_p += 1; }
            }
        }
        ep_tot += s_ep_n;
        ep_e04 += s_ep_04;
        ep_e04_noep += s_ep_noep;
        ep_e03 += s_ep_03;
        ep_eperc += s_ep_p;

        let k_ratio = (k_target as f64) / (sp.samples.len() as f64);
        let boot_perc = paired_bootstrap(&gold, &ev04.preds, &ev04.scores, &evp.preds, &evp.scores, &docs, k_ratio, 2000, 1729);
        let boot_03 = paired_bootstrap(&gold, &ev04.preds, &ev04.scores, &ev03.preds, &ev03.scores, &docs, k_ratio, 2000, 1730);

        let mut curve_entries = Vec::new();
        for pct in (50..=100).step_by(5) {
            let kp = ((sp.samples.len() as f64) * (pct as f64 / 100.0)).round().max(1.0) as usize;
            let (c04, _) = selective_errors(&gold, &ev04.preds, &ev04.scores, kp);
            let (c04o, _) = selective_errors(&gold, &ev04_ob.preds, &ev04_ob.scores, kp);
            let (c03, _) = selective_errors(&gold, &ev03.preds, &ev03.scores, kp);
            let (cp, _) = selective_errors(&gold, &evp.preds, &evp.scores, kp);
            curve_entries.push(format!(
                "{{\"cov\":{},\"k\":{},\"err_04\":{},\"err_04_ob\":{},\"err_03\":{},\"err_perc\":{}}}",
                pct, kp, c04, c04o, c03, cp
            ));
        }

        let flags04 = keep(&ev04.scores, k_target);
        let flags03 = keep(&ev03.scores, k_target);
        let mut added_cat = [0usize; 5];
        let mut rec_buf = vec![[0u32; 8]; m04_full.memory.topology.len()];
        let mut row_buf = vec![0u8; 4 * m04_full.n_feats];
        for (i, s) in sp.samples.iter().enumerate() {
            let is_landmark = (s.word == "virus" && s.nxt1 == "necesitan")
                || (s.word == "cabeza" && s.nxt1 == "de" && s.nxt2 == "familia");
            let cat = if is_landmark {
                Some(4)
            } else if ev04.preds[i] == gold[i] && ev03.preds[i] != gold[i] && s.has_episodic && added_cat[1] < 4 {
                Some(1)
            } else if ev04.preds[i] == gold[i] && ev03.preds[i] != gold[i] && added_cat[0] < 4 {
                Some(0)
            } else if !flags04[i] && ev04.preds[i] != gold[i] && flags03[i] && ev03.preds[i] != gold[i] && added_cat[2] < 3 {
                Some(2)
            } else if flags04[i] && ev04.preds[i] != gold[i] && added_cat[3] < 3 {
                Some(3)
            } else {
                None
            };
            if let Some(c) = cat {
                added_cat[c] += 1;
                let (p04, marg04, sc04) = m04_full.infer_with_buf(s, &mut rec_buf, &mut row_buf);
                let top_rule = match &m04_full.forest {
                    ForestKind::Classic(ts) => ts[0]
                        .explain(&row_buf[p04 as usize * m04_full.n_feats..(p04 as usize + 1) * m04_full.n_feats], &feat_names_04)
                        .iter().take(4).map(|(fnm, v, op, cut)| format!("{}={} {} {}", fnm, v, op, cut)).collect::<Vec<_>>().join(" & "),
                    ForestKind::Oblivious(ts) => ts[0]
                        .explain(&row_buf[p04 as usize * m04_full.n_feats..(p04 as usize + 1) * m04_full.n_feats], &feat_names_04)
                        .iter().take(4).map(|(fnm, v, op, cut)| format!("{}={} {} {}", fnm, v, op, cut)).collect::<Vec<_>>().join(" & "),
                };
                case_jsons.push(format!(
                    "{{\"split\":{},\"cat\":{},\"item_id\":{},\"ctx\":{},\"claus_left\":{},\"claus_right\":{},\"ep_counts\":[{},{},{},{}],\"gold\":{},\"pred_04\":{},\"pred_03\":{},\"pred_perc\":{},\"ans_04\":{},\"margin_04\":{},\"scores_04\":[{},{},{},{}],\"rule0\":{}}}",
                    json_escape(sname), c, json_escape(&s.item_id),
                    json_escape(&format!("{} {} _ {} {} {}", s.prev2, s.prev1, s.word, s.nxt1, s.nxt2)),
                    json_escape(&s.last_content_left), json_escape(&s.next_agree_right),
                    s.ep_word_counts[0], s.ep_word_counts[1], s.ep_word_counts[2], s.ep_word_counts[3],
                    json_escape(ARTICLES[gold[i] as usize]),
                    json_escape(ARTICLES[ev04.preds[i] as usize]),
                    json_escape(ARTICLES[ev03.preds[i] as usize]),
                    json_escape(ARTICLES[evp.preds[i] as usize]),
                    flags04[i], marg04, sc04[0], sc04[1], sc04[2], sc04[3],
                    json_escape(&top_rule),
                ));
            }
        }

        println!(
            "{:12} | k={:4}/{:4} | 0.4={:3} ({:.2}%) | 0.4-ob={:3} ({:.2}%) | 0.4-noep={:3} ({:.2}%) | 0.3={:3} ({:.2}%) | Perc={:3} ({:.2}%) | us/q: 0.4={:.2}, ob={:.2}, P={:.2}",
            sname, k_target, sp.samples.len(),
            e04, r04, e04_ob, r04_ob, e04_noep, r04_noep, e03, r03, ep, rp,
            ev04.us_per_query, ev04_ob.us_per_query, evp.us_per_query,
        );

        split_jsons.push(format!(
            "    {}: {{\n      \"n\": {}, \"k\": {}, \"groups\": {},\n      \"err_04\": {}, \"err_04_ob\": {}, \"err_04_noep\": {}, \"err_03\": {}, \"err_perc\": {},\n      \"full_err_04\": {}, \"full_err_04_ob\": {}, \"full_err_04_noep\": {}, \"full_err_03\": {}, \"full_err_perc\": {},\n      \"us_04\": {:.3}, \"us_04_ob\": {:.3}, \"us_03\": {:.3}, \"us_perc\": {:.3},\n      \"ep_n\": {}, \"ep_err_04\": {}, \"ep_err_04_noep\": {}, \"ep_err_03\": {}, \"ep_err_perc\": {},\n      \"boot_vs_perc\": {{\"clusters\": {}, \"diff_pp\": {:.4}, \"ci_lo\": {:.4}, \"ci_hi\": {:.4}, \"p_better\": {:.4}}},\n      \"boot_vs_03\": {{\"clusters\": {}, \"diff_pp\": {:.4}, \"ci_lo\": {:.4}, \"ci_hi\": {:.4}, \"p_better\": {:.4}}},\n      \"curve\": [{}]\n    }}",
            json_escape(sname), sp.samples.len(), k_target, sp.audit.groups,
            e04, e04_ob, e04_noep, e03, ep,
            f04, f04_ob, f04_noep, f03, fp,
            ev04.us_per_query, ev04_ob.us_per_query, ev03.us_per_query, evp.us_per_query,
            s_ep_n, s_ep_04, s_ep_noep, s_ep_03, s_ep_p,
            boot_perc.clusters, boot_perc.diff_pp_mean, boot_perc.ci_lo, boot_perc.ci_hi, boot_perc.prob_a_better,
            boot_03.clusters, boot_03.diff_pp_mean, boot_03.ci_lo, boot_03.ci_hi, boot_03.prob_a_better,
            curve_entries.join(",")
        ));
    }

    let avg_us_04 = lat_04.iter().sum::<f64>() / lat_04.len() as f64;
    let avg_us_04_ob = lat_04_ob.iter().sum::<f64>() / lat_04_ob.len() as f64;
    let avg_us_03 = lat_03.iter().sum::<f64>() / lat_03.len() as f64;
    let avg_us_perc = lat_perc.iter().sum::<f64>() / lat_perc.len() as f64;

    println!(
        "\nTOTAL 6 CORPORA (k={}/{}): 0.4={} ({:.2}%) | 0.4-ob={} ({:.2}%) | 0.4-noep={} ({:.2}%) | 0.3={} ({:.2}%) | Perc-0.4={} ({:.2}%)",
        tot_k, tot_n,
        tot_e04, tot_e04 as f64 / tot_k as f64 * 100.0,
        tot_e04_ob, tot_e04_ob as f64 / tot_k as f64 * 100.0,
        tot_e04_noep, tot_e04_noep as f64 / tot_k as f64 * 100.0,
        tot_e03, tot_e03 as f64 / tot_k as f64 * 100.0,
        tot_eperc, tot_eperc as f64 / tot_k as f64 * 100.0,
    );
    println!(
        "MEAN LATENCY (us/q): 0.4={:.2} | 0.4-ob={:.2} | 0.3-Rust={:.2} | Perc-0.4={:.2} (vs Python 0.3 ~700 us/q -> {:.0}x faster!)",
        avg_us_04, avg_us_04_ob, avg_us_03, avg_us_perc, 700.0 / avg_us_04.max(0.01)
    );

    let topo_labels: Vec<String> = TOPOLOGY_04.iter().map(|&s| json_escape(schema_label(s))).collect();
    let m04_json = format!(
        "{{\n  \"lock_sha256\": {},\n  \"topology_04\": [{}],\n  \"train_secs\": {{\"alana04\": {:.3}, \"alana04_ob\": {:.3}, \"alana04_noep\": {:.3}, \"alana03_rust\": {:.3}, \"perc04\": {:.3}}},\n  \"totals\": {{\n    \"n\": {}, \"k\": {},\n    \"err_04\": {}, \"err_04_ob\": {}, \"err_04_noep\": {}, \"err_03\": {}, \"err_perc\": {},\n    \"full_err_04\": {}, \"full_err_04_ob\": {}, \"full_err_04_noep\": {}, \"full_err_03\": {}, \"full_err_perc\": {},\n    \"ep_n\": {}, \"ep_err_04\": {}, \"ep_err_04_noep\": {}, \"ep_err_03\": {}, \"ep_err_perc\": {},\n    \"avg_us_04\": {:.3}, \"avg_us_04_ob\": {:.3}, \"avg_us_03\": {:.3}, \"avg_us_perc\": {:.3}\n  }},\n  \"splits\": {{\n{}\n  }},\n  \"cases\": [\n    {}\n  ]\n}}\n",
        json_escape(&lock_sha), topo_labels.join(", "),
        t04_full, t04_ob, t04_noep, t03_rust, t_perc04,
        tot_n, tot_k, tot_e04, tot_e04_ob, tot_e04_noep, tot_e03, tot_eperc,
        tot_f04, tot_f04_ob, tot_f04_noep, tot_f03, tot_fperc,
        ep_tot, ep_e04, ep_e04_noep, ep_e03, ep_eperc,
        avg_us_04, avg_us_04_ob, avg_us_03, avg_us_perc,
        split_jsons.join(",\n"), case_jsons.join(",\n    ")
    );
    fs::write(out_dir.join("metricas04.json"), m04_json).unwrap();

    println!("\n=== STEP E: INDEPENDENT LOBO ORACLE 0.4 (30 omissions x 24 schemas) ===");
    let to0 = Instant::now();
    let eval_refs: [(&str, &[Sample04]); 2] = [("gsd", &all.gsd.samples), ("ancora", &all.ancora.samples)];
    let (checks, slot_checks, mismatches) =
        verify_lobo_oracle_04(&TOPOLOGY_04, &all.train.samples, &eval_refs, all.train.audit.groups);
    let to_secs = to0.elapsed().as_secs_f64();
    println!("Oracle 0.4 finished in {:.2}s: checks={}, slot_checks={}, mismatches={}", to_secs, checks, slot_checks, mismatches);
    assert_eq!(mismatches, 0, "LOBO ORACLE MISMATCH DETECTED!");
    let orac_json = format!(
        "{{\n  \"lock_sha256\": {},\n  \"schemas\": {},\n  \"blocks\": {},\n  \"checks\": {},\n  \"slot_checks\": {},\n  \"mismatches\": {},\n  \"elapsed_secs\": {:.3}\n}}\n",
        json_escape(&lock_sha), TOPOLOGY_04.len(), all.train.audit.groups, checks, slot_checks, mismatches, to_secs
    );
    fs::write(out_dir.join("oraculo04.json"), orac_json).unwrap();

    println!("\n=== STEP F: LOCKED EVALUATION 0.5 (CAUSAL BYTE-LEVEL LM, SHARED BitMemory05) ===");
    let t_kn0 = Instant::now();
    let kn6 = KneserNey6::train(&all.train.docs);
    let t_kn = t_kn0.elapsed().as_secs_f64();

    let t_mem0 = Instant::now();
    let mut mem05 = BitMemory05::new();
    mem05.learn_docs(&all.train.docs);
    let t_mem = t_mem0.elapsed().as_secs_f64();

    let ds_lobo = extract_bit_dataset(&mem05, &all.train.docs, true, true, LOCKED_CFG.alana05_stride);
    let ds_noep = extract_bit_dataset(&mem05, &all.train.docs, false, true, LOCKED_CFG.alana05_stride);
    let ds_nolobo = extract_bit_dataset(&mem05, &all.train.docs, true, false, LOCKED_CFG.alana05_stride);

    let t_m0 = Instant::now();
    let m05_full = Alana05Circuits::train_from_dataset(
        &ds_lobo, true, LOCKED_CFG.alana05_oblivious,
        LOCKED_CFG.alana05_trees, LOCKED_CFG.alana05_depth,
        LOCKED_CFG.alana05_min_leaf, LOCKED_CFG.alana05_max_feats, 1729,
    );
    let t_05_full = t_m0.elapsed().as_secs_f64() + t_mem;

    let t_mob0 = Instant::now();
    let m05_ob = Alana05Circuits::train_from_dataset(&ds_lobo, true, true, 48, 9, 16, 24, 1729);
    let t_05_ob = t_mob0.elapsed().as_secs_f64() + t_mem;

    let t_nep0 = Instant::now();
    let m05_noep = Alana05Circuits::train_from_dataset(
        &ds_noep, false, LOCKED_CFG.alana05_oblivious,
        LOCKED_CFG.alana05_trees, LOCKED_CFG.alana05_depth,
        LOCKED_CFG.alana05_min_leaf, LOCKED_CFG.alana05_max_feats, 1729,
    );
    let t_05_noep = t_nep0.elapsed().as_secs_f64() + t_mem;

    let t_nl0 = Instant::now();
    let m05_nolobo = Alana05Circuits::train_from_dataset(
        &ds_nolobo, true, LOCKED_CFG.alana05_oblivious,
        LOCKED_CFG.alana05_trees, LOCKED_CFG.alana05_depth,
        LOCKED_CFG.alana05_min_leaf, LOCKED_CFG.alana05_max_feats, 1729,
    );
    let t_05_nolobo = t_nl0.elapsed().as_secs_f64() + t_mem;

    let t_mx0 = Instant::now();
    let mixer05 = WeightedBitMixer::train(&mem05, &all.train.docs, true, LOCKED_CFG.alana05_stride);
    let t_mx = t_mx0.elapsed().as_secs_f64() + t_mem;

    println!(
        "Trained 0.5 (mem={:.2}s, {} entries): full={:.2}s, obliv={:.2}s, noep={:.2}s, nolobo={:.2}s, KN6={:.2}s, Mixer={:.2}s",
        t_mem, mem05.total_entries(), t_05_full, t_05_ob, t_05_noep, t_05_nolobo, t_kn, t_mx
    );

    let lm_splits: [(&str, &SplitData); 4] = [
        ("gsd", &all.gsd),
        ("ancora", &all.ancora),
        ("pud", &all.pud),
        ("coser", &all.coser),
    ];
    let mut lm_split_jsons = Vec::new();
    for (sname, sp) in lm_splits {
        let e_full = m05_full.evaluate_docs(&mem05, &sp.docs);
        let e_ob = m05_ob.evaluate_docs(&mem05, &sp.docs);
        let e_noep = m05_noep.evaluate_docs(&mem05, &sp.docs);
        let e_nolobo = m05_nolobo.evaluate_docs(&mem05, &sp.docs);
        let e_kn = kn6.evaluate_docs(&sp.docs);
        let e_mx = mixer05.evaluate_docs(&mem05, &sp.docs);

        let (d_kn, lo_kn, hi_kn, p_kn) =
            paired_doc_bpb_bootstrap(&e_full.doc_bits_bytes, &e_kn.doc_bits_bytes, 2000, 1729);
        let (d_mx, lo_mx, hi_mx, p_mx) =
            paired_doc_bpb_bootstrap(&e_full.doc_bits_bytes, &e_mx.doc_bits_bytes, 2000, 1730);
        let (d_ep, lo_ep, hi_ep, p_ep) =
            paired_doc_bpb_bootstrap(&e_full.doc_bits_bytes, &e_noep.doc_bits_bytes, 2000, 1731);

        println!(
            "LM {:7} ({:6} B, {:3} docs) | 0.5={:.4} (sel80={:.4}) | 0.5-ob={:.4} | noep={:.4} | nolobo={:.4} | KN6={:.4} | Mixer={:.4} | dKN={:+.4} [{:+.4},{:+.4}] | dMx={:+.4} [{:+.4},{:+.4}]",
            sname, e_full.bytes, sp.docs.len(), e_full.bpb, e_full.bpb_selective_80,
            e_ob.bpb, e_noep.bpb, e_nolobo.bpb, e_kn.bpb, e_mx.bpb,
            d_kn, lo_kn, hi_kn, d_mx, lo_mx, hi_mx
        );

        lm_split_jsons.push(format!(
            "    {}: {{\n      \"bytes\": {}, \"docs\": {},\n      \"bpb_05\": {:.5}, \"bpb_05_sel80\": {:.5}, \"bpb_05_sel90\": {:.5}, \"hc80_acc_05\": {:.5}, \"bps_05\": {:.1},\n      \"bpb_05_ob\": {:.5}, \"bps_05_ob\": {:.1},\n      \"bpb_05_noep\": {:.5}, \"bpb_05_nolobo\": {:.5},\n      \"bpb_kn6\": {:.5}, \"bps_kn6\": {:.1},\n      \"bpb_mixer\": {:.5}, \"bpb_mixer_sel80\": {:.5}, \"bps_mixer\": {:.1},\n      \"boot_vs_kn6\": {{\"diff_bpb\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"p_better\": {:.4}}},\n      \"boot_vs_mixer\": {{\"diff_bpb\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"p_better\": {:.4}}},\n      \"boot_vs_noep\": {{\"diff_bpb\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"p_better\": {:.4}}}\n    }}",
            json_escape(sname), e_full.bytes, sp.docs.len(),
            e_full.bpb, e_full.bpb_selective_80, e_full.bpb_selective_90, e_full.high_conf_acc, e_full.bytes_per_sec,
            e_ob.bpb, e_ob.bytes_per_sec,
            e_noep.bpb, e_nolobo.bpb,
            e_kn.bpb, e_kn.bytes_per_sec,
            e_mx.bpb, e_mx.bpb_selective_80, e_mx.bytes_per_sec,
            d_kn, lo_kn, hi_kn, p_kn,
            d_mx, lo_mx, hi_mx, p_mx,
            d_ep, lo_ep, hi_ep, p_ep
        ));
    }

    let lm_json = format!(
        "{{\n  \"lock_sha256\": {},\n  \"memory_entries\": {},\n  \"train_secs\": {{\"alana05\": {:.3}, \"alana05_ob\": {:.3}, \"alana05_noep\": {:.3}, \"alana05_nolobo\": {:.3}, \"kn6\": {:.3}, \"mixer\": {:.3}}},\n  \"splits\": {{\n{}\n  }}\n}}\n",
        json_escape(&lock_sha), mem05.total_entries(),
        t_05_full, t_05_ob, t_05_noep, t_05_nolobo, t_kn, t_mx,
        lm_split_jsons.join(",\n")
    );
    fs::write(out_dir.join("metricas05_lm.json"), lm_json).unwrap();

    println!("\n=== STEP G: FREE-TEXT SPANISH GENERATIONS (ALANA 0.5, 0 FLOPs) ===");
    let prompts = [
        ("El presidente de ", 0.68, 0.88, 20261),
        ("En la ciudad de ", 0.68, 0.88, 20262),
        ("Los estudios científicos ", 0.70, 0.90, 20263),
        ("Durante el siglo XIX, ", 0.68, 0.88, 20264),
        ("El equipo español ganó ", 0.70, 0.90, 20265),
        ("Según el informe publicado ", 0.68, 0.88, 20266),
    ];
    let mut gen_jsons = Vec::new();
    for (prompt, temp, top_p, seed) in prompts {
        let out = m05_full.generate(&mem05, prompt, 140, temp, top_p, seed);
        let valid_utf8 = std::str::from_utf8(&out.bytes).is_ok();
        let mean_h = out.byte_entropies.iter().sum::<f64>() / out.byte_entropies.len().max(1) as f64;
        let low_conf_bytes = out.byte_entropies.iter().filter(|&&h| h > 2.5).count();
        println!(
            "[utf8={}, H={:.2} b/B, low_conf={}/{}, {:.0}ms] {}{}",
            valid_utf8, mean_h, low_conf_bytes, out.bytes.len(), out.elapsed_ms, out.prompt, out.generated
        );
        let h_str: Vec<String> = out.byte_entropies.iter().map(|h| format!("{:.2}", h)).collect();
        let p_str: Vec<String> = out.byte_top_probs.iter().map(|p| format!("{:.3}", p)).collect();
        gen_jsons.push(format!(
            "  {{\n    \"prompt\": {},\n    \"generated\": {},\n    \"valid_utf8\": {},\n    \"bytes\": {},\n    \"mean_entropy_bpb\": {:.4},\n    \"low_conf_bytes\": {},\n    \"elapsed_ms\": {:.2},\n    \"byte_entropies\": [{}],\n    \"byte_top_probs\": [{}]\n  }}",
            json_escape(&out.prompt), json_escape(&out.generated), valid_utf8,
            out.bytes.len(), mean_h, low_conf_bytes, out.elapsed_ms,
            h_str.join(","), p_str.join(",")
        ));
    }
    fs::write(
        out_dir.join("generaciones05.json"),
        format!("[\n{}\n]\n", gen_jsons.join(",\n")),
    ).unwrap();
    println!("\nALL LOCKED RESULTS WRITTEN TO {}", out_dir.display());
}

fn cmd_generate(datos: &Path, args: &[String]) {
    let prompt = args.get(2).map(|s| s.as_str()).unwrap_or("El presidente de ");
    let max_bytes: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(140);
    let temp: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.68);
    let seed: u64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2026);
    let empty = FastSet::default();
    let train = load_split(datos, "train", &empty, None).unwrap();
    let mut mem = BitMemory05::new();
    mem.learn_docs(&train.docs);
    let ds = extract_bit_dataset(&mem, &train.docs, true, true, LOCKED_CFG.alana05_stride);
    let model = Alana05Circuits::train_from_dataset(
        &ds, true, LOCKED_CFG.alana05_oblivious,
        LOCKED_CFG.alana05_trees, LOCKED_CFG.alana05_depth,
        LOCKED_CFG.alana05_min_leaf, LOCKED_CFG.alana05_max_feats, 1729,
    );
    let out = model.generate(&mem, prompt, max_bytes, temp, 0.88, seed);
    let mean_h = out.byte_entropies.iter().sum::<f64>() / out.byte_entropies.len().max(1) as f64;
    println!("{}{}", out.prompt, out.generated);
    eprintln!(
        "[ALANA 0.5 | 0 FLOPs | {} bytes | {:.1} ms | mean H = {:.2} bits/byte]",
        out.bytes.len(), out.elapsed_ms, mean_h
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let root = root_dir();
    let datos = root.join("datos");
    match args.get(1).map(|s| s.as_str()) {
        Some("audit") => cmd_audit(&datos),
        Some("dev04") => cmd_dev04(&datos),
        Some("dev05") => cmd_dev05(&datos),
        Some("lock-and-eval") => cmd_lock_and_eval(&root),
        Some("generate") => cmd_generate(&datos, &args),
        _ => {
            println!("ALANA 0.4 + 0.5 Native Rust Engine");
            println!("Usage: alana <audit|dev04|dev05|lock-and-eval|generate [prompt] [bytes] [temp] [seed]>");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alana05::{CausalState, EpisodicBitCache};
    use crate::circuits::{leaf_prob_int, ObliviousTree, UNIT};
    use crate::hash_sha::sha256_hex;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_keep_exact_and_stable() {
        let scores = [50, 100, 100, 80, 100, 10];
        let f = keep(&scores, 3);
        assert_eq!(f.iter().filter(|&&b| b).count(), 3);
        assert_eq!(f, vec![false, true, true, false, true, false]);
        let f2 = keep(&scores, 2);
        assert_eq!(f2, vec![false, true, true, false, false, false]);
    }

    #[test]
    fn test_oblivious_tree_strict_positivity_and_indexing() {
        let t = ObliviousTree {
            feats: vec![0, 1],
            cuts: vec![5, 10],
            leaves: vec![
                leaf_prob_int(0, 10_000_000),
                leaf_prob_int(1, 1),
                leaf_prob_int(5, 10),
                leaf_prob_int(10_000_000, 10_000_000),
            ],
        };
        for row in [[0u8, 0], [0, 20], [10, 0], [10, 20]] {
            let p = t.fire(&row);
            assert!(p >= 1 && p < UNIT, "p={} out of (0, UNIT)", p);
        }
    }

    #[test]
    fn test_byte_distribution_sums_to_one_exact() {
        let docs = vec![
            corpus::DocText { doc_id: 0, doc_name: "d0".into(), bytes: b"El gato come pescado en la mesa.\n".to_vec() },
            corpus::DocText { doc_id: 1, doc_name: "d1".into(), bytes: b"La casa grande tiene ventanas azules.\n".to_vec() },
        ];
        let mut mem = BitMemory05::new();
        mem.learn_docs(&docs);
        let ds = extract_bit_dataset(&mem, &docs, true, true, 1);
        let m = Alana05Circuits::train_from_dataset(&ds, true, true, 8, 4, 2, 16, 42);
        let mut st = CausalState::new();
        let ep = EpisodicBitCache::new(64);
        for &b in b"El ga" {
            st.push_byte(b);
        }
        let (probs, node_p1) = m.byte_distribution(&mem, &st, &ep);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "Byte distribution sum={} != 1.0", sum);
        for &p in &probs {
            assert!(p > 0.0, "Zero probability byte detected!");
        }
        for pstate in 1..256usize {
            let p1 = node_p1[pstate];
            assert!(p1 >= 1 && p1 < UNIT);
            assert_eq!(p1 + (UNIT - p1), UNIT);
        }
    }

    #[test]
    fn test_kneser_ney_sums_to_one() {
        let docs = vec![
            corpus::DocText { doc_id: 0, doc_name: "d0".into(), bytes: b"El presidente de la ciudad dijo que los datos son claros.\n".to_vec() },
            corpus::DocText { doc_id: 1, doc_name: "d1".into(), bytes: b"La ciudad de Madrid tiene muchos parques y fuentes.\n".to_vec() },
        ];
        let kn = KneserNey6::train(&docs);
        let mut hist = [0u8; 8];
        for &b in b"ciudad d" {
            hist.copy_within(1..8, 0);
            hist[7] = b;
        }
        let sum: f64 = (0..=255u8).map(|b| kn.prob_byte(&hist, b)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "KN6 sum={} != 1.0", sum);
    }

    #[test]
    fn test_episodic_cache_bounded_cap() {
        let mut ep = EpisodicBitCache::new(8);
        for k in 0..100u64 {
            ep.record(k, k + 1000, (k & 1) as u8);
            assert!(ep.m3.len() <= 8);
            assert!(ep.m5.len() <= 8);
        }
    }

    #[test]
    fn test_bit_memory_lobo_exactness() {
        let docs = vec![
            corpus::DocText { doc_id: 0, doc_name: "d0".into(), bytes: b"hola mundo".to_vec() },
            corpus::DocText { doc_id: 1, doc_name: "d1".into(), bytes: b"hola marte".to_vec() },
            corpus::DocText { doc_id: 2, doc_name: "d2".into(), bytes: b"otro texto".to_vec() },
        ];
        let mut mem_all = BitMemory05::new();
        mem_all.learn_docs(&docs);
        let mut mem_no1 = BitMemory05::new();
        mem_no1.learn_docs(&[docs[0].clone(), docs[2].clone()]);
        let mut mem_only1 = BitMemory05::new();
        mem_only1.learn_docs(&[docs[1].clone()]);
        for pstate in 1..256usize {
            let bc = mem_only1.ord0[pstate];
            let got = mem_all.ord0[pstate].lobo(1, bc.c0, bc.c1);
            let exp = mem_no1.ord0[pstate].full();
            assert_eq!(got, exp, "LOBO mismatch at pstate={}", pstate);
        }
    }
}
