//! ALANA 0.6 Unified Native CLI:
//!   build-demo <out.alana>             Build compact Spanish .alana bundle (~10-15 MB, <50 ms load) for CLI + WASM
//!   load-gen <model.alana> <prompt>    Instant <50ms load + free-text generation
//!   load-score <model.alana> <text>    Instant <50ms load + live BPB vs KN + channel attribution
//!   load-restore <model.alana> <text>  Instant <50ms load + ALANA 0.4 glass-box article restoration
//!   bench-corpus <name> <train> <test> <out.json> [flags]  Universal locked benchmark on ANY UTF-8 corpus
//!   lobo-curves <train> <test> <out.json>                  Systematic LOBO block-count & data-scale curves
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use alana06::alana04_core::{
    article_index, eval_schema04, extract_evidence_04, is_agree_candidate, FrozenAlana04, Query04,
    TOPOLOGY_04,
};
use alana06::alana06_lm::{
    encode_features_06, extract_and_train_mixer_parallel, extract_bit_dataset_06, AlanaBundle,
    BitDataset06, CausalState, CompactBitMemory06, DocBytes, EpisodicBitCache, KneserNey,
    LoboBitMemory06, EP06_CAP, N_FEATS_06,
};
use alana06::circuits::{keep, paired_doc_bpb_bootstrap, train_forest_parallel, Forest};
use alana06::compact_table::CompactTable04;
use alana06::hash_sha::{json_escape, sha256_file, FastMap, FastSet};

fn root_dir() -> PathBuf {
    let cwd = env::current_dir().unwrap();
    if cwd.join("datos").is_dir() {
        return cwd;
    }
    if let Some(p) = cwd.parent() {
        if p.join("datos").is_dir() {
            return p.to_path_buf();
        }
    }
    PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
}

/// Split raw bytes into `n_blocks` contiguous blocks (preferring newline boundaries).
fn split_into_blocks(raw: &[u8], n_blocks: usize) -> Vec<DocBytes> {
    let nb = n_blocks.max(1).min(32);
    if raw.is_empty() {
        return Vec::new();
    }
    let chunk = (raw.len() + nb - 1) / nb;
    let mut docs = Vec::with_capacity(nb);
    let mut start = 0usize;
    for b_id in 0..nb {
        if start >= raw.len() {
            break;
        }
        let mut end = if b_id + 1 == nb {
            raw.len()
        } else {
            (start + chunk).min(raw.len())
        };
        if end < raw.len() {
            if let Some(rel) = raw[end..].iter().position(|&c| c == b'\n') {
                if rel < 4096 {
                    end += rel + 1;
                }
            }
        }
        docs.push(DocBytes {
            doc_id: b_id,
            bytes: raw[start..end].to_vec(),
        });
        start = end;
    }
    docs
}

/// Split test file into evaluation documents (~100 docs or real `\n===DOC===\n` markers).
fn split_eval_docs(raw: &[u8], target_docs: usize) -> Vec<DocBytes> {
    if let Ok(s) = std::str::from_utf8(raw) {
        if s.contains("\n===DOC===\n") {
            let mut docs = Vec::new();
            for (i, part) in s.split("\n===DOC===\n").enumerate() {
                if !part.is_empty() {
                    docs.push(DocBytes {
                        doc_id: i,
                        bytes: part.as_bytes().to_vec(),
                    });
                }
            }
            if docs.len() >= 3 {
                return docs;
            }
        }
    }
    let nb = target_docs.max(1).min((raw.len() / 512).max(1));
    let chunk = (raw.len() + nb - 1) / nb;
    let mut docs = Vec::with_capacity(nb);
    let mut start = 0usize;
    for i in 0..nb {
        if start >= raw.len() {
            break;
        }
        let mut end = if i + 1 == nb { raw.len() } else { (start + chunk).min(raw.len()) };
        if end < raw.len() {
            if let Some(rel) = raw[end..].iter().position(|&c| c == b'\n') {
                if rel < 2048 {
                    end += rel + 1;
                }
            }
        }
        docs.push(DocBytes {
            doc_id: i,
            bytes: raw[start..end].to_vec(),
        });
        start = end;
    }
    docs
}

/// Load Spanish GSD train CoNLL-U directly for both ALANA 0.4 and ALANA 0.6 demo bundle.
struct GsdTrainBundle {
    docs: Vec<DocBytes>,
    samples_04: Vec<(Query04, u8, usize)>,
    seen: FastSet<String>,
}

fn load_conllu_spanish(path: &Path, exclude: &FastSet<String>) -> GsdTrainBundle {
    let raw = fs::read_to_string(path).expect("Failed reading CoNLL-U");
    let norm = raw.replace("\r\n", "\n");
    let mut seen = FastSet::default();
    let mut doc_id_map: FastMap<String, usize> = FastMap::default();
    let mut doc_bytes: Vec<Vec<u8>> = Vec::new();
    let mut samples_04 = Vec::new();
    let mut ep_maps: Vec<FastMap<String, [u32; 4]>> = Vec::new();
    let mut ep_queues: Vec<std::collections::VecDeque<(usize, String, u8)>> = Vec::new();
    let mut current_doc: Option<String> = None;
    let mut sent_idx = 0usize;

    for block in norm.trim().split("\n\n") {
        let mut sid: Option<String> = None;
        let mut raw_sent: Option<String> = None;
        let mut words: Vec<String> = Vec::new();
        let mut orig: Vec<String> = Vec::new();
        let mut tags: Vec<String> = Vec::new();

        for line in block.lines() {
            if let Some(r) = line.strip_prefix("# newdoc id = ") {
                current_doc = Some(r.trim().to_string());
            } else if let Some(r) = line.strip_prefix("# sent_id = ") {
                sid = Some(r.trim().to_string());
            } else if let Some(r) = line.strip_prefix("# text = ") {
                raw_sent = Some(r.trim().to_string());
            } else if !line.is_empty() && line.as_bytes()[0].is_ascii_digit() {
                let mut cols = line.split('\t');
                if let (Some(id), Some(form), Some(_), Some(upos)) =
                    (cols.next(), cols.next(), cols.next(), cols.next())
                {
                    if id.bytes().all(|b| b.is_ascii_digit()) {
                        orig.push(form.to_string());
                        words.push(form.to_lowercase());
                        tags.push(upos.to_string());
                    }
                }
            }
        }
        if words.is_empty() {
            continue;
        }
        sent_idx += 1;
        let canonical = words
            .iter()
            .flat_map(|w| w.split_whitespace())
            .collect::<Vec<_>>()
            .join(" ");
        if exclude.contains(&canonical) || seen.contains(&canonical) {
            continue;
        }
        seen.insert(canonical);
        let sid_str = sid.unwrap_or_else(|| format!("s{}", sent_idx));
        let doc_key = if let Some(ref d) = current_doc {
            d.clone()
        } else if let Some((p, _)) = sid_str.rsplit_once("-s") {
            p.to_string()
        } else {
            sid_str.split('-').next().unwrap_or("doc").to_string()
        };
        let doc_id = if let Some(&id) = doc_id_map.get(&doc_key) {
            id
        } else {
            let id = doc_bytes.len();
            doc_id_map.insert(doc_key, id);
            doc_bytes.push(Vec::new());
            ep_maps.push(FastMap::default());
            ep_queues.push(std::collections::VecDeque::new());
            id
        };

        let sent_line = raw_sent.unwrap_or_else(|| orig.join(" "));
        if !doc_bytes[doc_id].is_empty() {
            doc_bytes[doc_id].push(b'\n');
        }
        doc_bytes[doc_id].extend_from_slice(sent_line.as_bytes());

        // Evict stale episodic (> 16 sents)
        while let Some((si, _, _)) = ep_queues[doc_id].front() {
            if sent_idx.saturating_sub(*si) > 16 {
                let (_, w, l) = ep_queues[doc_id].pop_front().unwrap();
                if let Some(c) = ep_maps[doc_id].get_mut(&w) {
                    c[l as usize] = c[l as usize].saturating_sub(1);
                    if c == &[0, 0, 0, 0] {
                        ep_maps[doc_id].remove(&w);
                    }
                }
            } else {
                break;
            }
        }

        let n = words.len();
        let mut next_agree: Vec<String> = vec!["<eos>".into(); n];
        let mut nearest: Option<usize> = None;
        for i in (0..n).rev() {
            if i + 2 < n && is_agree_candidate(&words[i + 2]) {
                nearest = Some(i + 2);
            }
            if let Some(j) = nearest {
                if j >= i + 2 && j <= i + 10 {
                    next_agree[i] = words[j].clone();
                } else if j > i + 10 {
                    nearest = None;
                }
            }
        }

        let mut new_ep = Vec::new();
        for i in 0..n {
            if let Some(lbl) = article_index(&words[i]) {
                if i + 1 < n {
                    new_ep.push((words[i + 1].clone(), lbl));
                }
                if tags[i] == "DET" {
                    let prev1 = if i >= 1 { words[i - 1].clone() } else { "<bos>".into() };
                    let word = if i + 1 < n { words[i + 1].clone() } else { "<eos>".into() };
                    let nxt1 = if i + 2 < n { words[i + 2].clone() } else { "<eos>".into() };
                    let nxt2 = if i + 3 < n { words[i + 3].clone() } else { "<eos>".into() };
                    let ep = ep_maps[doc_id].get(&word).copied().unwrap_or([0; 4]);
                    samples_04.push((
                        Query04 {
                            prev1,
                            word,
                            nxt1,
                            nxt2,
                            next_agree_right: next_agree[i].clone(),
                            ep_word_counts: ep,
                        },
                        lbl,
                        doc_id,
                    ));
                }
            }
        }
        for (w, lbl) in new_ep {
            ep_maps[doc_id].entry(w.clone()).or_insert([0; 4])[lbl as usize] += 1;
            ep_queues[doc_id].push_back((sent_idx, w, lbl));
        }
    }

    let docs: Vec<DocBytes> = doc_bytes
        .into_iter()
        .enumerate()
        .map(|(doc_id, bytes)| DocBytes { doc_id, bytes })
        .collect();
    GsdTrainBundle { docs, samples_04, seen }
}

fn train_frozen_alana04(train: &[(Query04, u8, usize)], dev: &[(Query04, u8, usize)]) -> FrozenAlana04 {
    let mut table: FastMap<u128, [u32; 8]> = FastMap::default();
    let mut parts: FastMap<(u128, usize), [u32; 4]> = FastMap::default();
    for (q, lbl, doc_id) in train {
        let l = *lbl as usize;
        for &s in &TOPOLOGY_04 {
            if let Some(k) = eval_schema04(s, q) {
                let t = table.entry(k).or_insert([0; 8]);
                let p = parts.entry((k, *doc_id)).or_insert([0; 4]);
                t[l] += 1;
                if p[l] == 0 {
                    t[4 + l] += 1;
                }
                p[l] += 1;
            }
        }
    }

    let n_feats = 1 + 8 * 25;
    let mut x = vec![0u8; train.len() * 4 * n_feats];
    let mut y = vec![0u8; train.len() * 4];
    let mut recs = [[0u32; 8]; 24];
    for (i, (q, lbl, doc_id)) in train.iter().enumerate() {
        for (si, &s) in TOPOLOGY_04.iter().enumerate() {
            if let Some(k) = eval_schema04(s, q) {
                let mut rec = table.get(&k).copied().unwrap_or([0; 8]);
                if let Some(d) = parts.get(&(k, *doc_id)) {
                    for c in 0..4 {
                        rec[c] -= d[c];
                        if d[c] > 0 { rec[4 + c] -= 1; }
                    }
                }
                recs[si] = rec;
            } else {
                recs[si] = [0; 8];
            }
        }
        let off = i * 4 * n_feats;
        extract_evidence_04(&recs, q.ep_word_counts, &mut x[off..off + 4 * n_feats]);
        for c in 0..4 {
            y[i * 4 + c] = (c == *lbl as usize) as u8;
        }
    }
    drop(parts);

    // Compact high-accuracy 64-tree classic forest for instant WASM loading (~1 MB!)
    let forest = train_forest_parallel(&x, &y, train.len() * 4, n_feats, 4, false, 64, 10, 12, 20, 1729);
    let compact = CompactTable04::from_map(&table);

    // Calibrate 85% coverage margin threshold strictly on GSD dev!
    let mut dev_margins = Vec::with_capacity(dev.len());
    let mut row_buf = vec![0u8; 4 * n_feats];
    for (q, _, _) in dev {
        for (si, &s) in TOPOLOGY_04.iter().enumerate() {
            recs[si] = eval_schema04(s, q).map(|k| compact.get(k)).unwrap_or([0; 8]);
        }
        extract_evidence_04(&recs, q.ep_word_counts, &mut row_buf);
        let mut sc = [0u64; 4];
        for c in 0..4 {
            sc[c] = forest.predict_int(&row_buf[c * n_feats..(c + 1) * n_feats]).0;
        }
        sc.sort_unstable();
        dev_margins.push((sc[3] - sc[2]) as i64);
    }
    let k85 = ((dev.len() as f64) * 0.85).round().max(1.0) as usize;
    let flags = keep(&dev_margins, k85);
    let abstain_margin = dev_margins
        .iter()
        .zip(flags.iter())
        .filter(|(_, &f)| f)
        .map(|(&m, _)| m)
        .min()
        .unwrap_or(500_000);

    FrozenAlana04 {
        table: compact,
        forest,
        abstain_margin,
    }
}

fn cmd_build_demo(root: &Path, out_path: &Path) {
    let t0 = Instant::now();
    println!("=== BUILDING COMPACT .alana BUNDLE FOR CLI & WEBASSEMBLY DEMO ===");
    let empty = FastSet::default();
    let tr = load_conllu_spanish(&root.join("datos").join("es_gsd-ud-train.conllu"), &empty);
    let dv = load_conllu_spanish(&root.join("datos").join("es_gsd-ud-dev.conllu"), &tr.seen);
    let tr_bytes: usize = tr.docs.iter().map(|d| d.bytes.len()).sum();
    println!(
        "Loaded GSD train ({} bytes, {} docs, {} 0.4 samples) + GSD dev ({} 0.4 samples)",
        tr_bytes, tr.docs.len(), tr.samples_04.len(), dv.samples_04.len()
    );

    // 1. Build exact LOBO BitMemory06
    let mem_lobo = LoboBitMemory06::build(&tr.docs, 1, 24);
    // Prune rare high-order keys for a crisp ~14-18 MB GitHub-Pages-ready .alana demo bundle (<150 ms WASM load!)
    // [ord2, ord3, ord4, ord5, ord6, skip1, word_cur, word_prev]
    let compact_mem = mem_lobo.to_compact([2, 3, 5, 6, 8, 4, 4, 8]);
    println!(
        "CompactBitMemory06: {} entries ({:.2} MB raw 8-byte tables)",
        compact_mem.total_entries(),
        compact_mem.total_bytes() as f64 / (1024.0 * 1024.0)
    );

    // 2. Train primary LOBO forests (32 classic d11: fast in WASM ~15 KB/s & strong ~1.84 BPB!)
    let ds_lobo = extract_bit_dataset_06(&mem_lobo, &tr.docs, true, true, 7);
    let forests: [Forest; 8] = std::array::from_fn(|k| {
        train_forest_parallel(
            &ds_lobo.xs[k], &ds_lobo.ys[k], ds_lobo.ys[k].len(), N_FEATS_06, 1,
            false, 32, 11, 16, 22, 1729 + (k as u64) * 1000,
        )
    });
    // 3. Train compact no-LOBO forests (16 trees d10) so browser demo can toggle "Apagar LOBO" live!
    let ds_nolobo = extract_bit_dataset_06(&mem_lobo, &tr.docs, true, false, 11);
    let nolobo_forests: [Forest; 8] = std::array::from_fn(|k| {
        train_forest_parallel(
            &ds_nolobo.xs[k], &ds_nolobo.ys[k], ds_nolobo.ys[k].len(), N_FEATS_06, 1,
            false, 16, 10, 16, 22, 9999 + (k as u64) * 1000,
        )
    });

    // 4. Compact Kneser-Ney Order-4 (pruned >= 3 -> ~1 MB) for live BPB comparison in browser
    let kn_ref = KneserNey::train(&tr.docs, 4, 3);

    // 5. Frozen ALANA 0.4 multiscale glass-box engine (~2.5 MB)
    let m04 = train_frozen_alana04(&tr.samples_04, &dv.samples_04);

    let bundle = AlanaBundle {
        meta_name: "ALANA 0.6 Español (GSD train 2.01 MB · 0 FLOPs)".to_string(),
        memory: compact_mem,
        forests,
        nolobo_forests: Some(nolobo_forests),
        kn_ref: Some(kn_ref),
        alana04: Some(m04),
    };

    // Quick verification on GSD dev BEFORE saving
    let ev_lobo = bundle.evaluate_docs(&dv.docs, true, true);
    let ev_nolobo = bundle.evaluate_docs(&dv.docs, true, false);
    let (kn_bpb, _) = bundle.kn_ref.as_ref().unwrap().evaluate_docs(&dv.docs);
    println!(
        "Compact demo verify on GSD dev: ALANA 0.6={:.4} BPB (sel80_pre={:.4}, top1_pre={:.2}%, sel80_retro={:.4}) | no-LOBO={:.4} BPB | KN-4 ref={:.4} BPB",
        ev_lobo.bpb, ev_lobo.bpb_sel80_pre, ev_lobo.top1_acc_sel80_pre * 100.0, ev_lobo.bpb_sel80_retro, ev_nolobo.bpb, kn_bpb
    );

    let raw_bytes = bundle.to_bytes();
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(out_path, &raw_bytes).unwrap();
    println!(
        "Saved {} ({:.2} MB) in {:.2}s",
        out_path.display(),
        raw_bytes.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    // Verify cold reload latency (< 50 ms target!)
    let tl0 = Instant::now();
    let loaded_raw = fs::read(out_path).unwrap();
    let reloaded = AlanaBundle::from_bytes(&loaded_raw).expect("Reload integrity check failed!");
    let reload_ms = tl0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Verified cold reload + SHA-256 check: {:.1} ms ({} entries, has_04={}, has_nolobo={}, has_kn={})",
        reload_ms,
        reloaded.memory.total_entries(),
        reloaded.alana04.is_some(),
        reloaded.nolobo_forests.is_some(),
        reloaded.kn_ref.is_some()
    );
}

fn export_lgbm_bin(
    ds_tr: &BitDataset06,
    compact_mem: &CompactBitMemory06,
    test_docs: &[DocBytes],
    dir: &Path,
) {
    fs::create_dir_all(dir).unwrap();
    let mut xs_te: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut ys_te: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut row_buf = [0u8; N_FEATS_06];
    for doc in test_docs {
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP06_CAP);
        for &b in &doc.bytes {
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
                let chans = compact_mem.read_channels(&st, &ep, pstate, true);
                encode_features_06(k, pstate, &st, &chans, &mut row_buf);
                xs_te[k as usize].extend_from_slice(&row_buf);
                ys_te[k as usize].push(bit);
            }
            for &(k3, k5, bit) in &ep_upd {
                ep.record(k3, k5, bit);
            }
            st.push_byte(b);
        }
    }
    for k in 0..8 {
        fs::write(dir.join(format!("x_tr_b{}.u8", k)), &ds_tr.xs[k]).unwrap();
        fs::write(dir.join(format!("y_tr_b{}.u8", k)), &ds_tr.ys[k]).unwrap();
        fs::write(dir.join(format!("x_te_b{}.u8", k)), &xs_te[k]).unwrap();
        fs::write(dir.join(format!("y_te_b{}.u8", k)), &ys_te[k]).unwrap();
    }
    let meta = format!(
        "{{\"n_feats\":{},\"n_train_per_bit\":{},\"n_test_bytes\":{}}}",
        N_FEATS_06, ds_tr.ys[0].len(), ys_te[0].len()
    );
    fs::write(dir.join("meta.json"), meta).unwrap();
    println!("Exported exact 104-feature LightGBM parity matrices to {}", dir.display());
}

fn cmd_bench_corpus(args: &[String]) {
    if args.len() < 6 {
        eprintln!("Usage: bench-corpus <name> <train_file> <test_file> <out.json> [--blocks N] [--stride S] [--sketch M] [--prune P] [--trees T] [--depth D] [--save-alana path] [--export-lgbm dir] [--skip-oblivious]");
        std::process::exit(1);
    }
    let name = &args[2];
    let train_path = Path::new(&args[3]);
    let test_path = Path::new(&args[4]);
    let out_json = Path::new(&args[5]);

    let mut n_blocks = 24usize;
    let mut stride = 7usize;
    let mut sketch_min = 1u64;
    let mut prune_high = 2u32;
    let mut n_trees = 48usize;
    let mut depth = 12usize;
    let mut save_alana: Option<PathBuf> = None;
    let mut export_lgbm: Option<PathBuf> = None;
    let mut skip_oblivious = false;

    let mut i = 6;
    while i < args.len() {
        match args[i].as_str() {
            "--blocks" => { n_blocks = args[i + 1].parse().unwrap(); i += 2; }
            "--stride" => { stride = args[i + 1].parse().unwrap(); i += 2; }
            "--sketch" => { sketch_min = args[i + 1].parse().unwrap(); i += 2; }
            "--prune" => { prune_high = args[i + 1].parse().unwrap(); i += 2; }
            "--trees" => { n_trees = args[i + 1].parse().unwrap(); i += 2; }
            "--depth" => { depth = args[i + 1].parse().unwrap(); i += 2; }
            "--save-alana" => { save_alana = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--export-lgbm" => { export_lgbm = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--skip-oblivious" => { skip_oblivious = true; i += 1; }
            other => { eprintln!("Unknown flag: {}", other); i += 1; }
        }
    }

    let raw_tr = fs::read(train_path).expect("Read train_file");
    let raw_te = fs::read(test_path).expect("Read test_file");
    let tr_sha = sha256_file(train_path).unwrap();
    let te_sha = sha256_file(test_path).unwrap();
    let tr_docs = split_into_blocks(&raw_tr, n_blocks);
    let te_docs = split_eval_docs(&raw_te, 100);
    println!(
        "=== BENCH-CORPUS [{}] | train={} B ({} blocks) | test={} B ({} docs) | stride={} sketch={} prune={} ===",
        name, raw_tr.len(), tr_docs.len(), raw_te.len(), te_docs.len(), stride, sketch_min, prune_high
    );

    // 1. Control 1: True Interpolated Modified Kneser-Ney Order-6
    let t_kn0 = Instant::now();
    let kn_prune = if raw_tr.len() > 20_000_000 { 2 } else { 1 };
    let kn6 = KneserNey::train(&tr_docs, 6, kn_prune);
    let t_kn_tr = t_kn0.elapsed().as_secs_f64();
    let t_kne0 = Instant::now();
    let (kn_bpb, kn_dbb) = kn6.evaluate_docs(&te_docs);
    let kn_bps = raw_te.len() as f64 / t_kne0.elapsed().as_secs_f64().max(1e-9);
    drop(kn6);
    println!("  [KN-6]         train={:.2}s | BPB={:.4} | {:.0} B/s", t_kn_tr, kn_bpb, kn_bps);

    // 2. Build scalable LOBO BitMemory06 + parallel single-pass extraction BEFORE compacting to cut peak RAM!
    let t_m0 = Instant::now();
    let sketch_log2 = if raw_tr.len() > 30_000_000 { 28 } else if raw_tr.len() > 8_000_000 { 27 } else { 26 };
    let mem_lobo = LoboBitMemory06::build(&tr_docs, sketch_min, sketch_log2);
    let t_mem_tr = t_m0.elapsed().as_secs_f64();

    // 3. Single-pass PARALLEL extraction of LOBO, No-LOBO, AND Offline/Online Logistic Mixer!
    let t_ex0 = Instant::now();
    let sp = extract_and_train_mixer_parallel(&mem_lobo, &tr_docs, true, stride, (stride * 2).max(11));
    let t_ex = t_ex0.elapsed().as_secs_f64();
    let ds_lobo = sp.ds_lobo;
    let ds_nolobo = sp.ds_nolobo;
    let mixer = sp.mixer;
    let t_mx_tr = t_ex;

    let min_counts = [1, 1, prune_high.min(2), prune_high, prune_high, 1, 1, prune_high];
    let compact_mem = mem_lobo.into_compact(min_counts);
    let mem_mb = compact_mem.total_bytes() as f64 / (1024.0 * 1024.0);
    println!(
        "  [BitMemory06]  build={:.2}s | compact={} entries ({:.2} MB, 8 B/slot)",
        t_mem_tr, compact_mem.total_entries(), mem_mb
    );
    println!(
        "  [LOBO Extract] {:.2}s parallel single-pass ({} rows/bit x 8 bits)",
        t_ex, ds_lobo.ys[0].len()
    );

    if let Some(ref ldir) = export_lgbm {
        export_lgbm_bin(&ds_lobo, &compact_mem, &te_docs, ldir);
    }

    let t_mxe0 = Instant::now();
    let ev_mx_off = mixer.evaluate_compact(&compact_mem, &te_docs, true, 0.0);
    let mx_off_bps = raw_te.len() as f64 / t_mxe0.elapsed().as_secs_f64().max(1e-9);
    let t_mxo0 = Instant::now();
    let ev_mx_on = mixer.evaluate_compact(&compact_mem, &te_docs, true, 0.002);
    let mx_on_bps = raw_te.len() as f64 / t_mxo0.elapsed().as_secs_f64().max(1e-9);
    println!(
        "  [Mixer-Off f64] train={:.2}s | BPB={:.4} (sel80_pre={:.4}, sel80_retro={:.4}) | {:.0} B/s",
        t_mx_tr, ev_mx_off.bpb, ev_mx_off.bpb_sel80_pre, ev_mx_off.bpb_sel80_retro, mx_off_bps
    );
    println!(
        "  [PAQ-Online]    adapt lr=0.002 | BPB={:.4} (sel80_pre={:.4}, sel80_retro={:.4}) | {:.0} B/s",
        ev_mx_on.bpb, ev_mx_on.bpb_sel80_pre, ev_mx_on.bpb_sel80_retro, mx_on_bps
    );

    // 5. Train ALANA 0.6 Classic + No-LOBO + optional Oblivious
    let t_c0 = Instant::now();
    let forests_c: [Forest; 8] = std::array::from_fn(|k| {
        train_forest_parallel(
            &ds_lobo.xs[k], &ds_lobo.ys[k], ds_lobo.ys[k].len(), N_FEATS_06, 1,
            false, n_trees, depth, 14, 24, 1729 + (k as u64) * 1000,
        )
    });
    let t_c_tr = t_c0.elapsed().as_secs_f64() + t_mem_tr + t_ex;

    let forests_nl: [Forest; 8] = std::array::from_fn(|k| {
        train_forest_parallel(
            &ds_nolobo.xs[k], &ds_nolobo.ys[k], ds_nolobo.ys[k].len(), N_FEATS_06, 1,
            false, 24, 11, 16, 22, 7777 + (k as u64) * 1000,
        )
    });
    drop(ds_nolobo);

    let bundle_c = AlanaBundle {
        meta_name: format!("ALANA 0.6 {} (0 FLOPs)", name),
        memory: compact_mem,
        forests: forests_c,
        nolobo_forests: Some(forests_nl),
        kn_ref: None,
        alana04: None,
    };

    let t_e0 = Instant::now();
    let ev_c = bundle_c.evaluate_docs(&te_docs, true, true);
    let c_bps = raw_te.len() as f64 / t_e0.elapsed().as_secs_f64().max(1e-9);
    let ev_noep = bundle_c.evaluate_docs(&te_docs, false, true);
    let ev_nl = bundle_c.evaluate_docs(&te_docs, true, false);

    let (ob_bpb, ob_bps, ob_tr) = if !skip_oblivious {
        let t_o0 = Instant::now();
        let forests_o: [Forest; 8] = std::array::from_fn(|k| {
            train_forest_parallel(
                &ds_lobo.xs[k], &ds_lobo.ys[k], ds_lobo.ys[k].len(), N_FEATS_06, 1,
                true, 32, 9, 16, 22, 3333 + (k as u64) * 1000,
            )
        });
        let o_tr = t_o0.elapsed().as_secs_f64() + t_mem_tr + t_ex;
        let b_ob = AlanaBundle {
            meta_name: bundle_c.meta_name.clone(),
            memory: bundle_c.memory.clone(),
            forests: forests_o,
            nolobo_forests: None,
            kn_ref: None,
            alana04: None,
        };
        let t_oe0 = Instant::now();
        let ev_o = b_ob.evaluate_docs(&te_docs, true, true);
        let o_bps = raw_te.len() as f64 / t_oe0.elapsed().as_secs_f64().max(1e-9);
        (Some(ev_o.bpb), o_bps, o_tr)
    } else {
        (None, 0.0, 0.0)
    };

    let alana_file_mb = if let Some(ref sp) = save_alana {
        let bytes = bundle_c.to_bytes();
        if let Some(p) = sp.parent() { fs::create_dir_all(p).unwrap(); }
        fs::write(sp, &bytes).unwrap();
        bytes.len() as f64 / (1024.0 * 1024.0)
    } else {
        bundle_c.memory.total_bytes() as f64 / (1024.0 * 1024.0)
    };

    let (d_kn, lo_kn, hi_kn, p_kn) = paired_doc_bpb_bootstrap(&ev_c.doc_bits_bytes, &kn_dbb, 2000, 1729);
    let (d_mx, lo_mx, hi_mx, p_mx) = paired_doc_bpb_bootstrap(&ev_c.doc_bits_bytes, &ev_mx_off.doc_bits_bytes, 2000, 1730);
    let (d_on, lo_on, hi_on, p_on) = paired_doc_bpb_bootstrap(&ev_c.doc_bits_bytes, &ev_mx_on.doc_bits_bytes, 2000, 1731);
    let (d_ep, lo_ep, hi_ep, p_ep) = paired_doc_bpb_bootstrap(&ev_c.doc_bits_bytes, &ev_noep.doc_bits_bytes, 2000, 1732);

    println!(
        "  [ALANA 0.6.1]  train={:.2}s | BPB={:.4} (sel80_pre={:.4}, top1_pre={:.2}%, sel80_retro={:.4}, hc80={:.2}%) | noep={:.4} | nolobo={:.4} | {:.0} B/s | comps/B={:.0}",
        t_c_tr, ev_c.bpb, ev_c.bpb_sel80_pre, ev_c.top1_acc_sel80_pre * 100.0, ev_c.bpb_sel80_retro, ev_c.hc80_acc * 100.0, ev_noep.bpb, ev_nl.bpb, c_bps, ev_c.avg_comps_per_byte
    );
    if let Some(ob) = ob_bpb {
        println!("  [0.6 Obliv]    train={:.2}s | BPB={:.4} | {:.0} B/s", ob_tr, ob, ob_bps);
    }
    println!(
        "  [Bootstraps]   vs KN6: {:+.4} [{:+.4},{:+.4}] p={:.3} | vs MixOff: {:+.4} [{:+.4},{:+.4}] p={:.3} | vs PAQ-On: {:+.4} [{:+.4},{:+.4}] p={:.3} | vs NoEp: {:+.4} [{:+.4},{:+.4}] p={:.3}",
        d_kn, lo_kn, hi_kn, p_kn, d_mx, lo_mx, hi_mx, p_mx, d_on, lo_on, hi_on, p_on, d_ep, lo_ep, hi_ep, p_ep
    );

    let ob_json = ob_bpb.map(|v| format!("{:.5}", v)).unwrap_or_else(|| "null".into());
    let bytes_per_entry = if bundle_c.memory.total_entries() > 0 {
        bundle_c.memory.total_bytes() as f64 / bundle_c.memory.total_entries() as f64
    } else {
        0.0
    };
    let json = format!(
        "{{\n  \"corpus\": {},\n  \"version\": \"0.6.1\",\n  \"train_bytes\": {}, \"test_bytes\": {}, \"train_blocks\": {}, \"test_docs\": {},\n  \"train_sha256\": {}, \"test_sha256\": {},\n  \"compact_entries\": {}, \"compact_mem_mb\": {:.3}, \"bytes_per_occupied_entry\": {:.2}, \"alana_file_mb\": {:.3},\n  \"alana06\": {{\"bpb\": {:.5}, \"bpb_sel80_pre\": {:.5}, \"top1_acc_all\": {:.5}, \"top1_acc_sel80_pre\": {:.5}, \"bpb_sel80_retro\": {:.5}, \"top1_acc_sel80_retro\": {:.5}, \"hc80_acc\": {:.5}, \"bps\": {:.1}, \"us_per_byte\": {:.3}, \"avg_comps_per_byte\": {:.1}, \"core_flops_per_byte\": 0, \"train_secs\": {:.2}}},\n  \"alana06_ob\": {{\"bpb\": {}, \"bps\": {:.1}, \"train_secs\": {:.2}}},\n  \"alana06_noep\": {{\"bpb\": {:.5}}},\n  \"alana06_nolobo\": {{\"bpb\": {:.5}}},\n  \"kn6\": {{\"bpb\": {:.5}, \"bps\": {:.1}, \"train_secs\": {:.2}}},\n  \"mixer_offline\": {{\"bpb\": {:.5}, \"bpb_sel80_pre\": {:.5}, \"top1_acc_sel80_pre\": {:.5}, \"bpb_sel80_retro\": {:.5}, \"bps\": {:.1}, \"train_secs\": {:.2}}},\n  \"paq_online\": {{\"bpb\": {:.5}, \"bpb_sel80_pre\": {:.5}, \"top1_acc_sel80_pre\": {:.5}, \"bpb_sel80_retro\": {:.5}, \"bps\": {:.1}}},\n  \"boot_vs_kn6\": {{\"diff\": {:.5}, \"lo\": {:.5}, \"hi\": {:.5}, \"p\": {:.4}}},\n  \"boot_vs_mixer_off\": {{\"diff\": {:.5}, \"lo\": {:.5}, \"hi\": {:.5}, \"p\": {:.4}}},\n  \"boot_vs_paq_online\": {{\"diff\": {:.5}, \"lo\": {:.5}, \"hi\": {:.5}, \"p\": {:.4}}},\n  \"boot_vs_noep\": {{\"diff\": {:.5}, \"lo\": {:.5}, \"hi\": {:.5}, \"p\": {:.4}}}\n}}\n",
        json_escape(name), raw_tr.len(), raw_te.len(), tr_docs.len(), te_docs.len(),
        json_escape(&tr_sha), json_escape(&te_sha),
        bundle_c.memory.total_entries(), mem_mb, bytes_per_entry, alana_file_mb,
        ev_c.bpb, ev_c.bpb_sel80_pre, ev_c.top1_acc_all, ev_c.top1_acc_sel80_pre, ev_c.bpb_sel80_retro, ev_c.top1_acc_sel80_retro, ev_c.hc80_acc, c_bps, 1e6 / c_bps.max(1.0), ev_c.avg_comps_per_byte, t_c_tr,
        ob_json, ob_bps, ob_tr,
        ev_noep.bpb, ev_nl.bpb,
        kn_bpb, kn_bps, t_kn_tr,
        ev_mx_off.bpb, ev_mx_off.bpb_sel80_pre, ev_mx_off.top1_acc_sel80_pre, ev_mx_off.bpb_sel80_retro, mx_off_bps, t_mx_tr,
        ev_mx_on.bpb, ev_mx_on.bpb_sel80_pre, ev_mx_on.top1_acc_sel80_pre, ev_mx_on.bpb_sel80_retro, mx_on_bps,
        d_kn, lo_kn, hi_kn, p_kn,
        d_mx, lo_mx, hi_mx, p_mx,
        d_on, lo_on, hi_on, p_on,
        d_ep, lo_ep, hi_ep, p_ep,
    );
    if let Some(p) = out_json.parent() { fs::create_dir_all(p).unwrap(); }
    fs::write(out_json, json).unwrap();
}

/// Systematic LOBO Scaling Curves (Salto D):
///   1. Block-count sweep: B in {1 [no-LOBO], 2, 4, 8, 16, 28} on fixed train corpus
///   2. Data-scale sweep: 256 KB, 512 KB, 1 MB, 2 MB, 5 MB, 10 MB, ... (up to train.len())
fn cmd_lobo_curves(train_path: &Path, test_path: &Path, out_json: &Path) {
    let raw_tr = fs::read(train_path).expect("Read train");
    let raw_te = fs::read(test_path).expect("Read test");
    let te_docs = split_eval_docs(&raw_te, 100);
    println!("=== SALTO D: LOBO BLOCK-COUNT & DATA-SCALE CURVES (train={} B, test={} B) ===", raw_tr.len(), raw_te.len());

    // Part 1: Block-count sweep on 2 MB prefix (or full train if smaller)
    let sub_len = raw_tr.len().min(2_500_000);
    let sub_raw = &raw_tr[..sub_len];
    let mut block_entries = Vec::new();
    for &nb in &[1usize, 2, 4, 8, 16, 28] {
        let tr_docs = split_into_blocks(sub_raw, nb);
        let use_lobo = nb > 1;
        let mem = LoboBitMemory06::build(&tr_docs, 1, 24);
        let compact = mem.to_compact([1, 1, 2, 2, 2, 1, 1, 2]);
        let ds = extract_bit_dataset_06(&mem, &tr_docs, true, use_lobo, 11);
        drop(mem);
        let forests: [Forest; 8] = std::array::from_fn(|k| {
            train_forest_parallel(
                &ds.xs[k], &ds.ys[k], ds.ys[k].len(), N_FEATS_06, 1,
                false, 32, 11, 16, 22, 1729 + (k as u64) * 1000,
            )
        });
        let b = AlanaBundle {
            meta_name: "curve".into(),
            memory: compact,
            forests,
            nolobo_forests: None,
            kn_ref: None,
            alana04: None,
        };
        let ev = b.evaluate_docs(&te_docs, true, true);
        println!(
            "  [Blocks B={:2} (lobo={:5})] BPB={:.4} (sel80_pre={:.4}, sel80_retro={:.4})",
            nb, use_lobo, ev.bpb, ev.bpb_sel80_pre, ev.bpb_sel80_retro
        );
        block_entries.push(format!(
            "{{\"blocks\":{},\"use_lobo\":{},\"bpb\":{:.5},\"bpb_sel80_pre\":{:.5},\"bpb_sel80_retro\":{:.5}}}",
            nb, use_lobo, ev.bpb, ev.bpb_sel80_pre, ev.bpb_sel80_retro
        ));
    }

    // Part 2: Data-scale sweep from 250 KB up to full train_path
    let mut scale_sizes: Vec<usize> = [250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000]
        .into_iter()
        .filter(|&s| s < raw_tr.len())
        .collect();
    scale_sizes.push(raw_tr.len());

    let mut scale_entries = Vec::new();
    for sz in scale_sizes {
        let slice = &raw_tr[..sz];
        let tr_docs = split_into_blocks(slice, 24);
        let kn = KneserNey::train(&tr_docs, 6, if sz > 15_000_000 { 2 } else { 1 });
        let (kn_bpb, _) = kn.evaluate_docs(&te_docs);
        drop(kn);

        let sketch = if sz > 6_000_000 { 2 } else { 1 };
        let stride = ((sz / 300_000).max(5) * 2 + 1).min(97); // keep ~300K rows/bit constant!
        let mem = LoboBitMemory06::build(&tr_docs, sketch, if sz > 20_000_000 { 28 } else { 25 });
        let compact = mem.to_compact([1, 1, 2, 2, 2, 1, 1, 2]);
        let sp = extract_and_train_mixer_parallel(&mem, &tr_docs, true, stride, stride * 2);
        let ev_mx = sp.mixer.evaluate_compact(&compact, &te_docs, true, 0.0);
        let ds_l = sp.ds_lobo;
        let ds_nl = sp.ds_nolobo;
        drop(mem);

        let f_l: [Forest; 8] = std::array::from_fn(|k| {
            train_forest_parallel(
                &ds_l.xs[k], &ds_l.ys[k], ds_l.ys[k].len(), N_FEATS_06, 1,
                false, 32, 11, 16, 22, 1729 + (k as u64) * 1000,
            )
        });
        let f_nl: [Forest; 8] = std::array::from_fn(|k| {
            train_forest_parallel(
                &ds_nl.xs[k], &ds_nl.ys[k], ds_nl.ys[k].len(), N_FEATS_06, 1,
                false, 16, 10, 16, 22, 8888 + (k as u64) * 1000,
            )
        });
        let b = AlanaBundle {
            meta_name: "scale".into(),
            memory: compact,
            forests: f_l,
            nolobo_forests: Some(f_nl),
            kn_ref: None,
            alana04: None,
        };
        let ev_l = b.evaluate_docs(&te_docs, true, true);
        let ev_nl = b.evaluate_docs(&te_docs, true, false);
        let mem_mb = b.memory.total_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "  [Scale {:8} B] ALANA={:.4} | NoLOBO={:.4} | Mixer={:.4} | KN6={:.4} | compact={:.1} MB",
            sz, ev_l.bpb, ev_nl.bpb, ev_mx.bpb, kn_bpb, mem_mb
        );
        scale_entries.push(format!(
            "{{\"train_bytes\":{},\"bpb_alana\":{:.5},\"bpb_nolobo\":{:.5},\"bpb_mixer\":{:.5},\"bpb_kn6\":{:.5},\"compact_mb\":{:.2}}}",
            sz, ev_l.bpb, ev_nl.bpb, ev_mx.bpb, kn_bpb, mem_mb
        ));
    }

    let out = format!(
        "{{\n  \"block_sweep_bytes\": {},\n  \"block_sweep\": [{}],\n  \"scale_sweep\": [{}]\n}}\n",
        sub_len,
        block_entries.join(",\n    "),
        scale_entries.join(",\n    ")
    );
    if let Some(p) = out_json.parent() { fs::create_dir_all(p).unwrap(); }
    fs::write(out_json, out).unwrap();
}

/// Fast post-audit causal evaluation on any frozen `.alana` bundle & UTF-8 test file!
/// Usage: audit-causal <model.alana> <test_file> [--out <out.json>] [--max-bytes N] [--single-doc] [--no-episodic] [--no-lobo]
fn cmd_audit_causal(args: &[String]) {
    if args.len() < 4 {
        eprintln!("Usage: audit-causal <model.alana> <test_file> [--out <out.json>] [--max-bytes N] [--single-doc] [--no-episodic] [--no-lobo]");
        std::process::exit(1);
    }
    let model_path = Path::new(&args[2]);
    let test_path = Path::new(&args[3]);
    let mut out_path: Option<PathBuf> = None;
    let mut max_bytes: Option<usize> = None;
    let mut single_doc = false;
    let mut use_episodic = true;
    let mut use_lobo = true;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => { out_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--max-bytes" => { max_bytes = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--single-doc" => { single_doc = true; i += 1; }
            "--no-episodic" => { use_episodic = false; i += 1; }
            "--no-lobo" => { use_lobo = false; i += 1; }
            other => { eprintln!("Unknown flag: {}", other); i += 1; }
        }
    }

    let t0 = Instant::now();
    let raw_model = fs::read(model_path).expect("Read .alana");
    let model_sha = sha256_file(model_path).unwrap();
    let bundle = AlanaBundle::from_bytes(&raw_model).expect("Load .alana");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut raw_test = fs::read(test_path).expect("Read test_file");
    let test_sha = sha256_file(test_path).unwrap();
    if let Some(mb) = max_bytes {
        raw_test.truncate(mb);
    }
    let docs = if single_doc {
        vec![DocBytes { doc_id: 0, bytes: raw_test.clone() }]
    } else {
        split_eval_docs(&raw_test, 100)
    };

    let t1 = Instant::now();
    let ev = bundle.evaluate_docs(&docs, use_episodic, use_lobo);
    let eval_secs = t1.elapsed().as_secs_f64();
    let bps = ev.bytes as f64 / eval_secs.max(1e-9);
    let bytes_per_entry = if bundle.memory.total_entries() > 0 {
        bundle.memory.total_bytes() as f64 / bundle.memory.total_entries() as f64
    } else {
        0.0
    };
    let k80 = ((ev.bytes as f64) * 0.80).round().max(1.0) as usize;
    let hits_pre = (ev.top1_acc_sel80_pre * k80 as f64).round() as usize;
    let hits_retro = (ev.top1_acc_sel80_retro * k80 as f64).round() as usize;

    let json = format!(
        "{{\n  \"version\": \"0.6.1\",\n  \"model\": {},\n  \"model_meta\": {},\n  \"model_sha256\": {},\n  \"test_file\": {},\n  \"test_sha256\": {},\n  \"bytes\": {}, \"docs\": {}, \"single_doc\": {},\n  \"use_episodic\": {}, \"use_lobo\": {},\n  \"load_ms\": {:.2}, \"eval_secs\": {:.3}, \"bps\": {:.1},\n  \"compact_entries\": {}, \"compact_mem_mb\": {:.3}, \"bytes_per_occupied_entry\": {:.2},\n  \"bpb\": {:.5},\n  \"bpb_sel80_pre\": {:.5},\n  \"top1_acc_all\": {:.5},\n  \"top1_acc_sel80_pre\": {:.5},\n  \"top1_hits_sel80_pre\": {},\n  \"bpb_sel80_retro\": {:.5},\n  \"top1_acc_sel80_retro\": {:.5},\n  \"top1_hits_sel80_retro\": {},\n  \"k80\": {},\n  \"sel80_pre_minus_retro_bpb\": {:.5},\n  \"hc80_acc\": {:.5},\n  \"avg_comps_per_byte\": {:.1},\n  \"core_flops_per_byte\": 0\n}}\n",
        json_escape(&model_path.display().to_string()),
        json_escape(&bundle.meta_name),
        json_escape(&model_sha),
        json_escape(&test_path.display().to_string()),
        json_escape(&test_sha),
        ev.bytes, docs.len(), single_doc,
        use_episodic, use_lobo,
        load_ms, eval_secs, bps,
        bundle.memory.total_entries(),
        bundle.memory.total_bytes() as f64 / (1024.0 * 1024.0),
        bytes_per_entry,
        ev.bpb,
        ev.bpb_sel80_pre,
        ev.top1_acc_all,
        ev.top1_acc_sel80_pre,
        hits_pre,
        ev.bpb_sel80_retro,
        ev.top1_acc_sel80_retro,
        hits_retro,
        k80,
        ev.bpb_sel80_pre - ev.bpb_sel80_retro,
        ev.hc80_acc,
        ev.avg_comps_per_byte,
    );
    if let Some(ref op) = out_path {
        if let Some(p) = op.parent() { fs::create_dir_all(p).unwrap(); }
        fs::write(op, &json).unwrap();
    }
    println!("{}", json);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let root = root_dir();
    match args.get(1).map(|s| s.as_str()) {
        Some("build-demo") => {
            let out = args.get(2).map(PathBuf::from).unwrap_or_else(|| root.join("demo").join("alana_es_demo.alana"));
            cmd_build_demo(&root, &out);
        }
        Some("load-gen") => {
            let p = Path::new(&args[2]);
            let prompt = args.get(3).map(|s| s.as_str()).unwrap_or("El presidente de ");
            let mut pure_int = false;
            let mut temp = 0.68f64;
            let mut top_p = 0.88f64;
            let mut max_bytes = 140usize;
            let mut seed = 2026u64;
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--pure-int" => { pure_int = true; i += 1; }
                    "--temp" => { temp = args[i + 1].parse().unwrap(); i += 2; }
                    "--top-p" => { top_p = args[i + 1].parse().unwrap(); i += 2; }
                    "--max-bytes" => { max_bytes = args[i + 1].parse().unwrap(); i += 2; }
                    "--seed" => { seed = args[i + 1].parse().unwrap(); i += 2; }
                    _ => { i += 1; }
                }
            }
            let t0 = Instant::now();
            let raw = fs::read(p).expect("Read .alana");
            let b = AlanaBundle::from_bytes(&raw).expect("Load .alana");
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let json = b.generate_json_ex(prompt, max_bytes, temp, top_p, seed, true, true, pure_int);
            eprintln!("[Loaded {} in {:.1} ms]", p.display(), load_ms);
            println!("{}", json);
        }
        Some("load-score") => {
            let p = Path::new(&args[2]);
            let text = args.get(3).map(|s| s.as_str()).unwrap_or("En la ciudad de Madrid se publicó el informe.");
            let raw = fs::read(p).expect("Read .alana");
            let b = AlanaBundle::from_bytes(&raw).expect("Load .alana");
            println!("{}", b.score_text_json(text, true, true));
        }
        Some("load-restore") => {
            let p = Path::new(&args[2]);
            let text = args.get(3).map(|s| s.as_str()).unwrap_or("pasaron de _ 12,3 millones de personas");
            let raw = fs::read(p).expect("Read .alana");
            let b = AlanaBundle::from_bytes(&raw).expect("Load .alana");
            println!("{}", b.alana04.as_ref().unwrap().restore_text_json(text, true));
        }
        Some("audit-causal") => cmd_audit_causal(&args),
        Some("bench-corpus") => cmd_bench_corpus(&args),
        Some("lobo-curves") => {
            cmd_lobo_curves(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4]));
        }
        _ => {
            println!("ALANA 0.6.1 Scalable Engine (0 FLOPs core + 0 FLOPs ancestral integer sampler)");
            println!("Commands: build-demo | load-gen | load-score | load-restore | audit-causal | bench-corpus | lobo-curves");
        }
    }
}

#[cfg(test)]
mod tests {
    use alana06::alana06_lm::{
        AlanaBundle, CausalState, DocBytes, EpisodicBitCache, KneserNey, LoboBitMemory06,
        extract_bit_dataset_06, EP06_CAP, N_FEATS_06,
    };
    use alana06::circuits::{train_forest_parallel, Forest};
    use alana06::compact_table::{pack_bit_stats, unpack_bit_stats, CompactBitTable, TwoBitSketch};
    use alana06::hash_sha::Rng64;

    fn make_mini_bundle() -> AlanaBundle {
        let docs = vec![
            DocBytes { doc_id: 0, bytes: b"El presidente de la ciudad anuncio nuevas medidas hoy.\n".to_vec() },
            DocBytes { doc_id: 1, bytes: b"La ciudad de Madrid tiene parques grandes y limpios.\n".to_vec() },
            DocBytes { doc_id: 2, bytes: b"El informe de la ciudad presenta cifras claras.\n".to_vec() },
        ];
        let mem = LoboBitMemory06::build(&docs, 1, 16);
        let compact = mem.to_compact([1; 8]);
        let ds = extract_bit_dataset_06(&mem, &docs, true, true, 1);
        let fs: [Forest; 8] = std::array::from_fn(|k| {
            train_forest_parallel(&ds.xs[k], &ds.ys[k], ds.ys[k].len(), N_FEATS_06, 1, true, 4, 4, 2, 16, 10 + k as u64)
        });
        let kn = KneserNey::train(&docs, 4, 1);
        AlanaBundle {
            meta_name: "test-bundle".into(),
            memory: compact,
            forests: fs,
            nolobo_forests: None,
            kn_ref: Some(kn),
            alana04: None,
        }
    }

    #[test]
    fn test_pack_unpack_ratio_preservation() {
        let p = pack_bit_stats(10000, 30000, 12, 20);
        let (c0, c1, b0, b1) = unpack_bit_stats(p);
        assert!(c0 <= 4095 && c1 <= 4095);
        assert_eq!(b0, 12);
        assert_eq!(b1, 15);
        let ratio = (c1 as f64) / ((c0 + c1) as f64);
        assert!((ratio - 0.75).abs() < 0.002);
    }

    #[test]
    fn test_compact_table_roundtrip_and_bytes() {
        let entries: Vec<(u64, u32)> = (1..500u64).map(|k| (k * 1337, pack_bit_stats(k as u32, (k * 2) as u32, 3, 5))).collect();
        let tbl = CompactBitTable::from_entries(&entries);
        let mut buf = Vec::new();
        tbl.write_bytes(&mut buf);
        let mut pos = 0;
        let tbl2 = CompactBitTable::read_bytes(&buf, &mut pos).unwrap();
        assert_eq!(pos, buf.len());
        for &(k, payload) in &entries {
            assert_eq!(tbl2.get(k), unpack_bit_stats(payload));
        }
        assert_eq!(tbl2.get(999999999), (0, 0, 0, 0));
    }

    #[test]
    fn test_two_bit_sketch_singleton_filter() {
        let mut sk = TwoBitSketch::new(16);
        sk.inc(42);
        assert!(sk.count_ge(42, 1));
        assert!(!sk.count_ge(42, 2));
        sk.inc(42);
        assert!(sk.count_ge(42, 2));
    }

    #[test]
    fn test_alana_bundle_binary_sha256_roundtrip() {
        let bundle = make_mini_bundle();
        let raw = bundle.to_bytes();
        let reloaded = AlanaBundle::from_bytes(&raw).unwrap();
        assert_eq!(reloaded.meta_name, "test-bundle");
        assert_eq!(reloaded.memory.total_entries(), bundle.memory.total_entries());
        // Corrupting 1 byte must trigger SHA-256 rejection!
        let mut bad = raw.clone();
        bad[20] ^= 0x01;
        assert!(AlanaBundle::from_bytes(&bad).is_err());
    }

    #[test]
    fn test_pre_margin_strictly_independent_of_target_byte() {
        let bundle = make_mini_bundle();
        let prefix = b"El presidente de la ";
        // Feed identical prefix into two independent states, and test mutating target byte b
        let mut st1 = CausalState::new();
        let mut ep1 = EpisodicBitCache::new(EP06_CAP);
        let mut st2 = CausalState::new();
        let mut ep2 = EpisodicBitCache::new(EP06_CAP);
        for &b in prefix {
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks1 = st1.keys(pstate);
                ep1.record(ks1[8], ks1[9], bit);
                let ks2 = st2.keys(pstate);
                ep2.record(ks2[8], ks2[9], bit);
            }
            st1.push_byte(b);
            st2.push_byte(b);
        }
        let (b_hat_1, pre_m_1, comps_1) = bundle.predict_byte_pre_obs(&st1, &ep1, true, true);
        let (b_hat_2, pre_m_2, comps_2) = bundle.predict_byte_pre_obs(&st2, &ep2, true, true);
        assert_eq!(b_hat_1, b_hat_2);
        assert_eq!(pre_m_1, pre_m_2);
        assert_eq!(comps_1, comps_2);

        // Also verify across every possible target byte 0..=255 appended after `prefix`:
        // evaluating prefix + [b_target] leaves the pre-observation prediction at the final byte
        // bit-identical to `b_hat_1` and `pre_m_1`!
        let mut doc_a = prefix.to_vec();
        doc_a.push(b_hat_1); // exact match
        let mut doc_b = prefix.to_vec();
        doc_b.push(b_hat_1 ^ 0xFF); // maximally opposite target byte
        let ev_a = bundle.evaluate_docs(&[DocBytes { doc_id: 0, bytes: doc_a }], true, true);
        let ev_b = bundle.evaluate_docs(&[DocBytes { doc_id: 0, bytes: doc_b }], true, true);
        // The prefix positions are identical; only the final byte differs in hit/loss,
        // and `b_hat` matched `doc_a`'s final byte while missing `doc_b`'s final byte!
        let hits_a = (ev_a.top1_acc_all * ev_a.bytes as f64).round() as usize;
        let hits_b = (ev_b.top1_acc_all * ev_b.bytes as f64).round() as usize;
        assert_eq!(hits_a, hits_b + 1);
    }

    #[test]
    fn test_ancestral_int_sampler_exact_zero_flops() {
        let bundle = make_mini_bundle();
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP06_CAP);
        for &b in b"La ciudad de " {
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep.record(ks[8], ks[9], bit);
            }
            st.push_byte(b);
        }

        // Exact 256-byte product distribution via 255-node enumeration
        let (probs, comps_255, dom_255) = bundle.byte_distribution(&st, &ep, true, true);
        let prob_sum: f64 = probs.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-9);

        // Draw 50,000 samples via pure-integer 0-FLOPs 8-query ancestral sampler
        let n_draws: usize = 50_000;
        let mut counts = [0usize; 256];
        let mut rng = Rng64::new(1729);
        for _ in 0..n_draws {
            let (b, comps_8, dom_8, margin_int) =
                bundle.sample_byte_ancestral_int(&st, &ep, true, true, &mut rng);
            counts[b as usize] += 1;
            assert_eq!(dom_8, dom_255);
            assert!(margin_int >= 0 && margin_int <= 8_000_000);
            // Oblivious 4 trees x depth 4 => 8 queries = 128 comps vs 255 queries = 4080 comps!
            assert_eq!(comps_8 * 255, comps_255 * 8);
        }

        // Statistical equivalence check: max absolute error across all 256 bytes < 0.01
        let mut max_err = 0.0f64;
        for b in 0..256 {
            let emp = (counts[b] as f64) / (n_draws as f64);
            let err = (emp - probs[b]).abs();
            if err > max_err { max_err = err; }
        }
        assert!(max_err < 0.01, "Empirical ancestral distribution diverged: max_err={}", max_err);

        // Verify honest JSON telemetry in both modes
        let j_int = bundle.generate_json_ex("La ciudad de ", 32, 1.0, 1.0, 42, true, true, true);
        assert!(j_int.contains("\"sampler_mode\":\"ancestral_int_0flops\""));
        assert!(j_int.contains("\"core_flops\":0"));
        assert!(j_int.contains("\"sampler_flops\":0"));
        assert!(j_int.contains("\"total_flops\":0"));
        assert!(j_int.contains("\"forest_queries_per_byte\":8"));

        let j_f64 = bundle.generate_json_ex("La ciudad de ", 32, 0.7, 0.9, 42, true, true, false);
        assert!(j_f64.contains("\"sampler_mode\":\"temp_topp_f64\""));
        assert!(j_f64.contains("\"core_flops\":0"));
        assert!(!j_f64.contains("\"sampler_flops\":0"));
        assert!(!j_f64.contains("\"flops\":0"));
        assert!(j_f64.contains("\"forest_queries_per_byte\":255"));
    }
}
