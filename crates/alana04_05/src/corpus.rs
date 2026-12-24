//! Native CoNLL-U loader with SHA-256 verification, strict cross-split deduplication,
//! full document/sentence structure, O(L) multiscale recurrent context extraction,
//! and clean raw UTF-8 text extraction for ALANA 0.5 causal byte LM.
use std::fs;
use std::path::Path;

use crate::hash_sha::{sha256_hex, FastMap, FastSet};

pub const ARTICLES: [&str; 4] = ["el", "la", "los", "las"];

pub const CORPORA: [(&str, &str, &str); 8] = [
    ("train", "es_gsd-ud-train.conllu", "81af0ef69a5ec0f9a8b37352057d06fd27a66f1e13f7d926562ea1ff5c335fdb"),
    ("gsd_dev", "es_gsd-ud-dev.conllu", "d5018974cb6a4adb03435f76ac4914a388f4fc763b35b6c4a6a2dc27874b0dff"),
    ("gsd", "es_gsd-ud-test.conllu", "37612cb7cc13eab62e6f95b06504a31f252ecc56acb52a06d142bf872318b872"),
    ("ancora", "es_ancora-ud-test.conllu", "2a24316503a56e171f07b38cf2ec13c22e3b62a337c6dbf2d9d1a54ada2b012b"),
    ("pud", "es_pud-ud-test.conllu", "4c143cbf4ea9debebc94659a1fcee516e0de2ceba342ac943df3582f333f56de"),
    ("ancora_dev", "es_ancora-ud-dev.conllu", "e257745f4c339be53d5158867a28a2bfbcb98d890db86faa324e5f45f0284afc"),
    ("coser", "es_coser-ud-test.conllu", "4287b55a96b6f7366aa69d8f903d60137b55486dc5c50222eb37a1c01cf327c3"),
    ("ancora_train", "es_ancora-ud-train.conllu", "e0d6b9d48da565000f774ce013ddd93db59a615e96a281853248f009f111a01e"),
];

pub const EPISODIC_CAP: usize = 256;
pub const EPISODIC_SENT_WINDOW: usize = 16;

#[derive(Clone, Debug)]
pub struct Sample04 {
    /// Local 5-word window: [prev2, prev1, word, nxt1, nxt2]
    pub prev2: String,
    pub prev1: String,
    pub word: String,
    pub nxt1: String,
    pub nxt2: String,
    /// Clausal recurrent O(1)-per-token registers (strictly masking target position i)
    pub last_content_left: String,
    pub next_agree_right: String,
    #[allow(dead_code)]
    pub prev_det_left: u8, // 0..3 = el/la/los/las, 4 = none
    /// Strictly causal document episodic memory counts for `word` from EARLIER sentences in same doc
    pub ep_word_counts: [u32; 4],
    pub label: u8,
    pub doc_id: usize,
    #[allow(dead_code)]
    pub sent_id: String,
    pub item_id: String,
    /// True if episodic memory fired OR long-range register differs from immediate nxt1
    pub has_episodic: bool,
}

#[derive(Clone, Debug)]
pub struct DocText {
    pub doc_id: usize,
    #[allow(dead_code)]
    pub doc_name: String,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct Audit {
    pub tokens: usize,
    pub used_tokens: usize,
    pub sentences: usize,
    pub repeated: usize,
    pub excluded_overlap: usize,
    pub groups: usize,
    pub samples: usize,
    pub episodic_hits: usize,
}

#[derive(Clone, Debug)]
pub struct SplitData {
    pub name: String,
    pub samples: Vec<Sample04>,
    pub seen: FastSet<String>,
    pub docs: Vec<DocText>,
    #[allow(dead_code)]
    pub doc_names: Vec<String>,
    pub audit: Audit,
}

fn article_index(w: &str) -> Option<u8> {
    match w {
        "el" => Some(0),
        "la" => Some(1),
        "los" => Some(2),
        "las" => Some(3),
        _ => None,
    }
}

fn is_content_token(w: &str) -> bool {
    let chars = w.chars().count();
    chars >= 4 && w.chars().all(|c| c.is_alphabetic())
}

fn is_agree_candidate(w: &str) -> bool {
    if !w.chars().all(|c| c.is_alphabetic()) {
        return false;
    }
    let chars = w.chars().count();
    if chars < 4 {
        return false;
    }
    w.ends_with("an")
        || w.ends_with("en")
        || w.ends_with("on")
        || w.ends_with("as")
        || w.ends_with("os")
        || w.ends_with("es")
        || w.ends_with("ía")
        || w.ends_with("ba")
        || w.ends_with("do")
        || w.ends_with("da")
        || chars >= 6
}

/// Bounded recency-window per-document episodic cache (<= EPISODIC_CAP entries AND <= EPISODIC_SENT_WINDOW sentences).
struct EpisodicCache {
    map: FastMap<String, [u32; 4]>,
    fifo: std::collections::VecDeque<(usize, String, u8)>, // (sent_idx, word, label)
}

impl EpisodicCache {
    fn new() -> Self {
        Self {
            map: FastMap::default(),
            fifo: std::collections::VecDeque::with_capacity(EPISODIC_CAP + 1),
        }
    }

    fn evict_stale(&mut self, cur_sent: usize) {
        while let Some((s_idx, _, _)) = self.fifo.front() {
            if cur_sent.saturating_sub(*s_idx) > EPISODIC_SENT_WINDOW {
                let (_, w, lbl) = self.fifo.pop_front().unwrap();
                if let Some(cnt) = self.map.get_mut(&w) {
                    cnt[lbl as usize] = cnt[lbl as usize].saturating_sub(1);
                    if cnt == &[0, 0, 0, 0] {
                        self.map.remove(&w);
                    }
                }
            } else {
                break;
            }
        }
    }

    fn get(&self, word: &str) -> [u32; 4] {
        self.map.get(word).copied().unwrap_or([0; 4])
    }

    fn record(&mut self, cur_sent: usize, word: &str, label: u8) {
        self.evict_stale(cur_sent);
        while self.map.len() >= EPISODIC_CAP && !self.map.contains_key(word) {
            if let Some((_, old_w, old_lbl)) = self.fifo.pop_front() {
                if let Some(cnt) = self.map.get_mut(&old_w) {
                    cnt[old_lbl as usize] = cnt[old_lbl as usize].saturating_sub(1);
                    if cnt == &[0, 0, 0, 0] {
                        self.map.remove(&old_w);
                    }
                }
            } else {
                break;
            }
        }
        let cnt = self.map.entry(word.to_string()).or_insert([0u32; 4]);
        cnt[label as usize] += 1;
        self.fifo.push_back((cur_sent, word.to_string(), label));
    }
}

pub fn load_split(
    datos_dir: &Path,
    name: &str,
    exclude: &FastSet<String>,
    max_docs: Option<usize>,
) -> Result<SplitData, String> {
    let (_, filename, expected_sha) = CORPORA
        .iter()
        .find(|(n, _, _)| *n == name)
        .ok_or_else(|| format!("Unknown split: {}", name))?;
    let path = datos_dir.join(filename);
    let raw_bytes = fs::read(&path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let actual_sha = sha256_hex(&raw_bytes);
    if actual_sha != *expected_sha {
        return Err(format!(
            "SHA-256 mismatch for {}: got {}, expected {}",
            filename, actual_sha, expected_sha
        ));
    }
    let text = String::from_utf8(raw_bytes).map_err(|e| format!("UTF-8 error in {}: {}", filename, e))?;
    let norm = text.replace("\r\n", "\n");

    let mut samples = Vec::new();
    let mut seen: FastSet<String> = FastSet::default();
    let mut doc_id_map: FastMap<String, usize> = FastMap::default();
    let mut doc_names: Vec<String> = Vec::new();
    let mut doc_bytes_map: Vec<Vec<u8>> = Vec::new();
    let mut doc_episodic: Vec<EpisodicCache> = Vec::new();
    let mut audit = Audit::default();

    let mut current_doc: Option<String> = None;

    for block in norm.trim().split("\n\n") {
        let mut sid: Option<String> = None;
        let mut raw_sent_text: Option<String> = None;
        let mut words: Vec<String> = Vec::new();
        let mut orig_words: Vec<String> = Vec::new();
        let mut tags: Vec<String> = Vec::new();

        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("# newdoc id = ") {
                current_doc = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("# sent_id = ") {
                sid = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("# text = ") {
                raw_sent_text = Some(rest.trim().to_string());
            } else if !line.is_empty() && line.as_bytes()[0].is_ascii_digit() {
                let mut cols = line.split('\t');
                if let (Some(id), Some(form), Some(_lemma), Some(upos)) =
                    (cols.next(), cols.next(), cols.next(), cols.next())
                {
                    if id.bytes().all(|b| b.is_ascii_digit()) {
                        orig_words.push(form.to_string());
                        words.push(form.to_lowercase());
                        tags.push(upos.to_string());
                    }
                }
            }
        }
        if words.is_empty() {
            continue;
        }
        let sid_str = sid.ok_or_else(|| format!("Missing sent_id in {}", name))?;
        let doc_key = if let Some(ref d) = current_doc {
            d.clone()
        } else if let Some((prefix, _)) = sid_str.rsplit_once("-s") {
            prefix.to_string()
        } else if let Some((prefix, _)) = sid_str.split_once('-') {
            prefix.to_string()
        } else {
            sid_str.clone()
        };

        if let Some(limit) = max_docs {
            if !doc_id_map.contains_key(&doc_key) && doc_id_map.len() >= limit {
                break;
            }
        }

        audit.sentences += 1;
        audit.tokens += words.len();

        // Canonical sentence deduplication matching Python `" ".join(" ".join(words).split())`
        let canonical = words
            .iter()
            .flat_map(|w| w.split_whitespace())
            .collect::<Vec<_>>()
            .join(" ");
        if exclude.contains(&canonical) {
            audit.excluded_overlap += 1;
            continue;
        }
        if seen.contains(&canonical) {
            audit.repeated += 1;
            continue;
        }
        seen.insert(canonical);
        audit.used_tokens += words.len();

        let doc_id = if let Some(&id) = doc_id_map.get(&doc_key) {
            id
        } else {
            let id = doc_names.len();
            doc_id_map.insert(doc_key.clone(), id);
            doc_names.push(doc_key);
            doc_bytes_map.push(Vec::new());
            doc_episodic.push(EpisodicCache::new());
            id
        };

        // Append clean sentence text for ALANA 0.5 causal byte LM
        let sent_line = raw_sent_text.unwrap_or_else(|| orig_words.join(" "));
        if !doc_bytes_map[doc_id].is_empty() {
            doc_bytes_map[doc_id].push(b'\n');
        }
        doc_bytes_map[doc_id].extend_from_slice(sent_line.as_bytes());

        // Forward O(L) recurrent pass using surface words ONLY (zero gold POS tag usage!)
        let n = words.len();
        let mut last_content_left: Vec<String> = Vec::with_capacity(n);
        let mut prev_det_left: Vec<u8> = Vec::with_capacity(n);
        let mut cur_content = "<bos>".to_string();
        let mut cur_det: u8 = 4;

        for i in 0..n {
            last_content_left.push(cur_content.clone());
            prev_det_left.push(cur_det);
            if let Some(a) = article_index(&words[i]) {
                cur_det = a;
            } else if is_content_token(&words[i]) {
                cur_content = words[i].clone();
            }
        }

        // Backward O(L) recurrent pass for right-side clausal agreement register (strictly > i+1, surface words only)
        let mut next_agree_right: Vec<String> = vec!["<eos>".to_string(); n];
        let mut nearest_agree: Option<usize> = None;
        for i in (0..n).rev() {
            if i + 2 < n && is_agree_candidate(&words[i + 2]) {
                nearest_agree = Some(i + 2);
            }
            if let Some(j) = nearest_agree {
                if j >= i + 2 && j <= i + 10 {
                    next_agree_right[i] = words[j].clone();
                } else if j > i + 10 {
                    nearest_agree = None;
                }
            }
        }

        let cur_sent_idx = audit.sentences;
        doc_episodic[doc_id].evict_stale(cur_sent_idx);

        // Collect samples from this sentence reading episodic cache ONLY from EARLIER sentences
        let mut new_ep_pairs: Vec<(String, u8)> = Vec::new();
        for i in 0..n {
            if let Some(lbl) = article_index(&words[i]) {
                if i + 1 < n {
                    new_ep_pairs.push((words[i + 1].clone(), lbl));
                }
                if tags[i] == "DET" {
                    let prev2 = if i >= 2 { words[i - 2].clone() } else { "<bos>".to_string() };
                    let prev1 = if i >= 1 { words[i - 1].clone() } else { "<bos>".to_string() };
                    let word = if i + 1 < n { words[i + 1].clone() } else { "<eos>".to_string() };
                    let nxt1 = if i + 2 < n { words[i + 2].clone() } else { "<eos>".to_string() };
                    let nxt2 = if i + 3 < n { words[i + 3].clone() } else { "<eos>".to_string() };
                    let ep_counts = doc_episodic[doc_id].get(&word);
                    let has_ep = ep_counts.iter().sum::<u32>() > 0;
                    if has_ep {
                        audit.episodic_hits += 1;
                    }
                    samples.push(Sample04 {
                        prev2,
                        prev1,
                        word: word.clone(),
                        nxt1,
                        nxt2,
                        last_content_left: last_content_left[i].clone(),
                        next_agree_right: next_agree_right[i].clone(),
                        prev_det_left: prev_det_left[i],
                        ep_word_counts: ep_counts,
                        label: lbl,
                        doc_id,
                        sent_id: sid_str.clone(),
                        item_id: format!("{}:{}", sid_str, i + 1),
                        has_episodic: has_ep,
                    });
                }
            }
        }
        // Update episodic document memory AFTER finishing the entire sentence (strictly causal, surface-only!)
        for (w, lbl) in new_ep_pairs {
            doc_episodic[doc_id].record(cur_sent_idx, &w, lbl);
        }
    }

    let docs: Vec<DocText> = doc_names
        .iter()
        .zip(doc_bytes_map.into_iter())
        .enumerate()
        .map(|(id, (dn, bytes))| DocText {
            doc_id: id,
            doc_name: dn.clone(),
            bytes,
        })
        .collect();

    audit.groups = doc_names.len();
    audit.samples = samples.len();

    Ok(SplitData {
        name: name.to_string(),
        samples,
        seen,
        docs,
        doc_names,
        audit,
    })
}
