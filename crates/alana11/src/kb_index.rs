//! Pure-Integer Bounded O(1) Inverted + Entity Knowledge Index (`0 FLOPs`)
//! with hard compile-time posting cap (`MAX_POSTINGS = 64`), query-term cap (`MAX_QUERY_TERMS = 12`),
//! integer IDF-weighted BM25 scoring, and binary cold-shard serialization (`kb.alana11`).
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::text::{extract_content_stems_and_bigrams, int_log2_bucket, TokenInfo};

pub const MAX_QUERY_TERMS: usize = 12;
pub const MAX_POSTINGS: usize = 64;
pub const MAX_BIGRAMS: usize = 8;
pub const MAX_TOP_K: usize = 3;
pub const MAX_SECTIONS: usize = 4;

pub const SECTION_NAMES: [&str; MAX_SECTIONS] = [
    "Definición",
    "Mecanismo",
    "Ejemplo",
    "Contraste",
];

pub const FIELD_TITLE: u8 = 1 << 0;
pub const FIELD_DEF: u8 = 1 << 1;
pub const FIELD_MECH: u8 = 1 << 2;
pub const FIELD_EXAMPLE: u8 = 1 << 3;
pub const FIELD_CONTRAST: u8 = 1 << 4;
pub const FIELD_DOMAIN: u8 = 1 << 5;

const SHARD_MAGIC: &[u8; 8] = b"ALN11KB\0";
const SHARD_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct KbDocument {
    pub doc_id: u32,
    pub title: String,
    pub domain: String,
    pub source: String,
    pub sections: [String; MAX_SECTIONS],
    pub doc_len_tokens: u32,
    pub title_hashes: Vec<u64>,
    /// Sorted, deduplicated content stem hashes for O(log D) exact presence checks.
    pub all_hashes: Vec<u64>,
}

impl KbDocument {
    #[inline]
    pub fn has_stem(&self, h: u64) -> bool {
        self.all_hashes.binary_search(&h).is_ok()
    }

    #[inline]
    pub fn has_title_stem(&self, h: u64) -> bool {
        self.title_hashes.contains(&h)
    }

    pub fn full_text_contains_exact(&self, sec_idx: usize, start: usize, end: usize, span: &str) -> bool {
        if sec_idx >= MAX_SECTIONS {
            return false;
        }
        let sec = &self.sections[sec_idx];
        if start <= end && end <= sec.len() && sec.is_char_boundary(start) && sec.is_char_boundary(end) {
            &sec[start..end] == span
        } else {
            false
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Posting {
    pub doc_id: u32,
    pub tf: u16,
    pub field_mask: u8,
}

#[derive(Clone, Debug)]
pub struct PostingList {
    /// True document frequency across the full KB (for pure-integer IDF).
    pub df: u32,
    /// Strictly capped to `<= MAX_POSTINGS = 64` for guaranteed O(1) retrieval!
    pub postings: Vec<Posting>,
}

#[derive(Clone, Debug)]
pub struct CandidateHit {
    pub doc_id: u32,
    pub score: u32,
    pub margin_over_next: u32,
    pub matched_terms: u32,
    pub total_terms: u32,
    pub coverage_pct: u32,
    pub weighted_coverage_pct: u32,
    pub title_matched_terms: u32,
    pub title_total_terms: u32,
    pub unmatched_oov_terms: u32,
    pub unmatched_mid_caps: u32,
    pub bigram_hits: u32,
}

#[derive(Clone, Debug)]
pub struct RetrievalResult {
    pub hits: Vec<CandidateHit>,
    pub query_terms_used: usize,
    pub query_bigrams_used: usize,
    pub postings_scanned: u64,
    pub ops_count: u64,
    pub flops: u64, // Strictly 0!
}

#[derive(Clone, Debug)]
pub struct KnowledgeIndex {
    pub docs: Vec<KbDocument>,
    pub avg_doc_len: u32,
    pub unigram_index: HashMap<u64, PostingList>,
    pub bigram_index: HashMap<u64, PostingList>,
}

impl KnowledgeIndex {
    /// Build bounded O(1) pure-integer inverted index from frozen `kb_es.tsv`.
    pub fn build_from_tsv(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading KB TSV {}: {}", path.display(), e))?;
        let mut docs = Vec::new();
        for (line_no, line) in raw.lines().enumerate() {
            if line_no == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 8 {
                return Err(format!("Malformed TSV row {} (expected 8 cols, got {})", line_no + 1, cols.len()));
            }
            let doc_id: u32 = cols[0]
                .parse()
                .map_err(|_| format!("Invalid doc_id at line {}", line_no + 1))?;
            let title = cols[1].to_string();
            let domain = cols[2].to_string();
            let source = cols[3].to_string();
            let sections = [
                cols[4].to_string(),
                cols[5].to_string(),
                cols[6].to_string(),
                cols[7].to_string(),
            ];
            docs.push(KbDocument {
                doc_id,
                title,
                domain,
                source,
                sections,
                doc_len_tokens: 0,
                title_hashes: Vec::new(),
                all_hashes: Vec::new(),
            });
        }
        Ok(Self::build_from_docs(docs))
    }

    /// Build bounded O(1) index from an in-memory slice of documents (also used for O(1) scaling probes).
    pub fn build_from_docs(mut docs: Vec<KbDocument>) -> Self {
        let mut raw_uni: HashMap<u64, Vec<Posting>> = HashMap::new();
        let mut raw_bi: HashMap<u64, Vec<Posting>> = HashMap::new();
        let mut total_tokens: u64 = 0;

        for (idx, doc) in docs.iter_mut().enumerate() {
            // Re-assign dense local doc_id = idx for O(1) array indexing
            doc.doc_id = idx as u32;
            let mut term_acc: HashMap<u64, (u16, u8)> = HashMap::new();
            let mut bi_acc: HashMap<u64, (u16, u8)> = HashMap::new();
            let mut doc_tok_count: u32 = 0;

            let mut add_field = |text: &str, fbit: u8, weight_tf: u16| -> Vec<u64> {
                let (toks, bis) = extract_content_stems_and_bigrams(text);
                doc_tok_count += toks.len() as u32;
                let mut hashes = Vec::with_capacity(toks.len());
                for t in &toks {
                    hashes.push(t.hash);
                    let entry = term_acc.entry(t.hash).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(weight_tf);
                    entry.1 |= fbit;
                }
                for &bh in &bis {
                    let entry = bi_acc.entry(bh).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(weight_tf);
                    entry.1 |= fbit;
                }
                hashes
            };

            let mut title_h = add_field(&doc.title, FIELD_TITLE, 2);
            title_h.sort_unstable();
            title_h.dedup();
            doc.title_hashes = title_h;

            let _ = add_field(&doc.domain, FIELD_DOMAIN, 1);
            let _ = add_field(&doc.sections[0], FIELD_DEF, 1);
            let _ = add_field(&doc.sections[1], FIELD_MECH, 1);
            let _ = add_field(&doc.sections[2], FIELD_EXAMPLE, 1);
            let _ = add_field(&doc.sections[3], FIELD_CONTRAST, 1);

            doc.doc_len_tokens = doc_tok_count.max(1);
            total_tokens += doc.doc_len_tokens as u64;

            let mut all_h: Vec<u64> = term_acc.keys().copied().collect();
            all_h.sort_unstable();
            doc.all_hashes = all_h;

            for (th, (tf, fmask)) in term_acc {
                raw_uni.entry(th).or_default().push(Posting {
                    doc_id: doc.doc_id,
                    tf,
                    field_mask: fmask,
                });
            }
            for (bh, (tf, fmask)) in bi_acc {
                raw_bi.entry(bh).or_default().push(Posting {
                    doc_id: doc.doc_id,
                    tf,
                    field_mask: fmask,
                });
            }
        }

        let avg_doc_len = if docs.is_empty() {
            1
        } else {
            ((total_tokens / docs.len() as u64) as u32).max(1)
        };

        // Enforce compile-time hard posting cap `MAX_POSTINGS = 64`!
        // Sort postings by (title match DESC, tf DESC, doc_id ASC) before truncating.
        let mut unigram_index = HashMap::with_capacity(raw_uni.len());
        for (th, mut plist) in raw_uni {
            let df = plist.len() as u32;
            plist.sort_unstable_by(|a, b| {
                let ta = (a.field_mask & FIELD_TITLE) != 0;
                let tb = (b.field_mask & FIELD_TITLE) != 0;
                tb.cmp(&ta)
                    .then_with(|| b.tf.cmp(&a.tf))
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            plist.truncate(MAX_POSTINGS);
            unigram_index.insert(th, PostingList { df, postings: plist });
        }

        let mut bigram_index = HashMap::with_capacity(raw_bi.len());
        for (bh, mut plist) in raw_bi {
            let df = plist.len() as u32;
            plist.sort_unstable_by(|a, b| {
                let ta = (a.field_mask & FIELD_TITLE) != 0;
                let tb = (b.field_mask & FIELD_TITLE) != 0;
                tb.cmp(&ta)
                    .then_with(|| b.tf.cmp(&a.tf))
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            plist.truncate(MAX_POSTINGS);
            bigram_index.insert(bh, PostingList { df, postings: plist });
        }

        KnowledgeIndex {
            docs,
            avg_doc_len,
            unigram_index,
            bigram_index,
        }
    }

    /// Pure-integer IDF approximation using floor(log2) bucketing (0 FLOPs!).
    #[inline(always)]
    pub fn idf_int(&self, df: u32) -> u32 {
        let n = (self.docs.len() as u32).max(1);
        let ratio = (n.saturating_mul(4)) / (df.saturating_add(1));
        (int_log2_bucket(ratio) + 1) * 16
    }

    /// Strictly O(1) bounded pure-integer BM25 retrieval (`<= 12` terms, `<= 64` postings/term, `0 FLOPs`).
    pub fn search(&self, query: &str, preferred_field_bit: u8) -> RetrievalResult {
        let (raw_content, raw_bigrams) = extract_content_stems_and_bigrams(query);

        // Deduplicate content terms preserving order, prioritizing rarer/OOV terms if query > MAX_QUERY_TERMS
        let mut uniq_terms: Vec<TokenInfo> = Vec::new();
        for tok in raw_content {
            if !uniq_terms.iter().any(|u| u.hash == tok.hash) {
                uniq_terms.push(tok);
            }
        }
        if uniq_terms.len() > MAX_QUERY_TERMS {
            // Keep highest-IDF terms (smallest df first) up to MAX_QUERY_TERMS = 12
            uniq_terms.sort_by_key(|t| {
                self.unigram_index
                    .get(&t.hash)
                    .map(|p| p.df)
                    .unwrap_or(0)
            });
            uniq_terms.truncate(MAX_QUERY_TERMS);
        }

        let mut uniq_bigrams: Vec<u64> = Vec::new();
        for bh in raw_bigrams {
            if !uniq_bigrams.contains(&bh) {
                uniq_bigrams.push(bh);
                if uniq_bigrams.len() >= MAX_BIGRAMS {
                    break;
                }
            }
        }

        let mut scores: HashMap<u32, u32> = HashMap::new();
        let mut bi_hits: HashMap<u32, u32> = HashMap::new();
        let mut postings_scanned: u64 = 0;
        let mut ops_count: u64 = 0;

        // 1. Bounded unigram posting scan (<= 12 * 64 = 768 postings)
        for tok in &uniq_terms {
            ops_count += 1;
            if let Some(plist) = self.unigram_index.get(&tok.hash) {
                let idf = self.idf_int(plist.df);
                let cap = plist.postings.len().min(MAX_POSTINGS);
                for p in &plist.postings[..cap] {
                    postings_scanned += 1;
                    ops_count += 1;
                    let doc = &self.docs[p.doc_id as usize];
                    let len_norm = (doc.doc_len_tokens / self.avg_doc_len.max(1)).min(3);
                    let tf = p.tf as u32;
                    let tf_sat = (tf.saturating_mul(32)) / (tf + 1 + len_norm);
                    let mut contrib = (idf.saturating_mul(tf_sat)) / 8;
                    if (p.field_mask & FIELD_TITLE) != 0 {
                        contrib = contrib.saturating_add(idf.saturating_mul(2) + 48);
                    }
                    if (p.field_mask & FIELD_DOMAIN) != 0 {
                        contrib = contrib.saturating_add(12);
                    }
                    if preferred_field_bit != 0 && (p.field_mask & preferred_field_bit) != 0 {
                        contrib = contrib.saturating_add(16);
                    }
                    let e = scores.entry(p.doc_id).or_insert(0);
                    *e = e.saturating_add(contrib);
                }
            }
        }

        // 2. Bounded bigram posting scan (<= 8 * 64 = 512 postings)
        for &bh in &uniq_bigrams {
            ops_count += 1;
            if let Some(plist) = self.bigram_index.get(&bh) {
                let idf = self.idf_int(plist.df);
                let cap = plist.postings.len().min(MAX_POSTINGS);
                for p in &plist.postings[..cap] {
                    postings_scanned += 1;
                    ops_count += 1;
                    let bonus = if (p.field_mask & FIELD_TITLE) != 0 {
                        idf.saturating_mul(2) + 96
                    } else {
                        idf + 28
                    };
                    let e = scores.entry(p.doc_id).or_insert(0);
                    *e = e.saturating_add(bonus);
                    *bi_hits.entry(p.doc_id).or_insert(0) += 1;
                }
            }
        }

        // Compute query IDF weights once for weighted coverage scoring
        let mut term_weights: Vec<(u64, u32, bool, bool)> = Vec::with_capacity(uniq_terms.len());
        let mut total_weight: u32 = 0;
        for tok in &uniq_terms {
            let (df, is_oov) = match self.unigram_index.get(&tok.hash) {
                Some(pl) => (pl.df, false),
                None => (0, true),
            };
            let w = self.idf_int(df);
            total_weight = total_weight.saturating_add(w);
            term_weights.push((tok.hash, w, is_oov, tok.is_capitalized_mid));
        }

        // Apply exact title-coverage boost & select top-K candidates
        let mut ranked: Vec<(u32, u32, CandidateHit)> = Vec::with_capacity(scores.len());
        for (doc_id, raw_score) in scores {
            let doc = &self.docs[doc_id as usize];
            let mut matched_terms = 0u32;
            let mut matched_weight = 0u32;
            let mut unmatched_oov = 0u32;
            let mut unmatched_caps = 0u32;

            for &(th, w, is_oov, is_cap) in &term_weights {
                ops_count += 1;
                if doc.has_stem(th) {
                    matched_terms += 1;
                    matched_weight = matched_weight.saturating_add(w);
                } else {
                    if is_oov {
                        unmatched_oov += 1;
                    }
                    if is_cap {
                        unmatched_caps += 1;
                    }
                }
            }

            let title_total = doc.title_hashes.len() as u32;
            let mut title_matched = 0u32;
            let mut title_idf_sum = 0u32;
            let mut title_in_subject = false;
            for &th in &doc.title_hashes {
                let t_df = self.unigram_index.get(&th).map(|p| p.df).unwrap_or(1);
                title_idf_sum = title_idf_sum.saturating_add(self.idf_int(t_df));
                if let Some(pos) = uniq_terms.iter().position(|u| u.hash == th) {
                    title_matched += 1;
                    if pos < 2 {
                        title_in_subject = true;
                    }
                }
            }

            let mut final_score = raw_score;
            if title_total > 0 && title_matched == title_total {
                // Scale full-title bonus by average IDF of title stems + subject-position boost (0 FLOPs)
                let avg_title_idf = title_idf_sum / title_total;
                final_score = final_score.saturating_add(avg_title_idf.saturating_mul(2) + 80);
                if title_in_subject {
                    final_score = final_score.saturating_add(72);
                }
            } else if title_total >= 2 && title_matched > 0 {
                final_score = final_score.saturating_add((title_matched * 90) / title_total);
            }

            let total_t = uniq_terms.len() as u32;
            let cov_pct = if total_t == 0 {
                0
            } else {
                (matched_terms * 100) / total_t
            };
            let wcov_pct = if total_weight == 0 {
                0
            } else {
                (matched_weight * 100) / total_weight
            };

            // Boost multi-term coverage slightly so docs matching 100% of query concepts beat single-term hits
            final_score = final_score.saturating_add(wcov_pct * 2);

            let hit = CandidateHit {
                doc_id,
                score: final_score,
                margin_over_next: 0,
                matched_terms,
                total_terms: total_t,
                coverage_pct: cov_pct,
                weighted_coverage_pct: wcov_pct,
                title_matched_terms: title_matched,
                title_total_terms: title_total,
                unmatched_oov_terms: unmatched_oov,
                unmatched_mid_caps: unmatched_caps,
                bigram_hits: *bi_hits.get(&doc_id).unwrap_or(&0),
            };
            ranked.push((final_score, doc_id, hit));
        }

        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(MAX_TOP_K);

        let mut hits: Vec<CandidateHit> = ranked.into_iter().map(|(_, _, h)| h).collect();
        for i in 0..hits.len() {
            let next_score = if i + 1 < hits.len() { hits[i + 1].score } else { 0 };
            hits[i].margin_over_next = hits[i].score.saturating_sub(next_score);
        }

        RetrievalResult {
            hits,
            query_terms_used: uniq_terms.len(),
            query_bigrams_used: uniq_bigrams.len(),
            postings_scanned,
            ops_count,
            flops: 0,
        }
    }

    /// Save binary cold shard (`kb.alana11`) for instant loading with minimal RAM.
    pub fn save_binary(&self, path: &Path) -> Result<u64, String> {
        let file = File::create(path)
            .map_err(|e| format!("Failed creating shard {}: {}", path.display(), e))?;
        let mut w = BufWriter::new(file);

        let write_u32 = |w: &mut BufWriter<File>, v: u32| -> std::io::Result<()> {
            w.write_all(&v.to_le_bytes())
        };
        let write_u64 = |w: &mut BufWriter<File>, v: u64| -> std::io::Result<()> {
            w.write_all(&v.to_le_bytes())
        };
        let write_str = |w: &mut BufWriter<File>, s: &str| -> std::io::Result<()> {
            let b = s.as_bytes();
            w.write_all(&(b.len() as u32).to_le_bytes())?;
            w.write_all(b)
        };

        let res: std::io::Result<()> = (|| {
            w.write_all(SHARD_MAGIC)?;
            write_u32(&mut w, SHARD_VERSION)?;
            write_u32(&mut w, self.docs.len() as u32)?;
            write_u32(&mut w, self.avg_doc_len)?;

            for doc in &self.docs {
                write_u32(&mut w, doc.doc_id)?;
                write_str(&mut w, &doc.title)?;
                write_str(&mut w, &doc.domain)?;
                write_str(&mut w, &doc.source)?;
                for sec in &doc.sections {
                    write_str(&mut w, sec)?;
                }
                write_u32(&mut w, doc.doc_len_tokens)?;
                write_u32(&mut w, doc.title_hashes.len() as u32)?;
                for &h in &doc.title_hashes {
                    write_u64(&mut w, h)?;
                }
                write_u32(&mut w, doc.all_hashes.len() as u32)?;
                for &h in &doc.all_hashes {
                    write_u64(&mut w, h)?;
                }
            }

            // Deterministic ordering of posting maps for bit-exact reproducible shard files!
            let mut uni_keys: Vec<u64> = self.unigram_index.keys().copied().collect();
            uni_keys.sort_unstable();
            write_u32(&mut w, uni_keys.len() as u32)?;
            for k in uni_keys {
                let pl = &self.unigram_index[&k];
                write_u64(&mut w, k)?;
                write_u32(&mut w, pl.df)?;
                let cap = pl.postings.len().min(MAX_POSTINGS);
                w.write_all(&(cap as u16).to_le_bytes())?;
                for p in &pl.postings[..cap] {
                    write_u32(&mut w, p.doc_id)?;
                    w.write_all(&p.tf.to_le_bytes())?;
                    w.write_all(&[p.field_mask])?;
                }
            }

            let mut bi_keys: Vec<u64> = self.bigram_index.keys().copied().collect();
            bi_keys.sort_unstable();
            write_u32(&mut w, bi_keys.len() as u32)?;
            for k in bi_keys {
                let pl = &self.bigram_index[&k];
                write_u64(&mut w, k)?;
                write_u32(&mut w, pl.df)?;
                let cap = pl.postings.len().min(MAX_POSTINGS);
                w.write_all(&(cap as u16).to_le_bytes())?;
                for p in &pl.postings[..cap] {
                    write_u32(&mut w, p.doc_id)?;
                    w.write_all(&p.tf.to_le_bytes())?;
                    w.write_all(&[p.field_mask])?;
                }
            }

            w.flush()
        })();

        res.map_err(|e| format!("Failed writing shard {}: {}", path.display(), e))?;
        let meta = fs::metadata(path).map_err(|e| e.to_string())?;
        Ok(meta.len())
    }

    /// Load binary cold shard (`kb.alana11`) in a single linear pass.
    pub fn load_binary(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed opening shard {}: {}", path.display(), e))?;
        let mut r = BufReader::new(file);

        let read_u16 = |r: &mut BufReader<File>| -> std::io::Result<u16> {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(u16::from_le_bytes(b))
        };
        let read_u32 = |r: &mut BufReader<File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |r: &mut BufReader<File>| -> std::io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let read_str = |r: &mut BufReader<File>| -> std::io::Result<String> {
            let len = read_u32(r)? as usize;
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf)?;
            String::from_utf8(buf)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        };

        let res: std::io::Result<Self> = (|| {
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic)?;
            if &magic != SHARD_MAGIC {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Invalid ALN11KB magic",
                ));
            }
            let ver = read_u32(&mut r)?;
            if ver != SHARD_VERSION {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Unsupported ALN11KB version",
                ));
            }
            let n_docs = read_u32(&mut r)? as usize;
            let avg_doc_len = read_u32(&mut r)?;

            let mut docs = Vec::with_capacity(n_docs);
            for _ in 0..n_docs {
                let doc_id = read_u32(&mut r)?;
                let title = read_str(&mut r)?;
                let domain = read_str(&mut r)?;
                let source = read_str(&mut r)?;
                let s0 = read_str(&mut r)?;
                let s1 = read_str(&mut r)?;
                let s2 = read_str(&mut r)?;
                let s3 = read_str(&mut r)?;
                let doc_len_tokens = read_u32(&mut r)?;
                let n_th = read_u32(&mut r)? as usize;
                let mut title_hashes = Vec::with_capacity(n_th);
                for _ in 0..n_th {
                    title_hashes.push(read_u64(&mut r)?);
                }
                let n_ah = read_u32(&mut r)? as usize;
                let mut all_hashes = Vec::with_capacity(n_ah);
                for _ in 0..n_ah {
                    all_hashes.push(read_u64(&mut r)?);
                }
                docs.push(KbDocument {
                    doc_id,
                    title,
                    domain,
                    source,
                    sections: [s0, s1, s2, s3],
                    doc_len_tokens,
                    title_hashes,
                    all_hashes,
                });
            }

            let n_uni = read_u32(&mut r)? as usize;
            let mut unigram_index = HashMap::with_capacity(n_uni);
            for _ in 0..n_uni {
                let k = read_u64(&mut r)?;
                let df = read_u32(&mut r)?;
                let n_p = (read_u16(&mut r)? as usize).min(MAX_POSTINGS);
                let mut postings = Vec::with_capacity(n_p);
                for _ in 0..n_p {
                    let doc_id = read_u32(&mut r)?;
                    let tf = read_u16(&mut r)?;
                    let mut fm = [0u8; 1];
                    r.read_exact(&mut fm)?;
                    postings.push(Posting {
                        doc_id,
                        tf,
                        field_mask: fm[0],
                    });
                }
                unigram_index.insert(k, PostingList { df, postings });
            }

            let n_bi = read_u32(&mut r)? as usize;
            let mut bigram_index = HashMap::with_capacity(n_bi);
            for _ in 0..n_bi {
                let k = read_u64(&mut r)?;
                let df = read_u32(&mut r)?;
                let n_p = (read_u16(&mut r)? as usize).min(MAX_POSTINGS);
                let mut postings = Vec::with_capacity(n_p);
                for _ in 0..n_p {
                    let doc_id = read_u32(&mut r)?;
                    let tf = read_u16(&mut r)?;
                    let mut fm = [0u8; 1];
                    r.read_exact(&mut fm)?;
                    postings.push(Posting {
                        doc_id,
                        tf,
                        field_mask: fm[0],
                    });
                }
                bigram_index.insert(k, PostingList { df, postings });
            }

            Ok(KnowledgeIndex {
                docs,
                avg_doc_len,
                unigram_index,
                bigram_index,
            })
        })();

        res.map_err(|e| format!("Failed reading shard {}: {}", path.display(), e))
    }

    /// Estimate heap RAM used by the loaded index in bytes (pure integer accounting).
    pub fn approx_ram_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        for d in &self.docs {
            total += std::mem::size_of::<KbDocument>()
                + d.title.capacity()
                + d.domain.capacity()
                + d.source.capacity()
                + d.sections.iter().map(|s| s.capacity()).sum::<usize>()
                + d.title_hashes.capacity() * 8
                + d.all_hashes.capacity() * 8;
        }
        for pl in self.unigram_index.values() {
            total += 32 + pl.postings.capacity() * std::mem::size_of::<Posting>();
        }
        for pl in self.bigram_index.values() {
            total += 32 + pl.postings.capacity() * std::mem::size_of::<Posting>();
        }
        total
    }
}
