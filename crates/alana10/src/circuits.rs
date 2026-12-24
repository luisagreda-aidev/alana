//! Pure-integer discrete weightless oblivious circuits (`0 FLOPs` inference)
//! and 2,000-replicate story-clustered paired bootstraps with 95% CIs.
use std::thread;

use crate::hash_sha::{FastMap, Rng64};

pub const UNIT: u64 = 1_000_000;

#[inline(always)]
pub fn leaf_prob_int(pos: u32, tot: u32) -> u32 {
    ((((pos as u64 + 1) * UNIT) / (tot as u64 + 2)).clamp(1, UNIT - 1)) as u32
}

#[derive(Clone, Debug)]
pub struct ObliviousTree {
    pub feats: Vec<u16>,
    pub cuts: Vec<u8>,
    pub leaves: Vec<u32>,
}

impl ObliviousTree {
    #[inline(always)]
    pub fn fire(&self, row: &[u8]) -> u64 {
        let mut idx: usize = 0;
        for d in 0..self.feats.len() {
            let f = self.feats[d] as usize;
            let bit = (row[f] > self.cuts[d]) as usize;
            idx = (idx << 1) | bit;
        }
        self.leaves[idx] as u64
    }
}

#[inline]
fn xlog2x(x: f64) -> f64 {
    if x <= 0.0 { 0.0 } else { x * x.log2() }
}

#[inline]
fn scaled_entropy(pos: u32, tot: u32) -> f64 {
    if tot == 0 || pos == 0 || pos == tot {
        return 0.0;
    }
    let t = tot as f64;
    let p = pos as f64;
    let n = (tot - pos) as f64;
    xlog2x(t) - xlog2x(p) - xlog2x(n)
}

pub fn fit_oblivious_tree(
    x: &[u8],
    y: &[u8],
    n_rows: usize,
    n_feats: usize,
    group_size: usize,
    depth: usize,
    min_leaf: usize,
    max_features: usize,
    seed: u64,
) -> ObliviousTree {
    let mut rng = Rng64::new(seed);
    let n_groups = n_rows / group_size;
    let mut idx = Vec::with_capacity(n_rows);
    for _ in 0..n_groups {
        let g = rng.gen_range(n_groups);
        for k in 0..group_size {
            idx.push((g * group_size + k) as u32);
        }
    }
    let mut bucket_id = vec![0u16; idx.len()];
    let mut feats_out = Vec::with_capacity(depth);
    let mut cuts_out = Vec::with_capacity(depth);
    let mut feat_pool: Vec<usize> = (0..n_feats).collect();

    for d in 0..depth {
        let nb = 1usize << d;
        let mut b_tot = vec![0u32; nb];
        let mut b_pos = vec![0u32; nb];
        for (i, &r) in idx.iter().enumerate() {
            let b = bucket_id[i] as usize;
            b_tot[b] += 1;
            b_pos[b] += y[r as usize] as u32;
        }
        let parent_h: f64 = (0..nb).map(|b| scaled_entropy(b_pos[b], b_tot[b])).sum();
        let mut best_gain = -1.0f64;
        let mut best_f = 0usize;
        let mut best_c = 0u8;
        let k_f = max_features.min(n_feats);
        let mut cnt = vec![0u32; nb * 256];
        let mut pcnt = vec![0u32; nb * 256];
        let mut lt = vec![0u32; nb];
        let mut lp = vec![0u32; nb];
        let mut active_vals: Vec<u8> = Vec::with_capacity(64);

        for i in 0..k_f {
            let j = i + rng.gen_range(n_feats - i);
            feat_pool.swap(i, j);
            let f = feat_pool[i];
            cnt.fill(0);
            pcnt.fill(0);
            let mut seen_bits = [0u64; 4];
            for (pos_i, &r) in idx.iter().enumerate() {
                let v = x[r as usize * n_feats + f];
                seen_bits[(v >> 6) as usize] |= 1u64 << (v & 63);
                let off = (bucket_id[pos_i] as usize) * 256 + (v as usize);
                cnt[off] += 1;
                pcnt[off] += y[r as usize] as u32;
            }
            active_vals.clear();
            for word_i in 0..4 {
                let mut w = seen_bits[word_i];
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    active_vals.push(((word_i << 6) | tz) as u8);
                    w &= w - 1;
                }
            }
            if active_vals.len() <= 1 {
                continue;
            }
            lt.fill(0);
            lp.fill(0);
            for &c in &active_vals[..active_vals.len() - 1] {
                for b in 0..nb {
                    let off = b * 256 + c as usize;
                    lt[b] += cnt[off];
                    lp[b] += pcnt[off];
                }
                let mut child_h = 0.0f64;
                let mut valid_any = false;
                for b in 0..nb {
                    let rt = b_tot[b] - lt[b];
                    if (lt[b] as usize) >= min_leaf && (rt as usize) >= min_leaf {
                        valid_any = true;
                        child_h += scaled_entropy(lp[b], lt[b]) + scaled_entropy(b_pos[b] - lp[b], rt);
                    } else {
                        child_h += scaled_entropy(b_pos[b], b_tot[b]);
                    }
                }
                if valid_any {
                    let gain = parent_h - child_h;
                    if gain > best_gain {
                        best_gain = gain;
                        best_f = f;
                        best_c = c;
                    }
                }
            }
        }
        feats_out.push(best_f as u16);
        cuts_out.push(best_c);
        for (i, &r) in idx.iter().enumerate() {
            let bit = (x[r as usize * n_feats + best_f] > best_c) as u16;
            bucket_id[i] = (bucket_id[i] << 1) | bit;
        }
    }

    let n_leaves = 1usize << depth;
    let mut leaf_cnt = vec![(0u32, 0u32); n_leaves];
    for (i, &r) in idx.iter().enumerate() {
        let b = bucket_id[i] as usize;
        leaf_cnt[b].0 += y[r as usize] as u32;
        leaf_cnt[b].1 += 1;
    }
    let leaves: Vec<u32> = leaf_cnt.into_iter().map(|(p, t)| leaf_prob_int(p, t)).collect();
    ObliviousTree { feats: feats_out, cuts: cuts_out, leaves }
}

pub fn train_oblivious_forest(
    x: &[u8],
    y: &[u8],
    n_rows: usize,
    n_feats: usize,
    group_size: usize,
    n_trees: usize,
    depth: usize,
    min_leaf: usize,
    max_features: usize,
    seed_base: u64,
) -> Vec<ObliviousTree> {
    if n_rows == 0 {
        return Vec::new();
    }
    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(n_trees.max(1));
    let mut all_trees: Vec<Option<ObliviousTree>> = (0..n_trees).map(|_| None).collect();
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                let mut t = w;
                while t < n_trees {
                    let tree = fit_oblivious_tree(
                        x, y, n_rows, n_feats, group_size,
                        depth, min_leaf, max_features, seed_base + t as u64,
                    );
                    local.push((t, tree));
                    t += workers;
                }
                local
            }));
        }
        for h in handles {
            for (t, tree) in h.join().unwrap() {
                all_trees[t] = Some(tree);
            }
        }
    });
    all_trees.into_iter().map(|t| t.unwrap()).collect()
}

#[inline(always)]
pub fn forest_score_int(trees: &[ObliviousTree], row: &[u8]) -> u64 {
    if trees.is_empty() {
        return UNIT / 2;
    }
    let mut sum = 0u64;
    for t in trees {
        sum += t.fire(row);
    }
    sum / (trees.len() as u64)
}

#[derive(Clone, Debug)]
pub struct SingleBootCI {
    pub point_pct: f64,
    pub ci_lo_pct: f64,
    pub ci_hi_pct: f64,
}

#[derive(Clone, Debug)]
pub struct PairedBootCI {
    pub diff_pct: f64,
    pub ci_lo_pct: f64,
    pub ci_hi_pct: f64,
    pub p_a_better: f64,
}

pub fn cluster_bootstrap_single(
    ok: &[bool],
    clusters: &[usize],
    replicates: usize,
    seed: u64,
) -> SingleBootCI {
    let mut by_c: FastMap<usize, Vec<usize>> = FastMap::default();
    for (i, &c) in clusters.iter().enumerate() {
        by_c.entry(c).or_default().push(i);
    }
    let mut clist: Vec<Vec<usize>> = by_c.into_values().collect();
    clist.sort_by_key(|v| v[0]);
    let m = clist.len().max(1);
    let n = ok.len().max(1) as f64;
    let point = ok.iter().filter(|&&x| x).count() as f64 / n * 100.0;
    let mut rng = Rng64::new(seed);
    let mut vals = Vec::with_capacity(replicates);
    for _ in 0..replicates {
        let mut tot = 0usize;
        let mut s = 0usize;
        for _ in 0..m {
            let c = rng.gen_range(m);
            for &ix in &clist[c] {
                tot += 1;
                if ok[ix] { s += 1; }
            }
        }
        vals.push(s as f64 / (tot.max(1) as f64) * 100.0);
    }
    vals.sort_by(|x, y| x.partial_cmp(y).unwrap());
    SingleBootCI {
        point_pct: point,
        ci_lo_pct: vals[(replicates as f64 * 0.025) as usize],
        ci_hi_pct: vals[((replicates as f64 * 0.975) as usize).min(replicates - 1)],
    }
}

/// Story-clustered paired bootstrap comparing system A minus system B (positive = A > B).
pub fn cluster_bootstrap_paired(
    ok_a: &[bool],
    ok_b: &[bool],
    clusters: &[usize],
    replicates: usize,
    seed: u64,
) -> PairedBootCI {
    let len = ok_a.len().min(ok_b.len());
    let mut by_c: FastMap<usize, Vec<usize>> = FastMap::default();
    for (i, &c) in clusters.iter().take(len).enumerate() {
        by_c.entry(c).or_default().push(i);
    }
    let mut clist: Vec<Vec<usize>> = by_c.into_values().collect();
    clist.sort_by_key(|v| v[0]);
    let m = clist.len().max(1);
    let n = len.max(1) as f64;
    let pa = ok_a.iter().take(len).filter(|&&x| x).count() as f64 / n * 100.0;
    let pb = ok_b.iter().take(len).filter(|&&x| x).count() as f64 / n * 100.0;
    let diff = pa - pb;

    let mut rng = Rng64::new(seed);
    let mut diffs = Vec::with_capacity(replicates);
    let mut better = 0usize;
    for _ in 0..replicates {
        let mut tot = 0usize;
        let mut sa = 0usize;
        let mut sb = 0usize;
        for _ in 0..m {
            let c = rng.gen_range(m);
            for &ix in &clist[c] {
                tot += 1;
                if ok_a[ix] { sa += 1; }
                if ok_b[ix] { sb += 1; }
            }
        }
        let d = (sa as f64 - sb as f64) / (tot.max(1) as f64) * 100.0;
        if d > 0.0 {
            better += 1;
        }
        diffs.push(d);
    }
    diffs.sort_by(|x, y| x.partial_cmp(y).unwrap());
    PairedBootCI {
        diff_pct: diff,
        ci_lo_pct: diffs[(replicates as f64 * 0.025) as usize],
        ci_hi_pct: diffs[((replicates as f64 * 0.975) as usize).min(replicates - 1)],
        p_a_better: better as f64 / (replicates.max(1) as f64),
    }
}
