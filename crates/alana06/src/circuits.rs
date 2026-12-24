//! Pure-integer discrete weightless circuits (Classic & branchless Oblivious),
//! binary serialization for .alana format, and multi-threaded training (native only).
//! ZERO floating-point operations in inference (`0 FLOPs`).
use std::collections::BTreeMap;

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

    pub fn explain(&self, row: &[u8], names: &[String]) -> Vec<(String, u8, &'static str, u8)> {
        let mut path = Vec::with_capacity(self.feats.len());
        for d in 0..self.feats.len() {
            let f = self.feats[d] as usize;
            let v = row[f];
            let c = self.cuts[d];
            path.push((names[f].clone(), v, if v <= c { "<=" } else { ">" }, c));
        }
        path
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        out.push(self.feats.len() as u8);
        for &f in &self.feats {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&self.cuts);
        for &lv in &self.leaves {
            out.extend_from_slice(&lv.to_le_bytes());
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos >= data.len() {
            return Err("EOF ObliviousTree".into());
        }
        let depth = data[*pos] as usize;
        *pos += 1;
        let n_leaves = 1usize << depth;
        if *pos + depth * 3 + n_leaves * 4 > data.len() {
            return Err("EOF ObliviousTree body".into());
        }
        let mut feats = Vec::with_capacity(depth);
        for _ in 0..depth {
            feats.push(u16::from_le_bytes([data[*pos], data[*pos + 1]]));
            *pos += 2;
        }
        let cuts = data[*pos..*pos + depth].to_vec();
        *pos += depth;
        let mut leaves = Vec::with_capacity(n_leaves);
        for _ in 0..n_leaves {
            leaves.push(u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()));
            *pos += 4;
        }
        Ok(Self { feats, cuts, leaves })
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub feat: i16, // -1 for leaf
    pub cut: u8,
    pub left: u32,  // precomputed leaf prob in [1, UNIT - 1] if leaf
    pub right: u32,
}

#[derive(Clone, Debug)]
pub struct ClassicTree {
    pub nodes: Vec<Node>,
}

impl ClassicTree {
    #[inline(always)]
    pub fn fire(&self, row: &[u8]) -> u64 {
        let mut idx = 0usize;
        loop {
            let n = &self.nodes[idx];
            if n.feat < 0 {
                return n.left as u64;
            }
            idx = if row[n.feat as usize] <= n.cut {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    pub fn fire_and_steps(&self, row: &[u8]) -> (u64, usize) {
        let mut idx = 0usize;
        let mut steps = 0usize;
        loop {
            let n = &self.nodes[idx];
            if n.feat < 0 {
                return (n.left as u64, steps);
            }
            steps += 1;
            idx = if row[n.feat as usize] <= n.cut {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    pub fn explain(&self, row: &[u8], names: &[String]) -> Vec<(String, u8, &'static str, u8)> {
        let mut path = Vec::new();
        let mut idx = 0usize;
        loop {
            let n = &self.nodes[idx];
            if n.feat < 0 {
                break;
            }
            let f = n.feat as usize;
            let v = row[f];
            let go = v <= n.cut;
            let fname = names.get(f).cloned().unwrap_or_else(|| format!("f{}", f));
            path.push((fname, v, if go { "<=" } else { ">" }, n.cut));
            idx = if go { n.left as usize } else { n.right as usize };
        }
        path
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for n in &self.nodes {
            out.extend_from_slice(&n.feat.to_le_bytes());
            out.push(n.cut);
            out.extend_from_slice(&n.left.to_le_bytes());
            out.extend_from_slice(&n.right.to_le_bytes());
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + 4 > data.len() {
            return Err("EOF ClassicTree header".into());
        }
        let n_nodes = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4;
        if *pos + n_nodes * 11 > data.len() {
            return Err("EOF ClassicTree nodes".into());
        }
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let feat = i16::from_le_bytes([data[*pos], data[*pos + 1]]);
            let cut = data[*pos + 2];
            let left = u32::from_le_bytes(data[*pos + 3..*pos + 7].try_into().unwrap());
            let right = u32::from_le_bytes(data[*pos + 7..*pos + 11].try_into().unwrap());
            *pos += 11;
            nodes.push(Node { feat, cut, left, right });
        }
        Ok(Self { nodes })
    }
}

#[derive(Clone, Debug)]
pub enum Forest {
    Classic(Vec<ClassicTree>),
    Oblivious(Vec<ObliviousTree>),
}

impl Forest {
    #[inline(always)]
    pub fn predict_int(&self, row: &[u8]) -> (u64, usize) {
        match self {
            Forest::Classic(ts) => {
                let mut sum = 0u64;
                let mut comps = 0usize;
                for t in ts {
                    let (v, s) = t.fire_and_steps(row);
                    sum += v;
                    comps += s;
                }
                ((sum / ts.len().max(1) as u64).clamp(1, UNIT - 1), comps)
            }
            Forest::Oblivious(ts) => {
                let mut sum = 0u64;
                let mut comps = 0usize;
                for t in ts {
                    sum += t.fire(row);
                    comps += t.feats.len();
                }
                ((sum / ts.len().max(1) as u64).clamp(1, UNIT - 1), comps)
            }
        }
    }

    pub fn explain_first(&self, row: &[u8], names: &[String]) -> Vec<(String, u8, &'static str, u8)> {
        match self {
            Forest::Classic(ts) => ts.first().map(|t| t.explain(row, names)).unwrap_or_default(),
            Forest::Oblivious(ts) => ts.first().map(|t| t.explain(row, names)).unwrap_or_default(),
        }
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        match self {
            Forest::Classic(ts) => {
                out.push(0u8);
                out.extend_from_slice(&(ts.len() as u16).to_le_bytes());
                for t in ts {
                    t.write_bytes(out);
                }
            }
            Forest::Oblivious(ts) => {
                out.push(1u8);
                out.extend_from_slice(&(ts.len() as u16).to_le_bytes());
                for t in ts {
                    t.write_bytes(out);
                }
            }
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + 3 > data.len() {
            return Err("EOF Forest header".into());
        }
        let kind = data[*pos];
        let count = u16::from_le_bytes([data[*pos + 1], data[*pos + 2]]) as usize;
        *pos += 3;
        if kind == 0 {
            let mut ts = Vec::with_capacity(count);
            for _ in 0..count {
                ts.push(ClassicTree::read_bytes(data, pos)?);
            }
            Ok(Forest::Classic(ts))
        } else {
            let mut ts = Vec::with_capacity(count);
            for _ in 0..count {
                ts.push(ObliviousTree::read_bytes(data, pos)?);
            }
            Ok(Forest::Oblivious(ts))
        }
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

pub fn fit_classic_tree(
    x: &[u8],
    y: &[u8],
    n_rows: usize,
    n_feats: usize,
    group_size: usize,
    max_depth: usize,
    min_leaf: usize,
    max_features: usize,
    seed: u64,
) -> ClassicTree {
    let mut rng = Rng64::new(seed);
    let n_groups = n_rows / group_size;
    let mut idx = Vec::with_capacity(n_rows);
    for _ in 0..n_groups {
        let g = rng.gen_range(n_groups);
        for k in 0..group_size {
            idx.push((g * group_size + k) as u32);
        }
    }

    let mut nodes: Vec<Node> = Vec::with_capacity(1024);
    let mut feat_pool: Vec<usize> = (0..n_feats).collect();

    fn build(
        x: &[u8],
        y: &[u8],
        n_feats: usize,
        cur: &mut [u32],
        depth: usize,
        max_depth: usize,
        min_leaf: usize,
        max_features: usize,
        feat_pool: &mut [usize],
        rng: &mut Rng64,
        nodes: &mut Vec<Node>,
    ) -> u32 {
        let node_id = nodes.len() as u32;
        nodes.push(Node { feat: -1, cut: 0, left: 0, right: 0 });
        let tot = cur.len() as u32;
        let mut pos: u32 = 0;
        for &r in cur.iter() {
            pos += y[r as usize] as u32;
        }
        if depth >= max_depth || (tot as usize) < 2 * min_leaf || pos == 0 || pos == tot {
            nodes[node_id as usize] = Node { feat: -1, cut: 0, left: leaf_prob_int(pos, tot), right: tot };
            return node_id;
        }

        let parent_h = scaled_entropy(pos, tot);
        let mut best_gain = 1e-7f64;
        let mut best_feat: i16 = -1;
        let mut best_cut: u8 = 0;

        let k_f = max_features.min(n_feats);
        for i in 0..k_f {
            let j = i + rng.gen_range(n_feats - i);
            feat_pool.swap(i, j);
            let f = feat_pool[i];

            let mut cnt = [0u32; 256];
            let mut pcnt = [0u32; 256];
            let mut cmin = 255u8;
            let mut cmax = 0u8;
            for &r in cur.iter() {
                let v = x[r as usize * n_feats + f];
                cnt[v as usize] += 1;
                pcnt[v as usize] += y[r as usize] as u32;
                if v < cmin { cmin = v; }
                if v > cmax { cmax = v; }
            }
            if cmin == cmax {
                continue;
            }
            let mut lt = 0u32;
            let mut lp = 0u32;
            for c in cmin..cmax {
                let cv = cnt[c as usize];
                if cv == 0 { continue; }
                lt += cv;
                lp += pcnt[c as usize];
                let rt = tot - lt;
                if (lt as usize) < min_leaf || (rt as usize) < min_leaf { continue; }
                let rp = pos - lp;
                let gain = parent_h - (scaled_entropy(lp, lt) + scaled_entropy(rp, rt));
                if gain > best_gain {
                    best_gain = gain;
                    best_feat = f as i16;
                    best_cut = c;
                }
            }
        }

        if best_feat < 0 {
            nodes[node_id as usize] = Node { feat: -1, cut: 0, left: leaf_prob_int(pos, tot), right: tot };
            return node_id;
        }

        let bf = best_feat as usize;
        let mut split = 0usize;
        for i in 0..cur.len() {
            if x[cur[i] as usize * n_feats + bf] <= best_cut {
                cur.swap(split, i);
                split += 1;
            }
        }
        let (left_sl, right_sl) = cur.split_at_mut(split);
        let lid = build(x, y, n_feats, left_sl, depth + 1, max_depth, min_leaf, max_features, feat_pool, rng, nodes);
        let rid = build(x, y, n_feats, right_sl, depth + 1, max_depth, min_leaf, max_features, feat_pool, rng, nodes);
        nodes[node_id as usize] = Node { feat: best_feat, cut: best_cut, left: lid, right: rid };
        node_id
    }

    build(x, y, n_feats, &mut idx, 0, max_depth, min_leaf, max_features, &mut feat_pool, &mut rng, &mut nodes);
    ClassicTree { nodes }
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

#[cfg(not(target_arch = "wasm32"))]
pub fn train_forest_parallel(
    x: &[u8],
    y: &[u8],
    n_rows: usize,
    n_feats: usize,
    group_size: usize,
    use_oblivious: bool,
    n_trees: usize,
    depth: usize,
    min_leaf: usize,
    max_features: usize,
    seed_base: u64,
) -> Forest {
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(n_trees);
    if use_oblivious {
        let mut all: Vec<Option<ObliviousTree>> = (0..n_trees).map(|_| None).collect();
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(workers);
            for w in 0..workers {
                hs.push(s.spawn(move || {
                    let mut loc = Vec::new();
                    let mut t = w;
                    while t < n_trees {
                        loc.push((t, fit_oblivious_tree(x, y, n_rows, n_feats, group_size, depth, min_leaf, max_features, seed_base + t as u64)));
                        t += workers;
                    }
                    loc
                }));
            }
            for h in hs {
                for (t, tree) in h.join().unwrap() {
                    all[t] = Some(tree);
                }
            }
        });
        Forest::Oblivious(all.into_iter().map(|t| t.unwrap()).collect())
    } else {
        let mut all: Vec<Option<ClassicTree>> = (0..n_trees).map(|_| None).collect();
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(workers);
            for w in 0..workers {
                hs.push(s.spawn(move || {
                    let mut loc = Vec::new();
                    let mut t = w;
                    while t < n_trees {
                        loc.push((t, fit_classic_tree(x, y, n_rows, n_feats, group_size, depth, min_leaf, max_features, seed_base + t as u64)));
                        t += workers;
                    }
                    loc
                }));
            }
            for h in hs {
                for (t, tree) in h.join().unwrap() {
                    all[t] = Some(tree);
                }
            }
        });
        Forest::Classic(all.into_iter().map(|t| t.unwrap()).collect())
    }
}

pub fn keep(scores: &[i64], k: usize) -> Vec<bool> {
    assert!(k <= scores.len(), "invalid quota");
    if k == 0 {
        return vec![false; scores.len()];
    }
    let mut freqs: BTreeMap<i64, usize> = BTreeMap::new();
    for &s in scores {
        *freqs.entry(s).or_insert(0) += 1;
    }
    let mut rem = k;
    let mut cut = i64::MIN;
    for (&s, &cnt) in freqs.iter().rev() {
        if cnt >= rem {
            cut = s;
            break;
        }
        rem -= cnt;
    }
    let mut out = Vec::with_capacity(scores.len());
    for &s in scores {
        let take = s > cut || (s == cut && rem > 0);
        out.push(take);
        if take && s == cut {
            rem -= 1;
        }
    }
    out
}

pub fn paired_doc_bpb_bootstrap(
    a: &[(f64, usize)],
    b: &[(f64, usize)],
    replicates: usize,
    seed: u64,
) -> (f64, f64, f64, f64) {
    let m = a.len().min(b.len());
    if m == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut rng = Rng64::new(seed);
    let mut diffs = Vec::with_capacity(replicates);
    for _ in 0..replicates {
        let (mut ba, mut bb, mut n) = (0.0f64, 0.0f64, 0usize);
        for _ in 0..m {
            let idx = rng.gen_range(m);
            ba += a[idx].0;
            bb += b[idx].0;
            n += a[idx].1;
        }
        diffs.push((bb - ba) / (n.max(1) as f64));
    }
    let mean = diffs.iter().sum::<f64>() / replicates as f64;
    let p_better = diffs.iter().filter(|&&d| d > 0.0).count() as f64 / replicates as f64;
    diffs.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let lo = diffs[(replicates as f64 * 0.025) as usize];
    let hi = diffs[((replicates as f64 * 0.975) as usize).min(replicates - 1)];
    (mean, lo, hi, p_better)
}

#[allow(dead_code)]
pub fn paired_cluster_acc_bootstrap(
    gold: &[u8],
    p_a: &[u8],
    s_a: &[i64],
    p_b: &[u8],
    s_b: &[i64],
    clusters: &[usize],
    k_ratio: f64,
    replicates: usize,
    seed: u64,
) -> (usize, f64, f64, f64, f64) {
    let mut by_c: FastMap<usize, Vec<usize>> = FastMap::default();
    for (i, &c) in clusters.iter().enumerate() {
        by_c.entry(c).or_default().push(i);
    }
    let mut clist: Vec<Vec<usize>> = by_c.into_values().collect();
    clist.sort_by_key(|v| v[0]);
    let m = clist.len();
    let mut rng = Rng64::new(seed);
    let mut diffs = Vec::with_capacity(replicates);
    let mut oa: Vec<(i64, usize, u8)> = Vec::with_capacity(gold.len() * 2);
    let mut ob: Vec<(i64, usize, u8)> = Vec::with_capacity(gold.len() * 2);
    for _ in 0..replicates {
        oa.clear();
        ob.clear();
        let mut pos = 0usize;
        for _ in 0..m {
            let c = rng.gen_range(m);
            for &ix in &clist[c] {
                oa.push((-s_a[ix], pos, (p_a[ix] != gold[ix]) as u8));
                ob.push((-s_b[ix], pos, (p_b[ix] != gold[ix]) as u8));
                pos += 1;
            }
        }
        let nb = pos;
        let kb = ((nb as f64) * k_ratio).round().max(1.0).min(nb as f64) as usize;
        if kb < nb {
            oa.select_nth_unstable(kb);
            ob.select_nth_unstable(kb);
        }
        let ea: usize = oa[..kb].iter().map(|t| t.2 as usize).sum();
        let eb: usize = ob[..kb].iter().map(|t| t.2 as usize).sum();
        diffs.push(((eb as f64) - (ea as f64)) / (kb as f64) * 100.0);
    }
    let mean = diffs.iter().sum::<f64>() / replicates as f64;
    let p_better = diffs.iter().filter(|&&d| d > 0.0).count() as f64 / replicates as f64;
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = diffs[(replicates as f64 * 0.025) as usize];
    let hi = diffs[((replicates as f64 * 0.975) as usize).min(replicates - 1)];
    (m, mean, lo, hi, p_better)
}
