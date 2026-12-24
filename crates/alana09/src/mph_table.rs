//! Module 5 — ALANA 0.9b Pure-Integer Minimal Perfect Hashing (`MphBitTable`, `0 FLOPs`, ZERO external crates)
//! + 4-Byte Bit-Exact Packing `(tag16, c0_6, c1_6, b0_2, b1_2)`
//! + Stolcke / Pure-Integer Information-Gain Pruning (`prune_by_info_gain`)
//! + Sharded `mmap`-Ready Cold-Layer Disk Reader (`ShardedColdStore`) with bounded 4 KB-page LRU cache.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::hash_sha::{mix64, FastMap};

// ---------------------------------------------------------------------------
// 1. Exact v0.6.1 8-Byte Open-Addressing Baseline Table (for strict A/B comparison)
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn pack_bit_stats_v06(mut c0: u32, mut c1: u32, b0: u32, b1: u32) -> u32 {
    while c0 > 4095 || c1 > 4095 {
        c0 = (c0 + 1) >> 1;
        c1 = (c1 + 1) >> 1;
    }
    let pb0 = b0.min(15);
    let pb1 = b1.min(15);
    (c0 & 0xfff) | ((c1 & 0xfff) << 12) | ((pb0 & 0xf) << 24) | ((pb1 & 0xf) << 28)
}

#[inline(always)]
pub fn unpack_bit_stats_v06(v: u32) -> (u32, u32, u32, u32) {
    let c0 = v & 0xfff;
    let c1 = (v >> 12) & 0xfff;
    let b0 = (v >> 24) & 0xf;
    let b1 = (v >> 28) & 0xf;
    (c0, c1, b0, b1)
}

#[derive(Clone, Debug)]
pub struct CompactBitTable {
    pub slots: Vec<u64>,
    pub len: usize,
}

impl CompactBitTable {
    pub fn empty() -> Self {
        Self { slots: Vec::new(), len: 0 }
    }

    pub fn from_entries(entries: &[(u64, u32)]) -> Self {
        if entries.is_empty() {
            return Self::empty();
        }
        let min_cap = ((entries.len() as u64 * 100) / 70 + 1) as usize;
        let cap = min_cap.next_power_of_two().max(16);
        let mask = cap - 1;
        let mut slots = vec![0u64; cap];
        let mut inserted = 0usize;

        for &(raw_key, payload) in entries {
            let h = mix64(raw_key);
            let tag = ((h >> 32) as u32) | 1;
            let mut idx = (h as usize) & mask;
            loop {
                let cur = slots[idx];
                if cur == 0 {
                    slots[idx] = ((tag as u64) << 32) | (payload as u64);
                    inserted += 1;
                    break;
                }
                if (cur >> 32) as u32 == tag {
                    let (a0, a1, ab0, ab1) = unpack_bit_stats_v06(cur as u32);
                    let (b0, b1, bb0, bb1) = unpack_bit_stats_v06(payload);
                    let merged = pack_bit_stats_v06(a0 + b0, a1 + b1, ab0.max(bb0), ab1.max(bb1));
                    slots[idx] = ((tag as u64) << 32) | (merged as u64);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, len: inserted }
    }

    #[inline(always)]
    pub fn get(&self, raw_key: u64) -> (u32, u32, u32, u32) {
        if self.slots.is_empty() {
            return (0, 0, 0, 0);
        }
        let mask = self.slots.len() - 1;
        let h = mix64(raw_key);
        let tag = ((h >> 32) as u32) | 1;
        let mut idx = (h as usize) & mask;
        loop {
            let cur = self.slots[idx];
            if cur == 0 {
                return (0, 0, 0, 0);
            }
            if (cur >> 32) as u32 == tag {
                return unpack_bit_stats_v06(cur as u32);
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn byte_size(&self) -> usize {
        self.slots.len() * 8
    }
}

/// 2-bit saturating counting sketch prefilter (`0 FLOPs`, zero false negatives).
pub struct TwoBitSketch {
    bits: Vec<u64>,
    mask: usize,
}

impl TwoBitSketch {
    pub fn new(log2_counters: u32) -> Self {
        let n_counters = 1usize << log2_counters;
        Self {
            bits: vec![0u64; n_counters / 32],
            mask: n_counters - 1,
        }
    }

    #[inline(always)]
    pub fn inc(&mut self, key: u64) {
        let h = mix64(key);
        let idx = (h as usize) & self.mask;
        let word = idx >> 5;
        let shift = (idx & 31) * 2;
        let cur = (self.bits[word] >> shift) & 3;
        if cur < 3 {
            self.bits[word] = (self.bits[word] & !(3u64 << shift)) | ((cur + 1) << shift);
        }
    }

    #[inline(always)]
    pub fn count_ge(&self, key: u64, min_cnt: u64) -> bool {
        let h = mix64(key);
        let idx = (h as usize) & self.mask;
        let word = idx >> 5;
        let shift = (idx & 31) * 2;
        ((self.bits[word] >> shift) & 3) >= min_cnt
    }
}

// ---------------------------------------------------------------------------
// 2. Pure-Integer 4-Byte MPH Slot Packing (matches Lean Theorem `pack4ByteExact`)
//    Bit layout (32 bits total):
//      bits  0..5  : c0_6  (6 bits, 0..63)
//      bits  6..11 : c1_6  (6 bits, 0..63)
//      bits 12..13 : b0_2  (2 bits, 0..3)
//      bits 14..15 : b1_2  (2 bits, 0..3)
//      bits 16..31 : tag16 (16 bits, 0..65535 secondary hash fingerprint)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CountCodec {
    /// Proportional halving down to `<= 63` (exact for `0..=63`, preserves exact ratio).
    PropHalve,
    /// Pure-integer exact-below-32 + 3-bit-exp/2-bit-mantissa LUT covering `0..=7168`.
    LogLut6,
}

pub const LUT_B2: [u32; 4] = [0, 1, 4, 16];

pub const LUT_U6: [u32; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 40, 48, 56,
    64, 80, 96, 112,
    128, 160, 192, 224,
    256, 320, 384, 448,
    512, 640, 768, 896,
    1024, 1280, 1536, 1792,
    2048, 2560, 3072, 3584,
    4096, 5120, 6144, 7168,
];

#[inline(always)]
pub fn encode_u6_log(c: u32) -> u8 {
    if c <= 31 {
        c as u8
    } else {
        let clamped = c.min(7168);
        let msb = 31 - clamped.leading_zeros();
        let e = (msb - 5).min(7);
        let m = ((clamped >> (e + 3)) - 4).min(3);
        (32 + (e << 2) + m) as u8
    }
}

#[inline(always)]
pub fn encode_b2(b: u32) -> u8 {
    match b {
        0 => 0,
        1..=2 => 1,
        3..=7 => 2,
        _ => 3,
    }
}

/// Bit-exact lossless 32-bit slot packing (matches Lean Theorem `pack4ByteExact`).
#[inline(always)]
pub fn pack_slot_4b_raw(tag16: u16, c0_6: u8, c1_6: u8, b0_2: u8, b1_2: u8) -> u32 {
    ((tag16 as u32) << 16)
        | (((b1_2 as u32) & 0x3) << 14)
        | (((b0_2 as u32) & 0x3) << 12)
        | (((c1_6 as u32) & 0x3f) << 6)
        | ((c0_6 as u32) & 0x3f)
}

/// Bit-exact lossless 32-bit slot unpacking (matches Lean Theorem `pack4ByteExact`).
#[inline(always)]
pub fn unpack_slot_4b_raw(v: u32) -> (u16, u8, u8, u8, u8) {
    let c0_6 = (v & 0x3f) as u8;
    let c1_6 = ((v >> 6) & 0x3f) as u8;
    let b0_2 = ((v >> 12) & 0x3) as u8;
    let b1_2 = ((v >> 14) & 0x3) as u8;
    let tag16 = (v >> 16) as u16;
    (tag16, c0_6, c1_6, b0_2, b1_2)
}

#[inline(always)]
pub fn quantize_payload_16(mut c0: u32, mut c1: u32, b0: u32, b1: u32, codec: CountCodec) -> u16 {
    let (q0, q1) = match codec {
        CountCodec::PropHalve => {
            while c0 > 63 || c1 > 63 {
                c0 = (c0 + 1) >> 1;
                c1 = (c1 + 1) >> 1;
            }
            (c0 as u8, c1 as u8)
        }
        CountCodec::LogLut6 => (encode_u6_log(c0), encode_u6_log(c1)),
    };
    let qb0 = encode_b2(b0);
    let qb1 = encode_b2(b1);
    (pack_slot_4b_raw(0, q0, q1, qb0, qb1) & 0xffff) as u16
}

#[inline(always)]
pub fn unpack_payload_16(p16: u16, codec: CountCodec) -> (u32, u32, u32, u32) {
    let (_, c0_6, c1_6, b0_2, b1_2) = unpack_slot_4b_raw(p16 as u32);
    let (c0, c1) = match codec {
        CountCodec::PropHalve => (c0_6 as u32, c1_6 as u32),
        CountCodec::LogLut6 => (LUT_U6[c0_6 as usize], LUT_U6[c1_6 as usize]),
    };
    (c0, c1, LUT_B2[b0_2 as usize], LUT_B2[b1_2 as usize])
}

// ---------------------------------------------------------------------------
// 3. Pure-Integer Split-Bucket Displacement Minimal Perfect Hash (`MphBitTable`)
//    - 100.0% slot occupancy (`slots.len() == N`, ZERO empty slots!)
//    - ~4.58 bytes per occupied entry total (slots + seeds + tiny overflow)
//    - O(1) lookup, ZERO external crates, 0 FLOPs!
// ---------------------------------------------------------------------------

const OVERFLOW_SEED: u16 = u16::MAX;
const MAX_SEED_MULTI: u16 = 8192;
const MAX_SEED_SINGLE: u16 = 16384;

#[inline(always)]
fn fast_range(h: u64, n: usize) -> usize {
    (((h as u128) * (n as u128)) >> 64) as usize
}

#[inline(always)]
pub fn mph_hashes(raw_key: u64) -> (u64, u64, u16) {
    let h1 = mix64(raw_key ^ 0x9e3779b97f4a7c15);
    let h2 = mix64(raw_key.wrapping_mul(0xbf58476d1ce4e5b9) ^ 0x94d049bb133111eb);
    let tag16 = (mix64(raw_key ^ 0x55aa55aa55aa55aa) >> 48) as u16;
    (h1, h2, tag16)
}

#[inline(always)]
pub fn mph_slot_for(h2: u64, seed: u16, n: usize) -> usize {
    let x = mix64(h2 ^ ((seed as u64).wrapping_mul(0x517cc1b727220a95)));
    fast_range(x, n)
}

#[derive(Clone, Debug)]
pub struct MphBitTable {
    pub codec: CountCodec,
    pub len: usize,
    pub n_buckets: usize,
    pub seeds: Vec<u16>,
    /// Exact `len` slots (`load_factor == 1.0000`, ZERO empty slots!).
    pub slots: Vec<u32>,
    /// Sorted fallback `(raw_key, slot_pos)` for the `< 0.1%` residual keys exceeding `MAX_SEED`.
    pub overflow: Vec<(u64, u32)>,
}

impl MphBitTable {
    pub fn empty(codec: CountCodec) -> Self {
        Self {
            codec,
            len: 0,
            n_buckets: 0,
            seeds: Vec::new(),
            slots: Vec::new(),
            overflow: Vec::new(),
        }
    }

    /// Build a 100%-occupied Split-Bucket Displacement Minimal Perfect Hash from unique `(raw_key, packed_v06)` pairs.
    pub fn from_v06_entries(entries: &[(u64, u32)], codec: CountCodec) -> Self {
        let n = entries.len();
        if n == 0 {
            return Self::empty(codec);
        }

        // Target average bucket load lambda = 3.5 -> seeds overhead = 0.57 B/key!
        let n_buckets = ((n * 2) / 7).max(1);

        // Pass 1: Count keys per bucket in CSR format (zero Vec<Vec> fragmentation)
        let mut b_cnt = vec![0u32; n_buckets];
        for &(raw_key, _) in entries {
            let (h1, _, _) = mph_hashes(raw_key);
            let b = fast_range(h1, n_buckets);
            b_cnt[b] += 1;
        }

        let mut max_sz = 0usize;
        let mut b_off = vec![0u32; n_buckets + 1];
        for b in 0..n_buckets {
            let c = b_cnt[b] as usize;
            if c > max_sz {
                max_sz = c;
            }
            b_off[b + 1] = b_off[b] + b_cnt[b];
        }

        // Pass 2: Populate CSR order array (indices into `entries`)
        let mut order = vec![0u32; n];
        let mut cursor = b_off[..n_buckets].to_vec();
        for (idx, &(raw_key, _)) in entries.iter().enumerate() {
            let (h1, _, _) = mph_hashes(raw_key);
            let b = fast_range(h1, n_buckets);
            order[cursor[b] as usize] = idx as u32;
            cursor[b] += 1;
        }
        drop(cursor);

        // Pass 3: Group bucket indices by bucket size (descending) in O(B)
        let mut by_size: Vec<Vec<u32>> = vec![Vec::new(); max_sz + 1];
        for b in 0..n_buckets {
            let sz = b_cnt[b] as usize;
            if sz > 0 {
                by_size[sz].push(b as u32);
            }
        }
        drop(b_cnt);

        // Pass 4: Greedily displace buckets descending by size into `0..n`
        let mut seeds = vec![0u16; n_buckets];
        let mut slots = vec![0u32; n];
        let mut used = vec![0u64; (n + 63) / 64];
        let mut ovf_pending: Vec<(u64, u32)> = Vec::new();
        let mut local_pos: Vec<usize> = Vec::with_capacity(max_sz.max(16));
        let mut local_h2: Vec<u64> = Vec::with_capacity(max_sz.max(16));
        let mut local_slot_val: Vec<u32> = Vec::with_capacity(max_sz.max(16));

        for sz in (1..=max_sz).rev() {
            let max_seed = if sz == 1 { MAX_SEED_SINGLE } else { MAX_SEED_MULTI };
            for &b_u32 in &by_size[sz] {
                let b = b_u32 as usize;
                let s0 = b_off[b] as usize;
                let s1 = b_off[b + 1] as usize;

                local_h2.clear();
                local_slot_val.clear();
                for &ei in &order[s0..s1] {
                    let (raw_key, packed_v06) = entries[ei as usize];
                    let (_, h2, tag16) = mph_hashes(raw_key);
                    let (c0, c1, b0, b1) = unpack_bit_stats_v06(packed_v06);
                    let p16 = quantize_payload_16(c0, c1, b0, b1, codec);
                    let sv = ((tag16 as u32) << 16) | (p16 as u32);
                    local_h2.push(h2);
                    local_slot_val.push(sv);
                }

                let mut placed = false;
                for d in 0..max_seed {
                    local_pos.clear();
                    let mut ok = true;
                    for &h2 in &local_h2 {
                        let pos = mph_slot_for(h2, d, n);
                        if ((used[pos >> 6] >> (pos & 63)) & 1) != 0 {
                            ok = false;
                            break;
                        }
                        if sz > 1 && local_pos.contains(&pos) {
                            ok = false;
                            break;
                        }
                        local_pos.push(pos);
                    }
                    if ok {
                        seeds[b] = d;
                        for (j, &pos) in local_pos.iter().enumerate() {
                            used[pos >> 6] |= 1u64 << (pos & 63);
                            slots[pos] = local_slot_val[j];
                        }
                        placed = true;
                        break;
                    }
                }

                if !placed {
                    seeds[b] = OVERFLOW_SEED;
                    for (j, &ei) in order[s0..s1].iter().enumerate() {
                        let (raw_key, _) = entries[ei as usize];
                        ovf_pending.push((raw_key, local_slot_val[j]));
                    }
                }
            }
        }

        // Pass 5: Assign every overflow key directly into an exact remaining free slot in `0..n`,
        // guaranteeing 100.000% occupancy (ZERO empty slots in `slots[0..n]`!)
        let mut overflow = Vec::with_capacity(ovf_pending.len());
        if !ovf_pending.is_empty() {
            let mut free_cursor = 0usize;
            for (raw_key, slot_val) in ovf_pending {
                while free_cursor < n && ((used[free_cursor >> 6] >> (free_cursor & 63)) & 1) != 0 {
                    free_cursor += 1;
                }
                debug_assert!(free_cursor < n, "Bijection invariant violated: no free slot");
                used[free_cursor >> 6] |= 1u64 << (free_cursor & 63);
                slots[free_cursor] = slot_val;
                overflow.push((raw_key, free_cursor as u32));
                free_cursor += 1;
            }
            overflow.sort_unstable_by_key(|&(k, _)| k);
        }

        Self {
            codec,
            len: n,
            n_buckets,
            seeds,
            slots,
            overflow,
        }
    }

    /// Strictly O(1) pure-integer lookup (`0 FLOPs`).
    #[inline(always)]
    pub fn get(&self, raw_key: u64) -> (u32, u32, u32, u32) {
        if self.len == 0 {
            return (0, 0, 0, 0);
        }
        let (h1, h2, tag16) = mph_hashes(raw_key);
        let b = fast_range(h1, self.n_buckets);
        let d = self.seeds[b];
        let pos = if d != OVERFLOW_SEED {
            mph_slot_for(h2, d, self.len)
        } else {
            match self.overflow.binary_search_by_key(&raw_key, |&(k, _)| k) {
                Ok(idx) => self.overflow[idx].1 as usize,
                Err(_) => return (0, 0, 0, 0),
            }
        };
        let slot = self.slots[pos];
        if (slot >> 16) as u16 == tag16 {
            unpack_payload_16((slot & 0xffff) as u16, self.codec)
        } else {
            (0, 0, 0, 0)
        }
    }

    pub fn byte_size(&self) -> usize {
        self.slots.len() * 4 + self.seeds.len() * 2 + self.overflow.len() * 12
    }

    #[allow(dead_code)]
    pub fn occupancy(&self) -> f64 {
        if self.slots.is_empty() {
            1.0
        } else {
            (self.len as f64) / (self.slots.len() as f64)
        }
    }

    #[allow(dead_code)]
    pub fn overflow_fraction(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            (self.overflow.len() as f64) / (self.len as f64)
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Stolcke / Pure-Integer Information-Gain Pruning (`prune_by_info_gain`, `0 FLOPs`)
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn bucket(n: u32) -> u8 {
    if n < 16 {
        n as u8
    } else {
        let bits = 32 - n.leading_zeros();
        (11 + bits).min(255) as u8
    }
}

#[inline(always)]
pub fn int_logit(c0: u32, c1: u32) -> u8 {
    let tot = c0 + c1;
    if tot == 0 {
        return 255;
    }
    if c1 >= c0 {
        let ratio = (((c1 as u64) * 32) / ((c0 as u64) + 1)).min(u32::MAX as u64) as u32;
        (128 + bucket(ratio).min(126)) as u8
    } else {
        let ratio = (((c0 as u64) * 32) / ((c1 as u64) + 1)).min(u32::MAX as u64) as u32;
        (128u8).saturating_sub(bucket(ratio).min(127))
    }
}

/// Pure-integer Stolcke / KL-proxy information-gain pruning (`0 FLOPs`):
/// Prunes a child entry `(c0, c1)` iff its surviving backoff parent `(pc0, pc1)` exists AND
/// `tot * |int_logit(child) - int_logit(parent)| < ig_threshold` AND `|Δlogit| <= max_delta`.
/// (Matches Lean Theorem `infoGainPruneBoundedShift`!)
#[inline(always)]
pub fn should_prune_info_gain(
    c0: u32,
    c1: u32,
    pc0: u32,
    pc1: u32,
    ig_threshold: u64,
    max_delta: u8,
) -> bool {
    let tot = c0 + c1;
    let ptot = pc0 + pc1;
    if tot == 0 || ptot == 0 {
        return false;
    }
    let lc = int_logit(c0, c1);
    let lp = int_logit(pc0, pc1);
    let delta = lc.abs_diff(lp);
    delta <= max_delta && (tot as u64) * (delta as u64) < ig_threshold
}

/// Filter a high-order channel's entries against a parent lookup closure using pure-integer
/// Stolcke Information-Gain Pruning. Returns `(kept_entries, pruned_count)`.
pub fn prune_by_info_gain<F>(
    entries: &[(u64, u32)],
    parent_lookup: F,
    ig_threshold: u64,
    max_delta: u8,
) -> (Vec<(u64, u32)>, usize)
where
    F: Fn(usize, u64) -> (u32, u32),
{
    let mut kept = Vec::with_capacity(entries.len());
    let mut pruned = 0usize;
    for (idx, &(k, packed_v06)) in entries.iter().enumerate() {
        let (c0, c1, _, _) = unpack_bit_stats_v06(packed_v06);
        let (pc0, pc1) = parent_lookup(idx, k);
        if should_prune_info_gain(c0, c1, pc0, pc1, ig_threshold, max_delta) {
            pruned += 1;
        } else {
            kept.push((k, packed_v06));
        }
    }
    (kept, pruned)
}

// ---------------------------------------------------------------------------
// 5. Sharded `mmap`-Ready Cold-Layer Disk Reader (`ShardedColdStore`)
//    Keeps hot `ord0..ord4 + skip1 + word_cur` + forests in RAM and reads cold
//    `ord5, ord6, word_prev` 4 KB aligned pages on demand via `File::seek/read`
//    with a strictly bounded LRU page cache (100% bit-identical to in-RAM MPH!).
// ---------------------------------------------------------------------------

pub const COLD_MAGIC: &[u8; 8] = b"ALAN09CS";
pub const COLD_PAGE_BYTES: usize = 4096;

#[derive(Clone, Debug)]
struct ColdChannelDesc {
    len: usize,
    n_buckets: usize,
    seeds_offset: u64,
    slots_offset: u64,
    overflow: Vec<(u64, u32)>,
}

struct LruPageCache {
    cap_pages: usize,
    /// Map `(page_idx) -> slot_in_pool`
    index: FastMap<u64, usize>,
    pages: Vec<[u8; COLD_PAGE_BYTES]>,
    keys: Vec<u64>,
    last_used: Vec<u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl LruPageCache {
    fn new(cap_pages: usize) -> Self {
        let cap = cap_pages.max(16);
        Self {
            cap_pages: cap,
            index: FastMap::default(),
            pages: Vec::with_capacity(cap),
            keys: Vec::with_capacity(cap),
            last_used: Vec::with_capacity(cap),
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn get_or_load(&mut self, file: &mut File, page_idx: u64) -> &[u8; COLD_PAGE_BYTES] {
        self.clock += 1;
        if let Some(&slot) = self.index.get(&page_idx) {
            self.hits += 1;
            self.last_used[slot] = self.clock;
            return &self.pages[slot];
        }
        self.misses += 1;
        let mut buf = [0u8; COLD_PAGE_BYTES];
        file.seek(SeekFrom::Start(page_idx * COLD_PAGE_BYTES as u64))
            .expect("cold shard seek");
        let _ = file.read(&mut buf).expect("cold shard read");

        if self.pages.len() < self.cap_pages {
            let slot = self.pages.len();
            self.pages.push(buf);
            self.keys.push(page_idx);
            self.last_used.push(self.clock);
            self.index.insert(page_idx, slot);
            &self.pages[slot]
        } else {
            // Bounded O(cap) eviction (for small cap ~512 pages, or sample-based clock)
            let mut victim = 0usize;
            let mut oldest = u64::MAX;
            for (i, &ts) in self.last_used.iter().enumerate() {
                if ts < oldest {
                    oldest = ts;
                    victim = i;
                }
            }
            let old_key = self.keys[victim];
            self.index.remove(&old_key);
            self.pages[victim] = buf;
            self.keys[victim] = page_idx;
            self.last_used[victim] = self.clock;
            self.index.insert(page_idx, victim);
            &self.pages[victim]
        }
    }

    fn byte_size(&self) -> usize {
        self.cap_pages * COLD_PAGE_BYTES
    }
}

pub struct ShardedColdStore {
    codec: CountCodec,
    file: File,
    file_bytes: u64,
    channels: Vec<ColdChannelDesc>, // 3 cold channels: [ord5, ord6, word_prev]
    cache: LruPageCache,
}

impl ShardedColdStore {
    /// Serialize cold `MphBitTable` channels (`[ord5, ord6, word_prev]`) into a 4 KB page-aligned
    /// `mmap`-ready cold file on disk, then open it read-only with a bounded LRU page cache!
    pub fn write_and_open(
        path: &Path,
        cold_tables: [&MphBitTable; 3],
        codec: CountCodec,
        lru_cap_pages: usize,
    ) -> Result<Self, String> {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let mut f = File::create(path).map_err(|e| format!("Create cold shard: {}", e))?;
        let mut cur_off = COLD_PAGE_BYTES as u64; // Reserve page 0 for header
        let mut descs = Vec::with_capacity(3);

        // Compute page-aligned offsets for every channel's seeds & slots
        for t in cold_tables {
            let seeds_bytes = (t.seeds.len() * 2) as u64;
            let seeds_aligned = ((seeds_bytes + COLD_PAGE_BYTES as u64 - 1) / COLD_PAGE_BYTES as u64)
                * COLD_PAGE_BYTES as u64;
            let seeds_offset = cur_off;
            cur_off += seeds_aligned.max(COLD_PAGE_BYTES as u64);

            let slots_bytes = (t.slots.len() * 4) as u64;
            let slots_aligned = ((slots_bytes + COLD_PAGE_BYTES as u64 - 1) / COLD_PAGE_BYTES as u64)
                * COLD_PAGE_BYTES as u64;
            let slots_offset = cur_off;
            cur_off += slots_aligned.max(COLD_PAGE_BYTES as u64);

            descs.push(ColdChannelDesc {
                len: t.len,
                n_buckets: t.n_buckets,
                seeds_offset,
                slots_offset,
                overflow: t.overflow.clone(),
            });
        }

        // Write page 0 header
        let mut hdr = vec![0u8; COLD_PAGE_BYTES];
        hdr[0..8].copy_from_slice(COLD_MAGIC);
        hdr[8] = 3u8;
        f.write_all(&hdr).map_err(|e| e.to_string())?;

        // Write page-aligned seeds and slots for each cold channel
        for (ci, t) in cold_tables.iter().enumerate() {
            let d = &descs[ci];
            f.seek(SeekFrom::Start(d.seeds_offset)).map_err(|e| e.to_string())?;
            let mut sb = Vec::with_capacity(t.seeds.len() * 2);
            for &s in &t.seeds {
                sb.extend_from_slice(&s.to_le_bytes());
            }
            let pad_s = (((sb.len() + COLD_PAGE_BYTES - 1) / COLD_PAGE_BYTES) * COLD_PAGE_BYTES)
                .max(COLD_PAGE_BYTES);
            sb.resize(pad_s, 0);
            f.write_all(&sb).map_err(|e| e.to_string())?;

            f.seek(SeekFrom::Start(d.slots_offset)).map_err(|e| e.to_string())?;
            let mut slb = Vec::with_capacity(t.slots.len() * 4);
            for &sl in &t.slots {
                slb.extend_from_slice(&sl.to_le_bytes());
            }
            let pad_sl = (((slb.len() + COLD_PAGE_BYTES - 1) / COLD_PAGE_BYTES) * COLD_PAGE_BYTES)
                .max(COLD_PAGE_BYTES);
            slb.resize(pad_sl, 0);
            f.write_all(&slb).map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())?;
        drop(f);

        let file_bytes = fs::metadata(path).map_err(|e| e.to_string())?.len();
        let file = File::open(path).map_err(|e| e.to_string())?;
        Ok(Self {
            codec,
            file,
            file_bytes,
            channels: descs,
            cache: LruPageCache::new(lru_cap_pages),
        })
    }

    #[inline]
    pub fn get(&mut self, cold_idx: usize, raw_key: u64) -> (u32, u32, u32, u32) {
        let len = self.channels[cold_idx].len;
        if len == 0 {
            return (0, 0, 0, 0);
        }
        let n_buckets = self.channels[cold_idx].n_buckets;
        let seeds_offset = self.channels[cold_idx].seeds_offset;
        let slots_offset = self.channels[cold_idx].slots_offset;

        let (h1, h2, tag16) = mph_hashes(raw_key);
        let b = fast_range(h1, n_buckets);
        let seed_byte_off = seeds_offset + (b as u64) * 2;
        let seed_page = seed_byte_off / (COLD_PAGE_BYTES as u64);
        let seed_in_page = (seed_byte_off % (COLD_PAGE_BYTES as u64)) as usize;
        let page = self.cache.get_or_load(&mut self.file, seed_page);
        let d = u16::from_le_bytes([page[seed_in_page], page[seed_in_page + 1]]);

        let pos = if d != OVERFLOW_SEED {
            mph_slot_for(h2, d, len)
        } else {
            match self.channels[cold_idx]
                .overflow
                .binary_search_by_key(&raw_key, |&(k, _)| k)
            {
                Ok(idx) => self.channels[cold_idx].overflow[idx].1 as usize,
                Err(_) => return (0, 0, 0, 0),
            }
        };

        let slot_byte_off = slots_offset + (pos as u64) * 4;
        let slot_page = slot_byte_off / (COLD_PAGE_BYTES as u64);
        let slot_in_page = (slot_byte_off % (COLD_PAGE_BYTES as u64)) as usize;
        let page2 = self.cache.get_or_load(&mut self.file, slot_page);
        let slot = u32::from_le_bytes([
            page2[slot_in_page],
            page2[slot_in_page + 1],
            page2[slot_in_page + 2],
            page2[slot_in_page + 3],
        ]);
        if (slot >> 16) as u16 == tag16 {
            unpack_payload_16((slot & 0xffff) as u16, self.codec)
        } else {
            (0, 0, 0, 0)
        }
    }

    pub fn ram_overhead_bytes(&self) -> usize {
        let ovf: usize = self.channels.iter().map(|c| c.overflow.len() * 12).sum();
        self.cache.byte_size() + ovf
    }

    pub fn disk_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn cache_stats(&self) -> (u64, u64, f64) {
        let tot = self.cache.hits + self.cache.misses;
        let rate = if tot == 0 {
            0.0
        } else {
            (self.cache.hits as f64) / (tot as f64) * 100.0
        };
        (self.cache.hits, self.cache.misses, rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_sha::Rng64;

    #[test]
    fn test_pack_4byte_lossless_exhaustive_sample() {
        for tag16 in [0u16, 1, 255, 4096, 32768, 65535] {
            for c0 in [0u8, 1, 31, 32, 63] {
                for c1 in [0u8, 1, 31, 32, 63] {
                    for b0 in 0u8..4 {
                        for b1 in 0u8..4 {
                            let packed = pack_slot_4b_raw(tag16, c0, c1, b0, b1);
                            let (ut, u0, u1, ub0, ub1) = unpack_slot_4b_raw(packed);
                            assert_eq!((ut, u0, u1, ub0, ub1), (tag16, c0, c1, b0, b1));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_mph_100pct_occupancy_bijection_and_low_fp() {
        let mut rng = Rng64::new(90901);
        let n = 50_000usize;
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let k = mix64((i as u64) + 12345);
            let c0 = (rng.next_u64() % 30) as u32;
            let c1 = (rng.next_u64() % 30) as u32 + 1;
            let b0 = if c0 > 0 { 1 } else { 0 };
            let b1 = 2;
            entries.push((k, pack_bit_stats_v06(c0, c1, b0, b1)));
        }

        let mph = MphBitTable::from_v06_entries(&entries, CountCodec::LogLut6);
        assert_eq!(mph.slots.len(), n, "100% occupancy: slots.len() must equal N!");
        assert_eq!(mph.occupancy(), 1.0);
        assert!(mph.overflow_fraction() < 0.01, "overflow fraction too high: {}", mph.overflow_fraction());
        let bpe = mph.byte_size() as f64 / n as f64;
        assert!(bpe < 5.0, "bytes/entry should be < 5.0, got {:.3}", bpe);

        // Verify 100% exact lookup of every inserted key!
        for &(k, pv) in &entries {
            let (c0, c1, b0, b1) = unpack_bit_stats_v06(pv);
            let got = mph.get(k);
            assert_eq!(got, (c0, c1, LUT_B2[encode_b2(b0) as usize], LUT_B2[encode_b2(b1) as usize]));
        }

        // Verify < 0.01% false-positive rate on 100,000 unseen keys (theory: 1/65536 = 0.0015%)
        let mut fp = 0usize;
        for i in 0..100_000u64 {
            let unseen_k = mix64(i + 999_999_999);
            let (g0, g1, _, _) = mph.get(unseen_k);
            if g0 + g1 > 0 {
                fp += 1;
            }
        }
        assert!(fp < 10, "False positives on 100k unseen keys too high: {}", fp);
    }

    #[test]
    fn test_sharded_cold_store_bit_identical_to_ram_mph() {
        let mut e0 = Vec::new();
        let mut e1 = Vec::new();
        let mut e2 = Vec::new();
        for i in 0..5000u64 {
            e0.push((mix64(i + 1), pack_bit_stats_v06((i % 20) as u32, ((i + 3) % 20) as u32 + 1, 1, 2)));
            e1.push((mix64(i + 100001), pack_bit_stats_v06(((i * 3) % 25) as u32 + 1, (i % 15) as u32, 2, 1)));
            e2.push((mix64(i + 200001), pack_bit_stats_v06((i % 10) as u32, ((i * 7) % 30) as u32 + 1, 0, 3)));
        }
        let t0 = MphBitTable::from_v06_entries(&e0, CountCodec::LogLut6);
        let t1 = MphBitTable::from_v06_entries(&e1, CountCodec::LogLut6);
        let t2 = MphBitTable::from_v06_entries(&e2, CountCodec::LogLut6);

        let tmp_path = std::env::temp_dir().join("alana09_unit_cold_test.bin");
        let mut cold = ShardedColdStore::write_and_open(&tmp_path, [&t0, &t1, &t2], CountCodec::LogLut6, 32)
            .expect("write cold store");

        for &(k, _) in &e0 {
            assert_eq!(cold.get(0, k), t0.get(k));
        }
        for &(k, _) in &e1 {
            assert_eq!(cold.get(1, k), t1.get(k));
        }
        for &(k, _) in &e2 {
            assert_eq!(cold.get(2, k), t2.get(k));
        }
        // Also test unseen misses
        for i in 0..500u64 {
            let k = mix64(i + 888_888_888);
            assert_eq!(cold.get(0, k), t0.get(k));
        }
        drop(cold);
        let _ = fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_info_gain_prune_respects_delta_bound() {
        // Similar child and parent -> pruned
        assert!(should_prune_info_gain(3, 0, 30, 0, 32, 12));
        // Conflicting child and parent -> KEPT!
        assert!(!should_prune_info_gain(0, 3, 30, 0, 32, 12));
    }
}
