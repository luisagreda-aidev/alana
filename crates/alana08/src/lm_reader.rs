//! Read-only loader for frozen `demo/alana_es_demo.alana` (ALANA 0.6.1 compact byte LM)
//! with exact FIPS 180-4 SHA-256 verification and exact `0-FLOPs` pure-integer ancestral sampler.
use std::collections::VecDeque;
use std::fs;
use std::path::Path;

use crate::circuits::{Forest, UNIT};
use crate::compact_table::{unpack_bit_stats, CompactBitTable};
use crate::hash_sha::{mix64, sha256_bytes, sha256_hex, FastMap, Rng64};

pub const ALANA_MAGIC: &[u8; 8] = b"ALANA06\0";
pub const EP06_CAP: usize = 4096;
pub const N_CHANNELS_06: usize = 12;
pub const N_FEATS_06: usize = 4 + N_CHANNELS_06 * 7 + 2 * 8; // 104 u8 features

#[inline(always)]
pub fn hash_bytes_pstate(bytes: &[u8], pstate: u8) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ ((pstate as u64).wrapping_mul(0x9e3779b97f4a7c15));
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    mix64(h)
}

#[inline(always)]
pub fn hash_pair_pstate(a: u64, b: u64, pstate: u8) -> u64 {
    let h = a
        .wrapping_mul(0x9e3779b97f4a7c15)
        ^ b.rotate_left(23).wrapping_mul(0xbf58476d1ce4e5b9)
        ^ (pstate as u64).wrapping_mul(0x94d049bb133111eb);
    mix64(h)
}

#[inline(always)]
pub fn ascii_lower_byte(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b + 32 } else { b }
}

#[inline(always)]
pub fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80 || b == b'_'
}

#[inline(always)]
pub fn byte_class(b: u8) -> u8 {
    match b {
        0 | b'\n' | b'\r' => 0,
        b' ' | b'\t' => 1,
        b'0'..=b'9' => 2,
        b'A'..=b'Z' => 3,
        b'a' | b'e' | b'i' | b'o' | b'u' => 4,
        b'a'..=b'z' => 5,
        0x80..=0xFF => 6,
        _ => 7,
    }
}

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

#[inline(always)]
pub fn write_bit_chan(c0: u32, c1: u32, b0: u32, b1: u32, dst: &mut [u8]) {
    let tot = c0 + c1;
    let btot = b0 + b1;
    if tot == 0 {
        dst[0] = 0;
        dst[1] = 0;
        dst[2] = 255;
        dst[3] = 255;
        dst[4] = 255;
        dst[5] = 0;
        dst[6] = 0;
    } else {
        dst[0] = bucket(tot);
        dst[1] = bucket(btot);
        dst[2] = ((200 * c1 as u64) / tot as u64) as u8;
        dst[3] = int_logit(c0, c1);
        dst[4] = if btot == 0 { 255 } else { ((200 * b1 as u64) / btot as u64) as u8 };
        dst[5] = if c1 == tot { 2 } else if c0 == tot { 1 } else { 0 };
        dst[6] = bucket(c0.min(c1));
    }
}

#[derive(Clone, Debug)]
pub struct CausalState {
    pub hist: [u8; 8],
    pub len: usize,
    pub cur_word_hash: u64,
    pub cur_word_len: usize,
    pub prev_word_hash: u64,
}

impl CausalState {
    pub fn new() -> Self {
        Self {
            hist: [0u8; 8],
            len: 0,
            cur_word_hash: 0xcbf29ce484222325,
            cur_word_len: 0,
            prev_word_hash: 1,
        }
    }

    #[inline(always)]
    pub fn push_byte(&mut self, b: u8) {
        self.hist.copy_within(1..8, 0);
        self.hist[7] = b;
        self.len += 1;
        if is_word_byte(b) {
            let lb = ascii_lower_byte(b);
            self.cur_word_hash = (self.cur_word_hash ^ lb as u64).wrapping_mul(0x100000001b3);
            self.cur_word_len += 1;
        } else if self.cur_word_len > 0 {
            self.prev_word_hash = mix64(self.cur_word_hash ^ (self.cur_word_len as u64));
            self.cur_word_hash = 0xcbf29ce484222325;
            self.cur_word_len = 0;
        }
    }

    #[inline(always)]
    pub fn keys(&self, pstate: u8) -> [u64; 10] {
        let ord2 = ((self.hist[6] as u64) << 16) | ((self.hist[7] as u64) << 8) | (pstate as u64);
        let ord3 = ((self.hist[5] as u64) << 24) | ord2;
        let ord4 = ((self.hist[4] as u64) << 32) | ord3;
        let ord5 = ((self.hist[3] as u64) << 40) | ord4;
        let ord6 = hash_bytes_pstate(&self.hist[2..8], pstate);
        let skip1 = ((self.hist[5] as u64) << 16) | ((self.hist[6] as u64) << 8) | (pstate as u64);
        let w_cur = hash_pair_pstate(self.cur_word_hash, self.cur_word_len as u64, pstate);
        let w_prev = hash_pair_pstate(self.prev_word_hash, self.cur_word_hash, pstate);
        [ord2, ord3, ord4, ord5, ord6, skip1, w_cur, w_prev, ord3, ord5]
    }
}

#[derive(Clone, Debug)]
pub struct EpisodicBitCache {
    pub cap: usize,
    pub m3: FastMap<u64, (u32, u32)>,
    pub q3: VecDeque<u64>,
    pub m5: FastMap<u64, (u32, u32)>,
    pub q5: VecDeque<u64>,
}

impl EpisodicBitCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            m3: FastMap::default(),
            q3: VecDeque::with_capacity(cap.min(512) + 1),
            m5: FastMap::default(),
            q5: VecDeque::with_capacity(cap.min(512) + 1),
        }
    }

    #[inline(always)]
    pub fn get3(&self, k: u64) -> (u32, u32) {
        self.m3.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    pub fn get5(&self, k: u64) -> (u32, u32) {
        self.m5.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    pub fn record(&mut self, k3: u64, k5: u64, bit: u8) {
        Self::insert_one(&mut self.m3, &mut self.q3, self.cap, k3, bit);
        Self::insert_one(&mut self.m5, &mut self.q5, self.cap, k5, bit);
    }

    #[inline(always)]
    fn insert_one(map: &mut FastMap<u64, (u32, u32)>, q: &mut VecDeque<u64>, cap: usize, k: u64, bit: u8) {
        if let Some(entry) = map.get_mut(&k) {
            if bit == 0 { entry.0 += 1; } else { entry.1 += 1; }
            return;
        }
        if map.len() >= cap {
            if let Some(old) = q.pop_front() {
                map.remove(&old);
            }
        }
        let val = if bit == 0 { (1, 0) } else { (0, 1) };
        map.insert(k, val);
        q.push_back(k);
    }
}

#[inline(always)]
pub fn encode_features_06(
    bit_pos: u8,
    pstate: u8,
    st: &CausalState,
    chans: &[(u32, u32, u32, u32); N_CHANNELS_06],
    out: &mut [u8; N_FEATS_06],
) {
    out[0] = bit_pos;
    out[1] = pstate;
    out[2] = byte_class(st.hist[7]);
    out[3] = st.cur_word_len.min(32) as u8;

    for i in 0..N_CHANNELS_06 {
        let (c0, c1, b0, b1) = chans[i];
        write_bit_chan(c0, c1, b0, b1, &mut out[4 + 7 * i..4 + 7 * (i + 1)]);
    }

    let mut best_ord = 0usize;
    for ord in (0..=6).rev() {
        if chans[ord].0 + chans[ord].1 >= 1 {
            best_ord = ord;
            break;
        }
    }
    let (c0, c1, b0, b1) = chans[best_ord];
    let base1 = 4 + 7 * N_CHANNELS_06;
    out[base1] = best_ord as u8;
    write_bit_chan(c0, c1, b0, b1, &mut out[base1 + 1..base1 + 8]);

    let mut solid_ord = 0usize;
    for ord in (0..=6).rev() {
        if chans[ord].0 + chans[ord].1 >= 4 {
            solid_ord = ord;
            break;
        }
    }
    let (c0, c1, b0, b1) = chans[solid_ord];
    let base2 = base1 + 8;
    out[base2] = solid_ord as u8;
    write_bit_chan(c0, c1, b0, b1, &mut out[base2 + 1..base2 + 8]);
}

#[derive(Clone, Debug)]
pub struct CompactBitMemory06 {
    pub ord0: Vec<u32>,
    pub ord1: Vec<u32>,
    pub maps: [CompactBitTable; 8],
}

impl CompactBitMemory06 {
    #[inline(always)]
    pub fn read_channels(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        pstate: u8,
        use_episodic: bool,
    ) -> [(u32, u32, u32, u32); N_CHANNELS_06] {
        let prev_b = st.hist[7] as usize;
        let ks = st.keys(pstate);
        let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_06];
        chans[0] = unpack_bit_stats(self.ord0[pstate as usize]);
        chans[1] = unpack_bit_stats(self.ord1[(prev_b << 8) | (pstate as usize)]);
        for ch in 0..8 {
            chans[2 + ch] = self.maps[ch].get(ks[ch]);
        }
        if use_episodic {
            let (e3_0, e3_1) = ep.get3(ks[8]);
            let (e5_0, e5_1) = ep.get5(ks[9]);
            chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
            chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
        }
        chans
    }

    pub fn total_bytes(&self) -> usize {
        self.ord0.len() * 4
            + self.ord1.len() * 4
            + self.maps.iter().map(|m| m.byte_size()).sum::<usize>()
    }

    #[allow(dead_code)]
    pub fn total_entries(&self) -> usize {
        256 + 65536 + self.maps.iter().map(|m| m.len).sum::<usize>()
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + (256 + 65536) * 4 > data.len() {
            return Err("EOF CompactBitMemory06 ord0/ord1".into());
        }
        let mut ord0 = Vec::with_capacity(256);
        for _ in 0..256 {
            ord0.push(u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()));
            *pos += 4;
        }
        let mut ord1 = Vec::with_capacity(65536);
        for _ in 0..65536 {
            ord1.push(u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()));
            *pos += 4;
        }
        let mut maps_vec = Vec::with_capacity(8);
        for _ in 0..8 {
            maps_vec.push(CompactBitTable::read_bytes(data, pos)?);
        }
        let maps: [CompactBitTable; 8] = maps_vec.try_into().unwrap();
        Ok(Self { ord0, ord1, maps })
    }
}

/// Frozen ALANA 0.6.1 Spanish compact byte LM loaded read-only from `demo/alana_es_demo.alana`.
#[derive(Clone, Debug)]
pub struct FrozenLm06 {
    pub meta_name: String,
    pub sha256: String,
    pub memory: CompactBitMemory06,
    pub forests: [Forest; 8],
}

impl FrozenLm06 {
    /// Load and SHA-256-verify an `.alana` bundle (read-only).
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("Failed reading {}: {}", path.display(), e))?;
        let file_sha = sha256_hex(&data);
        if data.len() < 8 + 32 + 3 {
            return Err("File too small for .alana bundle".into());
        }
        let payload_len = data.len() - 32;
        let expected_sha = &data[payload_len..];
        let actual_sha = sha256_bytes(&data[..payload_len]);
        if expected_sha != actual_sha {
            return Err("SHA-256 integrity check failed on .alana bundle!".into());
        }
        if &data[0..8] != ALANA_MAGIC {
            return Err("Invalid .alana magic header".into());
        }
        let name_len = u16::from_le_bytes([data[9], data[10]]) as usize;
        let mut pos = 11;
        if pos + name_len > payload_len {
            return Err("Invalid meta_name length".into());
        }
        let meta_name = String::from_utf8_lossy(&data[pos..pos + name_len]).into_owned();
        pos += name_len;
        let memory = CompactBitMemory06::read_bytes(&data, &mut pos)?;
        let mut fvec = Vec::with_capacity(8);
        for _ in 0..8 {
            fvec.push(Forest::read_bytes(&data, &mut pos)?);
        }
        let forests: [Forest; 8] = fvec.try_into().unwrap();
        Ok(Self {
            meta_name,
            sha256: file_sha,
            memory,
            forests,
        })
    }

    /// Feed a context prompt into `(CausalState, EpisodicBitCache)` in strictly O(|prompt|) integer ops (0 FLOPs).
    pub fn feed_prompt(prompt: &[u8], use_episodic: bool) -> (CausalState, EpisodicBitCache) {
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP06_CAP);
        for &b in prompt {
            if use_episodic {
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep.record(ks[8], ks[9], bit);
                }
            }
            st.push_byte(b);
        }
        (st, ep)
    }

    /// Pure-integer `0-FLOPs` bit-by-bit ancestral byte sampler (exact ALANA 0.6.1 sampler).
    /// Executes 8 forest queries per byte, ZERO floating-point operations anywhere!
    #[inline]
    pub fn sample_byte_ancestral_int(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        use_episodic: bool,
        rng: &mut Rng64,
    ) -> (u8, usize, i64) {
        let mut row_buf = [0u8; N_FEATS_06];
        let mut pstate_u16: u16 = 1;
        let mut total_comps: usize = 0;
        let mut margin_sum_int: i64 = 0;

        for k in 0..8u8 {
            let pstate = pstate_u16 as u8;
            let chans = self.memory.read_channels(st, ep, pstate, use_episodic);
            encode_features_06(k, pstate, st, &chans, &mut row_buf);
            let (p1, comps) = self.forests[k as usize].predict_int(&row_buf);
            total_comps += comps;
            let m = ((2 * p1 as i64) - (UNIT as i64)).abs();
            margin_sum_int += m;
            let u = rng.gen_range_u64_unbiased(UNIT);
            let bit = (u < p1) as u8;
            pstate_u16 = (pstate_u16 << 1) | (bit as u16);
        }
        let chosen_byte = (pstate_u16 & 0xFF) as u8;
        (chosen_byte, total_comps, margin_sum_int)
    }

    /// Pure-integer `0-FLOPs` ungrounded ancestral continuation from `prompt` (for direct baseline comparison).
    /// Returns `(bytes, total_comps)` with `core_flops = 0, sampler_flops = 0`.
    pub fn generate_ancestral_int(
        &self,
        prompt: &str,
        max_bytes: usize,
        seed: u64,
        use_episodic: bool,
    ) -> (Vec<u8>, u64) {
        // Bound prompt window to last 512 bytes for O(1) context conditioning
        let pbytes = prompt.as_bytes();
        let slice = if pbytes.len() > 512 {
            &pbytes[pbytes.len() - 512..]
        } else {
            pbytes
        };
        let (mut st, mut ep) = Self::feed_prompt(slice, use_episodic);
        let mut rng = Rng64::new(seed);
        let mut out = Vec::with_capacity(max_bytes);
        let mut total_comps = 0u64;

        for _ in 0..max_bytes {
            let (chosen, comps, _) = self.sample_byte_ancestral_int(&st, &ep, use_episodic, &mut rng);
            total_comps += comps as u64;
            if use_episodic {
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((chosen as u16) >> (8 - k))) as u8;
                    let bit = (chosen >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep.record(ks[8], ks[9], bit);
                }
            }
            st.push_byte(chosen);
            out.push(chosen);
            if (chosen == b'\n' || chosen == b'.') && out.len() >= 12 {
                break;
            }
        }
        (out, total_comps)
    }

    /// Pure-integer `0-FLOPs` fluency score of a candidate Spanish phrasing given pre-fed context `(st0, ep0)`.
    /// Computes mean integer true-bit probability `sum(p_true_int) / (8 * len)` in `[0, UNIT]` — ZERO floats!
    pub fn score_candidate_int(
        &self,
        st0: &CausalState,
        ep0: &EpisodicBitCache,
        candidate: &[u8],
        use_episodic: bool,
    ) -> (u64, u64) {
        if candidate.is_empty() {
            return (0, 0);
        }
        let mut st = st0.clone();
        let mut ep = ep0.clone();
        let mut row_buf = [0u8; N_FEATS_06];
        let mut prob_sum: u64 = 0;
        let mut total_comps: u64 = 0;

        for &b in candidate {
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
                let chans = self.memory.read_channels(&st, &ep, pstate, use_episodic);
                encode_features_06(k, pstate, &st, &chans, &mut row_buf);
                let (p1, comps) = self.forests[k as usize].predict_int(&row_buf);
                total_comps += comps as u64;
                let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                prob_sum += p_true;
            }
            if use_episodic {
                for &(k3, k5, bit) in &ep_upd {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(b);
        }
        let mean_int_prob = prob_sum / ((candidate.len() as u64) * 8);
        (mean_int_prob, total_comps)
    }

    /// Offline evaluation-only causal BPB of a response conditioned on `prompt` under `ALANA 0.6.1`.
    /// (Never called during live `0-FLOPs` generation; used strictly for benchmark linguistic quality reporting.)
    pub fn eval_response_bpb(&self, prompt: &str, response: &[u8], use_episodic: bool) -> f64 {
        if response.is_empty() {
            return 8.0;
        }
        let pbytes = prompt.as_bytes();
        let slice = if pbytes.len() > 512 {
            &pbytes[pbytes.len() - 512..]
        } else {
            pbytes
        };
        let (mut st, mut ep) = Self::feed_prompt(slice, use_episodic);
        let mut row_buf = [0u8; N_FEATS_06];
        let log2_u = (UNIT as f64).log2();
        let mut total_bits = 0.0f64;

        for &b in response {
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
                let chans = self.memory.read_channels(&st, &ep, pstate, use_episodic);
                encode_features_06(k, pstate, &st, &chans, &mut row_buf);
                let (p1, _) = self.forests[k as usize].predict_int(&row_buf);
                let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                total_bits += log2_u - (p_true as f64).log2();
            }
            if use_episodic {
                for &(k3, k5, bit) in &ep_upd {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(b);
        }
        total_bits / (response.len() as f64)
    }
}
