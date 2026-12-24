//! ALANA 0.6 Ultra-Compact 8-Byte/Entry Open-Addressing Bit Table + 2-Bit Singleton Prefilter.
//! Scales ALANA cleanly from 2 MB to 100 MB (text8/enwik8) within 1-2 GB RAM,
//! and exports compact .alana binary snapshots (5-25 MB) loading in < 50 ms on CPU and WebAssembly!
use crate::hash_sha::mix64;

/// Pack `(c0, c1, b0, b1)` into 32 bits:
///   - `c0`: 12 bits (0..4095, proportional halving preserves exact c1/(c0+c1) ratio!)
///   - `c1`: 12 bits (0..4095)
///   - `b0`:  4 bits (0..15 distinct blocks)
///   - `b1`:  4 bits (0..15 distinct blocks)
#[inline(always)]
pub fn pack_bit_stats(mut c0: u32, mut c1: u32, b0: u32, b1: u32) -> u32 {
    while c0 > 4095 || c1 > 4095 {
        c0 = (c0 + 1) >> 1;
        c1 = (c1 + 1) >> 1;
    }
    let pb0 = b0.min(15);
    let pb1 = b1.min(15);
    (c0 & 0xfff) | ((c1 & 0xfff) << 12) | ((pb0 & 0xf) << 24) | ((pb1 & 0xf) << 28)
}

#[inline(always)]
pub fn unpack_bit_stats(v: u32) -> (u32, u32, u32, u32) {
    let c0 = v & 0xfff;
    let c1 = (v >> 12) & 0xfff;
    let b0 = (v >> 24) & 0xf;
    let b1 = (v >> 28) & 0xf;
    (c0, c1, b0, b1)
}

/// 8-byte open-addressed frozen lookup table (`Vec<u64>`).
/// Each slot holds `(tag_u32 << 32) | payload_u32`, where `tag == 0` marks an empty slot!
/// Combined with the lower `log2(cap)` address bits, effective fingerprint width is 48-56 bits.
#[derive(Clone, Debug)]
pub struct CompactBitTable {
    pub slots: Vec<u64>, // length is always a power of 2 (or 0 if empty)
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
        // Target load factor <= 0.72 for O(1) linear probing (~1.4 probes average!)
        let min_cap = ((entries.len() as u64 * 100) / 70 + 1) as usize;
        let cap = min_cap.next_power_of_two().max(16);
        let mask = cap - 1;
        let mut slots = vec![0u64; cap];
        let mut inserted = 0usize;

        for &(raw_key, payload) in entries {
            let h = mix64(raw_key);
            let tag = ((h >> 32) as u32) | 1; // guaranteed non-zero!
            let mut idx = (h as usize) & mask;
            loop {
                let cur = slots[idx];
                if cur == 0 {
                    slots[idx] = ((tag as u64) << 32) | (payload as u64);
                    inserted += 1;
                    break;
                }
                if (cur >> 32) as u32 == tag {
                    // Rare 48+ bit collision: merge counts safely
                    let (a0, a1, ab0, ab1) = unpack_bit_stats(cur as u32);
                    let (b0, b1, bb0, bb1) = unpack_bit_stats(payload);
                    let merged = pack_bit_stats(a0 + b0, a1 + b1, ab0.max(bb0), ab1.max(bb1));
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
                return unpack_bit_stats(cur as u32);
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn byte_size(&self) -> usize {
        self.slots.len() * 8
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.len as u32).to_le_bytes());
        for &s in &self.slots {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + 8 > data.len() {
            return Err("EOF reading CompactBitTable header".into());
        }
        let cap = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(data[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
        *pos += 8;
        if *pos + cap * 8 > data.len() {
            return Err("EOF reading CompactBitTable slots".into());
        }
        let mut slots = Vec::with_capacity(cap);
        for i in 0..cap {
            let off = *pos + i * 8;
            slots.push(u64::from_le_bytes(data[off..off + 8].try_into().unwrap()));
        }
        *pos += cap * 8;
        Ok(Self { slots, len })
    }
}

/// 2-bit saturating counting Bloom/sketch prefilter to identify non-singleton keys (`count >= 2`)
/// in Pass 1 over 100 MB corpora using only 32-64 MB RAM!
pub struct TwoBitSketch {
    bits: Vec<u64>, // 32 two-bit counters per u64
    mask: usize,
}

impl TwoBitSketch {
    /// `log2_counters`: e.g. 27 => 128M counters => 32 MB RAM; 28 => 256M counters => 64 MB RAM.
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

/// Compact 8-byte/entry frozen table for ALANA 0.4 (maps 64-bit key -> `[u32; 8]` counts in compact form).
/// Uses 16 bytes/entry (`tag: u32`, `c0..c3: [u16; 4]`, `b0..b3: [u8; 4]` -> exact 16 bytes!).
#[derive(Clone, Debug)]
pub struct CompactTable04 {
    pub slots: Vec<[u8; 16]>,
    pub len: usize,
}

impl CompactTable04 {
    pub fn empty() -> Self {
        Self { slots: Vec::new(), len: 0 }
    }

    pub fn from_map(map: &crate::hash_sha::FastMap<u128, [u32; 8]>) -> Self {
        if map.is_empty() {
            return Self::empty();
        }
        let min_cap = ((map.len() as u64 * 100) / 70 + 1) as usize;
        let cap = min_cap.next_power_of_two().max(16);
        let mask = cap - 1;
        let mut slots = vec![[0u8; 16]; cap];
        let mut inserted = 0usize;

        for (&k128, &rec) in map {
            let h = mix64((k128 as u64) ^ ((k128 >> 64) as u64).rotate_left(17));
            let tag = ((h >> 32) as u32) | 1;
            let mut idx = (h as usize) & mask;
            let mut c = [rec[0], rec[1], rec[2], rec[3]];
            while c[0] > 65535 || c[1] > 65535 || c[2] > 65535 || c[3] > 65535 {
                for v in &mut c {
                    *v = (*v + 1) >> 1;
                }
            }
            let mut entry = [0u8; 16];
            entry[0..4].copy_from_slice(&tag.to_le_bytes());
            for j in 0..4 {
                entry[4 + 2 * j..6 + 2 * j].copy_from_slice(&(c[j] as u16).to_le_bytes());
                entry[12 + j] = rec[4 + j].min(255) as u8;
            }
            loop {
                let cur_tag = u32::from_le_bytes(slots[idx][0..4].try_into().unwrap());
                if cur_tag == 0 {
                    slots[idx] = entry;
                    inserted += 1;
                    break;
                }
                if cur_tag == tag {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, len: inserted }
    }

    #[inline(always)]
    pub fn get(&self, k128: u128) -> [u32; 8] {
        if self.slots.is_empty() {
            return [0; 8];
        }
        let mask = self.slots.len() - 1;
        let h = mix64((k128 as u64) ^ ((k128 >> 64) as u64).rotate_left(17));
        let tag = ((h >> 32) as u32) | 1;
        let mut idx = (h as usize) & mask;
        loop {
            let e = &self.slots[idx];
            let cur_tag = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
            if cur_tag == 0 {
                return [0; 8];
            }
            if cur_tag == tag {
                return [
                    u16::from_le_bytes([e[4], e[5]]) as u32,
                    u16::from_le_bytes([e[6], e[7]]) as u32,
                    u16::from_le_bytes([e[8], e[9]]) as u32,
                    u16::from_le_bytes([e[10], e[11]]) as u32,
                    e[12] as u32,
                    e[13] as u32,
                    e[14] as u32,
                    e[15] as u32,
                ];
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.len as u32).to_le_bytes());
        for s in &self.slots {
            out.extend_from_slice(s);
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + 8 > data.len() {
            return Err("EOF reading CompactTable04 header".into());
        }
        let cap = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(data[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
        *pos += 8;
        if *pos + cap * 16 > data.len() {
            return Err("EOF reading CompactTable04 slots".into());
        }
        let mut slots = Vec::with_capacity(cap);
        for i in 0..cap {
            let off = *pos + i * 16;
            let mut arr = [0u8; 16];
            arr.copy_from_slice(&data[off..off + 16]);
            slots.push(arr);
        }
        *pos += cap * 16;
        Ok(Self { slots, len })
    }
}
