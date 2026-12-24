//! Ultra-Compact 8-Byte/Entry Open-Addressing Bit Table (identical binary format to ALANA 0.6.1).
use crate::hash_sha::mix64;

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
