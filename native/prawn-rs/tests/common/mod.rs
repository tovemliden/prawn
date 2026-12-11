//! Shared helpers for the integration tests: a display-list builder and a PRNG.
#![allow(dead_code)]

/// Builds serialized display lists (little-endian, DISPLAYLIST.md 2).
#[derive(Default, Clone)]
pub struct Dl {
    pub width: f64,
    pub height: f64,
    pub flags: u16,
    pub bg: [u8; 4],
    pub n_ops: Option<u32>,
    pub ops: Vec<u32>,
    pub f32s: Vec<f32>,
    pub u32s: Vec<u32>,
    pub u8s: Vec<u8>,
    pub count: u32,
}

impl Dl {
    pub fn new(w: f64, h: f64) -> Dl {
        Dl {
            width: w,
            height: h,
            ..Dl::default()
        }
    }
    pub fn op(&mut self, words: &[u32]) -> &mut Dl {
        self.ops.extend_from_slice(words);
        self.count += 1;
        self
    }
    pub fn f(&mut self, v: &[f32]) -> u32 {
        let o = self.f32s.len() as u32;
        self.f32s.extend_from_slice(v);
        o
    }
    pub fn u(&mut self, v: &[u32]) -> u32 {
        let o = self.u32s.len() as u32;
        self.u32s.extend_from_slice(v);
        o
    }
    pub fn b(&mut self, v: &[u8]) -> u32 {
        let o = self.u8s.len() as u32;
        self.u8s.extend_from_slice(v);
        o
    }
    /// A triangle item, black, nonzero.
    pub fn triangle(&mut self) -> &mut Dl {
        let c = self.b(&[0, 0, 0, 255]);
        let r = self.b(&[0]);
        let ic = self.u(&[1]);
        let cc = self.u(&[3]);
        let xy = self.f(&[1.0, 1.0, 9.0, 2.0, 4.0, 8.0]);
        self.op(&[3, 10, 1, c, r, ic, 1, cc, 3, xy])
    }
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"PRAWNDL\0");
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&64u32.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&self.bg);
        out.extend_from_slice(&self.n_ops.unwrap_or(self.count).to_le_bytes());
        for n in [
            self.ops.len(),
            self.f32s.len(),
            self.u32s.len(),
            self.u8s.len(),
        ] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        out.extend_from_slice(&[0; 8]);
        for w in &self.ops {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for v in &self.f32s {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for w in &self.u32s {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&self.u8s);
        out
    }
}

/// xorshift64*: a deterministic generator for mutation fuzzing.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}
