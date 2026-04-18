//! Uniform scalar quantizer: embedding (Vec<f64> in [-1, 1]) ↔ bit vector.
//!
//! Each dimension uses `bits_per_dim` bits of precision. The encoder maps the
//! component into `[0, 2^bits)` and encodes as a binary-reflected Gray code so
//! that a single bit flip from the channel produces a one-level magnitude error
//! instead of a potentially large numerical jump — this matters because the
//! BSC treats each bit independently and we want graceful degradation.

use nalgebra::DVector;

#[derive(Clone, Copy)]
pub struct Quantizer {
    pub dim: usize,
    pub bits_per_dim: usize,
    pub clip: f64,
}

impl Quantizer {
    pub fn new(dim: usize, bits_per_dim: usize) -> Self {
        assert!((1..=16).contains(&bits_per_dim));
        Self {
            dim,
            bits_per_dim,
            clip: 1.0,
        }
    }

    pub fn total_bits(&self) -> usize {
        self.dim * self.bits_per_dim
    }

    pub fn encode(&self, emb: &DVector<f64>) -> Vec<u8> {
        assert_eq!(emb.len(), self.dim);
        let levels = 1u32 << self.bits_per_dim;
        let max_level = levels - 1;
        let mut bits = Vec::with_capacity(self.total_bits());
        for i in 0..self.dim {
            let x = (emb[i] / self.clip).clamp(-1.0, 1.0);
            let norm = (x + 1.0) * 0.5; // [0, 1]
            let q = (norm * max_level as f64).round() as u32;
            let q = q.min(max_level);
            let gray = q ^ (q >> 1);
            for b in (0..self.bits_per_dim).rev() {
                bits.push(((gray >> b) & 1) as u8);
            }
        }
        bits
    }

    pub fn decode(&self, bits: &[u8]) -> DVector<f64> {
        assert_eq!(bits.len(), self.total_bits());
        let levels = 1u32 << self.bits_per_dim;
        let max_level = levels - 1;
        let mut out = DVector::<f64>::zeros(self.dim);
        for i in 0..self.dim {
            let mut gray = 0u32;
            for b in 0..self.bits_per_dim {
                gray = (gray << 1) | bits[i * self.bits_per_dim + b] as u32;
            }
            // Inverse Gray code.
            let mut q = gray;
            let mut shift = 1;
            while shift < self.bits_per_dim {
                q ^= q >> shift;
                shift *= 2;
            }
            q &= max_level;
            let norm = q as f64 / max_level as f64;
            out[i] = (norm * 2.0 - 1.0) * self.clip;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizer_roundtrip_is_close() {
        let q = Quantizer::new(8, 6);
        let mut v = DVector::<f64>::zeros(8);
        for i in 0..8 {
            v[i] = (i as f64 - 3.5) / 4.0;
        }
        let b = q.encode(&v);
        let r = q.decode(&b);
        for i in 0..8 {
            assert!((v[i] - r[i]).abs() < 0.05, "dim {i}: {} vs {}", v[i], r[i]);
        }
    }

    #[test]
    fn gray_code_single_bit_flip_is_one_level() {
        let q = Quantizer::new(1, 4);
        let mut v = DVector::<f64>::zeros(1);
        v[0] = 0.1;
        let mut b = q.encode(&v);
        let before = q.decode(&b)[0];
        // Flip LSB — Gray code guarantees adjacent level.
        let last = b.len() - 1;
        b[last] ^= 1;
        let after = q.decode(&b)[0];
        let step = 2.0 / ((1u32 << 4) - 1) as f64;
        assert!(
            (before - after).abs() < step * 1.5,
            "gray-adjacent flip gave Δ={}",
            (before - after).abs()
        );
    }
}
