//! Channel models.
//!
//! `Bsc`: Binary Symmetric Channel — each transmitted bit is flipped with
//! probability `p`, independently. Derived from the AWGN channel with BPSK
//! modulation and hard-decision demodulation, so the two are linked analytically.
//!
//! `Awgn`: Additive White Gaussian Noise channel with BPSK modulation.
//! Parameterized by Eb/N0 (energy-per-bit to noise-spectral-density ratio in dB),
//! the standard physical-layer figure of merit.

use rand::Rng;
use rand_distr::{Distribution, Normal};

#[derive(Clone, Copy)]
pub struct Bsc {
    pub p: f64,
}

impl Bsc {
    pub fn new(p: f64) -> Self {
        assert!((0.0..=1.0).contains(&p));
        Self { p }
    }

    pub fn transmit_bits<R: Rng + ?Sized>(&self, bits: &[u8], rng: &mut R) -> Vec<u8> {
        bits.iter()
            .map(|&b| if rng.gen_bool(self.p) { b ^ 1 } else { b })
            .collect()
    }

    pub fn transmit_bytes<R: Rng + ?Sized>(&self, bytes: &[u8], rng: &mut R) -> Vec<u8> {
        // Serialize into bits, flip per-bit, reassemble.
        let mut out = Vec::with_capacity(bytes.len());
        for &byte in bytes {
            let mut b = byte;
            for i in 0..8 {
                if rng.gen_bool(self.p) {
                    b ^= 1 << i;
                }
            }
            out.push(b);
        }
        out
    }
}

/// AWGN + BPSK channel. Each bit → ±√Eb; add Gaussian noise of variance N0/2;
/// hard-decision demod returns a bit. Parameterized by Eb/N0 in dB.
#[derive(Clone, Copy)]
pub struct Awgn {
    pub eb_over_n0_db: f64,
    pub coding_rate: f64, // bits of information per channel use (e.g. 4/7 for Hamming)
}

impl Awgn {
    pub fn new(eb_over_n0_db: f64, coding_rate: f64) -> Self {
        assert!(coding_rate > 0.0 && coding_rate <= 1.0);
        Self {
            eb_over_n0_db,
            coding_rate,
        }
    }

    /// Equivalent BSC crossover probability under hard-decision demod:
    ///   p = Q(sqrt(2 * Es/N0)),  Es/N0 = coding_rate * Eb/N0.
    pub fn equivalent_ber(&self) -> f64 {
        let eb_n0 = 10f64.powf(self.eb_over_n0_db / 10.0);
        let es_n0 = eb_n0 * self.coding_rate;
        q_function((2.0 * es_n0).sqrt())
    }

    pub fn transmit_bits<R: Rng + ?Sized>(&self, bits: &[u8], rng: &mut R) -> Vec<u8> {
        let eb_n0 = 10f64.powf(self.eb_over_n0_db / 10.0);
        let es_n0 = eb_n0 * self.coding_rate;
        // Eb = 1, so Es = coding_rate; noise sigma from Es/N0 = Es/(2 sigma^2).
        let sigma = (1.0 / (2.0 * es_n0)).sqrt();
        let normal = Normal::new(0.0, sigma).unwrap();
        bits.iter()
            .map(|&b| {
                let s = if b == 1 { 1.0 } else { -1.0 };
                let y = s + normal.sample(rng);
                if y > 0.0 { 1 } else { 0 }
            })
            .collect()
    }

    pub fn transmit_bytes<R: Rng + ?Sized>(&self, bytes: &[u8], rng: &mut R) -> Vec<u8> {
        let bits = crate::hamming::bytes_to_bits(bytes);
        let rx = self.transmit_bits(&bits, rng);
        crate::hamming::bits_to_bytes(&rx)
    }
}

/// Gaussian Q-function (tail of standard normal) via erfc.
pub fn q_function(x: f64) -> f64 {
    0.5 * erfc(x / std::f64::consts::SQRT_2)
}

/// Abramowitz–Stegun 7.1.26 — max error ~1.5e-7.
fn erfc(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    1.0 - sign * y
}

/// Shannon capacity of a BSC with crossover probability p, in bits/channel-use.
pub fn bsc_capacity(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return if p == 0.5 { 0.0 } else { 1.0 };
    }
    let h = -p * p.log2() - (1.0 - p) * (1.0 - p).log2();
    1.0 - h
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn bsc_empirical_flip_rate_matches_p() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let bsc = Bsc::new(0.1);
        let bits = vec![0u8; 100_000];
        let out = bsc.transmit_bits(&bits, &mut rng);
        let flips: usize = out.iter().map(|&b| b as usize).sum();
        let rate = flips as f64 / bits.len() as f64;
        assert!((rate - 0.1).abs() < 0.01, "rate={rate}");
    }

    #[test]
    fn capacity_endpoints() {
        assert!((bsc_capacity(0.0) - 1.0).abs() < 1e-9);
        assert!(bsc_capacity(0.5).abs() < 1e-9);
        assert!(bsc_capacity(0.1) > 0.5);
    }

    #[test]
    fn q_function_known_values() {
        // Q(0) = 0.5
        assert!((q_function(0.0) - 0.5).abs() < 1e-6);
        // Q(1) ≈ 0.1587
        assert!((q_function(1.0) - 0.1587).abs() < 1e-3);
        // Q(2) ≈ 0.0228
        assert!((q_function(2.0) - 0.0228).abs() < 1e-3);
    }

    #[test]
    fn awgn_equivalent_ber_matches_theory() {
        // At Eb/N0 = 6 dB, uncoded BPSK (rate=1) gives BER ≈ 2.39e-3.
        let ch = Awgn::new(6.0, 1.0);
        let theoretical = ch.equivalent_ber();
        assert!((theoretical - 2.388e-3).abs() < 1e-4, "got {theoretical}");
    }

    #[test]
    fn awgn_empirical_ber_matches_theory() {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let ch = Awgn::new(6.0, 1.0);
        let n = 200_000usize;
        let bits = vec![0u8; n];
        let rx = ch.transmit_bits(&bits, &mut rng);
        let errs: usize = rx.iter().map(|&b| b as usize).sum();
        let emp = errs as f64 / n as f64;
        let theor = ch.equivalent_ber();
        assert!((emp - theor).abs() < 0.002, "emp={emp} theor={theor}");
    }
}
