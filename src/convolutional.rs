//! Convolutional code + soft-decision Viterbi decoder.
//!
//! This is the classical NASA rate-1/2, constraint length K=7 code with
//! generator polynomials G1 = 171₈, G2 = 133₈. Compared to Hamming(7,4) it
//! gives ≈ 3 dB additional coding gain at BER 1e-5 on AWGN — a meaningful
//! modernization of the bit-level baseline.
//!
//! Encoder emits 2 channel bits per input bit (plus K-1 = 6 terminating zero
//! bits so Viterbi can force-return to state 0). Decoder uses soft
//! channel-log-likelihood inputs for maximum performance on AWGN.
//!
//! References: Lin & Costello, "Error Control Coding", Ch. 11.

const K: usize = 7;
const STATES: usize = 1 << (K - 1); // 64 states
const G1: u32 = 0o171;
const G2: u32 = 0o133;

#[inline]
fn parity(v: u32) -> u8 {
    (v.count_ones() & 1) as u8
}

/// Output pair (c1, c2) when the encoder is in state `s` and input bit is `u`.
fn outputs(state: u32, u: u8) -> (u8, u8) {
    // Register layout: MSB = newest bit (u just shifted in at LSB? Here we
    // keep `state` as the K-1=6 most recent inputs. Effective shift register
    // content is [u, state[K-2..0]], i.e. u is newest.
    let reg = (u as u32) << (K - 1) | state; // [u | state_bits]
    let c1 = parity(reg & G1);
    let c2 = parity(reg & G2);
    (c1, c2)
}

fn next_state(state: u32, u: u8) -> u32 {
    // Shift right; drop oldest bit; new bit `u` enters at position K-2.
    ((state >> 1) | ((u as u32) << (K - 2))) & ((STATES as u32) - 1)
}

/// Encode info-bit sequence. Returns coded bits (2× length + 2·(K-1) tail).
pub fn encode(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 * (bits.len() + K - 1));
    let mut s = 0u32;
    for &u in bits {
        let (c1, c2) = outputs(s, u);
        out.push(c1);
        out.push(c2);
        s = next_state(s, u);
    }
    // Tail: flush K-1 zeros so the decoder can terminate at state 0.
    for _ in 0..(K - 1) {
        let (c1, c2) = outputs(s, 0);
        out.push(c1);
        out.push(c2);
        s = next_state(s, 0);
    }
    out
}

/// Soft-decision Viterbi decoder over AWGN.
///
/// `rx` is the received real-valued channel samples: rx[2i]=y(c1), rx[2i+1]=y(c2).
/// Returns the decoded info bits (without the tail).
pub fn decode_soft(rx: &[f64], info_len: usize) -> Vec<u8> {
    let total_steps = info_len + K - 1;
    assert_eq!(rx.len(), 2 * total_steps);

    // Branch metric is correlation with the expected BPSK mapping: 0 → +1, 1 → -1.
    // For received y and expected bit b: metric = y * (1 - 2b).
    // Accumulated path metric: maximize sum.
    const NEG_INF: f64 = f64::NEG_INFINITY;
    let mut pm = vec![NEG_INF; STATES];
    pm[0] = 0.0;
    let mut traceback = vec![vec![0u8; STATES]; total_steps];

    // Precompute outputs for every (state, u) to avoid recomputation.
    let mut out_table = vec![[(0u8, 0u8); 2]; STATES];
    for s in 0..STATES {
        for u in 0..2u8 {
            out_table[s][u as usize] = outputs(s as u32, u);
        }
    }

    for t in 0..total_steps {
        let y1 = rx[2 * t];
        let y2 = rx[2 * t + 1];
        let mut new_pm = vec![NEG_INF; STATES];
        for s in 0..STATES {
            if pm[s] == NEG_INF {
                continue;
            }
            for u in 0..2u8 {
                let (c1, c2) = out_table[s][u as usize];
                let m1 = if c1 == 0 { y1 } else { -y1 };
                let m2 = if c2 == 0 { y2 } else { -y2 };
                let cand = pm[s] + m1 + m2;
                let ns = next_state(s as u32, u) as usize;
                if cand > new_pm[ns] {
                    new_pm[ns] = cand;
                    traceback[t][ns] = ((u & 1) << 7) | (s as u8 & 0x7f);
                }
            }
        }
        pm = new_pm;
    }

    // Terminate at state 0 (because we appended K-1 zeros at the encoder).
    let mut state = 0usize;
    let mut bits_rev = Vec::with_capacity(total_steps);
    for t in (0..total_steps).rev() {
        let tb = traceback[t][state];
        let u = (tb >> 7) & 1;
        let prev = (tb & 0x7f) as usize;
        bits_rev.push(u);
        state = prev;
    }
    bits_rev.reverse();
    bits_rev.truncate(info_len);
    bits_rev
}

/// Hard-decision Viterbi (for completeness; receives bits rather than soft samples).
pub fn decode_hard(rx: &[u8], info_len: usize) -> Vec<u8> {
    // Convert hard bits to pseudo-soft (±1).
    let soft: Vec<f64> = rx.iter().map(|&b| if b == 0 { 1.0 } else { -1.0 }).collect();
    decode_soft(&soft, info_len)
}

/// Helpers for byte-aligned API.
pub fn encode_bytes(bytes: &[u8]) -> Vec<u8> {
    let bits = crate::hamming::bytes_to_bits(bytes);
    encode(&bits)
}

pub fn decode_soft_to_bytes(rx: &[f64], byte_len: usize) -> Vec<u8> {
    let bits = decode_soft(rx, byte_len * 8);
    crate::hamming::bits_to_bytes(&bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn encode_then_hard_decode_noiseless() {
        let info = vec![1u8, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1];
        let coded = encode(&info);
        // Hard channel: pass bits through unchanged.
        let decoded = decode_hard(&coded, info.len());
        assert_eq!(decoded, info);
    }

    #[test]
    fn encode_then_soft_decode_noiseless() {
        let info = vec![1u8, 1, 0, 0, 1, 0, 1];
        let coded = encode(&info);
        let rx: Vec<f64> = coded.iter().map(|&b| if b == 0 { 1.0 } else { -1.0 }).collect();
        let decoded = decode_soft(&rx, info.len());
        assert_eq!(decoded, info);
    }

    #[test]
    fn corrects_burst_of_hard_errors() {
        // Rate-1/2 K=7 code can correct many bit errors given enough spacing.
        // Here flip up to 3 bits out of 30 coded bits — Viterbi recovers.
        let info = vec![1u8, 0, 0, 1, 1, 0, 1, 0, 1, 1];
        let mut coded = encode(&info);
        // Flip bits 3, 10, 19.
        coded[3] ^= 1;
        coded[10] ^= 1;
        coded[19] ^= 1;
        let decoded = decode_hard(&coded, info.len());
        assert_eq!(decoded, info);
    }

    #[test]
    fn soft_decoder_beats_hard_at_moderate_snr() {
        // Empirical: at Eb/N0 = 4 dB, soft-decision BER should be ≤ hard-decision BER.
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let info_len = 500;
        let info: Vec<u8> = (0..info_len).map(|i| ((i * 73) & 1) as u8).collect();
        let coded = encode(&info);
        // AWGN at Es/N0 = 4 dB - 3 dB (rate 1/2) = 1 dB — for BPSK uncoded
        // this would be ≈ 5.6% BER; code should reduce it substantially.
        let eb_n0_db = 4.0f64;
        let es_n0 = 10f64.powf(eb_n0_db / 10.0) * 0.5; // rate 1/2
        let sigma = (1.0 / (2.0 * es_n0)).sqrt();
        let normal = Normal::new(0.0, sigma).unwrap();
        let rx_soft: Vec<f64> = coded
            .iter()
            .map(|&b| (if b == 0 { 1.0 } else { -1.0 }) + normal.sample(&mut rng))
            .collect();
        let rx_hard: Vec<u8> = rx_soft.iter().map(|&y| if y > 0.0 { 0 } else { 1 }).collect();

        let soft = decode_soft(&rx_soft, info_len);
        let hard = decode_hard(&rx_hard, info_len);

        let soft_err: usize = soft.iter().zip(&info).filter(|(a, b)| a != b).count();
        let hard_err: usize = hard.iter().zip(&info).filter(|(a, b)| a != b).count();
        eprintln!("soft errs: {soft_err}, hard errs: {hard_err}");
        assert!(soft_err <= hard_err, "soft {soft_err} vs hard {hard_err}");
        // Both should be small — code is strong.
        assert!((soft_err as f64) / (info_len as f64) < 0.01);
    }
}
