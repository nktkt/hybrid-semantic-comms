//! Hamming(7,4) error-correcting code.
//!
//! Encodes every 4 data bits into 7 channel bits (rate 4/7), can correct any
//! single-bit error per block. This is the canonical minimal ECC and makes the
//! bit-level baseline a non-trivial opponent: a BSC with p ≤ 0.5/7 ≈ 0.07 is
//! effectively tolerable to the baseline.
//!
//! Generator (systematic form):
//!   c = [d0 d1 d2 d3 p0 p1 p2]
//!   p0 = d0 ⊕ d1 ⊕ d3
//!   p1 = d0 ⊕ d2 ⊕ d3
//!   p2 = d1 ⊕ d2 ⊕ d3
//!
//! Decoding uses the standard syndrome-to-error-position table.

/// Encode a byte stream to Hamming(7,4) coded bits. Each input byte becomes
/// two 7-bit code blocks (14 bits), so output length = bytes * 14.
pub fn encode(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 14);
    for &byte in bytes {
        for nibble_hi in [1u8, 0u8] {
            let n = if nibble_hi == 1 { byte >> 4 } else { byte & 0x0f };
            let d = [
                (n >> 0) & 1,
                (n >> 1) & 1,
                (n >> 2) & 1,
                (n >> 3) & 1,
            ];
            let p0 = d[0] ^ d[1] ^ d[3];
            let p1 = d[0] ^ d[2] ^ d[3];
            let p2 = d[1] ^ d[2] ^ d[3];
            out.extend_from_slice(&[d[0], d[1], d[2], d[3], p0, p1, p2]);
        }
    }
    out
}

/// Decode bit stream back to bytes, correcting any single-bit error per 7-bit
/// block. Returns `bytes` where `bytes.len() * 14 == bits.len()`.
pub fn decode(bits: &[u8]) -> Vec<u8> {
    assert_eq!(bits.len() % 14, 0, "not aligned to Hamming(7,4) byte-blocks");
    let mut out = Vec::with_capacity(bits.len() / 14);
    for chunk in bits.chunks(14) {
        let hi = decode_block(&chunk[..7]);
        let lo = decode_block(&chunk[7..]);
        out.push((hi << 4) | lo);
    }
    out
}

fn decode_block(block: &[u8]) -> u8 {
    // syndrome bits
    let s0 = block[0] ^ block[1] ^ block[3] ^ block[4];
    let s1 = block[0] ^ block[2] ^ block[3] ^ block[5];
    let s2 = block[1] ^ block[2] ^ block[3] ^ block[6];
    let syndrome = (s2 << 2) | (s1 << 1) | s0;
    // Syndrome → error position (1-indexed into the 7-bit block, reordered for
    // systematic [d0 d1 d2 d3 p0 p1 p2]).
    let err_pos = match syndrome {
        0b000 => None,
        0b011 => Some(0), // d0
        0b101 => Some(1), // d1
        0b110 => Some(2), // d2
        0b111 => Some(3), // d3
        0b001 => Some(4), // p0
        0b010 => Some(5), // p1
        0b100 => Some(6), // p2
        _ => None,
    };
    let mut b = [0u8; 7];
    b.copy_from_slice(&block[..7]);
    if let Some(p) = err_pos {
        b[p] ^= 1;
    }
    b[0] | (b[1] << 1) | (b[2] << 2) | (b[3] << 3)
}

/// Convenience: pack/unpack bytes for transmission over a bit channel.
pub fn bytes_to_bits(bytes: &[u8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(bytes.len() * 8);
    for &b in bytes {
        for i in 0..8 {
            bits.push((b >> i) & 1);
        }
    }
    bits
}

pub fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len().div_ceil(8));
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            b |= (bit & 1) << i;
        }
        out.push(b);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamming_roundtrip_no_errors() {
        let input = b"Hello semantic comms!";
        let encoded = encode(input);
        let decoded = decode(&encoded);
        assert_eq!(decoded, input);
    }

    #[test]
    fn hamming_corrects_single_bit_error_per_block() {
        let input = b"The quick brown fox";
        let mut encoded = encode(input);
        // Flip 1 bit in every 7-bit block — Hamming(7,4) should correct all.
        for i in 0..encoded.len() / 7 {
            encoded[i * 7 + (i % 7)] ^= 1;
        }
        let decoded = decode(&encoded);
        assert_eq!(decoded, input);
    }

    #[test]
    fn hamming_detects_but_may_miscorrect_double_errors() {
        // With 2 bit errors per block, Hamming(7,4) can't guarantee correction.
        // We just verify it doesn't panic and produces something.
        let input = b"X";
        let mut encoded = encode(input);
        encoded[0] ^= 1;
        encoded[1] ^= 1;
        let decoded = decode(&encoded);
        assert_eq!(decoded.len(), 1);
    }
}
