//! Baseline: classical bit-level transmission.
//!
//! Two variants are supported so the comparison is meaningful:
//!
//! * `transmit_utf8_full` — send the entire UTF-8 encoding of the message over
//!   the BSC. This uses MORE bits than the semantic system, so any advantage of
//!   semantic-comm here is a conservative lower bound.
//! * `transmit_utf8_matched_rate` — truncate/pad to exactly the semantic
//!   system's bit budget. This is the rate-matched comparison Weaver's framing
//!   actually calls for: same bandwidth, which scheme preserves more meaning?

use rand::Rng;

use crate::channel::Bsc;

pub struct BaselineDecoded {
    pub text: String,
    pub bits_sent: usize,
}

/// Send the full UTF-8 bytes of `message` over BSC, lossless-rate (no matching).
pub fn transmit_utf8_full<R: Rng + ?Sized>(message: &str, channel: Bsc, rng: &mut R) -> BaselineDecoded {
    let bytes = message.as_bytes().to_vec();
    let bits = bytes.len() * 8;
    let rx = channel.transmit_bytes(&bytes, rng);
    let text = String::from_utf8_lossy(&rx).replace('\u{FFFD}', "?").to_string();
    BaselineDecoded { text, bits_sent: bits }
}

/// Rate-matched baseline: truncate message to `budget_bits` (8-bit aligned),
/// transmit over BSC, then decode, padding the truncated tail with spaces.
pub fn transmit_utf8_matched<R: Rng + ?Sized>(
    message: &str,
    budget_bits: usize,
    channel: Bsc,
    rng: &mut R,
) -> BaselineDecoded {
    let byte_budget = budget_bits / 8;
    let src = message.as_bytes();
    let take = src.len().min(byte_budget);
    let mut buf = src[..take].to_vec();
    // Pad with spaces up to budget — so the receiver sees a consistent length.
    while buf.len() < byte_budget {
        buf.push(b' ');
    }
    let rx = channel.transmit_bytes(&buf, rng);
    let text = String::from_utf8_lossy(&rx).replace('\u{FFFD}', "?").to_string();
    BaselineDecoded {
        text,
        bits_sent: byte_budget * 8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn zero_noise_baseline_preserves_text() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let r = transmit_utf8_full("the cat ran", Bsc::new(0.0), &mut rng);
        assert_eq!(r.text, "the cat ran");
    }

    #[test]
    fn nonzero_noise_baseline_corrupts_text() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let r = transmit_utf8_full(
            "the cat ran to the garden and saw a ball",
            Bsc::new(0.1),
            &mut rng,
        );
        assert_ne!(r.text, "the cat ran to the garden and saw a ball");
    }
}
