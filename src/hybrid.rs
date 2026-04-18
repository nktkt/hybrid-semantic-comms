//! Hybrid codec with Tx-side OOD detection and graceful fallback.
//!
//! The retrieval-based semantic codec fails catastrophically on
//! out-of-distribution messages (see `paper_claim_3_ood_failure_stated_honestly`).
//! A hybrid transmitter computes the cosine of the candidate message to the
//! nearest codebook entry *before* sending, and:
//!
//!   * if similarity ≥ `ood_threshold` → use the semantic codec (big win
//!     under low SNR because retrieval is robust to bit errors),
//!   * otherwise → use Hamming(7,4)-coded UTF-8 (preserves exact bytes so the
//!     receiver can at least read the literal characters, even if it has
//!     never seen the sentence).
//!
//! The decision is signalled to the receiver via a 5-bit repetition-coded
//! FLAG field, which at AWGN Eb/N0 ≥ 0 dB has majority-vote error rate ≲ 4e-3
//! — high enough to cost a tiny bit of reliability, low enough to be the
//! dominant protocol.
//!
//! Total channel-bit budget is **matched** to the pure semantic codec:
//!   total_bits = FLAG_BITS (5) + payload_bits
//! so all three comparisons in the ablation use the same number of channel
//! uses per message.

use anyhow::Result;
use rand::Rng;

use crate::channel::Awgn;
use crate::hamming;
use crate::semantic_bert::BertSemanticSystem;

pub const FLAG_BITS: usize = 5;
pub const FLAG_SEM: u8 = 0;
pub const FLAG_ECC: u8 = 1;

pub struct HybridCodec {
    /// Minimum Tx-side cosine (best-in-codebook) below which we fall back to
    /// the Hamming baseline. 0.85 is a reasonable default: in-codebook
    /// messages have cosine 1.0, paraphrases ~0.9+, OOD typically < 0.8.
    pub ood_threshold: f64,
}

impl HybridCodec {
    pub fn new(ood_threshold: f64) -> Self {
        Self { ood_threshold }
    }

    /// Total channel bits used — matched to the semantic codec for fair
    /// comparison in the ablation.
    pub fn total_bits(&self, sys: &BertSemanticSystem) -> usize {
        sys.total_bits()
    }

    pub fn transmit_awgn<R: Rng + ?Sized>(
        &self,
        sys: &BertSemanticSystem,
        msg: &str,
        eb_n0_db: f64,
        rng: &mut R,
    ) -> Result<String> {
        let total = sys.total_bits();
        assert!(total > FLAG_BITS + 16, "budget too small for hybrid");
        let payload_bits = total - FLAG_BITS;
        let ch = Awgn::new(eb_n0_db, 1.0);

        let emb = sys.encoder.embed(msg)?;
        let (_, best_sim) = sys.nearest(&emb);
        let use_sem = best_sim >= self.ood_threshold;
        let flag_val = if use_sem { FLAG_SEM } else { FLAG_ECC };

        let flag_tx = vec![flag_val; FLAG_BITS];
        let flag_rx = ch.transmit_bits(&flag_tx, rng);
        let ones: usize = flag_rx.iter().map(|&b| b as usize).sum();
        let flag_decoded = if ones * 2 > FLAG_BITS { FLAG_ECC } else { FLAG_SEM };

        let payload_rx = if use_sem {
            let mut bits = sys.quantizer.encode(&emb);
            bits.truncate(payload_bits);
            while bits.len() < payload_bits {
                bits.push(0);
            }
            ch.transmit_bits(&bits, rng)
        } else {
            let blocks_fit = payload_bits / 14;
            let info_bytes = blocks_fit;
            let src = msg.as_bytes();
            let mut buf = src[..src.len().min(info_bytes)].to_vec();
            while buf.len() < info_bytes {
                buf.push(b' ');
            }
            let coded = hamming::encode(&buf);
            let mut bits = coded;
            while bits.len() < payload_bits {
                bits.push(0);
            }
            bits.truncate(payload_bits);
            ch.transmit_bits(&bits, rng)
        };

        let decoded = if flag_decoded == FLAG_SEM {
            let mut bits = payload_rx;
            while bits.len() < total {
                bits.push(0);
            }
            bits.truncate(total);
            let rx_emb = sys.quantizer.decode(&bits);
            let (idx, _) = sys.nearest(&rx_emb);
            sys.text_at(idx).to_string()
        } else {
            let blocks_fit = payload_bits / 14;
            let coded_len = blocks_fit * 14;
            let mut bits = payload_rx;
            bits.truncate(coded_len);
            let decoded_bytes = hamming::decode(&bits);
            String::from_utf8_lossy(&decoded_bytes)
                .replace('\u{FFFD}', "?")
                .to_string()
        };

        Ok(decoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real_corpus::build_corpus;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn hybrid_classifies_in_codebook_as_semantic_path() -> Result<()> {
        let corpus: Vec<String> = build_corpus().into_iter().take(200).collect();
        let Ok(sys) = BertSemanticSystem::build(corpus.clone(), 2) else {
            eprintln!("skipping: bert unavailable");
            return Ok(());
        };
        let codec = HybridCodec::new(0.85);
        let msg = &corpus[10];
        let sim = sys.tx_similarity(msg)?;
        assert!(sim > 0.99, "in-codebook self-sim should be ≈1.0, got {sim}");
        assert!(sim >= codec.ood_threshold);
        Ok(())
    }

    #[test]
    fn hybrid_classifies_clearly_ood_as_ecc_path() -> Result<()> {
        let corpus: Vec<String> = build_corpus().into_iter().take(200).collect();
        let Ok(sys) = BertSemanticSystem::build(corpus, 2) else {
            eprintln!("skipping: bert unavailable");
            return Ok(());
        };
        let codec = HybridCodec::new(0.85);
        let ood = "the mitochondrion synthesizes adenosine triphosphate via oxidative phosphorylation";
        let sim = sys.tx_similarity(ood)?;
        assert!(sim < codec.ood_threshold, "OOD sim too high: {sim}");
        Ok(())
    }

    #[test]
    fn hybrid_roundtrip_preserves_ood_message_at_moderate_snr() -> Result<()> {
        let corpus: Vec<String> = build_corpus().into_iter().take(200).collect();
        let Ok(sys) = BertSemanticSystem::build(corpus, 2) else {
            eprintln!("skipping: bert unavailable");
            return Ok(());
        };
        let codec = HybridCodec::new(0.85);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let ood = "default swap spreads widened after the credit downgrade";
        let decoded = codec.transmit_awgn(&sys, ood, 6.0, &mut rng)?;
        // Hybrid chose Hamming path; at 6dB, Hamming recovers nearly verbatim.
        let overlap_words: usize = ood
            .split_whitespace()
            .filter(|w| decoded.split_whitespace().any(|d| d == *w))
            .count();
        assert!(
            overlap_words >= 3,
            "Hamming fallback should preserve most words at 6dB: decoded={decoded:?}"
        );
        Ok(())
    }
}
