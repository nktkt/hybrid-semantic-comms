//! Semantic transmitter/receiver.
//!
//! Transmitter: sentence → LSA embedding → Gray-coded scalar quantization → bits.
//! Channel: BSC.
//! Receiver: noisy bits → noisy embedding → nearest-neighbor lookup in the
//! shared codebook of pre-embedded corpus sentences.
//!
//! This is the core semantic-communications primitive: the receiver reconstructs
//! meaning by snapping to the closest legal message, not by attempting to
//! recover every transmitted bit.

use nalgebra::{DMatrix, DVector};
use rand::Rng;

use crate::channel::Bsc;
use crate::lsa::LsaEncoder;
use crate::quantizer::Quantizer;

pub struct SemanticSystem {
    pub encoder: LsaEncoder,
    pub quantizer: Quantizer,
    pub codebook_texts: Vec<String>,
    codebook_embeddings: DMatrix<f64>,
}

impl SemanticSystem {
    pub fn build(corpus: Vec<String>, emb_dim: usize, bits_per_dim: usize) -> Self {
        let encoder = LsaEncoder::train(&corpus, emb_dim);
        let quantizer = Quantizer::new(encoder.dim, bits_per_dim);
        let codebook_embeddings = encoder.embed_all(&corpus);
        SemanticSystem {
            encoder,
            quantizer,
            codebook_texts: corpus,
            codebook_embeddings,
        }
    }

    pub fn total_bits(&self) -> usize {
        self.quantizer.total_bits()
    }

    pub fn transmit<R: Rng + ?Sized>(
        &self,
        message: &str,
        channel: Bsc,
        rng: &mut R,
    ) -> SemanticDecoded {
        let emb = self.encoder.embed(message);
        let bits = self.quantizer.encode(&emb);
        let rx_bits = channel.transmit_bits(&bits, rng);
        let rx_emb = self.quantizer.decode(&rx_bits);
        let (idx, score) = self.nearest(&rx_emb);
        SemanticDecoded {
            text: self.codebook_texts[idx].clone(),
            codebook_index: idx,
            similarity: score,
            bits_sent: bits.len(),
        }
    }

    fn nearest(&self, query: &DVector<f64>) -> (usize, f64) {
        // Normalize query; codebook rows are already normalized by embed().
        let qn: f64 = query.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        let mut best = (0usize, f64::NEG_INFINITY);
        for i in 0..self.codebook_embeddings.nrows() {
            let row = self.codebook_embeddings.row(i);
            let dot: f64 = row.iter().zip(query.iter()).map(|(a, b)| a * b).sum();
            let sim = dot / qn;
            if sim > best.1 {
                best = (i, sim);
            }
        }
        best
    }
}

pub struct SemanticDecoded {
    pub text: String,
    pub codebook_index: usize,
    pub similarity: f64,
    pub bits_sent: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::build_corpus;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn zero_noise_preserves_meaning() {
        // At zero channel noise, the only error source is quantization loss.
        // We don't require exact text recovery (a scalar quantizer at finite
        // rate can snap to a semantic neighbor), but the decoded sentence
        // MUST have near-unit cosine similarity to the sent one in the
        // semantic embedding space.
        let corpus = build_corpus();
        let sys = SemanticSystem::build(corpus.clone(), 32, 6);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let ch = Bsc::new(0.0);
        for idx in [0, 50, 123, 400, 777] {
            let msg = &corpus[idx % corpus.len()];
            let dec = sys.transmit(msg, ch, &mut rng);
            let s = crate::lsa::cosine(&sys.encoder.embed(msg), &sys.encoder.embed(&dec.text));
            assert!(
                s > 0.95,
                "zero-noise semantic sim too low at idx {idx}: sent=\"{msg}\" got=\"{}\" cos={s}",
                dec.text
            );
        }
    }

    #[test]
    fn higher_rate_quantizer_gives_exact_recovery_at_zero_noise() {
        // If we give the quantizer enough bits, zero-noise recovery IS exact.
        // This pins down the claim: quantization rate trades off bit-budget
        // against Level-A (exact) fidelity; Level-B (meaning) is already high.
        let corpus = build_corpus();
        let sys = SemanticSystem::build(corpus.clone(), 48, 10);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let ch = Bsc::new(0.0);
        let mut exact = 0;
        let total = 30usize;
        for i in 0..total {
            let msg = &corpus[(i * 41) % corpus.len()];
            let dec = sys.transmit(msg, ch, &mut rng);
            if dec.text == *msg {
                exact += 1;
            }
        }
        assert!(
            exact as f64 / total as f64 > 0.85,
            "exact recovery rate at high-rate quantizer too low: {}/{}",
            exact, total
        );
    }

    #[test]
    fn moderate_noise_preserves_semantics_on_average() {
        let corpus = build_corpus();
        let sys = SemanticSystem::build(corpus.clone(), 32, 6);
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let ch = Bsc::new(0.02);
        let mut sim_sum = 0.0;
        let trials = 100usize;
        for t in 0..trials {
            let msg = &corpus[(t * 37) % corpus.len()];
            let dec = sys.transmit(msg, ch, &mut rng);
            let sent = sys.encoder.embed(msg);
            let recv = sys.encoder.embed(&dec.text);
            sim_sum += crate::lsa::cosine(&sent, &recv);
        }
        let avg = sim_sum / trials as f64;
        assert!(avg > 0.8, "avg semantic similarity too low at BER=0.02: {avg}");
    }
}
