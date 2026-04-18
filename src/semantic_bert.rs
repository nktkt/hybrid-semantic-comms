//! Full semantic transmission system using the BERT encoder.
//!
//! Pipeline:
//!   message → BERT embedding (384-dim) → scalar quantization → bits
//!     → AWGN + BPSK channel (or BSC)
//!     → quantizer inverse → noisy embedding
//!     → nearest-neighbor over pre-embedded codebook → decoded message
//!
//! The codebook is a large, domain-diverse sentence set. Under enough noise
//! for the baseline to fail, the nearest-neighbor snap still recovers the
//! correct TOPIC — exactly the Weaver Level-B claim.

use anyhow::Result;
use nalgebra::{DMatrix, DVector};
use rand::Rng;

use crate::bert_encoder::BertEncoder;
use crate::channel::{Awgn, Bsc};
use crate::quantizer::Quantizer;

pub struct BertSemanticSystem {
    pub encoder: BertEncoder,
    pub quantizer: Quantizer,
    pub codebook_texts: Vec<String>,
    codebook_embeddings: DMatrix<f64>,
}

impl BertSemanticSystem {
    pub fn build(corpus: Vec<String>, bits_per_dim: usize) -> Result<Self> {
        let encoder = BertEncoder::new()?;
        let quantizer = Quantizer::new(encoder.dim, bits_per_dim);
        eprintln!(
            "embedding {} corpus sentences with BERT (this may take a minute) ...",
            corpus.len()
        );
        let codebook_embeddings = encoder.embed_batch(&corpus)?;
        Ok(Self {
            encoder,
            quantizer,
            codebook_texts: corpus,
            codebook_embeddings,
        })
    }

    pub fn total_bits(&self) -> usize {
        self.quantizer.total_bits()
    }

    pub fn transmit_bsc<R: Rng + ?Sized>(
        &self,
        message: &str,
        channel: Bsc,
        rng: &mut R,
    ) -> Result<SemanticDecoded> {
        let emb = self.encoder.embed(message)?;
        let bits = self.quantizer.encode(&emb);
        let rx = channel.transmit_bits(&bits, rng);
        let rx_emb = self.quantizer.decode(&rx);
        Ok(self.finish(rx_emb, bits.len()))
    }

    pub fn transmit_awgn<R: Rng + ?Sized>(
        &self,
        message: &str,
        channel: Awgn,
        rng: &mut R,
    ) -> Result<SemanticDecoded> {
        let emb = self.encoder.embed(message)?;
        let bits = self.quantizer.encode(&emb);
        let rx = channel.transmit_bits(&bits, rng);
        let rx_emb = self.quantizer.decode(&rx);
        Ok(self.finish(rx_emb, bits.len()))
    }

    fn finish(&self, rx_emb: DVector<f64>, bits_sent: usize) -> SemanticDecoded {
        let (idx, sim) = self.nearest(&rx_emb);
        SemanticDecoded {
            text: self.codebook_texts[idx].clone(),
            codebook_index: idx,
            similarity: sim,
            bits_sent,
        }
    }

    pub fn nearest(&self, query: &DVector<f64>) -> (usize, f64) {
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

    /// Tx-side OOD detector: for a candidate message, return the cosine of its
    /// embedding to the nearest codebook entry. Values near 1.0 mean
    /// in-codebook (or very close paraphrase); values ≲ 0.85 mean OOD.
    pub fn tx_similarity(&self, message: &str) -> Result<f64> {
        let emb = self.encoder.embed(message)?;
        Ok(self.nearest(&emb).1)
    }

    pub fn text_at(&self, idx: usize) -> &str {
        &self.codebook_texts[idx]
    }
}

pub struct SemanticDecoded {
    pub text: String,
    pub codebook_index: usize,
    pub similarity: f64,
    pub bits_sent: usize,
}
