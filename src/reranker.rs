//! Cross-encoder reranker metric.
//!
//! Bi-encoder cosine (the default BERT metric) scores two sentences by
//! independently embedding each and dotting the vectors. It is fast but
//! misses fine-grained semantic differences — two sentences that talk about
//! the same topic with reversed polarity ("the patient recovered" vs "the
//! patient did not recover") can get high cosine.
//!
//! A cross-encoder reranker (BGE-reranker-base) takes BOTH sentences jointly
//! through a shared transformer, attending across them, and outputs a single
//! relevance logit. This is what modern semantic-comm papers use as the
//! reference fidelity metric.

use anyhow::{Context, Result};
use fastembed::{InitOptions, RerankInitOptions, RerankerModel, TextRerank};

pub struct CrossEncoder {
    reranker: TextRerank,
}

impl CrossEncoder {
    pub fn new() -> Result<Self> {
        let reranker = TextRerank::try_new(
            RerankInitOptions::new(RerankerModel::BGERerankerBase)
                .with_show_download_progress(true),
        )
        .context("failed to initialize cross-encoder reranker")?;
        Ok(Self { reranker })
    }

    /// Relevance score: higher = more similar. The BGE reranker outputs a
    /// logit; we return it as-is so users see the native scale (typically
    /// ranges ~[-8, +8]).
    pub fn score(&self, query: &str, doc: &str) -> Result<f32> {
        let out = self.reranker.rerank(query, vec![doc], false, None)?;
        Ok(out[0].score)
    }

    /// Convenience: sigmoid of the logit to produce a probability-like [0,1]
    /// value, useful for averaging across many trials.
    pub fn score_sigmoid(&self, query: &str, doc: &str) -> Result<f64> {
        let s = self.score(query, doc)? as f64;
        Ok(1.0 / (1.0 + (-s).exp()))
    }
}

#[allow(dead_code)]
fn _silence_unused_init_options(_: InitOptions) {}
