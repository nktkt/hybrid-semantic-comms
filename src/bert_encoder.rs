//! Real semantic encoder: sentence-transformer (BAAI-bge-small-en-v1.5, 384-dim)
//! via the `fastembed` ONNX runtime. This replaces the toy LSA encoder with a
//! deep-learned embedding that actually captures compositional meaning.
//!
//! The model is downloaded and cached on first use (~130 MB to
//! `~/.cache/fastembed_cache`).

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use nalgebra::{DMatrix, DVector};

pub struct BertEncoder {
    model: TextEmbedding,
    pub dim: usize,
}

impl BertEncoder {
    pub fn new() -> Result<Self> {
        let model = TextEmbedding::try_new(
            InitOptions::new(EmbeddingModel::BGESmallENV15).with_show_download_progress(true),
        )
        .context("failed to initialize sentence-transformer (model download)")?;
        // BGE-small-en-v1.5 emits 384-dim vectors.
        Ok(Self { model, dim: 384 })
    }

    pub fn embed(&self, text: &str) -> Result<DVector<f64>> {
        let out = self.model.embed(vec![text.to_string()], None)?;
        let v = &out[0];
        let mut e = DVector::<f64>::zeros(self.dim);
        for (i, &x) in v.iter().enumerate() {
            e[i] = x as f64;
        }
        // Normalize (BGE outputs are already unit-norm but reassert for safety).
        let n = e.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        e /= n;
        Ok(e)
    }

    /// Batch embed — much faster than calling `embed` in a loop.
    pub fn embed_batch(&self, texts: &[String]) -> Result<DMatrix<f64>> {
        let out = self.model.embed(texts.to_vec(), None)?;
        let n = texts.len();
        let mut m = DMatrix::<f64>::zeros(n, self.dim);
        for (i, v) in out.iter().enumerate() {
            let mut row = DVector::<f64>::zeros(self.dim);
            for (j, &x) in v.iter().enumerate() {
                row[j] = x as f64;
            }
            let nrm = row.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            row /= nrm;
            for j in 0..self.dim {
                m[(i, j)] = row[j];
            }
        }
        Ok(m)
    }
}

pub fn cosine(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na < 1e-12 || nb < 1e-12 {
        0.0
    } else {
        dot / (na * nb)
    }
}
