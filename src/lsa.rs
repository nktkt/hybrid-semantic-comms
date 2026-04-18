//! Latent Semantic Analysis encoder.
//!
//! Fits a TF-IDF projection followed by truncated SVD on a training corpus.
//! The rank-`k` left-singular subspace becomes the semantic embedding space.
//! New sentences are projected via the same TF-IDF weighting and right-singular
//! vectors into a dense `k`-dim vector.

use nalgebra::{DMatrix, DVector};
use std::collections::HashMap;

use crate::corpus::tokenize;

pub struct LsaEncoder {
    vocab: HashMap<String, usize>,
    idf: DVector<f64>,
    // V_k: (vocab, k) — right singular vectors, used to project tf-idf rows
    projection: DMatrix<f64>,
    // Embedding scale: singular values kept on the projection so embeddings
    // live in a space where Euclidean ≈ semantic distance.
    singular: DVector<f64>,
    pub dim: usize,
}

impl LsaEncoder {
    /// Train an LSA encoder on `corpus` with target embedding dim `k`.
    pub fn train(corpus: &[String], k: usize) -> Self {
        // 1. Vocabulary: all tokens appearing in the corpus.
        let mut vocab: HashMap<String, usize> = HashMap::new();
        for doc in corpus {
            for tok in tokenize(doc) {
                let next = vocab.len();
                vocab.entry(tok).or_insert(next);
            }
        }
        let v = vocab.len();
        let n = corpus.len();

        // 2. Raw term-frequency matrix (n docs × v terms).
        let mut tf = DMatrix::<f64>::zeros(n, v);
        let mut df = vec![0usize; v];
        for (i, doc) in corpus.iter().enumerate() {
            let toks = tokenize(doc);
            let mut seen = vec![false; v];
            for t in &toks {
                if let Some(&j) = vocab.get(t) {
                    tf[(i, j)] += 1.0;
                    if !seen[j] {
                        df[j] += 1;
                        seen[j] = true;
                    }
                }
            }
        }

        // 3. IDF with smoothing.
        let mut idf = DVector::<f64>::zeros(v);
        for j in 0..v {
            idf[j] = ((n as f64 + 1.0) / (df[j] as f64 + 1.0)).ln() + 1.0;
        }

        // 4. TF-IDF and L2-normalize rows so cosine = dot.
        let mut tfidf = tf.clone();
        for i in 0..n {
            for j in 0..v {
                tfidf[(i, j)] *= idf[j];
            }
            let norm = tfidf.row(i).iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-12 {
                for j in 0..v {
                    tfidf[(i, j)] /= norm;
                }
            }
        }

        // 5. Truncated SVD: tfidf = U Σ V^T. We keep V_k and Σ_k.
        let k = k.min(v).min(n);
        let svd = tfidf.svd(true, true);
        let vt = svd.v_t.expect("V^T requested");
        let sigma = svd.singular_values;

        let mut projection = DMatrix::<f64>::zeros(v, k);
        let mut singular = DVector::<f64>::zeros(k);
        for i in 0..k {
            // v_t row i is the i-th right singular vector (length v)
            for j in 0..v {
                projection[(j, i)] = vt[(i, j)];
            }
            singular[i] = sigma[i];
        }

        LsaEncoder {
            vocab,
            idf,
            projection,
            singular,
            dim: k,
        }
    }

    /// Project a sentence into the semantic embedding space.
    ///
    /// Returns an L2-normalized vector so cosine similarity reduces to dot product.
    pub fn embed(&self, sentence: &str) -> DVector<f64> {
        let v = self.vocab.len();
        let mut tfidf = DVector::<f64>::zeros(v);
        for t in tokenize(sentence) {
            if let Some(&j) = self.vocab.get(&t) {
                tfidf[j] += 1.0;
            }
        }
        for j in 0..v {
            tfidf[j] *= self.idf[j];
        }
        let norm = tfidf.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            tfidf /= norm;
        }

        // e = V_k^T · tfidf, then scale by singular values.
        let mut emb = DVector::<f64>::zeros(self.dim);
        for i in 0..self.dim {
            let mut acc = 0.0;
            for j in 0..v {
                acc += self.projection[(j, i)] * tfidf[j];
            }
            emb[i] = acc * self.singular[i];
        }

        // Normalize so downstream quantization has a consistent dynamic range.
        let n = emb.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 1e-12 {
            emb /= n;
        }
        emb
    }

    /// Embed every sentence in `docs`, returning a (n, k) matrix.
    pub fn embed_all(&self, docs: &[String]) -> DMatrix<f64> {
        let n = docs.len();
        let mut m = DMatrix::<f64>::zeros(n, self.dim);
        for (i, d) in docs.iter().enumerate() {
            let e = self.embed(d);
            for j in 0..self.dim {
                m[(i, j)] = e[j];
            }
        }
        m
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::build_corpus;

    #[test]
    fn self_embedding_is_unit_norm() {
        let c = build_corpus();
        let enc = LsaEncoder::train(&c[..200.min(c.len())].to_vec(), 16);
        let e = enc.embed("the cat ran to the lake");
        let n: f64 = e.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((n - 1.0).abs() < 1e-6, "norm={}", n);
    }

    #[test]
    fn semantically_similar_have_higher_cosine_than_unrelated() {
        let c = build_corpus();
        let enc = LsaEncoder::train(&c, 32);
        let a = enc.embed("the cat ran to the lake");
        let b = enc.embed("the dog jumped to the river");
        let d = enc.embed("the teacher told a story");
        let ab = cosine(&a, &b);
        let ad = cosine(&a, &d);
        assert!(
            ab > ad,
            "expected animal-motion closer than animal-comm: ab={ab} ad={ad}"
        );
    }
}
