//! Evaluation metrics.
//!
//! Semantic communications cares about meaning fidelity, not bit fidelity, so
//! we report a mix:
//!   * exact_match      — Weaver Level A (bit/character exactness)
//!   * char_error_rate  — graceful character-level corruption
//!   * word_error_rate  — token-level corruption
//!   * bleu1            — unigram precision (rough but standard)
//!   * semantic_cosine  — Weaver Level B (meaning), computed in LSA space

use crate::corpus::tokenize;
use crate::lsa::{cosine, LsaEncoder};

pub fn exact_match(sent: &str, recv: &str) -> f64 {
    if sent.trim() == recv.trim() { 1.0 } else { 0.0 }
}

pub fn char_error_rate(sent: &str, recv: &str) -> f64 {
    // Levenshtein / max(len).
    let a: Vec<char> = sent.chars().collect();
    let b: Vec<char> = recv.chars().collect();
    let d = levenshtein(&a, &b);
    let denom = a.len().max(b.len()).max(1);
    d as f64 / denom as f64
}

pub fn word_error_rate(sent: &str, recv: &str) -> f64 {
    let a = tokenize(sent);
    let b = tokenize(recv);
    let d = levenshtein(&a, &b);
    let denom = a.len().max(b.len()).max(1);
    d as f64 / denom as f64
}

pub fn bleu1(sent: &str, recv: &str) -> f64 {
    let a = tokenize(sent);
    let b = tokenize(recv);
    if b.is_empty() {
        return 0.0;
    }
    use std::collections::HashMap;
    let mut ref_counts: HashMap<&String, usize> = HashMap::new();
    for w in &a {
        *ref_counts.entry(w).or_insert(0) += 1;
    }
    let mut matched = 0usize;
    let mut used: HashMap<&String, usize> = HashMap::new();
    for w in &b {
        let limit = *ref_counts.get(w).unwrap_or(&0);
        let u = used.entry(w).or_insert(0);
        if *u < limit {
            *u += 1;
            matched += 1;
        }
    }
    matched as f64 / b.len() as f64
}

pub fn semantic_cosine(encoder: &LsaEncoder, sent: &str, recv: &str) -> f64 {
    let a = encoder.embed(sent);
    let b = encoder.embed(recv);
    cosine(&a, &b)
}

fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let (n, m) = (a.len(), b.len());
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for i in 1..=n {
        curr[0] = i;
        for j in 1..=m {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_strings_have_zero_error() {
        assert_eq!(exact_match("a b", "a b"), 1.0);
        assert_eq!(char_error_rate("a b", "a b"), 0.0);
        assert_eq!(word_error_rate("a b", "a b"), 0.0);
        assert_eq!(bleu1("a b", "a b"), 1.0);
    }

    #[test]
    fn levenshtein_simple() {
        let a: Vec<char> = "kitten".chars().collect();
        let b: Vec<char> = "sitting".chars().collect();
        assert_eq!(levenshtein(&a, &b), 3);
    }
}
