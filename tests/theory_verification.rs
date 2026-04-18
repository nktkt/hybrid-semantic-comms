//! End-to-end theory verification.
//!
//! The defining claim of semantic communications (Weaver Level B) is:
//!
//!     On a noisy channel at matched transmission rate, a semantic-aware
//!     codec preserves MEANING better than a bit-optimal codec does.
//!
//! This integration test runs both schemes over the same BSC at several
//! crossover probabilities and asserts:
//!
//!   (a) At zero noise, both schemes are essentially perfect.
//!   (b) At every nonzero BER in the sweep, semantic cosine ≥ baseline cosine.
//!   (c) The advantage grows with BER (monotone non-decreasing, allowing
//!       a small tolerance for sampling noise).

use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

use semantic_comm::corpus::build_corpus;
use semantic_comm::experiment::run;
use semantic_comm::semantic::SemanticSystem;

#[test]
fn semantic_beats_bit_level_at_matched_rate_under_noise() {
    let corpus = build_corpus();
    let sys = SemanticSystem::build(corpus.clone(), 48, 6);

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let mut shuffled = corpus.clone();
    shuffled.shuffle(&mut rng);
    let test_msgs: Vec<String> = shuffled.into_iter().take(60).collect();

    let bers = [0.0, 0.01, 0.03, 0.08, 0.15];
    let rows = run(&sys, &test_msgs, &bers, 2, 11);

    // (a) Zero noise: both schemes must be essentially perfect.
    let r0 = &rows[0];
    assert!(r0.sem_cos > 0.95, "sem_cos at BER=0 too low: {}", r0.sem_cos);
    assert!(r0.base_cos > 0.95, "base_cos at BER=0 too low: {}", r0.base_cos);

    // (b) Every nonzero BER: semantic ≥ baseline in cosine.
    for r in &rows[1..] {
        assert!(
            r.sem_cos >= r.base_cos - 1e-3,
            "semantic LOST at BER={}: sem={}  base={}",
            r.ber,
            r.sem_cos,
            r.base_cos
        );
    }

    // (c) Advantage grows. Collect Δ(p) for nonzero p; the last Δ must be
    //     noticeably larger than the first (the regime where bit errors
    //     actually start destroying the baseline).
    let deltas: Vec<f64> = rows.iter().skip(1).map(|r| r.sem_cos - r.base_cos).collect();
    let first = deltas[0];
    let last = *deltas.last().unwrap();
    assert!(
        last > first + 0.05,
        "advantage did not grow with noise: first Δ={first}, last Δ={last}"
    );

    // Print a compact summary for humans running the test.
    eprintln!("\n--- theory verification summary ---");
    for r in &rows {
        eprintln!(
            "  BER={:<6.3}  sem_cos={:.3}  base_cos={:.3}  Δ={:+.3}",
            r.ber,
            r.sem_cos,
            r.base_cos,
            r.sem_cos - r.base_cos
        );
    }
}

#[test]
fn baseline_degrades_monotonically_with_ber() {
    // Sanity: the baseline is bit-optimal so by construction its character
    // error rate is p (for uniform random flips on random text). We just
    // check that CER grows with p.
    let corpus = build_corpus();
    let sys = SemanticSystem::build(corpus.clone(), 48, 6);
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let mut msgs = corpus.clone();
    msgs.shuffle(&mut rng);
    let msgs: Vec<String> = msgs.into_iter().take(40).collect();

    let bers = [0.0, 0.05, 0.15];
    let rows = run(&sys, &msgs, &bers, 1, 5);
    assert!(rows[0].base_cer < rows[1].base_cer);
    assert!(rows[1].base_cer < rows[2].base_cer);
}
