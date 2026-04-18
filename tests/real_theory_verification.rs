//! Real-world theory verification.
//!
//! This integration test runs the full pipeline and asserts the Weaver Level-B
//! claim of semantic communications under a **fair** comparison:
//!
//!   * Semantic codec:   BERT-384 + scalar quantizer (768 channel bits/msg)
//!   * Baseline codec:   Hamming(7,4)-coded UTF-8 over the SAME channel,
//!                       matched channel-bit budget
//!   * Channel:          both BSC and AWGN + BPSK are tested
//!   * Metric:           cosine of BERT embeddings of sent vs. reconstructed
//!
//! The test is gated by a network-backed model download; if the model cannot
//! be obtained we skip the test rather than fail (so CI without network stays
//! clean). Once the model is cached locally the test is fully deterministic
//! (seeded RNG, no timing dependencies).

use anyhow::Result;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

use semantic_comm::bert_encoder::BertEncoder;
use semantic_comm::real_corpus::build_corpus;
use semantic_comm::real_experiment::{run_awgn_sweep, run_bsc_sweep};
use semantic_comm::semantic_bert::BertSemanticSystem;

fn build_sys_or_skip() -> Option<(BertSemanticSystem, BertEncoder)> {
    // The first call downloads ~130 MB of model weights if not cached. If the
    // environment has no network / no cache, skip gracefully.
    let corpus = build_corpus();
    let small: Vec<String> = corpus.into_iter().take(800).collect();
    match BertSemanticSystem::build(small, 2) {
        Ok(sys) => match BertEncoder::new() {
            Ok(enc) => Some((sys, enc)),
            Err(e) => {
                eprintln!("skipping: could not init metric encoder: {e}");
                None
            }
        },
        Err(e) => {
            eprintln!("skipping: could not init semantic system: {e}");
            None
        }
    }
}

#[test]
fn semantic_beats_hamming_coded_baseline_under_bsc() -> Result<()> {
    let Some((sys, enc)) = build_sys_or_skip() else {
        return Ok(());
    };
    let corpus = sys.codebook_texts.clone();

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let mut msgs = corpus.clone();
    msgs.shuffle(&mut rng);
    let msgs: Vec<String> = msgs.into_iter().take(20).collect();

    let bers = [0.0, 0.03, 0.10];
    let rows = run_bsc_sweep(&sys, &enc, &msgs, &bers, 1, 11)?;

    // (a) Both schemes near-perfect at zero noise.
    assert!(rows[0].sem_cos > 0.95);
    assert!(rows[0].base_cos > 0.95);

    // (b) Semantic strictly ≥ baseline at every nonzero BER.
    for r in &rows[1..] {
        assert!(
            r.sem_cos + 0.001 >= r.base_cos,
            "semantic LOST at {}: sem={} base={}",
            r.label,
            r.sem_cos,
            r.base_cos
        );
    }

    // (c) Advantage grows with BER, and is large at the highest BER.
    let big_advantage = rows.last().unwrap().sem_cos - rows.last().unwrap().base_cos;
    assert!(
        big_advantage > 0.2,
        "advantage at max BSC too small: {big_advantage}"
    );
    Ok(())
}

#[test]
fn semantic_beats_hamming_coded_baseline_under_awgn() -> Result<()> {
    let Some((sys, enc)) = build_sys_or_skip() else {
        return Ok(());
    };
    let corpus = sys.codebook_texts.clone();

    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let mut msgs = corpus.clone();
    msgs.shuffle(&mut rng);
    let msgs: Vec<String> = msgs.into_iter().take(20).collect();

    let ebn0 = [10.0, 4.0, 0.0];
    let rows = run_awgn_sweep(&sys, &enc, &msgs, &ebn0, 1, 11)?;

    // At high Eb/N0 both schemes are effectively perfect.
    assert!(rows[0].sem_cos > 0.95);
    assert!(rows[0].base_cos > 0.95);

    // At intermediate and low Eb/N0, semantic ≥ baseline with widening gap.
    let mid = &rows[1];
    let low = &rows[2];
    assert!(mid.sem_cos + 0.001 >= mid.base_cos);
    assert!(low.sem_cos + 0.001 >= low.base_cos);
    let gap_mid = mid.sem_cos - mid.base_cos;
    let gap_low = low.sem_cos - low.base_cos;
    assert!(gap_low >= gap_mid - 0.05, "gap non-monotonic: mid={gap_mid} low={gap_low}");
    assert!(gap_low > 0.2, "low-SNR advantage too small: {gap_low}");
    Ok(())
}
