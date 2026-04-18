//! Held-out generalization ablation.
//!
//! Splits the training corpus into (codebook, held_out). The codebook is
//! used as the semantic shared dictionary; the test messages are drawn from
//! held_out and are guaranteed to NEVER appear in the codebook. This
//! removes the memorization confound from Claim 1 and reports the true
//! generalization behavior.
//!
//!   cargo run --release --bin generalization

use anyhow::Result;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

use semantic_comm::bert_encoder::BertEncoder;
use semantic_comm::real_corpus::build_corpus_split;
use semantic_comm::reranker::CrossEncoder;
use semantic_comm::research_experiment::{format_table, run, ResearchConfig, TestDist};
use semantic_comm::semantic_bert::BertSemanticSystem;

fn main() -> Result<()> {
    eprintln!("=== Held-out generalization ablation ===\n");

    let (codebook, held) = build_corpus_split(0.2, 2026);
    eprintln!(
        "corpus: {} codebook sentences, {} held-out (disjoint)",
        codebook.len(),
        held.len()
    );

    let sys = BertSemanticSystem::build(codebook.clone(), 2)?;
    let metric = BertEncoder::new()?;
    let cross = CrossEncoder::new()?;

    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let mut h = held.clone();
    h.shuffle(&mut rng);
    let test_held: Vec<String> = h.into_iter().take(24).collect();

    let cfg = ResearchConfig {
        eb_n0_list: vec![10.0, 6.0, 3.0, 0.0, -2.0],
        n_messages: 24,
        trials_per_msg: 1,
        seed: 7,
        channel_bit_budget: sys.total_bits(),
    };

    let cells = run(&sys, &metric, &cross, &[(TestDist::InDist, test_held)], &cfg)?;
    println!("{}", format_table(&cells));
    eprintln!(
        "\nInterpretation: these rows are labelled IN-DIST because the messages \n\
         are same-distribution (same templates), but the codebook itself does \n\
         not contain any of them. Compare against bin/research.rs output: the \n\
         SEM scores here are the TRUE (non-memorized) semantic win."
    );

    Ok(())
}
