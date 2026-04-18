//! Research-grade driver.
//!
//!   cargo run --release --bin research
//!
//! Runs the full ablation:  {in-dist, OOD, paraphrase} × {SEM, Hamming, Conv+Viterbi}
//! × {Eb/N0 list}, reporting bi-encoder cosine, cross-encoder sigmoid, WER,
//! and exact-match rate on each cell.

use anyhow::Result;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

use semantic_comm::bert_encoder::BertEncoder;
use semantic_comm::ood_corpus::{build_ood_corpus, paraphrase};
use semantic_comm::real_corpus::build_corpus;
use semantic_comm::reranker::CrossEncoder;
use semantic_comm::research_experiment::{format_table, run, verdict, ResearchConfig, TestDist};
use semantic_comm::semantic_bert::BertSemanticSystem;

fn main() -> Result<()> {
    eprintln!("=== Research-grade semantic comms ablation ===\n");

    // Build codebook from training corpus only.
    let train = build_corpus();
    eprintln!("training corpus / codebook: {} sentences", train.len());

    let bits_per_dim = 2;
    let sys = BertSemanticSystem::build(train.clone(), bits_per_dim)?;
    let budget = sys.total_bits();
    eprintln!(
        "semantic: BERT-{}d, {} bits/dim → {} channel bits/msg",
        sys.encoder.dim, bits_per_dim, budget
    );

    let metric = BertEncoder::new()?;
    let cross = CrossEncoder::new()?;

    // Three test distributions — all disjoint from each other in spirit:
    //   IN-DIST: from training corpus (self-bias)
    //   OOD:     medical/legal/finance/space/music/architecture (unseen domains)
    //   PARA:    paraphrases of in-dist messages
    let mut rng = ChaCha8Rng::seed_from_u64(2026);

    let mut t_in = train.clone();
    t_in.shuffle(&mut rng);
    let test_in: Vec<String> = t_in.iter().take(24).cloned().collect();

    let mut ood = build_ood_corpus();
    ood.shuffle(&mut rng);
    let test_ood: Vec<String> = ood.into_iter().take(24).collect();

    let test_para: Vec<String> = test_in.iter().map(|s| paraphrase(s)).collect();

    let test_sets = vec![
        (TestDist::InDist, test_in.clone()),
        (TestDist::Ood, test_ood.clone()),
        (TestDist::Paraphrase, test_para.clone()),
    ];

    let cfg = ResearchConfig {
        eb_n0_list: vec![10.0, 6.0, 3.0, 0.0, -2.0],
        n_messages: 24,
        trials_per_msg: 1,
        seed: 7,
        channel_bit_budget: budget,
    };

    let cells = run(&sys, &metric, &cross, &test_sets, &cfg)?;
    println!("{}", format_table(&cells));
    println!("{}", verdict(&cells));

    // Qualitative demos: show a typical OOD and PARA output at Eb/N0 = 3 dB.
    eprintln!("\n--- qualitative examples at Eb/N0 = 3 dB ---");
    let cell_pick = |dist: &str, scheme: &str| {
        cells.iter().find(|c| c.dist == dist && c.scheme == scheme && (c.eb_n0_db - 3.0).abs() < 0.01)
    };
    for dist_label in ["OOD", "PARA"] {
        if let (Some(s), Some(h), Some(v)) = (
            cell_pick(dist_label, "SEM-unc"),
            cell_pick(dist_label, "BASE-H"),
            cell_pick(dist_label, "BASE-CV"),
        ) {
            eprintln!(
                "  {dist_label} @3dB:  SEM cross={:.3}  Hamming cross={:.3}  Conv+Viterbi cross={:.3}",
                s.cross, h.cross, v.cross
            );
        }
    }

    Ok(())
}
