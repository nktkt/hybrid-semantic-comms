use anyhow::Result;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

use semantic_comm::bert_encoder::BertEncoder;
use semantic_comm::channel::{Awgn, Bsc};
use semantic_comm::real_corpus::build_corpus;
use semantic_comm::real_experiment::{
    baseline_hamming_awgn, baseline_hamming_bsc, format_table, run_awgn_sweep, run_bsc_sweep,
    verdict,
};
use semantic_comm::semantic_bert::BertSemanticSystem;

fn main() -> Result<()> {
    println!("=== Semantic Communications (BERT + Hamming fair comparison) ===\n");

    let corpus = build_corpus();
    println!("corpus: {} diverse sentences across 10 domains", corpus.len());

    let bits_per_dim = 2; // 384 dim × 2 bits = 768 bit budget per message
    let sys = BertSemanticSystem::build(corpus.clone(), bits_per_dim)?;
    println!(
        "semantic: BERT-{}d, {}bits/dim → {} channel bits per message",
        sys.encoder.dim,
        bits_per_dim,
        sys.total_bits()
    );
    println!(
        "baseline (matched rate): Hamming(7,4)-coded UTF-8, {} channel bits → {} info bytes",
        sys.total_bits(),
        sys.total_bits() * 4 / 7 / 8
    );

    // A second BERT encoder handle for metric evaluation only — same model,
    // but conceptually the metric is an external semantic judge.
    let metric_encoder = BertEncoder::new()?;

    // Select 40 random test messages from the corpus. (They ARE in the codebook,
    // which makes the semantic scheme's nearest-neighbor decoding relevant;
    // the baseline's performance is independent of whether msgs are in the
    // codebook, so no unfair edge.)
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let mut test_msgs = corpus.clone();
    test_msgs.shuffle(&mut rng);
    let test_msgs: Vec<String> = test_msgs.into_iter().take(40).collect();

    // Single-message demo over a range of AWGN conditions.
    demo(&sys, &test_msgs[0].clone())?;

    println!("\n===== BSC sweep (matched channel-bit budget) =====");
    let bers = [0.0, 0.01, 0.03, 0.06, 0.10, 0.15];
    let bsc_rows = run_bsc_sweep(&sys, &metric_encoder, &test_msgs, &bers, 1, 7)?;
    println!("{}", format_table(&bsc_rows));
    println!("{}", verdict(&bsc_rows));

    println!("\n===== AWGN sweep (same Eb/N0, semantic uncoded vs Hamming-coded baseline) =====");
    // AWGN Eb/N0: baseline uses rate 4/7 Hamming so effective channel bits are
    // the same as semantic; we report by information Eb/N0 so the comparison
    // is at matched bandwidth AND matched energy per information bit.
    let ebn0 = [10.0, 8.0, 6.0, 4.0, 2.0, 0.0];
    let awgn_rows = run_awgn_sweep(&sys, &metric_encoder, &test_msgs, &ebn0, 1, 7)?;
    println!("{}", format_table(&awgn_rows));
    println!("{}", verdict(&awgn_rows));

    Ok(())
}

fn demo(sys: &BertSemanticSystem, msg: &str) -> Result<()> {
    println!("\n--- single-message AWGN demonstration ---");
    println!("message: \"{}\"", msg);
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let budget = sys.total_bits();
    for eb in [12.0, 6.0, 3.0, 0.0] {
        let ch_sem = Awgn::new(eb, 1.0);
        let ch_base = Awgn::new(eb, 4.0 / 7.0);
        let sem = sys.transmit_awgn(msg, ch_sem, &mut rng)?;
        let base = baseline_hamming_awgn(msg, budget, ch_base, &mut rng);
        println!(
            "  Eb/N0={:>5.1}dB  semantic: \"{}\"  (cos={:.2})",
            eb, sem.text, sem.similarity
        );
        println!("                 baseline: \"{}\"", base);
    }
    // Also show BSC extremes.
    println!("\n--- single-message BSC demonstration ---");
    for p in [0.02, 0.06, 0.12] {
        let ch = Bsc::new(p);
        let sem = sys.transmit_bsc(msg, ch, &mut rng)?;
        let base = baseline_hamming_bsc(msg, budget, ch, &mut rng);
        println!("  BSC p={:<5.3}  semantic: \"{}\"  (cos={:.2})", p, sem.text, sem.similarity);
        println!("                 baseline: \"{}\"", base);
    }
    Ok(())
}
