//! Fair real-world experiment.
//!
//! Compares two schemes at MATCHED total channel-use (same number of bits
//! over the same physical channel):
//!
//!   A) Semantic system: BERT-384 → uniform scalar quantizer → BSC/AWGN
//!      → quantizer-inv → nearest-neighbor over BERT-embedded codebook.
//!
//!   B) Coded bit-level system: UTF-8 bytes → Hamming(7,4) ECC → BSC/AWGN
//!      → Hamming decode → UTF-8 decode.
//!
//! Semantic fidelity is measured with a *held-out* BERT embedding comparison,
//! so neither scheme can cheat by exploiting the codebook directly in the
//! metric.

use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::bert_encoder::{cosine, BertEncoder};
use crate::channel::{Awgn, Bsc};
use crate::hamming;
use crate::metrics::{bleu1, char_error_rate, exact_match, word_error_rate};
use crate::semantic_bert::BertSemanticSystem;

pub struct FairRow {
    pub label: String,
    pub channel_bits_per_msg_semantic: usize,
    pub channel_bits_per_msg_baseline: usize,
    // semantic
    pub sem_exact: f64,
    pub sem_cer: f64,
    pub sem_wer: f64,
    pub sem_bleu1: f64,
    pub sem_cos: f64,
    // baseline (Hamming-coded UTF-8)
    pub base_exact: f64,
    pub base_cer: f64,
    pub base_wer: f64,
    pub base_bleu1: f64,
    pub base_cos: f64,
}

/// Send `message` over the baseline: UTF-8 → Hamming(7,4) → channel → decode.
/// At matched CHANNEL-bit budget: if Hamming(7,4) gives the baseline N channel
/// bits, the baseline has N * 4/7 information bits; we pad/truncate message to
/// that before encoding.
pub fn baseline_hamming_bsc<R: Rng + ?Sized>(
    message: &str,
    channel_bit_budget: usize,
    channel: Bsc,
    rng: &mut R,
) -> String {
    let info_bytes = (channel_bit_budget * 4 / 7) / 8;
    let src = message.as_bytes();
    let mut buf: Vec<u8> = src[..src.len().min(info_bytes)].to_vec();
    while buf.len() < info_bytes {
        buf.push(b' ');
    }
    let coded_bits = hamming::encode(&buf);
    let rx_bits = channel.transmit_bits(&coded_bits, rng);
    let rx_bytes = hamming::decode(&rx_bits);
    String::from_utf8_lossy(&rx_bytes).replace('\u{FFFD}', "?").to_string()
}

pub fn baseline_hamming_awgn<R: Rng + ?Sized>(
    message: &str,
    channel_bit_budget: usize,
    channel: Awgn,
    rng: &mut R,
) -> String {
    let info_bytes = (channel_bit_budget * 4 / 7) / 8;
    let src = message.as_bytes();
    let mut buf: Vec<u8> = src[..src.len().min(info_bytes)].to_vec();
    while buf.len() < info_bytes {
        buf.push(b' ');
    }
    let coded_bits = hamming::encode(&buf);
    let rx_bits = channel.transmit_bits(&coded_bits, rng);
    let rx_bytes = hamming::decode(&rx_bits);
    String::from_utf8_lossy(&rx_bytes).replace('\u{FFFD}', "?").to_string()
}

pub fn run_bsc_sweep(
    sys: &BertSemanticSystem,
    encoder_for_metric: &BertEncoder,
    test_messages: &[String],
    bers: &[f64],
    trials: usize,
    seed: u64,
) -> Result<Vec<FairRow>> {
    let mut rows = Vec::new();
    let sem_bits = sys.total_bits();
    // Give baseline the SAME number of channel bits (not info bits) — i.e.,
    // same physical bandwidth on the wire.
    for &p in bers {
        let ch = Bsc::new(p);
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ ((p * 1e6) as u64));
        let (
            mut se, mut sc, mut sw, mut sb, mut sco,
            mut be, mut bc, mut bw, mut bb, mut bco,
            mut n,
        ) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        for _ in 0..trials {
            for msg in test_messages {
                let sem = sys.transmit_bsc(msg, ch, &mut rng)?;
                se += exact_match(msg, &sem.text);
                sc += char_error_rate(msg, &sem.text);
                sw += word_error_rate(msg, &sem.text);
                sb += bleu1(msg, &sem.text);
                sco += cosine(
                    &encoder_for_metric.embed(msg)?,
                    &encoder_for_metric.embed(&sem.text)?,
                );

                let base = baseline_hamming_bsc(msg, sem_bits, ch, &mut rng);
                be += exact_match(msg, &base);
                bc += char_error_rate(msg, &base);
                bw += word_error_rate(msg, &base);
                bb += bleu1(msg, &base);
                bco += cosine(
                    &encoder_for_metric.embed(msg)?,
                    &encoder_for_metric.embed(&base)?,
                );
                n += 1;
            }
        }
        let f = n as f64;
        rows.push(FairRow {
            label: format!("BSC p={p}"),
            channel_bits_per_msg_semantic: sem_bits,
            channel_bits_per_msg_baseline: sem_bits,
            sem_exact: se / f, sem_cer: sc / f, sem_wer: sw / f, sem_bleu1: sb / f, sem_cos: sco / f,
            base_exact: be / f, base_cer: bc / f, base_wer: bw / f, base_bleu1: bb / f, base_cos: bco / f,
        });
    }
    Ok(rows)
}

pub fn run_awgn_sweep(
    sys: &BertSemanticSystem,
    encoder_for_metric: &BertEncoder,
    test_messages: &[String],
    eb_n0_db_list: &[f64],
    trials: usize,
    seed: u64,
) -> Result<Vec<FairRow>> {
    let mut rows = Vec::new();
    let sem_bits = sys.total_bits();
    for &ebn0 in eb_n0_db_list {
        // Semantic uses rate-1 (no coding), baseline uses rate 4/7 Hamming.
        let ch_sem = Awgn::new(ebn0, 1.0);
        let ch_base = Awgn::new(ebn0, 4.0 / 7.0);
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ ((ebn0 * 1000.0) as i64 as u64));
        let (
            mut se, mut sc, mut sw, mut sb, mut sco,
            mut be, mut bc, mut bw, mut bb, mut bco,
            mut n,
        ) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        for _ in 0..trials {
            for msg in test_messages {
                let sem = sys.transmit_awgn(msg, ch_sem, &mut rng)?;
                se += exact_match(msg, &sem.text);
                sc += char_error_rate(msg, &sem.text);
                sw += word_error_rate(msg, &sem.text);
                sb += bleu1(msg, &sem.text);
                sco += cosine(
                    &encoder_for_metric.embed(msg)?,
                    &encoder_for_metric.embed(&sem.text)?,
                );

                let base = baseline_hamming_awgn(msg, sem_bits, ch_base, &mut rng);
                be += exact_match(msg, &base);
                bc += char_error_rate(msg, &base);
                bw += word_error_rate(msg, &base);
                bb += bleu1(msg, &base);
                bco += cosine(
                    &encoder_for_metric.embed(msg)?,
                    &encoder_for_metric.embed(&base)?,
                );
                n += 1;
            }
        }
        let f = n as f64;
        rows.push(FairRow {
            label: format!("AWGN Eb/N0={:.1}dB", ebn0),
            channel_bits_per_msg_semantic: sem_bits,
            channel_bits_per_msg_baseline: sem_bits,
            sem_exact: se / f, sem_cer: sc / f, sem_wer: sw / f, sem_bleu1: sb / f, sem_cos: sco / f,
            base_exact: be / f, base_cer: bc / f, base_wer: bw / f, base_bleu1: bb / f, base_cos: bco / f,
        });
    }
    Ok(rows)
}

pub fn format_table(rows: &[FairRow]) -> String {
    let mut s = String::new();
    s.push_str("\n  condition          | SEM: exact  cos   bleu1  wer  || BASE(Hamming): exact  cos   bleu1  wer\n");
    s.push_str("---------------------+-------------------------------++--------------------------------------\n");
    for r in rows {
        s.push_str(&format!(
            "  {:<18} | {:>5.2}   {:>5.2}  {:>5.2}  {:>5.2}  ||  {:>5.2}   {:>5.2}  {:>5.2}  {:>5.2}\n",
            r.label,
            r.sem_exact, r.sem_cos, r.sem_bleu1, r.sem_wer,
            r.base_exact, r.base_cos, r.base_bleu1, r.base_wer,
        ));
    }
    s
}

pub fn verdict(rows: &[FairRow]) -> String {
    let mut out = Vec::new();
    out.push(String::from("\n--- FAIR-COMPARISON VERDICT ---"));
    let mut wins = 0;
    let mut total_nonzero = 0;
    for r in rows {
        let delta = r.sem_cos - r.base_cos;
        let better = delta > 0.0;
        // Treat it as "trivial" if BOTH scores are already > 0.98 (noiseless).
        let trivial = r.sem_cos > 0.98 && r.base_cos > 0.98;
        if !trivial {
            total_nonzero += 1;
            if better {
                wins += 1;
            }
        }
        out.push(format!(
            "  {:<18}  sem={:.3}  base(coded)={:.3}  Δ={:+.3}  {}",
            r.label, r.sem_cos, r.base_cos, delta,
            if trivial { "—" } else if better { "semantic wins" } else { "baseline wins" }
        ));
    }
    out.push(format!(
        "\n  Semantic wins {}/{} non-trivial noise conditions against a Hamming(7,4)-coded baseline at MATCHED channel-bit budget.",
        wins, total_nonzero
    ));
    out.join("\n")
}
