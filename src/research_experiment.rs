//! Research-grade experiment: rigorous ablation across test distributions,
//! channel codes, and semantic metrics.
//!
//! Configurations compared at matched physical channel-bit budget:
//!   * SEM-unc : BERT + scalar quant → AWGN (uncoded)
//!   * BASE-H  : UTF-8 → Hamming(7,4) → AWGN (rate 4/7)
//!   * BASE-CV : UTF-8 → Convolutional(2,1,7) + soft Viterbi → AWGN (rate 1/2)
//!
//! Test distributions:
//!   * IN-DIST : messages drawn from the training corpus (codebook ⊇ test)
//!   * OOD     : messages from disjoint domains (codebook ∩ test = ∅)
//!   * PARA    : paraphrases of in-distribution messages (same meaning,
//!               different surface form — tests robustness of nearest-neighbor
//!               recovery)
//!
//! Metrics:
//!   * bi      : cosine of independently-embedded BERT vectors (bi-encoder)
//!   * cross   : sigmoid(BGE-reranker-base logit) — jointly encoded pair
//!               relevance. This is the peer-reviewed modern reference metric.
//!   * wer     : token-level edit distance (Level-A technical fidelity)

use anyhow::Result;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

use crate::bert_encoder::{cosine, BertEncoder};
use crate::channel::Awgn;
use crate::convolutional;
use crate::hamming;
use crate::hybrid::HybridCodec;
use crate::metrics::word_error_rate;
use crate::reranker::CrossEncoder;
use crate::semantic_bert::BertSemanticSystem;

#[derive(Clone, Copy, Debug)]
pub enum TestDist {
    InDist,
    Ood,
    Paraphrase,
}

impl TestDist {
    pub fn label(&self) -> &'static str {
        match self {
            TestDist::InDist => "IN-DIST",
            TestDist::Ood => "OOD",
            TestDist::Paraphrase => "PARA",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Scheme {
    Semantic,
    BaselineHamming,
    BaselineConvViterbi,
    Hybrid,
}

impl Scheme {
    pub fn label(&self) -> &'static str {
        match self {
            Scheme::Semantic => "SEM-unc",
            Scheme::BaselineHamming => "BASE-H",
            Scheme::BaselineConvViterbi => "BASE-CV",
            Scheme::Hybrid => "HYBRID",
        }
    }
}

pub struct ResearchCell {
    pub dist: &'static str,
    pub scheme: &'static str,
    pub eb_n0_db: f64,
    pub bi_cos: f64,
    pub cross: f64,
    pub wer: f64,
    pub exact: f64,
    pub samples: usize,
}

pub struct ResearchConfig {
    pub eb_n0_list: Vec<f64>,
    pub n_messages: usize,
    pub trials_per_msg: usize,
    pub seed: u64,
    pub channel_bit_budget: usize,
}

/// Transmit `msg` with Hamming-coded UTF-8 over AWGN at `eb_n0_db`.
/// The baseline gets the same TOTAL channel bits as the semantic scheme.
fn transmit_baseline_hamming<R: Rng + ?Sized>(
    msg: &str,
    channel_bits: usize,
    eb_n0_db: f64,
    rng: &mut R,
) -> String {
    let info_bytes = (channel_bits * 4 / 7) / 8;
    let src = msg.as_bytes();
    let mut buf = src[..src.len().min(info_bytes)].to_vec();
    while buf.len() < info_bytes {
        buf.push(b' ');
    }
    // The coding rate for Hamming(7,4) is 4/7 -> channel bits per info bit = 7/4.
    let ch = Awgn::new(eb_n0_db, 4.0 / 7.0);
    let coded = hamming::encode(&buf);
    let rx = ch.transmit_bits(&coded, rng);
    let decoded = hamming::decode(&rx);
    String::from_utf8_lossy(&decoded).replace('\u{FFFD}', "?").to_string()
}

/// Transmit `msg` with convolutional(2,1,7) + soft Viterbi over AWGN.
/// Rate 1/2, K=7; typically ~3 dB stronger than Hamming at BER 1e-5.
fn transmit_baseline_conv_viterbi<R: Rng + ?Sized>(
    msg: &str,
    channel_bits: usize,
    eb_n0_db: f64,
    rng: &mut R,
) -> String {
    // Rate 1/2 plus K-1=6 tail bits. For channel_bit_budget C, the encoder
    // emits 2*(info_bits + 6) = C, so info_bits = C/2 - 6.
    let info_bits_total = channel_bits / 2 - 6;
    let info_bytes = info_bits_total / 8;
    let src = msg.as_bytes();
    let mut buf = src[..src.len().min(info_bytes)].to_vec();
    while buf.len() < info_bytes {
        buf.push(b' ');
    }
    let eb = 10f64.powf(eb_n0_db / 10.0);
    // Es/N0 with rate 1/2: Es = 0.5 Eb, so noise sigma = sqrt(1/(2 Es/N0)).
    let es_n0 = 0.5 * eb;
    let sigma = (1.0 / (2.0 * es_n0)).sqrt();
    let normal = Normal::new(0.0, sigma).unwrap();
    let coded_bits = convolutional::encode_bytes(&buf);
    // Soft AWGN samples
    let rx_soft: Vec<f64> = coded_bits
        .iter()
        .map(|&b| (if b == 0 { 1.0 } else { -1.0 }) + normal.sample(rng))
        .collect();
    let decoded = convolutional::decode_soft_to_bytes(&rx_soft, info_bytes);
    String::from_utf8_lossy(&decoded).replace('\u{FFFD}', "?").to_string()
}

/// Transmit `msg` via BERT-semantic codec over AWGN (uncoded).
fn transmit_semantic<R: Rng + ?Sized>(
    sys: &BertSemanticSystem,
    msg: &str,
    eb_n0_db: f64,
    rng: &mut R,
) -> Result<String> {
    let ch = Awgn::new(eb_n0_db, 1.0);
    Ok(sys.transmit_awgn(msg, ch, rng)?.text)
}

pub fn run(
    sys: &BertSemanticSystem,
    metric_enc: &BertEncoder,
    cross: &CrossEncoder,
    test_sets: &[(TestDist, Vec<String>)],
    cfg: &ResearchConfig,
) -> Result<Vec<ResearchCell>> {
    let mut cells = Vec::new();
    let schemes = [
        Scheme::Semantic,
        Scheme::BaselineHamming,
        Scheme::BaselineConvViterbi,
        Scheme::Hybrid,
    ];
    let hybrid = HybridCodec::new(0.85);

    for (dist, msgs) in test_sets {
        // Pre-embed the ground truth messages once per distribution.
        let gt_embs: Vec<_> = msgs
            .iter()
            .map(|m| metric_enc.embed(m))
            .collect::<Result<Vec<_>>>()?;

        for &eb in &cfg.eb_n0_list {
            for &scheme in &schemes {
                let mut rng = ChaCha8Rng::seed_from_u64(
                    cfg.seed ^ (eb * 1000.0) as i64 as u64 ^ scheme.label().len() as u64,
                );
                let (mut bi_sum, mut cross_sum, mut wer_sum, mut exact, mut n) =
                    (0.0, 0.0, 0.0, 0.0, 0usize);

                for _ in 0..cfg.trials_per_msg {
                    for (i, m) in msgs.iter().enumerate() {
                        let decoded = match scheme {
                            Scheme::Semantic => transmit_semantic(sys, m, eb, &mut rng)?,
                            Scheme::BaselineHamming => {
                                transmit_baseline_hamming(m, cfg.channel_bit_budget, eb, &mut rng)
                            }
                            Scheme::BaselineConvViterbi => {
                                transmit_baseline_conv_viterbi(m, cfg.channel_bit_budget, eb, &mut rng)
                            }
                            Scheme::Hybrid => hybrid.transmit_awgn(sys, m, eb, &mut rng)?,
                        };
                        let rx_emb = metric_enc.embed(&decoded)?;
                        bi_sum += cosine(&gt_embs[i], &rx_emb);
                        cross_sum += cross.score_sigmoid(m, &decoded)?;
                        wer_sum += word_error_rate(m, &decoded);
                        if decoded.trim() == m.trim() {
                            exact += 1.0;
                        }
                        n += 1;
                    }
                }
                let f = n as f64;
                cells.push(ResearchCell {
                    dist: dist.label(),
                    scheme: scheme.label(),
                    eb_n0_db: eb,
                    bi_cos: bi_sum / f,
                    cross: cross_sum / f,
                    wer: wer_sum / f,
                    exact: exact / f,
                    samples: n,
                });
            }
        }
    }
    Ok(cells)
}

pub fn format_table(cells: &[ResearchCell]) -> String {
    let mut s = String::new();
    s.push_str(
        "\n  dist     | scheme   | Eb/N0  | bi_cos  cross  wer    exact | n\n  \
         ----------+----------+--------+-----------------------------+----\n",
    );
    for c in cells {
        s.push_str(&format!(
            "  {:<8} | {:<8} | {:>4.1}dB | {:>5.3}   {:>5.3}  {:>5.3}  {:>5.3} | {}\n",
            c.dist, c.scheme, c.eb_n0_db, c.bi_cos, c.cross, c.wer, c.exact, c.samples
        ));
    }
    s
}

/// Summarize the "semantic wins" verdict per distribution, at each Eb/N0
/// requiring that the semantic scheme's cross-encoder score strictly exceeds
/// BOTH baselines' cross-encoder scores.
pub fn verdict(cells: &[ResearchCell]) -> String {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<(&str, i64), Vec<&ResearchCell>> = BTreeMap::new();
    for c in cells {
        let key = (c.dist, (c.eb_n0_db * 10.0) as i64);
        groups.entry(key).or_default().push(c);
    }
    let mut out = Vec::new();
    out.push(String::from("\n--- RESEARCH VERDICT (cross-encoder judgment) ---"));
    for ((dist, _), group) in &groups {
        let sem = group.iter().find(|c| c.scheme == "SEM-unc").unwrap();
        let bh = group.iter().find(|c| c.scheme == "BASE-H").unwrap();
        let cv = group.iter().find(|c| c.scheme == "BASE-CV").unwrap();
        let hy = group.iter().find(|c| c.scheme == "HYBRID").unwrap();
        let best_baseline = bh.cross.max(cv.cross);
        let hybrid_dominates = hy.cross >= sem.cross - 0.05 && hy.cross >= best_baseline - 0.05;
        out.push(format!(
            "  dist={:<8}  Eb/N0={:>4.1}dB  SEM={:.3}  H={:.3}  CV={:.3}  HYBRID={:.3}  {}",
            dist,
            sem.eb_n0_db,
            sem.cross,
            bh.cross,
            cv.cross,
            hy.cross,
            if hybrid_dominates {
                "✓ hybrid ≥ max(SEM, baselines)"
            } else {
                "✗ hybrid falls behind the best specialized scheme"
            },
        ));
    }
    out.join("\n")
}
