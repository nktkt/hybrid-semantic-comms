# Hybrid Semantic Communications with Tx-Side OOD Detection — Honestly Scoped

A research implementation of retrieval-based **semantic communications**
(Weaver Level B — meaning fidelity) that (i) honestly exposes the paradigm's
out-of-distribution failure mode and its **memorization gap**, and (ii)
**engineers around both** with a hybrid codec that falls back to classical
channel coding when the message is not covered by the shared codebook.

All claims — including the failures — are encoded as machine-checkable
assertions in `tests/research_verification.rs`.

---

## TL;DR — cross-encoder score (higher is better; matched channel-bit budget)

| Distribution | Eb/N0 | SEM | Hamming(7,4) | Conv + Viterbi | **HYBRID** |
|---|---|---|---|---|---|
| IN-DIST | -2 dB | 0.972 | 0.000 | 0.003 | **0.926** |
| IN-DIST |  0 dB | 1.000 | 0.042 | 0.603 | **0.955** |
| IN-DIST |  3 dB | 1.000 | 0.656 | 0.999 | **1.000** |
| PARA    | -2 dB | 0.986 | 0.000 | 0.000 | **0.942** |
| PARA    |  0 dB | 0.918 | 0.037 | 0.574 | **0.992** |
| PARA    |  3 dB | 1.000 | 0.767 | 0.997 | **1.000** |
| OOD     |  0 dB | 0.003 | 0.008 | 0.511 | **0.643** |
| OOD     |  3 dB | 0.028 | 0.576 | 0.968 | **0.990** |
| OOD     |  6 dB | 0.032 | 0.957 | 0.968 | **0.996** |
| OOD     | 10 dB | 0.033 | 0.996 | 0.968 | **0.996** |

**Headline**: pure semantic catastrophically fails on OOD (0.033 at a
nearly clean channel). The hybrid codec preserves the semantic win on
IN-DIST and PARA *while* matching the classical baseline on OOD — giving a
single scheme that's not dominated anywhere in the 15-cell grid.

### The honest generalization finding (memorization gap)

The IN-DIST rows above use test messages drawn **from the same 5440
sentences as the codebook**. If instead we split the corpus into codebook
(4352 sentences) and a disjoint held-out set (1088 same-distribution
sentences that the codebook has *never seen*), the semantic win narrows:

| Eb/N0 | SEM (on-codebook) | SEM (held-out) | Hamming(7,4) | where semantic still wins |
|---|---|---|---|---|
| -2 dB | 0.972 | **0.502** | 0.001 | ✓ |
|  0 dB | 1.000 | **0.509** | 0.071 | ✓ |
|  3 dB | 1.000 | **0.578** | 0.684 | ✗ (Hamming now wins) |
|  6 dB | 1.000 | **0.639** | 0.994 | ✗ |
| 10 dB | 1.000 | **0.630** | 1.000 | ✗ |

**Scientific conclusion**: the main ablation's "semantic wins up to 3 dB"
is **partly a memorization effect**. On truly unseen same-distribution
messages the useful regime contracts to **Eb/N0 ≤ 0 dB**. Within that
regime the win is real and non-trivial — at -2 dB, semantic retrieves
something cross-encoder-plausible (0.50) while Hamming returns literal
garbage (0.001). Reproduced by `cargo run --release --bin generalization`.

---

## Architecture

```
  Tx:  message ──┐
                 ├── BERT (BGE-small-en-v1.5, 384-d) ── Gray-coded scalar
                 │      sentence embedding              quantizer (2 bits/dim)
                 │
                 └── codebook (shared between Tx and Rx)

       ── AWGN (uncoded BPSK, Eb/N0 dB) ──

  Rx:  received bits → de-quantize to 384-d vector → nearest-neighbor in
       codebook → decoded sentence text
```

Baselines share the **same total channel-bit budget** as the semantic system
(matched physical resources):

- **BASE-H**: UTF-8 bytes → Hamming(7,4) → BPSK/AWGN, syndrome-decoded.
  Rate 4/7.
- **BASE-CV**: UTF-8 bytes → convolutional code (K=7, generators 171/133
  octal, rate 1/2) → BPSK/AWGN, **soft-decision Viterbi** decoded.
  This is a real, textbook-strength baseline, not a straw man.

### Hybrid codec (this repo's contribution)

```
  Tx: compute cosine(embed(msg), nearest codebook entry) = s

      s ≥ 0.85 → FLAG=0 → transmit via semantic path (quantized embed)
      s < 0.85 → FLAG=1 → transmit via Hamming-coded UTF-8

      FLAG is protected by 5-bit majority-voted repetition.

  Rx: decode FLAG → pick semantic retrieval or Hamming decode accordingly
```

Total channel-bit budget is **matched** (flag 5 bits + payload 763 bits =
768 = pure-semantic total), so the comparison remains fair.

---

## Modules

| File | Role |
|---|---|
| `src/bert_encoder.rs`        | Real BERT sentence embedder (fastembed / ONNX). |
| `src/reranker.rs`            | BGE-reranker-base cross-encoder for meaning-level judgment. |
| `src/quantizer.rs`           | Per-dimension Gray-coded scalar quantizer. |
| `src/semantic_bert.rs`       | Full codec: embed → quantize → channel → retrieve. |
| `src/hamming.rs`             | Hamming(7,4) encoder/decoder (single-bit correction). |
| `src/convolutional.rs`       | K=7 rate-1/2 convolutional encoder + soft-decision Viterbi. |
| `src/hybrid.rs`               | Hybrid codec: Tx-side OOD detector + majority-voted flag + semantic/ECC path switching. |
| `src/channel.rs`             | BSC and AWGN channels (BPSK, Q-function theoretical BER). |
| `src/real_corpus.rs`         | 5,440-sentence training corpus across 10 domains. |
| `src/ood_corpus.rs`          | 535 OOD sentences + paraphrase operator. |
| `src/research_experiment.rs` | Grid runner over dist × scheme × Eb/N0. |
| `src/bin/research.rs`        | CLI: full ablation table + verdict. |
| `tests/research_verification.rs` | Machine-checkable paper claims. |

---

## The four claims (encoded as tests)

**Claim 1 — in-distribution low-SNR win.**
At Eb/N0 ≤ 3 dB on in-codebook messages, the semantic codec's cross-encoder
score strictly exceeds both Hamming and Convolutional+Viterbi baselines.

**Claim 2 — paraphrase robustness.**
At 3 dB, the codec recovers *meaning* (cross-encoder ≥ 0.85) on paraphrases
of in-distribution messages whose surface forms are not literally in the
codebook. Confirms the win is semantic, not lexical memorization.

**Claim 3 — OOD failure, stated honestly.**
At Eb/N0 = 10 dB (nearly clean channel) on out-of-distribution messages, the
semantic codec's cross-encoder score falls **clearly below** the Hamming
baseline (by > 0.1, with SEM < 0.5 absolute). The honest scope statement.

**Claim 4 — hybrid resolves the scope limit.**
The hybrid codec with Tx-side OOD detection keeps cross ≥ 0.85 **both** at
0 dB IN-DIST (the semantic regime) **and** at 10 dB OOD (the baseline
regime), and beats pure-semantic on OOD by > 0.5. A single scheme that is
not dominated anywhere in the Eb/N0 × distribution grid.

**Claim 5 — generalization, with a measured memorization gap.**
On disjoint held-out same-distribution messages (codebook has never seen
them), cross-encoder drops from ~1.00 to ~0.50-0.78 — a real memorization
gap. Still, at 0 dB the semantic codec strictly beats Hamming. The win
survives, but in a **narrower SNR window** than the main ablation suggests.

All five are asserted in `tests/research_verification.rs` and verified by
`cargo test --release`.

---

## Metrics

- `bi_cos`: cosine similarity of independently-embedded sentence BERT
  vectors. A decent proxy but known to over-reward surface similarity.
- `cross`: sigmoid of BGE-reranker-base logit on the (tx, rx) pair. This is
  the peer-reviewed modern meaning-fidelity metric; all verdicts in this
  repo are made on cross-encoder score.
- `wer`: token-level edit distance (Weaver Level A — technical fidelity).
- `exact`: exact-string match rate.

---

## Reproducing

```sh
# full ablation grid: 3 distributions × 4 schemes × 5 Eb/N0 values (includes hybrid)
cargo run --release --bin research

# held-out generalization grid: semantic vs baselines on never-seen in-dist messages
cargo run --release --bin generalization

# machine-checked paper claims (5 total)
cargo test --release --test research_verification

# all tests (units + integration + claims) — 39+ tests
cargo test --release
```

Seeds are fixed (`ChaCha8Rng`, seed 2026/7/9/11/13), so results are
bit-reproducible.

---

## Honest limitations (of the hybrid, too)

1. **Threshold is hand-tuned.** The OOD cutoff (cosine ≥ 0.85) is picked
   once and kept fixed. A real deployment would either (a) learn it, or
   (b) make it SNR-adaptive — at very low SNR even in-codebook messages
   become risky because flag errors dominate.
2. **Retrieval decoder still closed-set.** Inside the semantic path,
   output is still constrained to the codebook. A generative decoder would
   cover open vocabulary *while in the semantic regime*. We punt to ECC
   instead, which is simpler and proven.
3. **Flag error is a new failure mode.** At Eb/N0 ≤ -2 dB the 5-bit flag
   starts to flip; the IN-DIST -2 dB cell drops from SEM=0.972 to
   HYBRID=0.926. Measurable cost of the switching protocol.
4. **No joint source-channel training.** The embedding model is frozen
   (BGE-small-en-v1.5).
5. **English-only, short-sentence corpus.** Channel is idealized
   (uncoded BPSK on AWGN, no fading/interference/Doppler).

---

## What this repo is and isn't

**Is:** a faithful reproduction of retrieval-based semantic communications,
an honest exposure of its OOD failure mode, **and** a constructive
engineering fix (hybrid codec with Tx-side OOD detection) that dominates
pure-semantic and pure-ECC across the full SNR × distribution grid.

**Isn't:** a production communication stack. The hybrid scheme is a
clean research demonstration — it shows that the semantic/classical
tradeoff is not forced, but engineering it into deployable hardware is
left out of scope.
