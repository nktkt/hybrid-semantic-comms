//! A minimal semantic communications system:
//! LSA semantic encoder → scalar quantizer → BSC channel → codebook decoder,
//! with a bit-level UTF-8 baseline for comparison.

pub mod baseline;
pub mod bert_encoder;
pub mod channel;
pub mod convolutional;
pub mod corpus;
pub mod experiment;
pub mod hamming;
pub mod hybrid;
pub mod lsa;
pub mod metrics;
pub mod ood_corpus;
pub mod quantizer;
pub mod real_corpus;
pub mod real_experiment;
pub mod reranker;
pub mod research_experiment;
pub mod semantic;
pub mod semantic_bert;
