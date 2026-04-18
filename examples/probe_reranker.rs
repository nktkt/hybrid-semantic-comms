fn main() -> anyhow::Result<()> {
    use semantic_comm::reranker::CrossEncoder;
    let r = CrossEncoder::new()?;
    let s_same = r.score_sigmoid(
        "the patient recovered fully after the treatment",
        "the patient made a full recovery following treatment",
    )?;
    let s_inverted = r.score_sigmoid(
        "the patient recovered fully after the treatment",
        "the patient did not recover after the treatment",
    )?;
    let s_unrelated = r.score_sigmoid(
        "the patient recovered fully after the treatment",
        "the orchestra played a symphony at the concert hall",
    )?;
    println!("paraphrase : {:.3}", s_same);
    println!("negated    : {:.3}", s_inverted);
    println!("unrelated  : {:.3}", s_unrelated);
    assert!(s_same > s_inverted);
    assert!(s_inverted > s_unrelated);
    println!("OK: cross-encoder ranks paraphrase > negation > unrelated.");
    Ok(())
}
