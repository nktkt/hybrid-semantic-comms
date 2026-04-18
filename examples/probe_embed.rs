//! Small probe: download the sentence-transformer model and verify basic behavior.
fn main() -> anyhow::Result<()> {
    use semantic_comm::bert_encoder::{cosine, BertEncoder};
    let enc = BertEncoder::new()?;
    let a = enc.embed("the cat ran to the lake")?;
    let b = enc.embed("a feline sprinted toward the pond")?;
    let c = enc.embed("quantum cryptography hardware design")?;
    println!("dim = {}", enc.dim);
    println!("similar  (cat→lake vs feline→pond): cos = {:.3}", cosine(&a, &b));
    println!("unrelated(cat→lake vs quantum   ): cos = {:.3}", cosine(&a, &c));
    assert!(cosine(&a, &b) > cosine(&a, &c));
    println!("OK: semantically related pair scored higher.");
    Ok(())
}
