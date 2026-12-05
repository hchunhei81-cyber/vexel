use vexel::inference::GptWeights;

#[test]
fn forward_matches_shape() {
    let w = GptWeights::load("data/vexel_weights.json");
    let tokens = vec![0, 1, 2, 3];
    let logits = w.forward(&tokens);
    assert_eq!(logits.shape, vec![4, 4000]);
    // Check that the output is not all zeros.
    let max = logits.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = logits.data.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("logits range: [{:.4}, {:.4}]", min, max);
    println!("logits[0][:5]: {:?}", &logits.data[..5]);
    assert!(max > min, "logits all same");
}