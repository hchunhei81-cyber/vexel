#[test]
fn transformer_block_runs() {
    let (t, d, vocab) = (4, 8, 16);
    let mut tape = TensorTape::new();
    // 随机参数
    // ... 初始化所有 leaf
    let x = tape.leaf(random_matrix(t, d, 0));
    let out = transformer_block(&mut tape, x, /* 所有参数 */, 2, 1e-5);
    assert_eq!(tape.data(out).shape, vec![t, d]);
}

#[test]
fn transformer_block_finite_diff() {
    // 只对 x 做有限差分，参数太多
    // 前向两次 + 反向一次
}