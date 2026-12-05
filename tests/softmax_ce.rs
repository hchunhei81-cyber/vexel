use vexel::ops::{softmax_cross_entropy_backward, softmax_cross_entropy_forward};
use vexel::tensor::Tensor;

fn random_logits(b: usize, c: usize, seed: u64) -> Tensor {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5
    };
    Tensor::from_vec(b, c, (0..b * c).map(|_| next() * 4.0).collect())
}

#[test]
fn softmax_ce_finite_diff() {
    let (b, c) = (4, 5);
    let logits = random_logits(b, c, 123);
    let targets = vec![0, 3, 1, 4];

    let (_, lse) = softmax_cross_entropy_forward(&logits, &targets);
    let grad = softmax_cross_entropy_backward(&logits, &targets, &lse);

    let h = 1e-6;
    for i in 0..b {
        for j in 0..c {
            let mut lp = logits.clone();
            lp.set(i, j, lp.at(i, j) + h);
            let mut lm = logits.clone();
            lm.set(i, j, lm.at(i, j) - h);
            let fp = softmax_cross_entropy_forward(&lp, &targets).0;
            let fm = softmax_cross_entropy_forward(&lm, &targets).0;
            let num = (fp - fm) / (2.0 * h);
            let ana = grad.at(i, j);
            assert!(
                (ana - num).abs() < 1e-6,
                "grad[{},{}]: ana={} num={}",
                i,
                j,
                ana,
                num
            );
        }
    }
}

#[test]
fn softmax_ce_rows_sum_to_zero_grad() {
    // The gradient summed across classes is 0 for each sample:
    // softmax sums to 1, and the one-hot target also sums to 1.
    let (b, c) = (3, 6);
    let logits = random_logits(b, c, 42);
    let targets = vec![2, 0, 5];

    let (_, lse) = softmax_cross_entropy_forward(&logits, &targets);
    let grad = softmax_cross_entropy_backward(&logits, &targets, &lse);

    for i in 0..b {
        let mut row_sum = 0.0;
        for j in 0..c {
            row_sum += grad.at(i, j);
        }
        assert!(row_sum.abs() < 1e-12, "row {} grad sum = {}", i, row_sum);
    }
}


#[test]
fn softmax_ce_numerical_stability() {
    // Large logits overflow when exponentiated directly; verify stability from subtracting m.
    let logits = Tensor::from_vec(2, 3, vec![1000.0, 0.0, -1000.0, -500.0, 500.0, 0.0]);
    let targets = vec![0, 1];

    let (loss, _) = softmax_cross_entropy_forward(&logits, &targets);
    assert!(loss.is_finite(), "loss not finite: {}", loss);
    assert!(loss >= 0.0, "loss must be non-negative, got {}", loss);
    assert!(loss < 1.0, "loss too large: {}", loss);

    // Hand-computed reference:
    // sample 0 loss ≈ log(1 + exp(-1000) + exp(-2000)) - 0 ≈ 0.
    // sample 1 loss ≈ log(exp(-1000) + 1 + exp(-500)) - 500 ≈ 500 - 500 = 0.
    assert!(loss < 1.0, "loss too large: {}", loss);
}

#[test]
fn softmax_ce_perfect_prediction() {
    let logits = Tensor::from_vec(2, 3, vec![
        10.0, 0.0, 0.0,
        0.0, 10.0, 0.0,
    ]);
    let targets = vec![0, 1];
    let (loss, _) = softmax_cross_entropy_forward(&logits, &targets);
    // Loss per sample = ln(1 + 2·e^-10) ≈ 2·e^-10 ≈ 9.08e-5.
    assert!(loss > 9.0e-5 && loss < 9.2e-5,
        "loss should be ~9.08e-5, got {:e}", loss);
}