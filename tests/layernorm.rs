use vexel::tensor::Tensor;
use vexel::tensor_tape::TensorTape;

fn random_matrix(rows: usize, cols: usize, seed: u64) -> Tensor {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5
    };
    Tensor::from_vec(rows, cols, (0..rows * cols).map(|_| next()).collect())
}

#[test]
fn layernorm_forward_against_numpy() {
    // Numerical reference: calculate one row's mean, variance, and x_hat by hand.
    let t = 2; let d = 4;
    let x = Tensor::from_vec(t, d, vec![
        1.0, 2.0, 3.0, 4.0,
        -1.0, 0.0, 1.0, 2.0,
    ]);
    let gamma = Tensor::from_vec(1, d, vec![1.0; d]);
    let beta = Tensor::from_vec(1, d, vec![0.0; d]);
    let eps = 1e-5;

    let (y, x_hat, mu, var) = vexel::ops::layernorm_forward(&x, &gamma, &beta, eps);

    // Row 0: mean = 2.5, variance = 1.25.
    assert!((mu[0] - 2.5).abs() < 1e-12);
    assert!((var[0] - 1.25).abs() < 1e-12);

    // x_hat[0] = (1-2.5)/sqrt(1.25+1e-5) = -1.5/1.118...
    let inv_std = 1.0 / (1.25 + eps).sqrt();
    assert!((x_hat.at(0, 0) - (-1.5 * inv_std)).abs() < 1e-12);

    // y = gamma*x_hat + beta = x_hat
    for j in 0..d {
        assert!((y.at(0, j) - x_hat.at(0, j)).abs() < 1e-12);
    }
}

#[test]
fn layernorm_finite_diff() {
    let (t, d) = (3, 4);
    let x = random_matrix(t, d, 1);
    let gamma = random_matrix(1, d, 2);
    let beta = random_matrix(1, d, 3);
    let eps = 1e-5;

    let compute_grads = |x: &Tensor, gamma: &Tensor, beta: &Tensor| -> (Tensor, Tensor, Tensor) {
        let mut tape = TensorTape::new();
        let x_n = tape.leaf(x.clone());
        let g_n = tape.leaf(gamma.clone());
        let b_n = tape.leaf(beta.clone());
        let y = tape.layernorm(x_n, g_n, b_n, eps);
        let loss = tape.sum(y);
        tape.backward(loss);
        (tape.grad(x_n).clone(), tape.grad(g_n).clone(), tape.grad(b_n).clone())
    };

    let loss_of = |x: &Tensor, gamma: &Tensor, beta: &Tensor| -> f64 {
        let mut tape = TensorTape::new();
        let x_n = tape.leaf(x.clone());
        let g_n = tape.leaf(gamma.clone());
        let b_n = tape.leaf(beta.clone());
        let y = tape.layernorm(x_n, g_n, b_n, eps);
        let loss = tape.sum(y);
        tape.data(loss).data[0]
    };

    let (gx, gg, gb) = compute_grads(&x, &gamma, &beta);
    let h = 1e-6;

    for i in 0..t {
        for j in 0..d {
            let mut xp = x.clone(); xp.set(i, j, xp.at(i, j) + h);
            let mut xm = x.clone(); xm.set(i, j, xm.at(i, j) - h);
            let num = (loss_of(&xp, &gamma, &beta) - loss_of(&xm, &gamma, &beta)) / (2.0 * h);
            assert!((gx.at(i, j) - num).abs() < 1e-5,
                "dX[{},{}]: ana={} num={} diff={}", i, j, gx.at(i, j), num, (gx.at(i, j) - num).abs());
        }
    }
    for j in 0..d {
        let mut gp = gamma.clone(); gp.set(0, j, gp.at(0, j) + h);
        let mut gm = gamma.clone(); gm.set(0, j, gm.at(0, j) - h);
        let num = (loss_of(&x, &gp, &beta) - loss_of(&x, &gm, &beta)) / (2.0 * h);
        assert!((gg.at(0, j) - num).abs() < 1e-5,
            "dGamma[{}]: ana={} num={}", j, gg.at(0, j), num);
    }
    for j in 0..d {
        let mut bp = beta.clone(); bp.set(0, j, bp.at(0, j) + h);
        let mut bm = beta.clone(); bm.set(0, j, bm.at(0, j) - h);
        let num = (loss_of(&x, &gamma, &bp) - loss_of(&x, &gamma, &bm)) / (2.0 * h);
        assert!((gb.at(0, j) - num).abs() < 1e-5,
            "dBeta[{}]: ana={} num={}", j, gb.at(0, j), num);
    }
}