use vexel::attention::{transformer_block, BlockParams};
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

/// Creates all leaves required by a block and returns `(x, params)`.
fn setup_block(
    tape: &mut TensorTape, t: usize, d: usize, h: usize, seed_base: u64,
) -> (usize, BlockParams) {
    let x = tape.leaf(random_matrix(t, d, seed_base));
    let params = BlockParams {
        wq: tape.leaf(random_matrix(d, d, seed_base + 1)),
        wk: tape.leaf(random_matrix(d, d, seed_base + 2)),
        wv: tape.leaf(random_matrix(d, d, seed_base + 3)),
        wo: tape.leaf(random_matrix(d, d, seed_base + 4)),
        ln1_gamma: tape.leaf(Tensor::from_vec(1, d, vec![1.0; d])),
        ln1_beta: tape.leaf(Tensor::zeros([1, d])),
        w1: tape.leaf(random_matrix(d, 4 * d, seed_base + 5)),
        b1: tape.leaf(Tensor::zeros([1, 4 * d])),
        w2: tape.leaf(random_matrix(4 * d, d, seed_base + 6)),
        b2: tape.leaf(Tensor::zeros([1, d])),
        ln2_gamma: tape.leaf(Tensor::from_vec(1, d, vec![1.0; d])),
        ln2_beta: tape.leaf(Tensor::zeros([1, d])),
        h,
        eps: 1e-5,
    };
    (x, params)
}

#[test]
fn transformer_block_shape() {
    let (t, d, h) = (4, 8, 2);
    let mut tape = TensorTape::new();
    let (x, params) = setup_block(&mut tape, t, d, h, 0);
    let out = transformer_block(&mut tape, x, &params);
    assert_eq!(tape.data(out).shape, vec![t, d]);
}

#[test]
fn transformer_block_finite_diff_on_x() {
    let (t, d, h) = (3, 4, 2);
    let mut tape = TensorTape::new();
    let (x_idx, params) = setup_block(&mut tape, t, d, h, 0);

    // Forward and backward passes.
    let out = transformer_block(&mut tape, x_idx, &params);
    let loss = tape.sum(out);
    tape.backward(loss);
    let grad_x = tape.grad(x_idx).clone();

    // Use finite differences for x only; there are too many parameters.
    let h_eps = 1e-5;
    let x0 = tape.data(x_idx).clone();

    // Rebuild the tape and compute the loss with a Python-style closure.
    let loss_of = |x: &Tensor| -> f64 {
        let mut tape = TensorTape::new();
        let (xi, params) = setup_block(&mut tape, t, d, h, 0);
        // Restore the original x data.
        tape.nodes[xi].data = x.clone();
        let out = transformer_block(&mut tape, xi, &params);
        let loss = tape.sum(out);
        tape.data(loss).data[0]
    };

    for i in 0..t {
        for j in 0..d {
            let mut xp = x0.clone(); xp.set(i, j, xp.at(i, j) + h_eps);
            let mut xm = x0.clone(); xm.set(i, j, xm.at(i, j) - h_eps);
            let num = (loss_of(&xp) - loss_of(&xm)) / (2.0 * h_eps);
            let ana = grad_x.at(i, j);
            assert!((ana - num).abs() < 1e-4,
                "dX[{},{}]: ana={} num={} diff={}", i, j, ana, num, (ana - num).abs());
        }
    }
}