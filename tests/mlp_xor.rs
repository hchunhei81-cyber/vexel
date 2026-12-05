use vexel::tensor::Tensor;
use vexel::tensor_tape::TensorTape;
#[test]
fn mlp_xor_converges() {
    let x = Tensor::from_vec(4, 2, vec![
        0.0, 0.0,
        0.0, 1.0,
        1.0, 0.0,
        1.0, 1.0,
    ]);
    let targets = vec![0, 1, 1, 0];

    // Keep weights outside the tape so their lifetimes are independent.
    let mut w1_val = random_matrix(2, 8, 1, 1.0);
    let mut b1_val = Tensor::zeros([1, 8]);
    let mut w2_val = random_matrix(8, 2, 2, 1.0);
    let mut b2_val = Tensor::zeros([1, 2]);
    let lr = 0.5;

    for step in 0..2000 {
        let mut tape = TensorTape::new();
        let w1 = tape.leaf(w1_val.clone());
        let b1 = tape.leaf(b1_val.clone());
        let w2 = tape.leaf(w2_val.clone());
        let b2 = tape.leaf(b2_val.clone());
        let xn = tape.leaf(x.clone());

        // h_pre = x @ w1 + b1  (4, 8)
        let z1 = tape.matmul(xn, w1);
        let h_pre = tape.add(z1, b1);
        let h = tape.tanh(h_pre);
        // logits = h @ w2 + b2  (4, 2)
        let z2 = tape.matmul(h, w2);
        let logits = tape.add(z2, b2);
        // loss
        let loss = tape.softmax_ce(logits, targets.clone());

        tape.backward(loss);

        // Implement SGD manually.
        let grad_w1 = tape.grad(w1).clone();
        let grad_b1 = tape.grad(b1).clone();
        let grad_w2 = tape.grad(w2).clone();
        let grad_b2 = tape.grad(b2).clone();
        drop(tape);   // Drop the tape; weights are updated outside it.

        for (p, g) in w1_val.data.iter_mut().zip(&grad_w1.data) { *p -= lr * g; }
        for (p, g) in b1_val.data.iter_mut().zip(&grad_b1.data) { *p -= lr * g; }
        for (p, g) in w2_val.data.iter_mut().zip(&grad_w2.data) { *p -= lr * g; }
        for (p, g) in b2_val.data.iter_mut().zip(&grad_b2.data) { *p -= lr * g; }

        if step % 200 == 0 || step == 1999 {
            let l = tape_value_loss(&x, &targets, &w1_val, &b1_val, &w2_val, &b2_val);
            println!("step {:4} loss {:.6}", step, l);
        }
    }

    let final_loss = tape_value_loss(&x, &targets, &w1_val, &b1_val, &w2_val, &b2_val);
    assert!(final_loss < 0.1, "XOR 未收敛, loss = {}", final_loss);

    // Verify that the predictions are correct.
    let preds = predict(&x, &w1_val, &b1_val, &w2_val, &b2_val);
    assert_eq!(preds, vec![0, 1, 1, 0], "预测错: {:?}", preds);
}

fn tape_value_loss(
    x: &Tensor, targets: &[usize],
    w1: &Tensor, b1: &Tensor, w2: &Tensor, b2: &Tensor,
) -> f64 {
    let mut tape = TensorTape::new();
    let w1n = tape.leaf(w1.clone());
    let b1n = tape.leaf(b1.clone());
    let w2n = tape.leaf(w2.clone());
    let b2n = tape.leaf(b2.clone());
    let xn = tape.leaf(x.clone());
    let h_pre_mm = tape.matmul(xn, w1n);

    let h_pre = tape.add(h_pre_mm, b1n);
    let h = tape.tanh(h_pre);
    let logits_mm = tape.matmul(h, w2n);

    let logits = tape.add(logits_mm, b2n);
    let loss = tape.softmax_ce(logits, targets.to_vec());
    tape.data(loss).data[0]
}

fn predict(
    x: &Tensor,
    w1: &Tensor, b1: &Tensor, w2: &Tensor, b2: &Tensor,
) -> Vec<usize> {
    let mut tape = TensorTape::new();
    let w1n = tape.leaf(w1.clone());
    let b1n = tape.leaf(b1.clone());
    let w2n = tape.leaf(w2.clone());
    let b2n = tape.leaf(b2.clone());
    let xn = tape.leaf(x.clone());
    let h_pre_mm = tape.matmul(xn, w1n);

    let h_pre = tape.add(h_pre_mm, b1n);
    let h = tape.tanh(h_pre);
    let logits_mm = tape.matmul(h, w2n);

    let logits = tape.add(logits_mm, b2n);

    // argmax per row
    let logits_t = tape.data(logits);
    (0..logits_t.rows()).map(|i| {
        let mut best = 0;
        let mut best_v = logits_t.at(i, 0);
        for j in 1..logits_t.cols() {
            let v = logits_t.at(i, j);
            if v > best_v { best = j; best_v = v; }
        }
        best
    }).collect()
}
fn random_matrix(rows: usize, cols: usize, seed: u64, scale: f64) -> Tensor {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5
    };
    Tensor::from_vec(rows, cols, (0..rows * cols).map(|_| next() * scale).collect())
}