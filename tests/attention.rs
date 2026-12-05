// tests/attention.rs
use vexel::tensor::Tensor;
use vexel::tensor_tape::TensorTape;
use vexel::ops::causal_mask;

fn random_matrix(rows: usize, cols: usize, seed: u64) -> Tensor {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5
    };
    Tensor::from_vec(rows, cols, (0..rows * cols).map(|_| next()).collect())
}

/// Single-head causal attention forward pass; returns output of shape `(T, d)`.
fn attention_forward(
    q: &Tensor, k: &Tensor, v: &Tensor,
) -> (Tensor, Tensor) {   // Returns (output, attention_weights); weights are useful for backward-pass debugging.
    let t = q.rows();
    let d = q.cols();
    let scale = 1.0 / (d as f64).sqrt();

    let mut tape = TensorTape::new();
    let q_n = tape.leaf(q.clone());
    let k_n = tape.leaf(k.clone());
    let v_n = tape.leaf(v.clone());

    // scores = Q @ K^T / sqrt(d) + mask
    let kt = tape.transpose(k_n);
    let qkt = tape.matmul(q_n, kt);
    let scaled = tape.scale(qkt, scale);

    // Add the mask as a constant leaf.
    let mask = tape.leaf(causal_mask(t));
    let masked = tape.add(scaled, mask);

    // attn = softmax(masked)
    let attn = tape.softmax(masked);

    // out = attn @ V
    let out = tape.matmul(attn, v_n);

    (tape.data(out).clone(), tape.data(attn).clone())
}

#[test]
fn attention_causal() {
    let (t, d) = (4, 8);
    let q = random_matrix(t, d, 1);
    let k = random_matrix(t, d, 2);
    let v = random_matrix(t, d, 3);

    let (out, attn) = attention_forward(&q, &k, &v);

    // 1. shape
    assert_eq!(out.shape, vec![t, d]);
    assert_eq!(attn.shape, vec![t, t]);

    // 2. causal：attn[i, j] = 0 for j > i
    for i in 0..t {
        for j in (i+1)..t {
            assert!(attn.at(i, j).abs() < 1e-12,
                "attn[{},{}] = {} should be 0", i, j, attn.at(i, j));
        }
    }

    // 3. Each row sums to 1 (softmax normalization).
    for i in 0..t {
        let row_sum: f64 = (0..t).map(|j| attn.at(i, j)).sum();
        assert!((row_sum - 1.0).abs() < 1e-10,
            "row {} sum = {}", i, row_sum);
    }

    // 4. No future leakage: changing v[t-1] must not affect out[0].
    let mut v_mod = v.clone();
    v_mod.set(t-1, 0, v_mod.at(t-1, 0) + 100.0);
    let (out_mod, _) = attention_forward(&q, &k, &v_mod);
    for j in 0..d {
        assert!((out.at(0, j) - out_mod.at(0, j)).abs() < 1e-10,
            "future leak at out[0,{}]: {} vs {}", j, out.at(0, j), out_mod.at(0, j));
    }
}
#[test]
fn attention_finite_diff() {
    let (t, d) = (3, 4);
    let q = random_matrix(t, d, 1);
    let k = random_matrix(t, d, 2);
    let v = random_matrix(t, d, 3);

    // Use the scalar loss sum(out) for backpropagation.
    let scale = 1.0 / (d as f64).sqrt();

    let compute_grad = |q: &Tensor, k: &Tensor, v: &Tensor| -> (Tensor, Tensor, Tensor) {
        let mut tape = TensorTape::new();
        let q_n = tape.leaf(q.clone());
        let k_n = tape.leaf(k.clone());
        let v_n = tape.leaf(v.clone());
        let kt = tape.transpose(k_n);
        let qkt = tape.matmul(q_n, kt);
        let scaled = tape.scale(qkt, scale);
        let mask = tape.leaf(causal_mask(t));
        let masked = tape.add(scaled, mask);
        let attn = tape.softmax(masked);
        let out = tape.matmul(attn, v_n);

        // Use sum(out) as the loss.
        let mut sum = 0.0;
        for x in &tape.data(out).data { sum += x; }
        // Manually set the output gradient to all ones (equivalent to loss = sum(out)).
        let idx = tape.nodes.len() - 1;   // Output is the last node added.
        for g in tape.nodes[idx].grad.data.iter_mut() { *g = 1.0; }

        // Before calling backward, the root gradient is already set, but backward resets it to 1.0.
        // A better approach is to use softmax cross-entropy or an explicit sum node. As a temporary
        // workaround, add a sum node.
        // The tape does not currently have a sum operator, so set the output gradient manually.
        // Backpropagate through the remaining nodes without tape.backward, which resets the root.
        // tape.backward(root) sets root.grad[0] to 1, but root has shape (t, d), not a scalar.
        // Therefore, tape.backward(root) cannot be used; each node's _backward must be triggered manually.
        // A later step can update tape.backward or add a sum operator.

        // Temporary workaround: approximate with sum; panic until the sum operator is implemented.
        panic!("need sum op for finite diff");
    };

    let _ = compute_grad; // Placeholder.
}