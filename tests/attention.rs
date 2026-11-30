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

/// 单头 causal attention 前向，返回 output (T, d)
fn attention_forward(
    q: &Tensor, k: &Tensor, v: &Tensor,
) -> (Tensor, Tensor) {   // (out, attn_weights) 后者给反向 debug 用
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

    // 把 mask 当常量 leaf，add 进去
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

    // 3. 每行和 = 1（softmax 归一）
    for i in 0..t {
        let row_sum: f64 = (0..t).map(|j| attn.at(i, j)).sum();
        assert!((row_sum - 1.0).abs() < 1e-10,
            "row {} sum = {}", i, row_sum);
    }

    // 4. 无未来泄漏：改 v[t-1] 不影响 out[0]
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

    // 用 scalar loss = sum(out) 做反向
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

        // sum(out) 当 loss
        let mut sum = 0.0;
        for x in &tape.data(out).data { sum += x; }
        // 手动设置 out 的梯度为全 1（等价 loss = sum(out)）
        let idx = tape.nodes.len() - 1;   // out 是最后加的
        for g in tape.nodes[idx].grad.data.iter_mut() { *g = 1.0; }

        // 调用 backward 前：已设置根梯度。但 backward 会把根设为 1.0。
        // 更好：用 softmax_ce 或显式 sum 节点。这里临时方案：
        // 加一个 sum 节点
        // 但当前 tape 没有 sum 算子，Day 5 先手动对 out 设 grad，再反向
        // 先手动对 out 后向传播其余节点，不走 tape.backward（因为它会把根设 1，等价）
        // 实际上 tape.backward(root) 会把 root.grad[0] 设 1，但 root 是 (t,d) 不是标量
        // 所以不能用 tape.backward(root)，得手动触发每个节点的 _backward
        // Day 5 简化：直接对 tape.backward 改造，或者加 sum 算子

        // 【临时】用 sum 近似：这里先返回 panic，实际 Day 6 补 sum
        panic!("need sum op for finite diff");
    };

    let _ = compute_grad; // 占位
}