use vexel::tensor::{matmul, matmul_backward, Tensor};

fn random_matrix(rows: usize, cols: usize, seed: u64) -> Tensor {
    // Use a simple LCG to avoid adding the rand crate.
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5 // [-0.5, 0.5)
    };
    Tensor::from_vec(rows, cols, (0..rows * cols).map(|_| next()).collect())
}

fn scalar_loss(c: &Tensor) -> f64 {
    // Use sum(C) as a scalar loss; its gradient is all ones and easy to verify.
    c.data.iter().sum()
}

#[test]
fn matmul_finite_diff() {
    let (m, n, p) = (3, 4, 2);
    let a = random_matrix(m, n, 42);
    let b = random_matrix(n, p, 7);

    // Analytic gradient.
    let _c = matmul(&a, &b);
    let grad_out = Tensor::from_vec(m, p, vec![1.0; m * p]); // sum loss
    let (ga, gb) = matmul_backward(&a, &b, &grad_out);

    // Numerical gradient.
    let h = 1e-6;
    for i in 0..a.data.len() {
        let mut ap = a.clone();
        ap.data[i] += h;
        let mut am = a.clone();
        am.data[i] -= h;
        let num = (scalar_loss(&matmul(&ap, &b)) - scalar_loss(&matmul(&am, &b))) / (2.0 * h);
        assert!(
            (ga.data[i] - num).abs() < 1e-6,
            "grad_a[{}]: {} vs {}",
            i,
            ga.data[i],
            num
        );
    }
    for i in 0..b.data.len() {
        let mut bp = b.clone();
        bp.data[i] += h;
        let mut bm = b.clone();
        bm.data[i] -= h;
        let num = (scalar_loss(&matmul(&a, &bp)) - scalar_loss(&matmul(&a, &bm))) / (2.0 * h);
        assert!(
            (gb.data[i] - num).abs() < 1e-6,
            "grad_b[{}]: {} vs {}",
            i,
            gb.data[i],
            num
        );
    }
}

#[test]
fn matmul_shape_consistency() {
    let a = random_matrix(5, 3, 1);
    let b = random_matrix(3, 7, 2);
    let c = matmul(&a, &b);
    assert_eq!(c.shape, vec![5, 7]);

    // Hand-computed reference for C[1,2].
    let mut expected = 0.0;
    for k in 0..3 {
        expected += a.at(1, k) * b.at(k, 2);
    }
    assert!((c.at(1, 2) - expected).abs() < 1e-12);
}
