// tests/json_replay.rs requires serde_json in dev-dependencies.
use serde::Deserialize;
use vexel::tensor::{matmul, matmul_backward, Tensor};

#[derive(Deserialize)]
struct Case {
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    grad_out: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
    grad_a: Vec<Vec<f64>>,
    grad_b: Vec<Vec<f64>>,
}

fn to_tensor(m: &Vec<Vec<f64>>) -> Tensor {
    let rows = m.len();
    let cols = m[0].len();
    Tensor::from_vec(rows, cols, m.iter().flatten().copied().collect())
}

#[test]
fn replay_numpy_golden() {
    let data = include_str!("../golden/matmul.json");
    let cases: Vec<Case> = serde_json::from_str(data).unwrap();
    for (idx, case) in cases.iter().enumerate() {
        let a = to_tensor(&case.a);
        let b = to_tensor(&case.b);
        let go = to_tensor(&case.grad_out);

        let c = matmul(&a, &b);
        let (ga, gb) = matmul_backward(&a, &b, &go);

        for (k, v) in c.data.iter().enumerate() {
            let want = case.c[k / c.cols()][k % c.cols()];
            assert!(
                (v - want).abs() < 1e-12,
                "case {} C[{}]: {} vs {}",
                idx,
                k,
                v,
                want
            );
        }
        for (k, v) in ga.data.iter().enumerate() {
            let want = case.grad_a[k / ga.cols()][k % ga.cols()];
            assert!(
                (v - want).abs() < 1e-12,
                "case {} gA[{}]: {} vs {}",
                idx,
                k,
                v,
                want
            );
        }
        for (k, v) in gb.data.iter().enumerate() {
            let want = case.grad_b[k / gb.cols()][k % gb.cols()];
            assert!(
                (v - want).abs() < 1e-12,
                "case {} gB[{}]: {} vs {}",
                idx,
                k,
                v,
                want
            );
        }
    }
}
