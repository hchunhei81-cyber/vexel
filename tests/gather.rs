use vexel::tensor::Tensor;
use vexel::tensor_tape::TensorTape;

#[test]
fn gather_forward() {
    let table = Tensor::from_vec(3, 2, vec![
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0,
    ]);
    let tokens = vec![2, 0, 2];
    let out = table.gather_rows(&tokens);
    assert_eq!(out.shape, vec![3, 2]);
    assert_eq!(out.at(0, 0), 5.0);
    assert_eq!(out.at(1, 1), 2.0);
    assert_eq!(out.at(2, 0), 5.0);
}

#[test]
fn gather_backward_scatter_add() {
    // Token 0 is used twice, so its gradients must accumulate.
    let mut tape = TensorTape::new();
    let table = tape.leaf(Tensor::from_vec(3, 2, vec![1.0; 6]));
    let tokens = vec![0, 0, 2];
    let out = tape.gather_rows(table, &tokens);
    let loss = tape.sum(out);
    tape.backward(loss);

    let g = tape.grad(table);
    // Row 0 is used twice, so each column's gradient is 2.
    assert_eq!(g.at(0, 0), 2.0);
    assert_eq!(g.at(0, 1), 2.0);
    // Row 1 is unused.
    assert_eq!(g.at(1, 0), 0.0);
    // Row 2 is used once.
    assert_eq!(g.at(2, 0), 1.0);
}

#[test]
fn gather_finite_diff() {
    let mut tape = TensorTape::new();
    let table = tape.leaf(Tensor::from_vec(3, 2, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]));
    let tokens = vec![1, 2, 1];
    let out = tape.gather_rows(table, &tokens);
    let loss = tape.sum(out);
    tape.backward(loss);
    let g = tape.grad(table).clone();

    let h = 1e-6;
    for v in 0..3 {
        for j in 0..2 {
            let mut tp = Tensor::from_vec(3, 2, table_data(&tape, table));
            let mut tm = tp.clone();
            tp.set(v, j, tp.at(v, j) + h);
            tm.set(v, j, tm.at(v, j) - h);
            let fp = tp.gather_rows(&tokens).data.iter().sum::<f64>();
            let fm = tm.gather_rows(&tokens).data.iter().sum::<f64>();
            let num = (fp - fm) / (2.0 * h);
            assert!((g.at(v, j) - num).abs() < 1e-6,
                "dTable[{},{}]: ana={} num={}", v, j, g.at(v, j), num);
        }
    }
}

fn table_data(tape: &TensorTape, idx: usize) -> Vec<f64> {
    tape.data(idx).data.clone()
}