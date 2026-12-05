use vexel::Tape;

#[test]
fn grad_check_tanh_mul_add() {
    // f(a,b) = tanh(a*b + a)
    let (a0, b0) = (0.5, -1.3);
    let h = 1e-6;

    let mut t = Tape::new();
    let a = t.leaf(a0);
    let b = t.leaf(b0);
    let ab = t.mul(a, b);
    let s = t.add(ab, a);
    let y = t.tanh(s);
    t.backward(y);

    let ga = t.grad(a);
    let gb = t.grad(b);

    let f = |a: f64, b: f64| (a * b + a).tanh();
    let na = (f(a0 + h, b0) - f(a0 - h, b0)) / (2.0 * h);
    let nb = (f(a0, b0 + h) - f(a0, b0 - h)) / (2.0 * h);

    assert!((ga - na).abs() < 1e-7, "d/da: {ga} vs {na}");
    assert!((gb - nb).abs() < 1e-7, "d/db: {gb} vs {nb}");
}

#[test]
fn grad_check_shared_subgraph() {
    // f(a,b) = (a*b + b)**2 * tanh(a); b appears twice, verifying gradient accumulation with +=.
    let (a0, b0) = (0.3, -0.7);
    let h = 1e-6;

    let mut t = Tape::new();
    let a = t.leaf(a0);
    let b = t.leaf(b0);
    let ab = t.mul(a, b);
    let s = t.add(ab, b);
    let sq = t.mul(s, s);
    let th = t.tanh(a);
    let y = t.mul(sq, th);
    t.backward(y);

    let f = |a: f64, b: f64| {
        let s = a * b + b;
        s * s * a.tanh()
    };
    let na = (f(a0 + h, b0) - f(a0 - h, b0)) / (2.0 * h);
    let nb = (f(a0, b0 + h) - f(a0, b0 - h)) / (2.0 * h);

    assert!((t.grad(a) - na).abs() < 1e-6);
    assert!((t.grad(b) - nb).abs() < 1e-6);
}
