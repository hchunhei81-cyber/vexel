//! Numerically stable softmax cross-entropy, forward and backward.
//! Contract: logits have shape `(B, C)`, targets have shape `(B,)`, and the result is
//! `(loss: f64, grad_logits: Tensor)`.
//! The backward pass is a pure function independent of the tape, making it easy to test
//! with finite differences and attach to the tape.

use crate::tensor::Tensor;

/// Forward pass: returns `(mean_loss, logsumexp_per_sample: Vec<f64>)`.
/// Saves log-sum-exp values for the backward pass to avoid recomputing exponentials.
pub fn softmax_cross_entropy_forward(logits: &Tensor, targets: &[usize]) -> (f64, Vec<f64>) {
    let (b, c) = (logits.rows(), logits.cols());
    assert_eq!(targets.len(), b, "batch size mismatch");

    let mut total = 0.0;
    let mut lse = Vec::with_capacity(b);

    for i in 0..b {
        // 1. Find the maximum for numerical stability.
        let mut m = f64::NEG_INFINITY;
        for j in 0..c {
            let z = logits.at(i, j);
            if z > m {
                m = z;
            }
        }

        // 2. Sum exp(z - m); each exponent input is <= 0, preventing overflow.
        let mut s = 0.0;
        for j in 0..c {
            s += (logits.at(i, j) - m).exp();
        }

        // 3. logsumexp = m + log(s)
        let l = m + s.ln();
        lse.push(l);

        // 4. Accumulate the loss: lse - z[target].
        let t = targets[i];
        assert!(t < c, "target {} out of range [0,{})", t, c);
        total += l - logits.at(i, t);
    }

    (total / b as f64, lse)
}

pub fn tanh_forward(x: &Tensor) -> Tensor {
    let mut out = x.clone();
    for v in out.data.iter_mut() {
        *v = v.tanh();
    }
    out
}

/// `d tanh / dx = 1 - tanh²(x)`, reusing the forward output `y = tanh(x)`.
pub fn tanh_backward(y: &Tensor, grad_out: &Tensor) -> Tensor {
    let mut g = grad_out.clone();
    for (gi, yi) in g.data.iter_mut().zip(&y.data) {
        *gi *= 1.0 - yi * yi;
    }
    g
}

/// Backward pass: `d loss / d logits = (1/B) * (softmax(logits) - onehot(target))`.
pub fn softmax_cross_entropy_backward(logits: &Tensor, targets: &[usize], lse: &[f64]) -> Tensor {
    let (b, c) = (logits.rows(), logits.cols());
    assert_eq!(targets.len(), b);
    assert_eq!(lse.len(), b);

    let inv_b = 1.0 / b as f64;
    let mut grad = Tensor::zeros([b, c]);

    for i in 0..b {
        // p[j] = exp(z[j] - lse[i])
        // Since log-sum-exp is m + log(s), exp(z - lse) directly gives softmax.
        for j in 0..c {
            let p = (logits.at(i, j) - lse[i]).exp();
            grad.set(i, j, p * inv_b);
        }
        // Subtract the one-hot target.
        let t = targets[i];
        let cur = grad.at(i, t);
        grad.set(i, t, cur - inv_b);
    }

    grad
}
// ===== transpose =====
pub fn transpose_backward(grad_out: &Tensor) -> Tensor {
    // d/dA (A^T) = grad^T
    grad_out.transpose()
}

// ===== scale =====
pub fn scale_forward(x: &Tensor, s: f64) -> Tensor {
    let mut out = x.clone();
    out.scale_inplace(s);
    out
}

pub fn scale_backward(grad_out: &Tensor, s: f64) -> Tensor {
    let mut g = grad_out.clone();
    g.scale_inplace(s);
    g
}

// ===== softmax (per row, axis=1) =====
/// Returns the softmax output. The backward pass needs the forward probabilities `p`,
/// so the tape caches them.
pub fn softmax_forward(x: &Tensor) -> Tensor {
    let (r, c) = (x.rows(), x.cols());
    let mut out = Tensor::zeros([r, c]);
    for i in 0..r {
        // 1. Find the maximum for numerical stability.
        let mut m = f64::NEG_INFINITY;
        for j in 0..c {
            let v = x.at(i, j);
            if v > m { m = v; }
        }
        // 2. sum exp
        let mut s = 0.0;
        for j in 0..c {
            s += (x.at(i, j) - m).exp();
        }
        // 3. Normalize.
        for j in 0..c {
            out.set(i, j, (x.at(i, j) - m).exp() / s);
        }
    }
    out
}

/// Backward pass: `dL/dx[i,j] = p[i,j] * (g[i,j] - sum_k g[i,k]*p[i,k])`.
/// Here `p` is the forward softmax output and `g` is the upstream gradient.
pub fn softmax_backward(p: &Tensor, grad_out: &Tensor) -> Tensor {
    let (r, c) = (p.rows(), p.cols());
    let mut g = Tensor::zeros([r, c]);
    for i in 0..r {
        // sum_k g[i,k] * p[i,k]
        let mut dot = 0.0;
        for j in 0..c {
            dot += grad_out.at(i, j) * p.at(i, j);
        }
        for j in 0..c {
            let v = p.at(i, j) * (grad_out.at(i, j) - dot);
            g.set(i, j, v);
        }
    }
    g
}
/// Returns a `(T, T)` mask with `NEG_INFINITY` above the diagonal (`j > i`) and 0 elsewhere.
pub fn causal_mask(t: usize) -> Tensor {
    let mut m = Tensor::zeros([t, t]);
    for i in 0..t {
        for j in 0..t {
            if j > i {
                m.set(i, j, f64::NEG_INFINITY);
            }
        }
    }
    m
}

/// Adds two tensors elementwise (same shape), used for `scores + mask`.
pub fn add_elementwise(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.shape, b.shape);
    let mut out = a.clone();
    out.add_assign(b);
    out
}

// ===== layernorm =====

/// Forward pass: returns `(y, x_hat, mean, var)`; the latter values are used by the backward pass.
pub fn layernorm_forward(
    x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64,
) -> (Tensor, Tensor, Vec<f64>, Vec<f64>) {
    let (t, d) = (x.rows(), x.cols());
    assert_eq!(gamma.shape, vec![1, d], "gamma shape must be (1, D)");
    assert_eq!(beta.shape, vec![1, d], "beta shape must be (1, D)");

    let mut x_hat = Tensor::zeros([t, d]);
    let mut mu = Vec::with_capacity(t);
    let mut var = Vec::with_capacity(t);

    for i in 0..t {
        // mean
        let mut m = 0.0;
        for j in 0..d { m += x.at(i, j); }
        m /= d as f64;
        mu.push(m);

        // variance
        let mut v = 0.0;
        for j in 0..d {
            let diff = x.at(i, j) - m;
            v += diff * diff;
        }
        v /= d as f64;
        var.push(v);

        // x_hat
        let inv_std = 1.0 / (v + eps).sqrt();
        for j in 0..d {
            x_hat.set(i, j, (x.at(i, j) - m) * inv_std);
        }
    }

    // y = gamma * x_hat + beta
    let mut y = Tensor::zeros([t, d]);
    for i in 0..t {
        for j in 0..d {
            let v = gamma.at(0, j) * x_hat.at(i, j) + beta.at(0, j);
            y.set(i, j, v);
        }
    }

    (y, x_hat, mu, var)
}

/// Backward pass: returns `(d x, d gamma, d beta)`.
pub fn layernorm_backward(
    grad_out: &Tensor,
    x: &Tensor,
    x_hat: &Tensor,
    gamma: &Tensor,
    var: &[f64],
    eps: f64,
) -> (Tensor, Tensor, Tensor) {
    let (t, d) = (x.rows(), x.cols());
    let mut dx = Tensor::zeros([t, d]);
    let mut dgamma = Tensor::zeros([1, d]);
    let mut dbeta = Tensor::zeros([1, d]);

    for i in 0..t {
        let inv_std = 1.0 / (var[i] + eps).sqrt();

        // d beta[j] = sum_i dy[i,j]
        for j in 0..d {
            let cur = dbeta.at(0, j);
            dbeta.set(0, j, cur + grad_out.at(i, j));
        }

        // d gamma[j] = sum_i dy[i,j] * x_hat[i,j]
        for j in 0..d {
            let cur = dgamma.at(0, j);
            dgamma.set(0, j, cur + grad_out.at(i, j) * x_hat.at(i, j));
        }

        // Per row: compute d x_hat, d var, and d mu.
        let mut d_x_hat = vec![0.0; d];
        for j in 0..d {
            d_x_hat[j] = grad_out.at(i, j) * gamma.at(0, j);
        }

        let mut d_var = 0.0;
        for j in 0..d {
            // d var = sum_j d_x_hat * (x - mu) * (-0.5) * (var + eps)^{-3/2}
            // (x - mu) = x_hat * std，std = 1/sqrt(var+eps)
            // Simplified: d var = sum_j d_x_hat * x_hat * (-0.5) * (var+eps)^{-1}.
            d_var += d_x_hat[j] * x_hat.at(i, j);
        }
        d_var *= -0.5 * inv_std * inv_std;   // (var+eps)^{-1} = inv_std²

        let mut d_mu = 0.0;
        for j in 0..d {
            d_mu += d_x_hat[j] * (-inv_std);
        }
        // The second term of d_mu, d_var * mean(-2*(x-mu)), is zero because sum(x-mu) = 0.

        // d x[i,j] = d_x_hat[j] * inv_std + d_var * 2*(x-mu)/D + d_mu/D
        for j in 0..d {
            let term1 = d_x_hat[j] * inv_std;
                        // x - mu = x_hat / inv_std
            let term2 = d_var * 2.0 * x_hat.at(i, j) / inv_std / d as f64;
            let term3 = d_mu / d as f64;
            dx.set(i, j, term1 + term2 + term3);
        }
    }

    (dx, dgamma, dbeta)
}
pub fn relu_forward(x: &Tensor) -> Tensor {
    let mut out = x.clone();
    for v in out.data.iter_mut() {
        if *v < 0.0 { *v = 0.0; }
    }
    out
}

pub fn relu_backward(x: &Tensor, grad_out: &Tensor) -> Tensor {
    let mut g = grad_out.clone();
    for (gi, xi) in g.data.iter_mut().zip(&x.data) {
        if *xi <= 0.0 { *gi = 0.0; }
    }
    g
}
/// Backward pass for gather: scatter-add.
/// grad_embed[tokens[i], :] += grad_out[i, :]
pub fn gather_rows_backward(
    grad_out: &Tensor, tokens: &[usize], vocab: usize,
) -> Tensor {
    let d = grad_out.cols();
    let mut g = Tensor::zeros([vocab, d]);
    for (i, &row) in tokens.iter().enumerate() {
        for j in 0..d {
            let cur = g.at(row, j);
            g.set(row, j, cur + grad_out.at(i, j));
        }
    }
    g
}
pub fn layernorm_forward_plain(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> Tensor {
    let (y, _, _, _) = layernorm_forward(x, gamma, beta, eps);
    y
}
