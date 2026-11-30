//! 数值稳定的 softmax_cross_entropy，前向 + 反向。
//! 约定：logits (B, C)，targets (B,)，返回 (loss: f64, grad_logits: Tensor)。
//! 反向独立于 tape，作为纯函数，方便有限差分测试和 tape 挂载。

use crate::tensor::Tensor;

/// 前向：返回 (mean_loss, logsumexp_per_sample: Vec<f64>)
/// logsumexp 保存下来给反向用，避免重算 exp
pub fn softmax_cross_entropy_forward(logits: &Tensor, targets: &[usize]) -> (f64, Vec<f64>) {
    let (b, c) = (logits.rows(), logits.cols());
    assert_eq!(targets.len(), b, "batch size mismatch");

    let mut total = 0.0;
    let mut lse = Vec::with_capacity(b);

    for i in 0..b {
        // 1. 找 max，数值稳定
        let mut m = f64::NEG_INFINITY;
        for j in 0..c {
            let z = logits.at(i, j);
            if z > m {
                m = z;
            }
        }

        // 2. sum(exp(z - m))，此时 exp 的输入 <= 0，不会溢出
        let mut s = 0.0;
        for j in 0..c {
            s += (logits.at(i, j) - m).exp();
        }

        // 3. logsumexp = m + log(s)
        let l = m + s.ln();
        lse.push(l);

        // 4. loss 累加：lse - z[target]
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

/// d tanh / dx = 1 - tanh²(x)，用前向输出 y=tanh(x) 复用
pub fn tanh_backward(y: &Tensor, grad_out: &Tensor) -> Tensor {
    let mut g = grad_out.clone();
    for (gi, yi) in g.data.iter_mut().zip(&y.data) {
        *gi *= 1.0 - yi * yi;
    }
    g
}

/// 反向：d loss / d logits = (1/B) * (softmax(logits) - onehot(target))
pub fn softmax_cross_entropy_backward(logits: &Tensor, targets: &[usize], lse: &[f64]) -> Tensor {
    let (b, c) = (logits.rows(), logits.cols());
    assert_eq!(targets.len(), b);
    assert_eq!(lse.len(), b);

    let inv_b = 1.0 / b as f64;
    let mut grad = Tensor::zeros([b, c]);

    for i in 0..b {
        // p[j] = exp(z[j] - lse[i])
        // 这里 logsumexp 是 m + log(s)，所以 exp(z - lse) 直接就是 softmax
        for j in 0..c {
            let p = (logits.at(i, j) - lse[i]).exp();
            grad.set(i, j, p * inv_b);
        }
        // 减去 onehot
        let t = targets[i];
        let cur = grad.at(i, t);
        grad.set(i, t, cur - inv_b);
    }

    grad
}
