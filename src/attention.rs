//! Single-head and multi-head attention, plus Transformer blocks.
//! These are compositions of existing tape primitives and introduce no new operators.

use crate::ops::causal_mask;
use crate::tensor_tape::TensorTape;

/// Single-head causal self-attention.
/// `q`, `k`, and `v` are nodes of shape `(T, D)`; returns a node of shape `(T, D)`.
pub fn single_head_attention(
    tape: &mut TensorTape,
    q: usize, k: usize, v: usize,
    causal: bool,
) -> usize {
    let t = tape.data(q).rows();
    let d = tape.data(q).cols();
    let scale = 1.0 / (d as f64).sqrt();

    let kt = tape.transpose(k);
    let qkt = tape.matmul(q, kt);
    let scaled = tape.scale(qkt, scale);

    let masked = if causal {
        let mask = tape.leaf(causal_mask(t));
        tape.add(scaled, mask)
    } else {
        scaled
    };

    let attn = tape.softmax(masked);
    tape.matmul(attn, v)
}

/// Multi-head causal attention.
/// The `q`, `k`, and `v` inputs are nodes of shape `(T, D)`; `wo` is the `(D, D)` output projection node.
/// Returns a node of shape `(T, D)`.
pub fn multi_head_attention(
    tape: &mut TensorTape,
    q: usize, k: usize, v: usize,
    wo: usize,
    h: usize,
) -> usize {
    let q_parts = tape.split_cols(q, h);
    let k_parts = tape.split_cols(k, h);
    let v_parts = tape.split_cols(v, h);

    let head_outs: Vec<usize> = (0..h).map(|i| {
        single_head_attention(tape, q_parts[i], k_parts[i], v_parts[i], true)
    }).collect();

    let concat = tape.concat_cols(head_outs);
    tape.matmul(concat, wo)
}

/// Transformer block parameters, grouped into a struct to avoid 12 positional arguments.
pub struct BlockParams {
    pub wq: usize, pub wk: usize, pub wv: usize, pub wo: usize,
    pub ln1_gamma: usize, pub ln1_beta: usize,
    pub w1: usize, pub b1: usize, pub w2: usize, pub b2: usize,
    pub ln2_gamma: usize, pub ln2_beta: usize,
    pub h: usize,
    pub eps: f64,
}

/// Pre-LN Transformer block：
///   x = x + MHA(LN1(x))
///   x = x + FFN(LN2(x))
/// Returns a node of shape `(T, D)`.
pub fn transformer_block(
    tape: &mut TensorTape,
    x: usize,
    p: &BlockParams,
) -> usize {
    // --- attention sublayer ---
    let x_norm = tape.layernorm(x, p.ln1_gamma, p.ln1_beta, p.eps);
    let q = tape.matmul(x_norm, p.wq);
    let k = tape.matmul(x_norm, p.wk);
    let v = tape.matmul(x_norm, p.wv);
    let attn_out = multi_head_attention(tape, q, k, v, p.wo, p.h);
    let x1 = tape.add(x, attn_out);

    // --- FFN sublayer ---
    let x1_norm = tape.layernorm(x1, p.ln2_gamma, p.ln2_beta, p.eps);
    let h_pre = tape.matmul(x1_norm, p.w1);
    let h_bias = tape.add(h_pre, p.b1);
    let h_act = tape.relu(h_bias);
    let ffn_pre = tape.matmul(h_act, p.w2);
    let ffn_out = tape.add(ffn_pre, p.b2);

    tape.add(x1, ffn_out)
}