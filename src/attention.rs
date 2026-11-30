use crate::tensor::Tensor;
use crate::tensor_tape::{TensorOp, TensorTape};

/// 单头 causal attention（Day 5 已有，抽成函数复用）
pub fn single_head_attention(
    tape: &mut TensorTape,
    q: usize,
    k: usize,
    v: usize,
    causal: bool,
) -> usize {
    let t = tape.nodes[q].data.rows();
    let d = tape.nodes[q].data.cols();
    let scale = 1.0 / (d as f64).sqrt();

    let kt = tape.transpose(k);
    let qkt = tape.matmul(q, kt);
    let scaled = tape.scale(qkt, scale);

    let masked = if causal {
        let mask = tape.leaf(crate::ops::causal_mask(t));
        tape.add(scaled, mask)
    } else {
        scaled
    };

    let attn = tape.softmax(masked);
    tape.matmul(attn, v)
}

/// 多头 causal attention。
/// 输入：q, k, v 都是 (T, D) 节点；h 头数。
/// 输出：(T, D) 节点，已过 Wo 投影。
pub fn multi_head_attention(
    tape: &mut TensorTape,
    q: usize,
    k: usize,
    v: usize,
    wo: usize, // (D, D) 输出投影
    h: usize,
) -> usize {
    let q_parts = tape.split_cols(q, h);
    let k_parts = tape.split_cols(k, h);
    let v_parts = tape.split_cols(v, h);

    let head_outs: Vec<usize> = (0..h)
        .map(|i| single_head_attention(tape, q_parts[i], k_parts[i], v_parts[i], true))
        .collect();

    let concat = tape.concat_cols(head_outs);
    tape.matmul(concat, wo)
}

/// Pre-LN Transformer block：
///   x = x + MHA(LN1(x))
///   x = x + FFN(LN2(x))
pub fn transformer_block(
    tape: &mut TensorTape,
    x: usize,
    // MHA 参数
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    // LN1 参数
    ln1_gamma: usize,
    ln1_beta: usize,
    // FFN 参数
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
    // LN2 参数
    ln2_gamma: usize,
    ln2_beta: usize,
    h: usize,
    eps: f64,
) -> usize {
    // x_norm = LN1(x)
    let x_norm = tape.layernorm(x, ln1_gamma, ln1_beta, eps);

    // Q/K/V 投影
    let q = tape.matmul(x_norm, wq);
    let k = tape.matmul(x_norm, wk);
    let v = tape.matmul(x_norm, wv);

    // MHA
    let attn_out = multi_head_attention(tape, q, k, v, wo, h);

    // 残差 1
    let x1 = tape.add(x, attn_out);

    // FFN: relu(x1 @ W1 + b1) @ W2 + b2
    let x1_norm = tape.layernorm(x1, ln2_gamma, ln2_beta, eps);
    let h_pre = tape.matmul(x1_norm, w1);
    let ffn_hidden = tape.add(h_pre, b1);
    let ffn_act = tape.relu(ffn_hidden);
    let ffn_out = tape.add(tape.matmul(ffn_act, w2), b2);

    // 残差 2
    tape.add(x1, ffn_out)
}

/// 完整单层 GPT：
///   tokens (T,) -> embed (T, D) -> +pos (T, D) -> block -> LN_f -> lm_head (T, vocab)
pub fn tiny_gpt_forward(
    tape: &mut TensorTape,
    tokens: &[usize],
    // embedding
    tok_embed: usize,   // (vocab, D)
    pos_embed: usize,   // (T_max, D)
    // block 参数（省略，见 transformer_block）
    // ...
) -> usize {
    let t = tokens.len();
    // tok_embed[tokens] 需要 gather 算子，Day 6 先用"one-hot @ embed"
    // 或者：直接构造 (T, D) 的 embedding 矩阵，作为 leaf
    // 简单做法：Python 侧构造 embedding 矩阵传进来
    unimplemented!("day 7 做 embedding gather")
}