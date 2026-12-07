//! GPT inference in Rust. Loads JSON weights exported from PyTorch and runs the forward pass.
//! Simplifications: no BPE (inputs are token IDs) and no KV cache.

use rayon::prelude::*;
use crate::tensor::Tensor;
use serde::Deserialize;
use std::fs;

#[derive(Deserialize)]
pub struct GptConfig {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_mult: usize,
    pub eps: f64,
}

#[derive(Deserialize)]
pub struct WeightFile {
    pub config: GptConfig,
    pub weights: std::collections::HashMap<String, Vec<Vec<f64>>>,
}

pub struct GptWeights {
    pub config: GptConfig,
    pub tok_embed: Tensor,      // (vocab, d)
    pub pos_embed: Tensor,      // (seq, d)
    pub blocks: Vec<BlockWeights>,
    pub ln_f_gamma: Tensor,
    pub ln_f_beta: Tensor,
    pub lm_head: Tensor,        // (d, vocab)
}

pub struct BlockWeights {
    pub wq: Tensor, pub wk: Tensor, pub wv: Tensor, pub wo: Tensor,
    pub ln1_gamma: Tensor, pub ln1_beta: Tensor,
    pub w1: Tensor, pub b1: Tensor, pub w2: Tensor, pub b2: Tensor,
    pub ln2_gamma: Tensor, pub ln2_beta: Tensor,
}

fn to_tensor(v: &Vec<Vec<f64>>) -> Tensor {
    let r = v.len();
    let c = v[0].len();
    let flat: Vec<f64> = v.iter().flatten().copied().collect();
    Tensor::from_vec(r, c, flat)
}

/// LayerNorm parameters are 1D `(d,)` tensors in Python. Export stores them as `Vec<Vec<f64>>`,
/// with one value per row, yielding shape `(d, 1)`. Rust converts them to `(1, d)`.
fn to_row(v: &Vec<Vec<f64>>) -> Tensor {
    let d = v.len();
    let flat: Vec<f64> = v.iter().map(|r| r[0]).collect();
    Tensor::from_vec(1, d, flat)
}


fn matmul_fast(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.cols(), b.rows(), "matmul shape mismatch");
    let (m, n, p) = (a.rows(), a.cols(), b.cols());
    let b_t = b.transpose();
    let mut out_data = vec![0.0; m * p];
    out_data.par_chunks_mut(p).enumerate().for_each(|(i, out_row)| {
        for j in 0..p {
            let mut sum = 0.0;
            for k in 0..n {
                sum += a.at(i, k) * b_t.at(j, k);
            }
            out_row[j] = sum;
        }
    });
    Tensor::from_vec(m, p, out_data)
}

impl GptWeights {
    pub fn load(path: &str) -> Self {
        let text = fs::read_to_string(path).expect("read weights");
        let wf: WeightFile = serde_json::from_str(&text).expect("parse weights");
        let cfg = wf.config;
        let w = wf.weights;

        let get = |k: &str| -> Tensor {
            to_tensor(w.get(k).unwrap_or_else(|| panic!("missing {k}"))).transpose()
        };
        let get_row = |k: &str| -> Tensor {
            to_row(w.get(k).unwrap_or_else(|| panic!("missing {k}")))
        };

        let mut blocks = Vec::new();
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blocks.{i}.{s}");
            blocks.push(BlockWeights {
                wq: get(&p("attn.wq.weight")),
                wk: get(&p("attn.wk.weight")),
                wv: get(&p("attn.wv.weight")),
                wo: get(&p("attn.wo.weight")),
                ln1_gamma: get_row(&p("ln1.weight")),
                ln1_beta: get_row(&p("ln1.bias")),
                w1: get(&p("ffn.w1.weight")),
                b1: get_row(&p("ffn.w1.bias")),
                w2: get(&p("ffn.w2.weight")),
                b2: get_row(&p("ffn.w2.bias")),
                ln2_gamma: get_row(&p("ln2.weight")),
                ln2_beta: get_row(&p("ln2.bias")),
            });
        }

        Self {
            tok_embed: to_tensor(w.get("tok_embed.weight").expect("tok_embed")),
            pos_embed: to_tensor(w.get("pos_embed.weight").expect("pos_embed")),
            blocks,
            ln_f_gamma: get_row("ln_f.weight"),
            ln_f_beta: get_row("ln_f.bias"),
            lm_head: get("lm_head.weight"),
            config: cfg,
        }
    }

    /// Forward pass: token IDs -> logits of shape `(T, vocab)`.
    pub fn forward(&self, tokens: &[usize]) -> Tensor {
        use crate::ops::*;
        let t = tokens.len();
        let d = self.config.d_model;
        let h = self.config.n_heads;
        let eps = self.config.eps;

        // embedding
        let mut x = self.tok_embed.gather_rows(tokens);
        let pos_ids: Vec<usize> = (0..t).collect();
        let pos = self.pos_embed.gather_rows(&pos_ids);
        x.add_assign(&pos);

        // Transformer layers
        for blk in &self.blocks {
            // attention
            let x_norm = layernorm_forward_plain(&x, &blk.ln1_gamma, &blk.ln1_beta, eps);
            let q = matmul_fast(&x_norm, &blk.wq);
            let k = matmul_fast(&x_norm, &blk.wk);
            let v = matmul_fast(&x_norm, &blk.wv);

            // Split columns manually to form the attention heads.
            let q_parts = q.split_cols(h);
            let k_parts = k.split_cols(h);
            let v_parts = v.split_cols(h);
            let mut heads = Vec::new();
            for hh in 0..h {
                let kt = k_parts[hh].transpose();
                let qkt = matmul_fast(&q_parts[hh], &kt);
                let scale = 1.0 / ((d / h) as f64).sqrt();
                let mut scaled = qkt.clone();
                scaled.scale_inplace(scale);
                // causal mask + softmax
                let mut masked = scaled;
                for i in 0..t {
                    for j in (i+1)..t {
                        masked.set(i, j, f64::NEG_INFINITY);
                    }
                }
                let attn = softmax_forward(&masked);
                heads.push(matmul_fast(&attn, &v_parts[hh]));
            }
            let concat = Tensor::concat_cols(&heads);
            let attn_out = matmul_fast(&concat, &blk.wo);
            x.add_assign(&attn_out);

            // FFN
            let x_norm2 = layernorm_forward_plain(&x, &blk.ln2_gamma, &blk.ln2_beta, eps);
            let h_pre = matmul_fast(&x_norm2, &blk.w1);
            let h_bias = {
                let b1_bc = blk.b1.broadcast_to(h_pre.rows(), h_pre.cols());
                let mut r = h_pre.clone();
                r.add_assign(&b1_bc);
                r
            };
            let h_act = relu_forward(&h_bias);
            let f_pre = matmul_fast(&h_act, &blk.w2);
            let f_out = {
                let b2_bc = blk.b2.broadcast_to(f_pre.rows(), f_pre.cols());
                let mut r = f_pre.clone();
                r.add_assign(&b2_bc);
                r
            };
            x.add_assign(&f_out);
        }

        // final LN + lm head
        let x_final = layernorm_forward_plain(&x, &self.ln_f_gamma, &self.ln_f_beta, eps);
        matmul_fast(&x_final, &self.lm_head)
    }
}