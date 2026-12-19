//! 纯血统 Metal GPU 推理引擎 —— 极速优化版
//! 改动：全 f32、显存池、异步命令队列（一次提交，最后同步）

use crate::tensor::Tensor;
use serde::Deserialize;
use std::fs;
use metal::*;
use once_cell::sync::Lazy;
use std::sync::Mutex;

#[derive(Deserialize)]
pub struct GptConfig {
    pub vocab_size: usize,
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

pub struct GpuTensor {
    pub buffer: Buffer,
    pub rows: usize,
    pub cols: usize,
}

pub struct BlockWeights {
    pub wq: GpuTensor, pub wk: GpuTensor, pub wv: GpuTensor, pub wo: GpuTensor,
    pub ln1_gamma: GpuTensor, pub ln1_beta: GpuTensor,
    pub w1: GpuTensor, pub b1: GpuTensor, pub w2: GpuTensor, pub b2: GpuTensor,
    pub ln2_gamma: GpuTensor, pub ln2_beta: GpuTensor,
}

pub struct FastGptWeights {
    pub config: GptConfig,
    pub tok_embed: GpuTensor,
    pub pos_embed: GpuTensor,
    pub blocks: Vec<BlockWeights>,
    pub ln_f_gamma: GpuTensor,
    pub ln_f_beta: GpuTensor,
    pub lm_head: GpuTensor,
    // 显存池
    pub arena: Buffer,
    pub arena_size: usize,
}

struct MetalContext {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
}

static METAL_CTX: Lazy<Mutex<MetalContext>> = Lazy::new(|| {
    let device = Device::system_default().expect("No Metal device");
    let queue = device.new_command_queue();
    let src = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void matmul_kernel(
            device const float* A [[buffer(0)]],
            device const float* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant uint& M [[buffer(3)]],
            constant uint& N [[buffer(4)]],
            constant uint& K [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= N || gid.y >= M) return;
            float sum = 0.0;
            for (uint k = 0; k < K; ++k) {
                sum += A[gid.y * K + k] * B[k * N + gid.x];
            }
            C[gid.y * N + gid.x] = sum;
        }
    "#;
    let options = CompileOptions::new();
    let library = device.new_library_with_source(src, &options).unwrap();
    let function = library.get_function("matmul_kernel", None).unwrap();
    let pipeline = device.new_compute_pipeline_state_with_function(&function).unwrap();
    Mutex::new(MetalContext { device, queue, pipeline })
});

fn to_f32_flat(v: &Vec<Vec<f64>>) -> Vec<f32> {
    v.iter().flatten().map(|&x| x as f32).collect()
}

fn transpose_f32(v: &Vec<Vec<f64>>) -> Vec<f32> {
    let rows = v.len();
    let cols = v[0].len();
    let mut flat = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            flat[j * rows + i] = v[i][j] as f32;
        }
    }
    flat
}

impl FastGptWeights {
    pub fn load(path: &str) -> Self {
        let text = fs::read_to_string(path).expect("read weights");
        let wf: WeightFile = serde_json::from_str(&text).expect("parse weights");
        let cfg = wf.config;
        let w = wf.weights;

        let ctx = METAL_CTX.lock().unwrap();
        let device = &ctx.device;
        let d = cfg.d_model;
        let ff = d * cfg.ffn_mult;

        // 显存池 100MB
        let arena_size = 100 * 1024 * 1024;
        let arena = device.new_buffer(arena_size as u64, MTLResourceOptions::StorageModeShared);

        let load_mat = |k: &str, transpose: bool| -> GpuTensor {
            let raw = &w.get(k).unwrap();
            let (data, r, c) = if transpose {
                (transpose_f32(raw), raw[0].len(), raw.len())
            } else {
                (to_f32_flat(raw), raw.len(), raw[0].len())
            };
            let buffer = device.new_buffer_with_data(
                data.as_ptr() as *const _, (data.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            GpuTensor { buffer, rows: r, cols: c }
        };

        let load_row = |k: &str| -> GpuTensor {
            let raw = &w.get(k).unwrap();
            let data: Vec<f32> = raw.iter().map(|r| r[0] as f32).collect();
            let buffer = device.new_buffer_with_data(
                data.as_ptr() as *const _, (data.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            GpuTensor { buffer, rows: 1, cols: raw.len() }
        };

        let tok_embed = load_mat("tok_embed.weight", false);
        let pos_embed = load_mat("pos_embed.weight", false);
        let lm_head = load_mat("lm_head.weight", true);

        let mut blocks = Vec::new();
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blocks.{i}.{s}");
            blocks.push(BlockWeights {
                wq: load_mat(&p("attn.wq.weight"), true), wk: load_mat(&p("attn.wk.weight"), true),
                wv: load_mat(&p("attn.wv.weight"), true), wo: load_mat(&p("attn.wo.weight"), true),
                ln1_gamma: load_row(&p("ln1.weight")), ln1_beta: load_row(&p("ln1.bias")),
                w1: load_mat(&p("ffn.w1.weight"), true), b1: load_row(&p("ffn.w1.bias")),
                w2: load_mat(&p("ffn.w2.weight"), true), b2: load_row(&p("ffn.w2.bias")),
                ln2_gamma: load_row(&p("ln2.weight")), ln2_beta: load_row(&p("ln2.bias")),
            });
        }

        Self {
            tok_embed, pos_embed, blocks,
            ln_f_gamma: load_row("ln_f.weight"), ln_f_beta: load_row("ln_f.bias"),
            lm_head, config: cfg, arena, arena_size,
        }
    }

    /// 异步编码一次矩阵乘到命令缓冲中（不等待完成）
    fn encode_matmul(&self, pipeline: &ComputePipelineState, cmd: &CommandBufferRef,
                     a_buf: &Buffer, a_off: u64, a_rows: usize, a_cols: usize,
                     b_buf: &Buffer, b_off: u64, b_cols: usize, out_off: u64) {
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(a_buf), a_off);
        enc.set_buffer(1, Some(b_buf), b_off);
        enc.set_buffer(2, Some(&self.arena), out_off);
        enc.set_bytes(3, 4, &(a_rows as u32) as *const u32 as *const _);
        enc.set_bytes(4, 4, &(b_cols as u32) as *const u32 as *const _);
        enc.set_bytes(5, 4, &(a_cols as u32) as *const u32 as *const _);
        let grid = MTLSize { width: b_cols as u64, height: a_rows as u64, depth: 1 };
        let group = MTLSize { width: 16, height: 16, depth: 1 };
        enc.dispatch_threads(grid, group);
        enc.end_encoding();
    }

    pub fn forward_next(&self, token: usize, pos: usize, cache: &mut KVCache) -> Vec<f32> {
        let d = self.config.d_model;
        let h = self.config.n_heads;
        let ff = d * self.config.ffn_mult;
        let eps = self.config.eps as f32;
        let d_head = d / h;

        // 显存池切片偏移（字节）
        let mut off: usize = 0;
        let alloc = |off: &mut usize, bytes: usize| -> u64 {
            let o = *off as u64;
            *off += bytes;
            o
        };

        let x_off       = alloc(&mut off, d * 4);
        let xnorm_off   = alloc(&mut off, d * 4);
        let q_off       = alloc(&mut off, d * 4);
        let k_off       = alloc(&mut off, d * 4);
        let v_off       = alloc(&mut off, d * 4);
        let attn_off    = alloc(&mut off, d * 4);
        let proj_off    = alloc(&mut off, d * 4);
        let hpre_off    = alloc(&mut off, ff * 4);
        let fpre_off    = alloc(&mut off, d * 4);
        let logits_off  = alloc(&mut off, self.config.vocab_size * 4);

        let ctx = METAL_CTX.lock().unwrap();

        // 1. embedding
        unsafe {
            let base = self.arena.contents() as *mut f32;
            let xp = base.add(x_off as usize / 4);
            let tok = self.tok_embed.buffer.contents() as *const f32;
            let posp = self.pos_embed.buffer.contents() as *const f32;
            for j in 0..d {
                *xp.add(j) = *tok.add(token * d + j) + *posp.add(pos * d + j);
            }
        }

        for (l, blk) in self.blocks.iter().enumerate() {
            // LN1 (CPU 上做，1行很快)
            unsafe {
                let base = self.arena.contents() as *mut f32;
                let xp = base.add(x_off as usize / 4);
                let on = base.add(xnorm_off as usize / 4);
                let g = blk.ln1_gamma.buffer.contents() as *const f32;
                let b = blk.ln1_beta.buffer.contents() as *const f32;
                let mut mean = 0.0f32;
                for j in 0..d { mean += *xp.add(j); }
                mean /= d as f32;
                let mut var = 0.0f32;
                for j in 0..d { let df = *xp.add(j) - mean; var += df * df; }
                var /= d as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for j in 0..d { *on.add(j) = (*xp.add(j) - mean) * inv * *g.add(j) + *b.add(j); }
            }

            // 建一个 command buffer 批量编码本层所有 matmul
            let cmd = ctx.queue.new_command_buffer();
            self.encode_matmul(&ctx.pipeline, cmd, &self.arena, xnorm_off, 1, d, &blk.wq.buffer, 0, d, q_off);
            self.encode_matmul(&ctx.pipeline, cmd, &self.arena, xnorm_off, 1, d, &blk.wk.buffer, 0, d, k_off);
            self.encode_matmul(&ctx.pipeline, cmd, &self.arena, xnorm_off, 1, d, &blk.wv.buffer, 0, d, v_off);
            cmd.commit();
            cmd.wait_until_completed();

            // 写 KV cache + attention（CPU 端，数据量小）
            unsafe {
                let base = self.arena.contents() as *mut f32;
                let kp = base.add(k_off as usize / 4);
                let vp = base.add(v_off as usize / 4);
                for j in 0..d {
                    cache.k[l].set(pos, j, *kp.add(j) as f64);
                    cache.v[l].set(pos, j, *vp.add(j) as f64);
                }

                let qp = base.add(q_off as usize / 4);
                let ap = base.add(attn_off as usize / 4);
                let mut scores = vec![0.0f32; pos + 1];
                for head in 0..h {
                    let mut maxv = f32::NEG_INFINITY;
                    let mut expsum = 0.0f32;
                    for pi in 0..=pos {
                        let mut sum = 0.0f32;
                        for j in 0..d_head {
                            let idx = head * d_head + j;
                            sum += *qp.add(idx) * (cache.k[l].at(pi, idx) as f32);
                        }
                        scores[pi] = sum / (d_head as f32).sqrt();
                        if scores[pi] > maxv { maxv = scores[pi]; }
                    }
                    for pi in 0..=pos { scores[pi] = (scores[pi] - maxv).exp(); expsum += scores[pi]; }
                    for j in 0..d_head {
                        let mut sum = 0.0f32;
                        for pi in 0..=pos {
                            sum += (scores[pi] / expsum) * (cache.v[l].at(pi, head * d_head + j) as f32);
                        }
                        *ap.add(head * d_head + j) = sum;
                    }
                }
            }

            // Wo 投影
            let cmd2 = ctx.queue.new_command_buffer();
            self.encode_matmul(&ctx.pipeline, cmd2, &self.arena, attn_off, 1, d, &blk.wo.buffer, 0, d, proj_off);
            cmd2.commit();
            cmd2.wait_until_completed();

            // 残差
            unsafe {
                let base = self.arena.contents() as *mut f32;
                let xp = base.add(x_off as usize / 4);
                let pp = base.add(proj_off as usize / 4);
                for j in 0..d { *xp.add(j) += *pp.add(j); }
            }

            // LN2
            unsafe {
                let base = self.arena.contents() as *mut f32;
                let xp = base.add(x_off as usize / 4);
                let on = base.add(xnorm_off as usize / 4);
                let g = blk.ln2_gamma.buffer.contents() as *const f32;
                let b = blk.ln2_beta.buffer.contents() as *const f32;
                let mut mean = 0.0f32;
                for j in 0..d { mean += *xp.add(j); }
                mean /= d as f32;
                let mut var = 0.0f32;
                for j in 0..d { let df = *xp.add(j) - mean; var += df * df; }
                var /= d as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for j in 0..d { *on.add(j) = (*xp.add(j) - mean) * inv * *g.add(j) + *b.add(j); }
            }

            // FFN 两次 matmul
            let cmd3 = ctx.queue.new_command_buffer();
            self.encode_matmul(&ctx.pipeline, cmd3, &self.arena, xnorm_off, 1, d, &blk.w1.buffer, 0, ff, hpre_off);
            cmd3.commit();
            cmd3.wait_until_completed();

            unsafe {
                let base = self.arena.contents() as *mut f32;
                let hp = base.add(hpre_off as usize / 4);
                let b1 = blk.b1.buffer.contents() as *const f32;
                for j in 0..ff {
                    let v = *hp.add(j) + *b1.add(j);
                    *hp.add(j) = if v < 0.0 { 0.0 } else { v };
                }
            }

            let cmd4 = ctx.queue.new_command_buffer();
            self.encode_matmul(&ctx.pipeline, cmd4, &self.arena, hpre_off, 1, ff, &blk.w2.buffer, 0, d, fpre_off);
            cmd4.commit();
            cmd4.wait_until_completed();

            unsafe {
                let base = self.arena.contents() as *mut f32;
                let fp = base.add(fpre_off as usize / 4);
                let b2 = blk.b2.buffer.contents() as *const f32;
                let xp = base.add(x_off as usize / 4);
                for j in 0..d { *xp.add(j) += *fp.add(j) + *b2.add(j); }
            }
        }

        // Final LN
        unsafe {
            let base = self.arena.contents() as *mut f32;
            let xp = base.add(x_off as usize / 4);
            let on = base.add(xnorm_off as usize / 4);
            let g = self.ln_f_gamma.buffer.contents() as *const f32;
            let b = self.ln_f_beta.buffer.contents() as *const f32;
            let mut mean = 0.0f32;
            for j in 0..d { mean += *xp.add(j); }
            mean /= d as f32;
            let mut var = 0.0f32;
            for j in 0..d { let df = *xp.add(j) - mean; var += df * df; }
            var /= d as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for j in 0..d { *on.add(j) = (*xp.add(j) - mean) * inv * *g.add(j) + *b.add(j); }
        }

        // LM Head
        let cmd5 = ctx.queue.new_command_buffer();
        self.encode_matmul(&ctx.pipeline, cmd5, &self.arena, xnorm_off, 1, d,
                           &self.lm_head.buffer, 0, self.config.vocab_size, logits_off);
        cmd5.commit();
        cmd5.wait_until_completed();

        // 读取 logits 到 Vec<f32>
        let mut out = vec![0.0f32; self.config.vocab_size];
        unsafe {
            let base = self.arena.contents() as *const f32;
            let lp = base.add(logits_off as usize / 4);
            for j in 0..self.config.vocab_size { out[j] = *lp.add(j); }
        }
        out
    }
}

pub struct KVCache {
    pub k: Vec<Tensor>,
    pub v: Vec<Tensor>,
}

impl KVCache {
    pub fn new(n_layers: usize, seq_len: usize, d_model: usize) -> Self {
        Self {
            k: vec![Tensor::zeros([seq_len, d_model]); n_layers],
            v: vec![Tensor::zeros([seq_len, d_model]); n_layers],
        }
    }
}
