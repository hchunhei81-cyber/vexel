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
    pub offset: u64, // 在全局 Buffer 中的字节偏移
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
    
    // 内存池（常驻显存）
    pub arena: Buffer,
    pub arena_offset: Mutex<u64>,
}

// 全局 Metal 上下文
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

fn to_matrix(v: &Vec<Vec<f64>>) -> Vec<f64> {
    v.iter().flatten().copied().collect()
}
fn transpose_vec(v: &Vec<Vec<f64>>) -> Vec<f64> {
    let rows = v.len();
    let cols = v[0].len();
    let mut flat = vec![0.0; rows * cols];
    for i in 0..rows { for j in 0..cols { flat[j * rows + i] = v[i][j]; } }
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

        // 分配一块 100MB 的显存池，供前向传播反复读写
        let arena_size = 100 * 1024 * 1024;
        let arena = device.new_buffer(arena_size, MTLResourceOptions::StorageModeShared);

        let mut load_mat = |k: &str, transpose: bool| -> GpuTensor {
            let raw = &w.get(k).unwrap();
            let data = if transpose { transpose_vec(raw) } else { to_matrix(raw) };
            let r = raw.len(); let c = raw[0].len();
            let (rows, cols) = if transpose { (c, r) } else { (r, c) };
            let f32_data: Vec<f32> = data.iter().map(|&x| x as f32).collect();
            let buffer = device.new_buffer_with_data(
                f32_data.as_ptr() as *const _,
                (f32_data.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            GpuTensor { buffer, offset: 0, rows, cols }
        };
        
        let mut load_row = |k: &str| -> GpuTensor {
            let raw = &w.get(k).unwrap();
            let data: Vec<f64> = raw.iter().map(|r| r[0]).collect();
            let f32_data: Vec<f32> = data.iter().map(|&x| x as f32).collect();
            let buffer = device.new_buffer_with_data(
                f32_data.as_ptr() as *const _,
                (f32_data.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            GpuTensor { buffer, offset: 0, rows: 1, cols: raw.len() }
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

        let ln_f_gamma = load_row("ln_f.weight");
        let ln_f_beta = load_row("ln_f.bias");

        Self {
            tok_embed, pos_embed, blocks, ln_f_gamma, ln_f_beta, lm_head,
            config: cfg, arena, arena_offset: Mutex::new(0),
        }
    }

    // 内存池分配器：重置偏移量
    fn reset_arena(&self) {
        let mut offset = self.arena_offset.lock().unwrap();
        *offset = 0;
    }

    // 从池里切一块显存出来
    fn alloc(&self, rows: usize, cols: usize) -> (u64, usize, usize) {
        let mut offset = self.arena_offset.lock().unwrap();
        let start = *offset;
        *offset += (rows * cols * 4) as u64;
        (start, rows, cols)
    }

    // 使用池内存进行矩阵乘法
    fn gpu_matmul(&self, a_buf: &Buffer, a_off: u64, a_rows: usize, a_cols: usize,
                  b_buf: &Buffer, b_off: u64, b_cols: usize,
                  out_off: u64) {
        let ctx = METAL_CTX.lock().unwrap();
        let cmd = ctx.queue.new_command_buffer();
        let encoder = cmd.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&ctx.pipeline);
        
        encoder.set_buffer(0, Some(a_buf), a_off);
        encoder.set_buffer(1, Some(b_buf), b_off);
        encoder.set_buffer(2, Some(&self.arena), out_off);
        
        encoder.set_bytes(3, 4, &(a_rows as u32) as *const u32 as *const _);
        encoder.set_bytes(4, 4, &(b_cols as u32) as *const u32 as *const _);
        encoder.set_bytes(5, 4, &(a_cols as u32) as *const u32 as *const _);
        
        let grid = MTLSize { width: b_cols as u64, height: a_rows as u64, depth: 1 };
        let group = MTLSize { width: 16, height: 16, depth: 1 };
        encoder.dispatch_threads(grid, group);
        encoder.end_encoding();
        
        cmd.commit();
        // 这里不阻塞等待，让 GPU 队列自己跑，最后只同步一次
    }

    pub fn forward_next(&self, token: usize, pos: usize, cache: &mut KVCache) -> Tensor {
        let d = self.config.d_model;
        let h = self.config.n_heads;
        let ff = d * self.config.ffn_mult;
        let eps = self.config.eps as f32;
        let d_head = d / h;

        self.reset_arena();

        // 在内存池中分配所有需要的中间变量
        let (x_off, _, _) = self.alloc(1, d);
        let (x_norm_off, _, _) = self.alloc(1, d);
        let (q_off, _, _) = self.alloc(1, d);
        let (k_off, _, _) = self.alloc(1, d);
        let (v_off, _, _) = self.alloc(1, d);
        let (attn_off, _, _) = self.alloc(1, d);
        let (proj_off, _, _) = self.alloc(1, d);
        let (h_pre_off, _, _) = self.alloc(1, ff);
        let (f_pre_off, _, _) = self.alloc(1, d);
        let (logits_off, _, _) = self.alloc(1, self.config.vocab_size);

        unsafe {
            let ptr_arena = self.arena.contents() as *mut f32;
            let ptr_x = ptr_arena.add((x_off / 4) as usize);
            let ptr_tok = self.tok_embed.buffer.contents() as *const f32;
            let ptr_pos = self.pos_embed.buffer.contents() as *const f32;
            for j in 0..d {
                *ptr_x.add(j) = *ptr_tok.add(token * d + j) + *ptr_pos.add(pos * d + j);
            }
        }

        for (l, blk) in self.blocks.iter().enumerate() {
            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_x = ptr_arena.add((x_off / 4) as usize);
                let ptr_out = ptr_arena.add((x_norm_off / 4) as usize);
                let ptr_g = blk.ln1_gamma.buffer.contents() as *const f32;
                let ptr_b = blk.ln1_beta.buffer.contents() as *const f32;
                
                let mut mean = 0.0;
                for j in 0..d { mean += *ptr_x.add(j); }
                mean /= d as f32;
                let mut var = 0.0;
                for j in 0..d { let diff = *ptr_x.add(j) - mean; var += diff * diff; }
                var /= d as f32;
                let inv_std = 1.0 / (var + eps).sqrt();
                for j in 0..d {
                    *ptr_out.add(j) = (*ptr_x.add(j) - mean) * inv_std * *ptr_g.add(j) + *ptr_b.add(j);
                }
            }

            self.gpu_matmul(&self.arena, x_norm_off, 1, d, &blk.wq.buffer, 0, d, q_off);
            self.gpu_matmul(&self.arena, x_norm_off, 1, d, &blk.wk.buffer, 0, d, k_off);
            self.gpu_matmul(&self.arena, x_norm_off, 1, d, &blk.wv.buffer, 0, d, v_off);

            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_k = ptr_arena.add((k_off / 4) as usize);
                let ptr_v = ptr_arena.add((v_off / 4) as usize);
                for j in 0..d {
                    cache.k[l].set(pos, j, *ptr_k.add(j) as f64);
                    cache.v[l].set(pos, j, *ptr_v.add(j) as f64);
                }
            }

            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_q = ptr_arena.add((q_off / 4) as usize);
                let ptr_attn = ptr_arena.add((attn_off / 4) as usize);
                
                let mut scores = vec![0.0f32; pos + 1];
                for head in 0..h {
                    let mut max_val = f32::NEG_INFINITY;
                    let mut exp_sum = 0.0;
                    
                    for p_idx in 0..=pos {
                        let mut sum = 0.0;
                        for j in 0..d_head {
                            let idx = head * d_head + j;
                            let qv = *ptr_q.add(idx);
                            let kv = cache.k[l].at(p_idx, idx) as f32;
                            sum += qv * kv;
                        }
                        scores[p_idx] = sum / (d_head as f32).sqrt();
                        if scores[p_idx] > max_val { max_val = scores[p_idx]; }
                    }
                    
                    for p_idx in 0..=pos {
                        scores[p_idx] = (scores[p_idx] - max_val).exp();
                        exp_sum += scores[p_idx];
                    }
                    
                    for j in 0..d_head {
                        let mut sum = 0.0;
                        for p_idx in 0..=pos {
                            let vv = cache.v[l].at(p_idx, head * d_head + j) as f32;
                            sum += (scores[p_idx] / exp_sum) * vv;
                        }
                        *ptr_attn.add(head * d_head + j) = sum;
                    }
                }
            }

            self.gpu_matmul(&self.arena, attn_off, 1, d, &blk.wo.buffer, 0, d, proj_off);
            
            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_x = ptr_arena.add((x_off / 4) as usize);
                let ptr_p = ptr_arena.add((proj_off / 4) as usize);
                for j in 0..d { *ptr_x.add(j) += *ptr_p.add(j); }
            }

            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_x = ptr_arena.add((x_off / 4) as usize);
                let ptr_out = ptr_arena.add((x_norm_off / 4) as usize);
                let ptr_g = blk.ln2_gamma.buffer.contents() as *const f32;
                let ptr_b = blk.ln2_beta.buffer.contents() as *const f32;
                
                let mut mean = 0.0;
                for j in 0..d { mean += *ptr_x.add(j); }
                mean /= d as f32;
                let mut var = 0.0;
                for j in 0..d { let diff = *ptr_x.add(j) - mean; var += diff * diff; }
                var /= d as f32;
                let inv_std = 1.0 / (var + eps).sqrt();
                for j in 0..d {
                    *ptr_out.add(j) = (*ptr_x.add(j) - mean) * inv_std * *ptr_g.add(j) + *ptr_b.add(j);
                }
            }

            self.gpu_matmul(&self.arena, x_norm_off, 1, d, &blk.w1.buffer, 0, ff, h_pre_off);
            
            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_h = ptr_arena.add((h_pre_off / 4) as usize);
                let ptr_b1 = blk.b1.buffer.contents() as *const f32;
                for j in 0..ff {
                    let v = *ptr_h.add(j) + *ptr_b1.add(j);
                    *ptr_h.add(j) = if v < 0.0 { 0.0 } else { v };
                }
            }

            self.gpu_matmul(&self.arena, h_pre_off, 1, ff, &blk.w2.buffer, 0, d, f_pre_off);

            unsafe {
                let ptr_arena = self.arena.contents() as *mut f32;
                let ptr_f = ptr_arena.add((f_pre_off / 4) as usize);
                let ptr_b2 = blk.b2.buffer.contents() as *const f32;
                let ptr_x = ptr_arena.add((x_off / 4) as usize);
                for j in 0..d {
                    *ptr_x.add(j) += *ptr_f.add(j) + *ptr_b2.add(j);
                }
            }
        }

        unsafe {
            let ptr_arena = self.arena.contents() as *mut f32;
            let ptr_x = ptr_arena.add((x_off / 4) as usize);
            let ptr_out = ptr_arena.add((x_norm_off / 4) as usize);
            let ptr_g = self.ln_f_gamma.buffer.contents() as *const f32;
            let ptr_b = self.ln_f_beta.buffer.contents() as *const f32;
            
            let mut mean = 0.0;
            for j in 0..d { mean += *ptr_x.add(j); }
            mean /= d as f32;
            let mut var = 0.0;
            for j in 0..d { let diff = *ptr_x.add(j) - mean; var += diff * diff; }
            var /= d as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            for j in 0..d {
                *ptr_out.add(j) = (*ptr_x.add(j) - mean) * inv_std * *ptr_g.add(j) + *ptr_b.add(j);
            }
        }

        self.gpu_matmul(&self.arena, x_norm_off, 1, d, &self.lm_head.buffer, 0, self.config.vocab_size, logits_off);

        let mut result = Tensor::zeros([1, self.config.vocab_size]);
        unsafe {
            let ptr_arena = self.arena.contents() as *const f32;
            let ptr_l = ptr_arena.add((logits_off / 4) as usize);
            for j in 0..self.config.vocab_size {
                result.data[j] = *ptr_l.add(j) as f64;
            }
        }
        
        // 在这里阻塞一次，确保所有 GPU 计算已完成（因为在这个调用结束后需要立即读取结果）
        METAL_CTX.lock().unwrap().queue.new_command_buffer().wait_until_completed();

        result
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
