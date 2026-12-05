//! Tensor-level tape with enum-based operator dispatch.
//! Nodes are created in topological order, so backward can traverse them in reverse.

use crate::ops::{
    scale_backward, scale_forward, softmax_backward, softmax_cross_entropy_backward,
    softmax_cross_entropy_forward, softmax_forward, tanh_backward, tanh_forward,
    transpose_backward,
};
use crate::tensor::{matmul, matmul_backward, Tensor};

#[derive(Clone, Debug)]
pub enum TensorOp {
    Leaf,
    MatMul(usize, usize),
    Add(usize, usize),
    Tanh(usize),
    SoftmaxCE {
        logits: usize,
        targets: Vec<usize>,
        lse: Vec<f64>,
    },
    Transpose(usize),
    Scale {
        input: usize,
        factor: f64,
    },
    Softmax(usize),
    Sum(usize),
    LayerNorm {
        input: usize,
        gamma: usize,
        beta: usize,
        x_hat: Tensor,
        var: Vec<f64>,
        eps: f64,
    },
    SplitCols {
        input: usize,
        k: usize,
        h: usize,
    },
    ConcatCols(Vec<usize>),
    Relu(usize),
    GatherRows {
        table: usize,
        tokens: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
pub struct TensorNode {
    pub data: Tensor,
    pub grad: Tensor,
    pub op: TensorOp,
}

#[derive(Default)]
pub struct TensorTape {
    pub nodes: Vec<TensorNode>,
}

impl TensorTape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn leaf(&mut self, data: Tensor) -> usize {
        let grad = Tensor::zeros([data.rows(), data.cols()]);
        self.nodes.push(TensorNode {
            data,
            grad,
            op: TensorOp::Leaf,
        });
        self.nodes.len() - 1
    }

    pub fn matmul(&mut self, a: usize, b: usize) -> usize {
        let c = matmul(&self.nodes[a].data, &self.nodes[b].data);
        let grad = Tensor::zeros([c.rows(), c.cols()]);
        self.nodes.push(TensorNode {
            data: c,
            grad,
            op: TensorOp::MatMul(a, b),
        });
        self.nodes.len() - 1
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let (ta, tb) = (&self.nodes[a].data, &self.nodes[b].data);
        let (out_shape, needs_a_bcast, needs_b_bcast) = if ta.shape == tb.shape {
            (ta.shape.clone(), false, false)
        } else if ta.rows() == 1 && tb.rows() > 1 {
            assert_eq!(ta.cols(), tb.cols(), "add broadcast cols mismatch");
            (tb.shape.clone(), true, false)
        } else if tb.rows() == 1 && ta.rows() > 1 {
            assert_eq!(ta.cols(), tb.cols(), "add broadcast cols mismatch");
            (ta.shape.clone(), false, true)
        } else {
            panic!("add: incompatible shapes {:?} and {:?}", ta.shape, tb.shape);
        };

        let a_data = if needs_a_bcast {
            ta.broadcast_to(out_shape[0], out_shape[1])
        } else {
            ta.clone()
        };
        let b_data = if needs_b_bcast {
            tb.broadcast_to(out_shape[0], out_shape[1])
        } else {
            tb.clone()
        };

        let mut c = a_data.clone();
        c.add_assign(&b_data);
        let grad = Tensor::zeros([c.rows(), c.cols()]);
        self.nodes.push(TensorNode {
            data: c,
            grad,
            op: TensorOp::Add(a, b),
        });
        self.nodes.len() - 1
    }

    pub fn tanh(&mut self, a: usize) -> usize {
        let y = tanh_forward(&self.nodes[a].data);
        let grad = Tensor::zeros([y.rows(), y.cols()]);
        self.nodes.push(TensorNode {
            data: y,
            grad,
            op: TensorOp::Tanh(a),
        });
        self.nodes.len() - 1
    }

    pub fn softmax_ce(&mut self, logits: usize, targets: Vec<usize>) -> usize {
        let (loss, lse) = softmax_cross_entropy_forward(&self.nodes[logits].data, &targets);
        let data = Tensor::from_vec(1, 1, vec![loss]);
        let grad = Tensor::zeros([1, 1]);
        self.nodes.push(TensorNode {
            data,
            grad,
            op: TensorOp::SoftmaxCE {
                logits,
                targets,
                lse,
            },
        });
        self.nodes.len() - 1
    }

    pub fn transpose(&mut self, a: usize) -> usize {
        let t = self.nodes[a].data.transpose();
        let grad = Tensor::zeros([t.rows(), t.cols()]);
        self.nodes.push(TensorNode {
            data: t,
            grad,
            op: TensorOp::Transpose(a),
        });
        self.nodes.len() - 1
    }

    pub fn scale(&mut self, a: usize, factor: f64) -> usize {
        let t = scale_forward(&self.nodes[a].data, factor);
        let grad = Tensor::zeros([t.rows(), t.cols()]);
        self.nodes.push(TensorNode {
            data: t,
            grad,
            op: TensorOp::Scale { input: a, factor },
        });
        self.nodes.len() - 1
    }

    pub fn softmax(&mut self, a: usize) -> usize {
        let p = softmax_forward(&self.nodes[a].data);
        let grad = Tensor::zeros([p.rows(), p.cols()]);
        self.nodes.push(TensorNode {
            data: p,
            grad,
            op: TensorOp::Softmax(a),
        });
        self.nodes.len() - 1
    }

    pub fn sum(&mut self, a: usize) -> usize {
        let total: f64 = self.nodes[a].data.data.iter().sum();
        let data = Tensor::from_vec(1, 1, vec![total]);
        let grad = Tensor::zeros([1, 1]);
        self.nodes.push(TensorNode {
            data,
            grad,
            op: TensorOp::Sum(a),
        });
        self.nodes.len() - 1
    }

    pub fn data(&self, i: usize) -> &Tensor {
        &self.nodes[i].data
    }

    pub fn grad(&self, i: usize) -> &Tensor {
        &self.nodes[i].grad
    }

    pub fn zero_grad(&mut self) {
        for n in &mut self.nodes {
            n.grad.data.fill(0.0);
        }
    }

    pub fn backward(&mut self, root: usize) {
        assert_eq!(self.nodes[root].data.data.len(), 1, "backward 只接受标量根");
        self.nodes[root].grad.data[0] = 1.0;

        for i in (0..self.nodes.len()).rev() {
            if self.nodes[i].grad.data.iter().all(|&g| g == 0.0) {
                continue;
            }

            let op = self.nodes[i].op.clone();
            let upstream = self.nodes[i].grad.clone();

            match op {
                TensorOp::Leaf => {}
                TensorOp::MatMul(a, b) => {
                    let (ga, gb) =
                        matmul_backward(&self.nodes[a].data, &self.nodes[b].data, &upstream);
                    self.nodes[a].grad.add_assign(&ga);
                    self.nodes[b].grad.add_assign(&gb);
                }
                TensorOp::Add(a, b) => {
                    let ga = if self.nodes[a].data.shape == upstream.shape {
                        upstream.clone()
                    } else {
                        assert_eq!(self.nodes[a].data.rows(), 1);
                        upstream.sum_rows()
                    };
                    let gb = if self.nodes[b].data.shape == upstream.shape {
                        upstream.clone()
                    } else {
                        assert_eq!(self.nodes[b].data.rows(), 1);
                        upstream.sum_rows()
                    };
                    self.nodes[a].grad.add_assign(&ga);
                    self.nodes[b].grad.add_assign(&gb);
                }
                TensorOp::Tanh(a) => {
                    let g = tanh_backward(&self.nodes[i].data, &upstream);
                    self.nodes[a].grad.add_assign(&g);
                }
                TensorOp::SoftmaxCE {
                    logits,
                    targets,
                    lse,
                } => {
                    let g = upstream.data[0];
                    let mut grad_logits =
                        softmax_cross_entropy_backward(&self.nodes[logits].data, &targets, &lse);
                    for v in grad_logits.data.iter_mut() {
                        *v *= g;
                    }
                    self.nodes[logits].grad.add_assign(&grad_logits);
                }
                TensorOp::Transpose(a) => {
                    let g = transpose_backward(&upstream);
                    self.nodes[a].grad.add_assign(&g);
                }
                TensorOp::Scale { input, factor } => {
                    let g = scale_backward(&upstream, factor);
                    self.nodes[input].grad.add_assign(&g);
                }
                TensorOp::Softmax(a) => {
                    let g = softmax_backward(&self.nodes[i].data, &upstream);
                    self.nodes[a].grad.add_assign(&g);
                }
                TensorOp::Sum(a) => {
                    let g = upstream.data[0];
                    let shape = self.nodes[a].data.shape.clone();
                    let mut grad = Tensor::zeros([shape[0], shape[1]]);
                    for v in grad.data.iter_mut() {
                        *v = g;
                    }
                    self.nodes[a].grad.add_assign(&grad);
                }
                TensorOp::LayerNorm {
                    input,
                    gamma,
                    beta,
                    x_hat,
                    var,
                    eps,
                } => {
                    let (dx, dgamma, dbeta) = crate::ops::layernorm_backward(
                        &upstream,
                        &self.nodes[input].data,
                        &x_hat,
                        &self.nodes[gamma].data,
                        &var,
                        eps,
                    );
                    self.nodes[input].grad.add_assign(&dx);
                    self.nodes[gamma].grad.add_assign(&dgamma);
                    self.nodes[beta].grad.add_assign(&dbeta);
                }

                TensorOp::Relu(a) => {
                    let g = crate::ops::relu_backward(&self.nodes[a].data, &upstream);
                    self.nodes[a].grad.add_assign(&g);
                }

                TensorOp::SplitCols { input, k, h } => {
                    let (t, d) = (self.nodes[input].data.rows(), self.nodes[input].data.cols());
                    let dh = d / h;
                    let mut g = Tensor::zeros([t, d]);
                    for i in 0..t {
                        for j in 0..dh {
                            g.set(i, k * dh + j, upstream.at(i, j));
                        }
                    }
                    self.nodes[input].grad.add_assign(&g);
                }

                TensorOp::ConcatCols(parts) => {
                    let (t, dh) = (upstream.rows(), upstream.cols() / parts.len());
                    for (k, &p) in parts.iter().enumerate() {
                        let mut g = Tensor::zeros([t, dh]);
                        for i in 0..t {
                            for j in 0..dh {
                                g.set(i, j, upstream.at(i, k * dh + j));
                            }
                        }
                        self.nodes[p].grad.add_assign(&g);
                    }
                }
                TensorOp::GatherRows { table, tokens } => {
                    let vocab = self.nodes[table].data.rows();
                    let g = crate::ops::gather_rows_backward(&upstream, &tokens, vocab);
                    self.nodes[table].grad.add_assign(&g);
                }
            }
        }
    }
    pub fn layernorm(&mut self, input: usize, gamma: usize, beta: usize, eps: f64) -> usize {
        let (y, x_hat, _mu, var) = crate::ops::layernorm_forward(
            &self.nodes[input].data,
            &self.nodes[gamma].data,
            &self.nodes[beta].data,
            eps,
        );
        let grad = Tensor::zeros([y.rows(), y.cols()]);
        self.nodes.push(TensorNode {
            data: y,
            grad,
            op: TensorOp::LayerNorm {
                input,
                gamma,
                beta,
                x_hat,
                var,
                eps,
            },
        });
        self.nodes.len() - 1
    }
    pub fn relu(&mut self, a: usize) -> usize {
        let y = crate::ops::relu_forward(&self.nodes[a].data);
        let grad = Tensor::zeros([y.rows(), y.cols()]);
        self.nodes.push(TensorNode {
            data: y,
            grad,
            op: TensorOp::Relu(a),
        });
        self.nodes.len() - 1
    }
    pub fn split_cols(&mut self, input: usize, h: usize) -> Vec<usize> {
        let parts = self.nodes[input].data.split_cols(h);
        parts
            .into_iter()
            .enumerate()
            .map(|(k, p)| {
                let grad = Tensor::zeros([p.rows(), p.cols()]);
                self.nodes.push(TensorNode {
                    data: p,
                    grad,
                    op: TensorOp::SplitCols { input, k, h },
                });
                self.nodes.len() - 1
            })
            .collect()
    }

    pub fn concat_cols(&mut self, parts: Vec<usize>) -> usize {
        let tensors: Vec<Tensor> = parts.iter().map(|&i| self.nodes[i].data.clone()).collect();
        let out = Tensor::concat_cols(&tensors);
        let grad = Tensor::zeros([out.rows(), out.cols()]);
        self.nodes.push(TensorNode {
            data: out,
            grad,
            op: TensorOp::ConcatCols(parts),
        });
        self.nodes.len() - 1
    }
    pub fn gather_rows(&mut self, table: usize, tokens: &[usize]) -> usize {
        let out = self.nodes[table].data.gather_rows(&tokens);
        let grad = Tensor::zeros([out.rows(), out.cols()]);
        self.nodes.push(TensorNode {
            data: out,
            grad,
            op: TensorOp::GatherRows { table, tokens: tokens.to_vec() },
        });
        self.nodes.len() - 1
    }
}
