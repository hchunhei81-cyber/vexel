//! 张量级 tape，枚举式算子分派。
//! 节点创建顺序 = 拓扑序，backward 逆序遍历即可。

use crate::ops::{
    scale_backward, scale_forward,
    softmax_backward, softmax_forward,
    softmax_cross_entropy_backward, softmax_cross_entropy_forward,
    tanh_backward, tanh_forward, transpose_backward,
};
use crate::tensor::{matmul, matmul_backward, Tensor};

#[derive(Clone, Debug)]
pub enum TensorOp {
    Leaf,
    MatMul(usize, usize),
    Add(usize, usize),
    Tanh(usize),
    SoftmaxCE { logits: usize, targets: Vec<usize>, lse: Vec<f64> },
    Transpose(usize),
    Scale { input: usize, factor: f64 },
    Softmax(usize),
    Sum(usize),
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
        self.nodes.push(TensorNode { data, grad, op: TensorOp::Leaf });
        self.nodes.len() - 1
    }

    pub fn matmul(&mut self, a: usize, b: usize) -> usize {
        let c = matmul(&self.nodes[a].data, &self.nodes[b].data);
        let grad = Tensor::zeros([c.rows(), c.cols()]);
        self.nodes.push(TensorNode { data: c, grad, op: TensorOp::MatMul(a, b) });
        self.nodes.len() - 1
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let (ta, tb) = (&self.nodes[a].data, &self.nodes[b].data);
        let (out_shape, needs_a_bcast, needs_b_bcast) =
            if ta.shape == tb.shape {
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

        let a_data = if needs_a_bcast { ta.broadcast_to(out_shape[0], out_shape[1]) } else { ta.clone() };
        let b_data = if needs_b_bcast { tb.broadcast_to(out_shape[0], out_shape[1]) } else { tb.clone() };

        let mut c = a_data.clone();
        c.add_assign(&b_data);
        let grad = Tensor::zeros([c.rows(), c.cols()]);
        self.nodes.push(TensorNode { data: c, grad, op: TensorOp::Add(a, b) });
        self.nodes.len() - 1
    }

    pub fn tanh(&mut self, a: usize) -> usize {
        let y = tanh_forward(&self.nodes[a].data);
        let grad = Tensor::zeros([y.rows(), y.cols()]);
        self.nodes.push(TensorNode { data: y, grad, op: TensorOp::Tanh(a) });
        self.nodes.len() - 1
    }

    pub fn softmax_ce(&mut self, logits: usize, targets: Vec<usize>) -> usize {
        let (loss, lse) = softmax_cross_entropy_forward(&self.nodes[logits].data, &targets);
        let data = Tensor::from_vec(1, 1, vec![loss]);
        let grad = Tensor::zeros([1, 1]);
        self.nodes.push(TensorNode {
            data, grad,
            op: TensorOp::SoftmaxCE { logits, targets, lse },
        });
        self.nodes.len() - 1
    }

    pub fn transpose(&mut self, a: usize) -> usize {
        let t = self.nodes[a].data.transpose();
        let grad = Tensor::zeros([t.rows(), t.cols()]);
        self.nodes.push(TensorNode { data: t, grad, op: TensorOp::Transpose(a) });
        self.nodes.len() - 1
    }

    pub fn scale(&mut self, a: usize, factor: f64) -> usize {
        let t = scale_forward(&self.nodes[a].data, factor);
        let grad = Tensor::zeros([t.rows(), t.cols()]);
        self.nodes.push(TensorNode {
            data: t, grad,
            op: TensorOp::Scale { input: a, factor },
        });
        self.nodes.len() - 1
    }

    pub fn softmax(&mut self, a: usize) -> usize {
        let p = softmax_forward(&self.nodes[a].data);
        let grad = Tensor::zeros([p.rows(), p.cols()]);
        self.nodes.push(TensorNode { data: p, grad, op: TensorOp::Softmax(a) });
        self.nodes.len() - 1
    }

    pub fn sum(&mut self, a: usize) -> usize {
        let total: f64 = self.nodes[a].data.data.iter().sum();
        let data = Tensor::from_vec(1, 1, vec![total]);
        let grad = Tensor::zeros([1, 1]);
        self.nodes.push(TensorNode { data, grad, op: TensorOp::Sum(a) });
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
                    let (ga, gb) = matmul_backward(
                        &self.nodes[a].data,
                        &self.nodes[b].data,
                        &upstream,
                    );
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
                TensorOp::SoftmaxCE { logits, targets, lse } => {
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
            }
        }
    }
}