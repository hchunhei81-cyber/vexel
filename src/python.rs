//! PyO3 bindings with a minimal API: `Tensor` (read-only data and shape) and
//! `TensorTape` (operators and backward pass).
//! No zero-copy NumPy support; Python values are converted with `tolist()` and `Tensor(list_of_lists)`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor as RustTensor;
use crate::fast_inference::{FastGptWeights, KVCache};
use crate::tensor_tape::{TensorOp, TensorTape as RustTape};

#[pyclass]
#[derive(Clone)]
pub struct Tensor {
    inner: RustTensor,
}

#[pymethods]
impl Tensor {
    #[new]
    fn new(data: Vec<Vec<f64>>) -> PyResult<Self> {
        if data.is_empty() || data[0].is_empty() {
            return Err(PyValueError::new_err("empty tensor"));
        }
        let rows = data.len();
        let cols = data[0].len();
        let flat: Vec<f64> = data.into_iter().flatten().collect();
        Ok(Self {
            inner: RustTensor::from_vec(rows, cols, flat),
        })
    }

    #[staticmethod]
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            inner: RustTensor::zeros([rows, cols]),
        }
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.rows(), self.inner.cols())
    }

    fn tolist(&self) -> Vec<Vec<f64>> {
        let (r, c) = (self.inner.rows(), self.inner.cols());
        (0..r)
            .map(|i| (0..c).map(|j| self.inner.at(i, j)).collect())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Tensor(shape=({}, {}))",
            self.inner.rows(),
            self.inner.cols()
        )
    }
}

#[pyclass]
pub struct TensorTape {
    inner: RustTape,
}

#[pymethods]
impl TensorTape {
    #[new]
    fn new() -> Self {
        Self {
            inner: RustTape::new(),
        }
    }

    fn leaf(&mut self, data: &Tensor) -> usize {
        self.inner.leaf(data.inner.clone())
    }

    fn matmul(&mut self, a: usize, b: usize) -> usize {
        self.inner.matmul(a, b)
    }

    fn add(&mut self, a: usize, b: usize) -> usize {
        self.inner.add(a, b)
    }

    fn tanh(&mut self, a: usize) -> usize {
        self.inner.tanh(a)
    }

    fn softmax_ce(&mut self, logits: usize, targets: Vec<usize>) -> usize {
        self.inner.softmax_ce(logits, targets)
    }

    fn transpose(&mut self, a: usize) -> usize {
        self.inner.transpose(a)
    }
    fn scale(&mut self, a: usize, factor: f64) -> usize {
        self.inner.scale(a, factor)
    }
    fn softmax(&mut self, a: usize) -> usize {
        self.inner.softmax(a)
    }
    fn sum(&mut self, a: usize) -> usize {
        self.inner.sum(a)
    }

    fn data(&self, i: usize) -> Tensor {
        Tensor {
            inner: self.inner.data(i).clone(),
        }
    }

    fn grad(&self, i: usize) -> Tensor {
        Tensor {
            inner: self.inner.grad(i).clone(),
        }
    }
    fn gather_rows(&mut self, table: usize, tokens: Vec<usize>) -> usize {
        self.inner.gather_rows(table, &tokens)
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad()
    }

    fn backward(&mut self, root: usize) {
        self.inner.backward(root)
    }

    fn relu(&mut self, a: usize) -> usize {
        self.inner.relu(a)
    }

    fn layernorm(&mut self, input: usize, gamma: usize, beta: usize, eps: f64) -> usize {
        self.inner.layernorm(input, gamma, beta, eps)
    }

    fn split_cols(&mut self, a: usize, h: usize) -> Vec<usize> {
        self.inner.split_cols(a, h)
    }

    fn concat_cols(&mut self, parts: Vec<usize>) -> usize {
        self.inner.concat_cols(parts)
    }

    fn __len__(&self) -> usize {
        self.inner.nodes.len()
    }

    fn op_name(&self, i: usize) -> String {
        match &self.inner.nodes[i].op {
            TensorOp::Leaf => "Leaf".into(),
            TensorOp::MatMul(_, _) => "MatMul".into(),
            TensorOp::Add(_, _) => "Add".into(),
            TensorOp::Tanh(_) => "Tanh".into(),
            TensorOp::SoftmaxCE { .. } => "SoftmaxCE".into(),
            TensorOp::Transpose(_) => "Transpose".into(),
            TensorOp::Scale { .. } => "Scale".into(),
            TensorOp::Softmax(_) => "Softmax".into(),
            TensorOp::Sum(_) => "Sum".into(),
            TensorOp::LayerNorm { .. } => "LayerNorm".into(),
            TensorOp::Relu(_) => "Relu".into(),
            TensorOp::SplitCols { .. } => "SplitCols".into(),
            TensorOp::ConcatCols(_) => "ConcatCols".into(),
            TensorOp::GatherRows { .. } => "GatherRows".into(),
        }
    }
}






#[pyclass]
pub struct PyGptWeights {
    inner: FastGptWeights,
    cache: std::sync::Mutex<KVCache>, // 加锁，保证线程安全
}

#[pymethods]
impl PyGptWeights {
    #[new]
    fn new(path: &str) -> Self {
        let inner = FastGptWeights::load(path);
        let cfg = &inner.config;
        let seq_len = 256; // 最大上下文
        let cache = KVCache::new(cfg.n_layers, seq_len, cfg.d_model);
        Self { inner, cache: std::sync::Mutex::new(cache) }
    }

    fn reset_cache(&self) {
        let mut c = self.cache.lock().unwrap();
        for l in 0..self.inner.config.n_layers {
            c.k[l].data.fill(0.0);
            c.v[l].data.fill(0.0);
        }
    }

    /// 输入单个 token 和位置，返回当前 token 的 logits
    fn forward(&self, token: usize, pos: usize) -> PyResult<Vec<f64>> {
        let mut c = self.cache.lock().unwrap();
        let logits_f32 = self.inner.forward_next(token, pos, &mut c);
        Ok(logits_f32.iter().map(|&x| x as f64).collect())
    }
}

#[pymodule]
fn vexel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tensor>()?;
    m.add_class::<TensorTape>()?;
    m.add_class::<PyGptWeights>()?;
    Ok(())
}
