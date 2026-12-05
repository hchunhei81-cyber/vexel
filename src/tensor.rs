//! Minimal 2D tensor. Strides, broadcasting, and views are intentionally unsupported.
//! Data is stored contiguously in row-major order; only shape validity is checked.

impl Tensor {
    /// Expands `(1, C)` to `(B, C)`; returns `(B, C)` unchanged.
    /// Only broadcasting along the first dimension is supported.
    pub fn broadcast_to(&self, rows: usize, cols: usize) -> Tensor {
        assert_eq!(self.cols(), cols, "broadcast cols mismatch");
        if self.rows() == rows {
            return self.clone();
        }
        assert_eq!(self.rows(), 1, "only broadcast from 1 row supported");
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            data.extend_from_slice(&self.data);
        }
        Tensor::from_vec(rows, cols, data)
    }

    /// Sums along dimension 0: `(B, C) -> (1, C)`.
    pub fn sum_rows(&self) -> Tensor {
        let (b, c) = (self.rows(), self.cols());
        let mut out = Tensor::zeros([1, c]);
        for i in 0..b {
            for j in 0..c {
                let v = self.at(i, j);
                let cur = out.at(0, j);
                out.set(0, j, cur + v);
            }
        }
        out
    }
    pub fn transpose(&self) -> Tensor {
        let (r, c) = (self.rows(), self.cols());
        let mut out = Tensor::zeros([c, r]);
        for i in 0..r {
            for j in 0..c {
                let v = self.at(i, j);
                out.set(j, i, v);
            }
        }
        out
    }

    pub fn scale_inplace(&mut self, s: f64) {
        for v in self.data.iter_mut() {
            *v *= s;
        }
    }
    pub fn split_cols(&self, h: usize) -> Vec<Tensor> {
        let (t, d) = (self.rows(), self.cols());
        assert_eq!(d % h, 0, "D must be divisible by H");
        let dh = d / h;
        (0..h)
            .map(|k| {
                let mut out = Tensor::zeros([t, dh]);
                for i in 0..t {
                    for j in 0..dh {
                        out.set(i, j, self.at(i, k * dh + j));
                    }
                }
                out
            })
            .collect()
    }

    /// Concatenates `H` tensors of shape `(T, D/H)` by columns into `(T, D)`.
    pub fn concat_cols(parts: &[Tensor]) -> Tensor {
        let h = parts.len();
        let t = parts[0].rows();
        let dh = parts[0].cols();
        for p in parts {
            assert_eq!(p.shape, vec![t, dh]);
        }
        let mut out = Tensor::zeros([t, h * dh]);
        for k in 0..h {
            for i in 0..t {
                for j in 0..dh {
                    out.set(i, k * dh + j, parts[k].at(i, j));
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub data: Vec<f64>,
    pub shape: Vec<usize>, // Currently supports only [rows, cols].
}

impl Tensor {
    pub fn zeros(shape: [usize; 2]) -> Self {
        let n = shape[0] * shape[1];
        Self {
            data: vec![0.0; n],
            shape: shape.to_vec(),
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols, "data len mismatch");
        Self {
            data,
            shape: vec![rows, cols],
        }
    }

    pub fn rows(&self) -> usize {
        self.shape[0]
    }
    pub fn cols(&self) -> usize {
        self.shape[1]
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols() + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        let cols = self.cols(); // Read the column count before ending the immutable borrow.
        self.data[i * cols + j] = v;
    }

    pub fn add_assign(&mut self, other: &Tensor) {
        assert_eq!(self.shape, other.shape, "add_assign shape mismatch");
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }
    pub fn gather_rows(&self, tokens: &[usize]) -> Tensor {
        let (v, d) = (self.rows(), self.cols());
        let t = tokens.len();
        let mut out = Tensor::zeros([t, d]);
        for i in 0..t {
            let row = tokens[i];
            assert!(row < v, "token {} out of range [0,{})", row, v);
            for j in 0..d {
                out.set(i, j, self.at(row, j));
            }
        }
        out
    }
}

/// (m,n) @ (n,p) -> (m,p)
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.cols(), b.rows(), "matmul shape mismatch");
    let (m, n, p) = (a.rows(), a.cols(), b.cols());
    let mut out = Tensor::zeros([m, p]);

    // Naive ikj order: the inner loop walks k, with contiguous rows in a and strided columns in b.
    // Leave it unoptimized for now; blocking and SIMD can be added later.
    for i in 0..m {
        for k in 0..n {
            let aik = a.at(i, k);
            if aik == 0.0 {
                continue;
            } // Skip sparse entries; this also helps for small matrices.
            let b_row = &b.data[k * p..(k + 1) * p];
            let out_row = &mut out.data[i * p..(i + 1) * p];
            for j in 0..p {
                out_row[j] += aik * b_row[j];
            }
        }
    }
    out
}

/// dL/dA = dL/dC @ B^T，dL/dB = A^T @ dL/dC
pub fn matmul_backward(a: &Tensor, b: &Tensor, grad_out: &Tensor) -> (Tensor, Tensor) {
    assert_eq!(
        grad_out.shape,
        vec![a.rows(), b.cols()],
        "grad shape mismatch"
    );
    let (m, n, p) = (a.rows(), a.cols(), b.cols());

    let mut grad_a = Tensor::zeros([m, n]);
    let mut grad_b = Tensor::zeros([n, p]);

    // grad_a[i,k] = sum_j grad_out[i,j] * b[k,j]
    for i in 0..m {
        for j in 0..p {
            let go = grad_out.at(i, j);
            if go == 0.0 {
                continue;
            }
            for k in 0..n {
                grad_a.data[i * n + k] += go * b.at(k, j);
            }
        }
    }

    // grad_b[k,j] = sum_i a[i,k] * grad_out[i,j]
    for i in 0..m {
        for k in 0..n {
            let ai = a.at(i, k);
            if ai == 0.0 {
                continue;
            }
            for j in 0..p {
                grad_b.data[k * p + j] += ai * grad_out.at(i, j);
            }
        }
    }

    (grad_a, grad_b)
}
